"""Cache: query results on disk per index version."""

import json
import os
import shutil
import threading
from typing import Any, List, Optional

from pydantic import TypeAdapter, ValidationError

from src.logs.run_log import RunLog
from src.shared.defaults import (CACHE_ANSWER_FIELD, CACHE_CORRUPT_MESSAGE,
                                 CACHE_DIR, CACHE_HIT_MESSAGE,
                                 CACHE_KEY_SEPARATOR, CACHE_NO_ENTRY,
                                 CACHE_READ_ERRORS,
                                 CACHE_SUFFIX, CACHE_TEMP_SUFFIX,
                                 CACHE_VERSION_FAILED_MESSAGE,
                                 CACHE_WRITE_FAILED_MESSAGE, LOG_INFO_TYPE,
                                 LOG_WARNING_TYPE, VERSION_NAME)
from src.shared.hashing import content_hash
from src.shared.models import (ActiveVersionInput, ContentHashInput,
                               GetAnswerInput, GetAnswerOutput,
                               GetSearchInput, GetSearchOutput, MinimalSource,
                               PutAnswerInput, PutAnswerOutput,
                               PutSearchInput, PutSearchOutput, RunLogInput)
from src.store.storekeeper import StoreKeeper


class Cache:
    """Stores the result of a search or an answer in the folder of the active
    index version and serves it again for the same call.

    Attributes:
        store_keeper: Tells which index version is active.
        run_log: Receives the warnings and the hit events.
        lock: Keeps two writes at once from sharing a temporary file.
        sources_adapter: Checks the stored list of sources.
    """

    def __init__(self, store_keeper: StoreKeeper, run_log: RunLog) -> None:
        """Keep the two objects; read and create nothing on disk.

        Args:
            store_keeper: Tells which index version is active.
            run_log: Receives the warnings and the hit events.
        """
        self.store_keeper: StoreKeeper = store_keeper
        self.run_log: RunLog = run_log
        self.lock: threading.Lock = threading.Lock()
        self.sources_adapter: TypeAdapter[List[MinimalSource]] = TypeAdapter(
            List[MinimalSource])

    def get_search(self, data: GetSearchInput) -> GetSearchOutput:
        """Look for the stored sources of a search in the active version.

        Args:
            data: The folder and the data that identify the search.

        Returns:
            The stored sources, or None when there is no entry, no active
            version or the entry cannot be read; never raises.
        """
        version: Optional[str] = self._active(data.processed_dir)
        if version is None:
            return GetSearchOutput(sources=None)
        path: str = self._entry_path(
            data.processed_dir, version, self._search_hash(data))
        content: Any = self._read(path)
        if content is CACHE_NO_ENTRY:
            return GetSearchOutput(sources=None)
        try:
            sources: List[MinimalSource] = (
                self.sources_adapter.validate_python(content))
        except ValidationError as error:
            self._record(LOG_WARNING_TYPE, CACHE_CORRUPT_MESSAGE.format(
                path=path, cause=error.errors()[0]["msg"]))
            return GetSearchOutput(sources=None)
        self._record(LOG_INFO_TYPE, CACHE_HIT_MESSAGE.format(version=version))
        return GetSearchOutput(sources=sources)

    def put_search(self, data: PutSearchInput) -> PutSearchOutput:
        """Store the sources of a search if its version is still active and
        remove the folders of the other versions.

        Args:
            data: The search, its version and its sources.

        Returns:
            Whether the entry was written; never raises.
        """
        if not self._is_current(data.processed_dir, data.version):
            return PutSearchOutput(stored=False)
        path: str = self._entry_path(
            data.processed_dir, data.version, self._search_hash(data))
        stored: bool = self._write(
            path, [source.model_dump() for source in data.sources])
        return PutSearchOutput(stored=stored)

    def get_answer(self, data: GetAnswerInput) -> GetAnswerOutput:
        """Look for the stored answer of a call in the active version.

        Args:
            data: The folder, the search data and the generation settings.

        Returns:
            The stored answer, or None when there is no entry, no active
            version or the entry cannot be read; never raises.
        """
        version: Optional[str] = self._active(data.processed_dir)
        if version is None:
            return GetAnswerOutput(answer=None)
        path: str = self._entry_path(
            data.processed_dir, version, self._answer_hash(data))
        content: Any = self._read(path)
        if content is CACHE_NO_ENTRY:
            return GetAnswerOutput(answer=None)
        answer: Any = (
            content.get(CACHE_ANSWER_FIELD)
            if isinstance(content, dict) else None)
        if not isinstance(answer, str):
            self._record(LOG_WARNING_TYPE, CACHE_CORRUPT_MESSAGE.format(
                path=path, cause=CACHE_ANSWER_FIELD))
            return GetAnswerOutput(answer=None)
        self._record(LOG_INFO_TYPE, CACHE_HIT_MESSAGE.format(version=version))
        return GetAnswerOutput(answer=answer)

    def put_answer(self, data: PutAnswerInput) -> PutAnswerOutput:
        """Store an answer if its version is still active and remove the
        folders of the other versions.

        Args:
            data: The call, its version and its answer.

        Returns:
            Whether the entry was written; never raises.
        """
        if not self._is_current(data.processed_dir, data.version):
            return PutAnswerOutput(stored=False)
        path: str = self._entry_path(
            data.processed_dir, data.version, self._answer_hash(data))
        stored: bool = self._write(path, {CACHE_ANSWER_FIELD: data.answer})
        return PutAnswerOutput(stored=stored)

    def _active(self, processed_dir: str) -> Optional[str]:
        """Ask the store for the active version.

        Args:
            processed_dir: The processed folder.

        Returns:
            The name of the active version, or None when there is none, its
            name is not a version name or the pointer cannot be read (a
            warning is recorded in that last case).
        """
        try:
            version: Optional[str] = self.store_keeper.active_version(
                ActiveVersionInput(processed_dir=processed_dir)).version
        except OSError as error:
            self._record(LOG_WARNING_TYPE,
                         CACHE_VERSION_FAILED_MESSAGE.format(cause=error))
            return None
        if version is None or VERSION_NAME.fullmatch(version) is None:
            return None
        return version

    def _is_current(self, processed_dir: str, version: str) -> bool:
        """Tell if a version is the active one and remove the folders of the
        other versions.

        Args:
            processed_dir: The processed folder.
            version: The version a result was computed with.

        Returns:
            True if it is the active version.
        """
        active: Optional[str] = self._active(processed_dir)
        if active is None:
            return False
        self._clean(processed_dir, active)
        return active == version

    @staticmethod
    def _entry_path(processed_dir: str, version: str, name: str) -> str:
        """Build the path of an entry.

        Args:
            processed_dir: The processed folder.
            version: The version that holds the entry.
            name: The hash that names the entry.

        Returns:
            The path of the entry file.
        """
        return os.path.join(
            processed_dir, CACHE_DIR, version, name + CACHE_SUFFIX)

    @staticmethod
    def _hash_text(text: str) -> str:
        """Hash a text that identifies an entry.

        Args:
            text: The text to hash.

        Returns:
            The SHA-256 of the text, as 64 hexadecimal characters.
        """
        return content_hash(ContentHashInput(
            content=text.encode("utf-8", errors="surrogatepass")))

    def _search_hash(self, data: GetSearchInput) -> str:
        """Name the entry of a search.

        Args:
            data: The search.

        Returns:
            The hash of the method, the query and k.
        """
        return self._hash_text(
            data.method + data.query + CACHE_KEY_SEPARATOR + str(data.k))

    def _answer_hash(self, data: GetAnswerInput) -> str:
        """Name the entry of an answer.

        Args:
            data: The search and the generation settings.

        Returns:
            The hash of the model, the parameters and the hash of the search.
        """
        return self._hash_text(
            data.model + data.parameters + self._search_hash(data))

    def _read(self, path: str) -> Any:
        """Read an entry file.

        Args:
            path: The entry file.

        Returns:
            Its JSON content (which may be None), or CACHE_NO_ENTRY when the
            file does not exist or cannot be read (a warning is recorded in
            that last case).
        """
        try:
            with open(path, "r", encoding="utf-8") as file:
                return json.load(file)
        except FileNotFoundError:
            return CACHE_NO_ENTRY
        except CACHE_READ_ERRORS as error:
            self._record(LOG_WARNING_TYPE, CACHE_CORRUPT_MESSAGE.format(
                path=path, cause=error))
            return CACHE_NO_ENTRY

    def _write(self, path: str, content: Any) -> bool:
        """Write an entry apart and make it visible at once.

        Args:
            path: The entry file.
            content: The JSON value to store.

        Returns:
            True if the entry was written; False, with a warning, when the
            folder cannot be written or the disk is full.
        """
        temp_path: str = path + CACHE_TEMP_SUFFIX
        with self.lock:
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(temp_path, "w", encoding="utf-8") as file:
                    json.dump(content, file)
                os.replace(temp_path, path)
            except OSError as error:
                self._remove_file(temp_path)
                self._record(LOG_WARNING_TYPE,
                             CACHE_WRITE_FAILED_MESSAGE.format(
                                 path=path, cause=error))
                return False
            except BaseException:
                self._remove_file(temp_path)
                raise
        return True

    @staticmethod
    def _remove_file(path: str) -> None:
        """Remove a file if it exists, ignoring any failure.

        Args:
            path: The file to remove.
        """
        try:
            os.remove(path)
        except OSError:
            pass

    @staticmethod
    def _clean(processed_dir: str, active: str) -> None:
        """Remove the folders of the versions that are not the active one.

        Args:
            processed_dir: The processed folder.
            active: Name of the active version, which stays.
        """
        cache_dir: str = os.path.join(processed_dir, CACHE_DIR)
        try:
            names: List[str] = os.listdir(cache_dir)
        except OSError:
            return
        name: str
        for name in names:
            path: str = os.path.join(cache_dir, name)
            if name != active and os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)

    def _record(self, log_type: str, message: str) -> None:
        """Send an event to the run log.

        Args:
            log_type: Kind of event.
            message: Text of the event.
        """
        self.run_log.record(RunLogInput(type=log_type, message=message))
