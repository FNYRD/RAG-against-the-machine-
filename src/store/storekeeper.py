"""StoreKeeper: saves, verifies, activates and loads the index versions of
one processed folder.
"""

import json
import os
import re
import shutil
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from numpy.typing import NDArray

from src.shared.defaults import (BM25_FILE, CHUNKS_FILE, POINTER_FILE,
                                 POINTER_TEMP_FILE, SETTINGS_FILE,
                                 STORE_READ_ERRORS, VECTORS_FILE,
                                 VECTORS_TEMP_FILE, VERSION_NAME,
                                 WRITING_DIR)
from src.shared.models import (ActiveVersionInput, ActiveVersionOutput,
                               AddVectorsInput, AddVectorsOutput,
                               Bm25DataMinerOutput, Chunk, IndexSettings,
                               LoadVersionInput, LoadVersionOutput,
                               SaveVersionInput, SaveVersionOutput,
                               VersionData)


class StoreKeeper:
    """Keeps every index version complete in its own folder of the
    processed folder, names the active one in a pointer file and keeps the
    last loaded version in memory.
    """

    def __init__(self) -> None:
        """Start with no version in memory and no failed version, both kept
        per processed folder.
        """
        self._loaded: Dict[str, VersionData] = {}
        self._failed: Dict[str, Tuple[str, str]] = {}
        self._lock: threading.Lock = threading.Lock()

    def active_version(self, data: ActiveVersionInput) -> ActiveVersionOutput:
        """Read the name of the active version from the pointer file.

        Args:
            data: The processed folder to ask.

        Returns:
            The name of the active version, or None when there is no index.

        Raises:
            OSError: If the pointer file exists but cannot be read.
        """
        return ActiveVersionOutput(
            version=self._read_pointer(data.processed_dir))

    def load_version(self, data: LoadVersionInput) -> LoadVersionOutput:
        """Load the active version, or give the copy kept in memory.

        Args:
            data: The processed folder to load from.

        Returns:
            The active version and no failure; the old version in memory
            (or None) with the reason when the active one cannot be
            loaded; None and no failure when there is no index.
        """
        with self._lock:
            return self._load_version(data.processed_dir)

    def _load_version(self, folder: str) -> LoadVersionOutput:
        """Do the work of load_version, with the lock already held.

        Args:
            folder: The processed folder to load from.

        Returns:
            The same as load_version.
        """
        old: Optional[VersionData] = self._loaded.get(folder)
        try:
            name: Optional[str] = self._read_pointer(folder)
        except OSError as error:
            return LoadVersionOutput(
                data=old, failure=f"pointer file cannot be read: {error}")
        if name is None:
            return LoadVersionOutput(data=None, failure=None)
        if old is not None and old.version == name:
            self._failed.pop(folder, None)
            return self._refresh_vectors(folder, old)
        failed: Optional[Tuple[str, str]] = self._failed.get(folder)
        if failed is not None and failed[0] == name:
            return LoadVersionOutput(data=old, failure=failed[1])
        try:
            if re.fullmatch(VERSION_NAME, name) is None:
                raise ValueError(f"not a version name: {name!r}")
            loaded: VersionData = self._read_version(
                os.path.join(folder, name), name)
        except STORE_READ_ERRORS as error:
            reason: str = f"index version {name} cannot be loaded: {error}"
            self._failed[folder] = (name, reason)
            return LoadVersionOutput(data=old, failure=reason)
        self._loaded[folder] = loaded
        self._failed.pop(folder, None)
        return LoadVersionOutput(data=loaded, failure=None)

    def save_version(self, data: SaveVersionInput) -> SaveVersionOutput:
        """Activate an equal version, or write, verify and activate a new
        one.

        Args:
            data: The processed folder, the chunks, the BM25 data and the
                settings of the version.

        An existing version that this object failed to load is never
        reused: a new generation is written in its place.

        Returns:
            The name of the version left active and whether it already was.

        Raises:
            RuntimeError: If the new version fails its verification; it is
                removed and the previous one stays active.
            OSError: If the disk cannot be written.
            KeyboardInterrupt: Raised again after removing what was
                half-written.
        """
        folder: str = data.processed_dir
        self._remove_leftovers(folder)
        versions: Dict[str, int] = self._list_versions(folder)
        generation: int = max(versions.values(), default=0)
        current: List[str] = sorted(
            name for name in versions if versions[name] == generation)
        hashes: Dict[str, str] = {
            path: entry[0] for path, entry in data.chunks.items()}
        new_generation: bool = (
            not current
            or self._read_hashes(os.path.join(folder, current[0])) != hashes)
        failed: Optional[Tuple[str, str]] = self._failed.get(folder)
        if not new_generation:
            name: str
            for name in current:
                if (self._read_settings(os.path.join(folder, name))
                        == data.settings
                        and (failed is None or failed[0] != name)):
                    return self._activate(folder, name)
        new_name: str = f"v{generation}_{data.settings.max_chunk_size}"
        if new_generation or new_name in versions:
            generation += 1
            new_name = f"v{generation}_{data.settings.max_chunk_size}"
            new_generation = True
        self._write_version(folder, new_name, data)
        if new_generation:
            self._remove_old_generations(folder, versions, generation)
        return SaveVersionOutput(version=new_name, up_to_date=False)

    def add_vectors(self, data: AddVectorsInput) -> AddVectorsOutput:
        """Add the vectors to a version, written apart and made visible
        with one os.replace.

        Args:
            data: The processed folder, the version and its vectors.

        Returns:
            The name of the version that now has vectors.

        Raises:
            FileNotFoundError: If the version does not exist.
            ValueError: If a chunk of the version has no vectors, or a
                vector belongs to no chunk of the version.
            OSError: If the disk cannot be written.
            KeyboardInterrupt: Raised again after removing the temporary
                file.
        """
        version_dir: str = os.path.join(data.processed_dir, data.version)
        if (re.fullmatch(VERSION_NAME, data.version) is None
                or not os.path.isdir(version_dir)):
            raise FileNotFoundError(
                f"index version {data.version} not found in "
                f"{data.processed_dir}")
        chunk_ids: Set[str] = self._read_chunk_ids(version_dir)
        vector_ids: Set[str] = {
            chunk_id for entry in data.vectors.values()
            for chunk_id in entry[1]}
        if chunk_ids != vector_ids:
            raise ValueError(
                f"vectors do not match the chunks of {data.version}: "
                f"{len(chunk_ids - vector_ids)} chunks without vectors, "
                f"{len(vector_ids - chunk_ids)} vectors without chunk")
        temp_path: str = os.path.join(version_dir, VECTORS_TEMP_FILE)
        try:
            with open(temp_path, "wb") as file:
                np.save(file, np.array(data.vectors, dtype=object),
                        allow_pickle=True)
            os.replace(temp_path, os.path.join(version_dir, VECTORS_FILE))
        except BaseException:
            self._remove_file(temp_path)
            raise
        return AddVectorsOutput(version=data.version)

    def _refresh_vectors(
            self, folder: str, old: VersionData) -> LoadVersionOutput:
        """Give the version in memory, adding its vectors when the
        background process wrote them after it was loaded.

        Args:
            folder: The processed folder.
            old: The version in memory, named by the pointer file.

        Returns:
            The version in memory, with its vectors if they now exist.
        """
        vectors_path: str = os.path.join(folder, old.version, VECTORS_FILE)
        if old.vectors is not None or not os.path.isfile(vectors_path):
            return LoadVersionOutput(data=old, failure=None)
        try:
            refreshed: VersionData = old._replace(vectors=self._read_vectors(
                vectors_path, folder, old.version))
        except STORE_READ_ERRORS as error:
            return LoadVersionOutput(
                data=old,
                failure=f"vectors of {old.version} cannot be loaded: {error}")
        self._loaded[folder] = refreshed
        return LoadVersionOutput(data=refreshed, failure=None)

    @staticmethod
    def _read_pointer(folder: str) -> Optional[str]:
        """Read the version name written in the pointer file.

        Args:
            folder: The processed folder.

        Returns:
            The name, or None when the pointer file does not exist.

        Raises:
            OSError: If the pointer file exists but cannot be read.
        """
        try:
            with open(os.path.join(folder, POINTER_FILE), "r",
                      encoding="utf-8") as file:
                return file.read().strip()
        except (FileNotFoundError, NotADirectoryError):
            return None

    @staticmethod
    def _write_pointer(folder: str, name: str) -> None:
        """Name a version in the pointer file with one os.replace.

        Args:
            folder: The processed folder.
            name: The version to make active.

        Raises:
            OSError: If the disk cannot be written; the pointer is then
                unchanged.
        """
        temp_path: str = os.path.join(folder, POINTER_TEMP_FILE)
        try:
            with open(temp_path, "w", encoding="utf-8") as file:
                file.write(name)
            os.replace(temp_path, os.path.join(folder, POINTER_FILE))
        except BaseException:
            StoreKeeper._remove_file(temp_path)
            raise

    def _activate(self, folder: str, name: str) -> SaveVersionOutput:
        """Make an existing version active, if it is not already.

        Args:
            folder: The processed folder.
            name: The version with the same corpus and settings.

        Returns:
            The name and whether it was already active.
        """
        if self._read_pointer(folder) == name:
            return SaveVersionOutput(version=name, up_to_date=True)
        self._write_pointer(folder, name)
        return SaveVersionOutput(version=name, up_to_date=False)

    def _write_version(
            self, folder: str, name: str, data: SaveVersionInput) -> None:
        """Write a version in the temporary folder, verify it, give it its
        final name and make it active.

        Args:
            folder: The processed folder.
            name: The final name of the version.
            data: The chunks, BM25 data and settings to write.

        Raises:
            RuntimeError: If the verification fails.
            OSError: If the disk cannot be written.
            KeyboardInterrupt: Raised again after removing the temporary
                folder.
        """
        temp_dir: str = os.path.join(folder, WRITING_DIR)
        try:
            os.makedirs(temp_dir)
            self._write_json(os.path.join(temp_dir, CHUNKS_FILE), {
                path: [entry[0], [
                    chunk.model_dump(exclude={"max_chunk_size"})
                    for chunk in entry[1]]]
                for path, entry in data.chunks.items()})
            self._write_json(os.path.join(temp_dir, BM25_FILE), {
                "tf": data.bm25.tf, "idf": data.bm25.idf,
                "lengths": data.bm25.lengths, "avgdl": data.bm25.avgdl,
                "keywords": sorted(data.bm25.keywords)})
            self._write_json(os.path.join(temp_dir, SETTINGS_FILE),
                             data.settings.model_dump())
            self._verify(temp_dir, data)
            os.rename(temp_dir, os.path.join(folder, name))
        except BaseException:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise
        self._write_pointer(folder, name)

    def _verify(self, temp_dir: str, data: SaveVersionInput) -> None:
        """Load the written version back and check it against what was
        given.

        Args:
            temp_dir: The temporary folder of the version.
            data: What was given to save.

        Raises:
            RuntimeError: If it cannot be loaded or its parts disagree.
        """
        try:
            written: VersionData = self._read_version(temp_dir, WRITING_DIR)
        except STORE_READ_ERRORS as error:
            raise RuntimeError(
                f"index verification failed: {error}") from error
        chunk_ids: Set[str] = {
            chunk.id for entry in written.chunks.values()
            for chunk in entry[1]}
        if (written.chunks != data.chunks or written.bm25 != data.bm25
                or written.settings != data.settings
                or chunk_ids != set(written.bm25.lengths)):
            raise RuntimeError(
                "index verification failed: the written chunks, BM25 data "
                "and settings do not match")

    def _read_version(self, version_dir: str, name: str) -> VersionData:
        """Read the four files of a version.

        Args:
            version_dir: The folder of the version.
            name: The name of the version.

        Returns:
            The version, with vectors None when they were not added yet.

        Raises:
            OSError, ValueError, KeyError, TypeError, AttributeError,
            IndexError, EOFError, pickle.UnpicklingError: If a file is
                missing or damaged.
        """
        settings: IndexSettings = IndexSettings.model_validate_json(
            self._read_text(os.path.join(version_dir, SETTINGS_FILE)))
        raw_chunks: Dict[str, Any] = json.loads(
            self._read_text(os.path.join(version_dir, CHUNKS_FILE)))
        chunks: Dict[str, Tuple[str, List[Chunk]]] = {}
        path: str
        entry: Any
        for path, entry in raw_chunks.items():
            chunks[path] = (entry[0], [
                Chunk(**fields, max_chunk_size=settings.max_chunk_size)
                for fields in entry[1]])
        raw_bm25: Dict[str, Any] = json.loads(
            self._read_text(os.path.join(version_dir, BM25_FILE)))
        bm25: Bm25DataMinerOutput = Bm25DataMinerOutput(
            tf=raw_bm25["tf"], idf=raw_bm25["idf"],
            lengths=raw_bm25["lengths"], avgdl=float(raw_bm25["avgdl"]),
            keywords=frozenset(raw_bm25["keywords"]))
        vectors_path: str = os.path.join(version_dir, VECTORS_FILE)
        vectors: Optional[
            Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]] = (
            self._read_vectors(vectors_path, version_dir, name)
            if os.path.isfile(vectors_path) else None)
        return VersionData(version=name, chunks=chunks, bm25=bm25,
                           vectors=vectors, settings=settings)

    @staticmethod
    def _read_vectors(
            vectors_path: str, folder: str, name: str
    ) -> Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]:
        """Read and check the vectors file of a version.

        Args:
            vectors_path: The vectors file.
            folder: The folder given to the check model.
            name: The name of the version.

        Returns:
            The vectors, path to (hash, {chunk id: float32 matrix}).

        Raises:
            OSError, ValueError, EOFError, pickle.UnpicklingError: If the
                file is missing or damaged.
        """
        raw: Any = np.load(vectors_path, allow_pickle=True).item()
        return AddVectorsInput(processed_dir=folder, version=name,
                               vectors=raw).vectors

    @staticmethod
    def _read_hashes(version_dir: str) -> Optional[Dict[str, str]]:
        """Read the {path: hash} of a version.

        Args:
            version_dir: The folder of the version.

        Returns:
            The hashes, or None when the chunks file cannot be read.
        """
        try:
            raw_chunks: Dict[str, Any] = json.loads(StoreKeeper._read_text(
                os.path.join(version_dir, CHUNKS_FILE)))
            return {path: str(entry[0]) for path, entry in raw_chunks.items()}
        except STORE_READ_ERRORS:
            return None

    @staticmethod
    def _read_settings(version_dir: str) -> Optional[IndexSettings]:
        """Read the settings of a version.

        Args:
            version_dir: The folder of the version.

        Returns:
            The settings, or None when the file cannot be read.
        """
        try:
            return IndexSettings.model_validate_json(StoreKeeper._read_text(
                os.path.join(version_dir, SETTINGS_FILE)))
        except STORE_READ_ERRORS:
            return None

    @staticmethod
    def _read_chunk_ids(version_dir: str) -> Set[str]:
        """Read the chunk ids of a version without building the chunks.

        Args:
            version_dir: The folder of the version.

        Returns:
            Every chunk id of the version.

        Raises:
            OSError: If the chunks file cannot be read.
            ValueError: If the chunks file is damaged.
        """
        try:
            raw_chunks: Dict[str, Any] = json.loads(StoreKeeper._read_text(
                os.path.join(version_dir, CHUNKS_FILE)))
            return {str(fields["id"]) for entry in raw_chunks.values()
                    for fields in entry[1]}
        except (KeyError, TypeError, IndexError, AttributeError) as error:
            raise ValueError(
                f"chunks file of {version_dir} is damaged: {error}"
            ) from error

    @staticmethod
    def _list_versions(folder: str) -> Dict[str, int]:
        """List the folders with a final version name and their generation.

        Args:
            folder: The processed folder.

        Returns:
            Version name to its generation number; empty when the folder
            does not exist.
        """
        try:
            names: List[str] = os.listdir(folder)
        except (FileNotFoundError, NotADirectoryError):
            return {}
        versions: Dict[str, int] = {}
        name: str
        for name in names:
            match: Optional[re.Match[str]] = re.fullmatch(VERSION_NAME, name)
            if match is not None and os.path.isdir(
                    os.path.join(folder, name)):
                versions[name] = int(match.group(1))
        return versions

    @staticmethod
    def _remove_leftovers(folder: str) -> None:
        """Remove what a dead run left: the temporary version folder, the
        temporary pointer and the temporary vectors file of each version.

        Args:
            folder: The processed folder.
        """
        shutil.rmtree(os.path.join(folder, WRITING_DIR), ignore_errors=True)
        StoreKeeper._remove_file(os.path.join(folder, POINTER_TEMP_FILE))
        name: str
        for name in StoreKeeper._list_versions(folder):
            StoreKeeper._remove_file(
                os.path.join(folder, name, VECTORS_TEMP_FILE))

    @staticmethod
    def _remove_old_generations(
            folder: str, versions: Dict[str, int], generation: int) -> None:
        """Remove every version of an older generation.

        Args:
            folder: The processed folder.
            versions: The versions that existed before the new one.
            generation: The generation of the new active version.
        """
        name: str
        for name in versions:
            if versions[name] < generation:
                shutil.rmtree(os.path.join(folder, name), ignore_errors=True)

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
    def _read_text(path: str) -> str:
        """Read a whole UTF-8 text file.

        Args:
            path: The file to read.

        Returns:
            Its text.

        Raises:
            OSError: If it cannot be read.
            UnicodeDecodeError: If it is not UTF-8.
        """
        with open(path, "r", encoding="utf-8") as file:
            return file.read()

    @staticmethod
    def _write_json(path: str, content: Any) -> None:
        """Write a value as JSON.

        Args:
            path: The file to write.
            content: The value.

        Raises:
            OSError: If the disk cannot be written.
        """
        with open(path, "w", encoding="utf-8") as file:
            json.dump(content, file)
