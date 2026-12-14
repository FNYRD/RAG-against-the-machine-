"""Search service: the operations behind search and search_dataset."""

import json
import os
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

from pydantic import ValidationError
from tqdm import tqdm

from src.cache.cache import Cache
from src.logs.run_log import RunLog
from src.retrieval.bm25_retriever import Bm25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.retriever import Retriever
from src.retrieval.semantic_retriever import SemanticRetriever
from src.shared.defaults import (BAD_DATASET_MESSAGE, BAD_JSON_MESSAGE,
                                 BAD_TEXT_MESSAGE, DATASET_FOLDER_MESSAGE,
                                 DUPLICATE_QUESTION_MESSAGE,
                                 EMPTY_QUESTION_MESSAGE,
                                 FEWER_RESULTS_MESSAGE, LOG_INFO_TYPE,
                                 LOG_WARNING_TYPE, METHOD_UNAVAILABLE_MESSAGE,
                                 NO_DATASET_MESSAGE, NO_INDEX_MESSAGE,
                                 NO_QUESTIONS_MESSAGE, NO_TERM_MESSAGE,
                                 NO_VECTORS_REASON, NONSENSE_QUESTION_MESSAGE,
                                 RESULTS_CAPPED_MESSAGE,
                                 SAVE_DIRECTORY_MESSAGE,
                                 SEARCH_PROGRESS_LABEL)
from src.shared.models import (ActiveIndexInput, ActiveIndexOutput,
                               ActiveVersionInput, AnsweredQuestion,
                               GetSearchInput, LoadVersionInput,
                               LoadVersionOutput, MinimalSearchResults,
                               MinimalSource, PutSearchInput, RagDataset,
                               RunLogInput, SearchDatasetInput,
                               SearchDatasetOutput, SearchInput, SearchOutput,
                               StudentSearchResults, TokenizeInput,
                               UnansweredQuestion, VersionData)
from src.shared.tokenizer import tokenize
from src.store.storekeeper import StoreKeeper

if TYPE_CHECKING:
    from src.indexing.embedder import Embedder


class SearchService:
    """Checks the cache, loads the index, picks the retriever of the method
    and returns or writes the sources.
    """

    def __init__(self, run_log: RunLog) -> None:
        """Create the storekeeper and the cache; read nothing.

        Args:
            run_log: Receives every warning.
        """
        self._run_log: RunLog = run_log
        self._store: StoreKeeper = StoreKeeper()
        self._cache: Cache = Cache(self._store, run_log)
        self._embedder: Optional["Embedder"] = None
        self._lock: threading.Lock = threading.Lock()

    def search(self, data: SearchInput) -> SearchOutput:
        """Find the sources of one query.

        Args:
            data: The query, k, the method and the processed folder.

        Returns:
            At most k sources, best first.

        Raises:
            FileNotFoundError: If there is no index.
            ValueError: If no query word is in the index.
            RuntimeError: If the semantic part of the method fails.
        """
        key: GetSearchInput = GetSearchInput(
            processed_dir=data.processed_dir, method=data.method,
            query=data.query, k=data.k)
        cached: Optional[List[MinimalSource]] = (
            self._cache.get_search(key).sources)
        if cached is not None:
            return SearchOutput(sources=cached)
        loaded: LoadVersionOutput = self._load(data.processed_dir)
        version: VersionData = self._version(data.method, loaded)
        if not self._has_indexed_word(data.query, version):
            raise ValueError(NO_TERM_MESSAGE)
        retriever: Retriever = self._create_retriever(data.method, loaded)
        total: int = self._count_chunks(version)
        self._report_cap(data.k, total)
        return SearchOutput(sources=self._retrieve(
            retriever, version, key, total, None))

    def search_dataset(
        self, data: SearchDatasetInput
    ) -> SearchDatasetOutput:
        """Find the sources of every question of a dataset and write them.

        Args:
            data: The dataset, k, the method and the folders.

        Returns:
            The number of questions written and the path of the file.

        Raises:
            FileNotFoundError: If the dataset or the index does not exist.
            IsADirectoryError: If the dataset path is a folder.
            ValueError: If the dataset is not a valid RagDataset.
            RuntimeError: If the semantic part of the method fails.
            OSError: If the results cannot be written.
        """
        dataset: RagDataset = self._read_dataset(data.dataset_path)
        path: str = self._prepare_output(
            data.save_directory, data.dataset_path)
        results: StudentSearchResults = StudentSearchResults(
            search_results=[], k=data.k, method=data.method,
            processed_dir=data.processed_dir)
        if not dataset.rag_questions:
            self._record(LOG_WARNING_TYPE, NO_QUESTIONS_MESSAGE)
        else:
            self._fill(results, dataset, data)
        self._write(path, results.model_dump_json())
        return SearchDatasetOutput(
            questions=len(results.search_results), path=path)

    def active_index(self, data: ActiveIndexInput) -> ActiveIndexOutput:
        """Tell whether there is an index that can be searched.

        Args:
            data: The processed folder to ask.

        Returns:
            Whether there is an index and why the last one failed to load.
        """
        loaded: LoadVersionOutput = self._store.load_version(
            LoadVersionInput(processed_dir=data.processed_dir))
        return ActiveIndexOutput(
            active=loaded.data is not None, failure=loaded.failure)

    def _fill(self, results: StudentSearchResults, dataset: RagDataset,
              data: SearchDatasetInput) -> None:
        """Run the checks of the run once and search every question.

        Args:
            results: The results to fill.
            dataset: The questions.
            data: The values of the command.
        """
        loaded: LoadVersionOutput = self._load(data.processed_dir)
        version: VersionData = self._version(data.method, loaded)
        retriever: Retriever = self._create_retriever(data.method, loaded)
        total: int = self._count_chunks(version)
        self._report_cap(data.k, total)
        results.index_version = version.version
        results.max_chunk_size = version.settings.max_chunk_size
        seen: Set[str] = set()
        question: AnsweredQuestion | UnansweredQuestion
        for question in tqdm(
                dataset.rag_questions, desc=SEARCH_PROGRESS_LABEL):
            question_id: str = question.question_id
            if question_id in seen:
                self._record(LOG_WARNING_TYPE, DUPLICATE_QUESTION_MESSAGE,
                             question_id)
                continue
            seen.add(question_id)
            sources: List[MinimalSource] = []
            if not question.question.strip():
                self._record(LOG_WARNING_TYPE, EMPTY_QUESTION_MESSAGE,
                             question_id)
            elif not self._has_indexed_word(question.question, version):
                self._record(LOG_WARNING_TYPE, NONSENSE_QUESTION_MESSAGE,
                             question_id)
            else:
                sources = self._search_question(
                    retriever, version, GetSearchInput(
                        processed_dir=data.processed_dir, method=data.method,
                        query=question.question, k=data.k),
                    total, question_id)
            source: MinimalSource
            for source in sources:
                results.file_hashes[source.file_path] = (
                    version.chunks[source.file_path][0])
            results.search_results.append(MinimalSearchResults(
                question_id=question_id, question=question.question,
                retrieved_sources=sources))

    def _search_question(
        self, retriever: Retriever, version: VersionData,
        key: GetSearchInput, total: int, question_id: str
    ) -> List[MinimalSource]:
        """Serve one question from the cache, or retrieve it.

        The cache is read only while the loaded version is still the active
        one, so every source belongs to the version of the results file.

        Args:
            retriever: Retriever of the method.
            version: The loaded version.
            key: The data that identify the search.
            total: Number of chunks of the version.
            question_id: Identifier of the question.

        Returns:
            At most k sources, best first.
        """
        active: Optional[str] = self._store.active_version(
            ActiveVersionInput(processed_dir=key.processed_dir)).version
        if active == version.version:
            cached: Optional[List[MinimalSource]] = (
                self._cache.get_search(key).sources)
            if cached is not None:
                return cached
        return self._retrieve(retriever, version, key, total, question_id)

    def _retrieve(
        self, retriever: Retriever, version: VersionData,
        key: GetSearchInput, total: int, question_id: Optional[str]
    ) -> List[MinimalSource]:
        """Search with k capped to the number of chunks and store only a
        complete result, so the warnings of a short one are never lost.

        Args:
            retriever: Retriever of the method.
            version: The loaded version.
            key: The data that identify the search.
            total: Number of chunks of the version.
            question_id: Identifier of the question, or None.

        Returns:
            At most k sources, best first.
        """
        limit: int = min(key.k, total)
        sources: List[MinimalSource] = (
            retriever.search(key.query, limit) if limit else [])
        if len(sources) < limit:
            self._record(
                LOG_WARNING_TYPE,
                FEWER_RESULTS_MESSAGE.format(found=len(sources), k=limit),
                question_id)
        if len(sources) == key.k:
            self._cache.put_search(PutSearchInput(
                processed_dir=key.processed_dir, method=key.method,
                query=key.query, k=key.k, version=version.version,
                sources=sources))
        return sources

    def _load(self, processed_dir: str) -> LoadVersionOutput:
        """Load the active version and report why a newer one failed.

        Args:
            processed_dir: The processed folder.

        Returns:
            What the storekeeper loaded.
        """
        loaded: LoadVersionOutput = self._store.load_version(
            LoadVersionInput(processed_dir=processed_dir))
        if loaded.failure is not None:
            self._record(LOG_WARNING_TYPE, loaded.failure)
        return loaded

    @staticmethod
    def _version(method: str, loaded: LoadVersionOutput) -> VersionData:
        """Give the loaded version.

        Args:
            method: One of METHODS.
            loaded: What the storekeeper loaded.

        Returns:
            The version.

        Raises:
            RuntimeError: If the version exists but cannot be loaded and
                the method needs the semantic part.
            FileNotFoundError: If there is none.
        """
        if loaded.data is None:
            if method != "lexical" and loaded.failure is not None:
                raise RuntimeError(METHOD_UNAVAILABLE_MESSAGE.format(
                    method=method, reason=loaded.failure))
            raise FileNotFoundError(NO_INDEX_MESSAGE)
        return loaded.data

    def _create_retriever(
        self, method: str, loaded: LoadVersionOutput
    ) -> Retriever:
        """Create the retriever of a method; the only place that names the
        retriever classes.

        Args:
            method: One of METHODS, already checked.
            loaded: What the storekeeper loaded.

        Returns:
            The retriever.

        Raises:
            RuntimeError: If the method needs the semantic part and the
                vectors or the embedding model are not available.
        """
        version: VersionData = self._version(method, loaded)
        if method == "lexical":
            return Bm25Retriever(version.chunks, version.bm25)
        if version.vectors is None:
            raise RuntimeError(METHOD_UNAVAILABLE_MESSAGE.format(
                method=method, reason=loaded.failure or NO_VECTORS_REASON))
        with self._lock:
            if self._embedder is None:
                from src.indexing.embedder import Embedder
                try:
                    self._embedder = Embedder()
                except FileNotFoundError as error:
                    raise RuntimeError(METHOD_UNAVAILABLE_MESSAGE.format(
                        method=method, reason=error)) from error
        if method == "semantic":
            return SemanticRetriever(
                version.vectors, version.chunks, self._embedder)
        return HybridRetriever(
            version.chunks, version.bm25, version.vectors, self._embedder)

    @staticmethod
    def _has_indexed_word(query: str, version: VersionData) -> bool:
        """Tell if some word of a query is in the index.

        Args:
            query: Text of the question.
            version: The loaded version.

        Returns:
            True if at least one word is in the vocabulary.
        """
        words: List[str] = tokenize(
            TokenizeInput(text=query, keywords=version.bm25.keywords))
        word: str
        for word in words:
            if word in version.bm25.idf:
                return True
        return False

    @staticmethod
    def _count_chunks(version: VersionData) -> int:
        """Count the chunks of a version.

        Args:
            version: The loaded version.

        Returns:
            The number of chunks.
        """
        return len(version.bm25.lengths)

    def _report_cap(self, k: int, total: int) -> None:
        """Tell that only the existing chunks are returned when k is above
        their number.

        Args:
            k: Number of sources asked for.
            total: Number of chunks of the version.
        """
        if k > total:
            self._record(
                LOG_INFO_TYPE, RESULTS_CAPPED_MESSAGE.format(total=total))

    def _record(self, event_type: str, message: str,
                question_id: Optional[str] = None) -> None:
        """Send one event to the run log.

        Args:
            event_type: One of the log types.
            message: Text of the event.
            question_id: Identifier of the question, or None.
        """
        self._run_log.record(RunLogInput(
            type=event_type, message=message, question_id=question_id))

    @staticmethod
    def _read_dataset(path: str) -> RagDataset:
        """Read and validate the questions.

        Args:
            path: JSON file of the dataset.

        Returns:
            The dataset.

        Raises:
            FileNotFoundError: If the path does not exist.
            IsADirectoryError: If the path is a folder.
            ValueError: If the content is not a valid RagDataset.
            OSError: If the file cannot be read.
        """
        if os.path.isdir(path):
            raise IsADirectoryError(DATASET_FOLDER_MESSAGE.format(path=path))
        if not os.path.isfile(path):
            raise FileNotFoundError(NO_DATASET_MESSAGE.format(path=path))
        content: Any
        try:
            with open(path, "r", encoding="utf-8") as file:
                content = json.load(file)
        except json.JSONDecodeError as error:
            raise ValueError(BAD_JSON_MESSAGE.format(
                path=path, line=error.lineno, column=error.colno)) from error
        except (UnicodeDecodeError, RecursionError, ValueError) as error:
            raise ValueError(
                BAD_TEXT_MESSAGE.format(path=path, cause=error)) from error
        try:
            return RagDataset.model_validate(content)
        except ValidationError as error:
            first: Dict[str, Any] = dict(error.errors()[0])
            location: str = ".".join(str(part) for part in first["loc"])
            raise ValueError(BAD_DATASET_MESSAGE.format(
                path=path, location=location or "file", cause=first["msg"],
                count=error.error_count())) from error

    @staticmethod
    def _prepare_output(save_directory: str, dataset_path: str) -> str:
        """Create the output folder and check that it can be written before
        any search.

        Args:
            save_directory: Folder of the results file.
            dataset_path: Dataset whose file name the results file takes.

        Returns:
            Path of the results file.

        Raises:
            OSError: If the folder cannot be created or written, or the
                results path is a folder.
        """
        path: str = os.path.join(
            save_directory, os.path.basename(dataset_path))
        try:
            os.makedirs(save_directory, exist_ok=True)
            with tempfile.TemporaryFile(dir=save_directory):
                pass
        except OSError as error:
            raise OSError(SAVE_DIRECTORY_MESSAGE.format(
                path=save_directory, cause=error.strerror)) from error
        if os.path.isdir(path):
            raise IsADirectoryError(SAVE_DIRECTORY_MESSAGE.format(
                path=path, cause="is a folder"))
        return path

    @staticmethod
    def _write(path: str, content: str) -> None:
        """Write the results apart and make them visible at once.

        Args:
            path: Path of the results file.
            content: JSON of the results.

        Raises:
            OSError: If the disk cannot be written.
        """
        temporary: str = f"{path}.{os.getpid()}.tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as file:
                file.write(content)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)
