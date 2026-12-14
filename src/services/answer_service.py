"""Answer service: the operations behind answer and answer_dataset."""

import json
import os
import tempfile
import uuid
from typing import (Any, Dict, List, NamedTuple, Optional, Set, Tuple)

from pydantic import ValidationError
from tqdm import tqdm

from src.cache.cache import Cache
from src.logs.run_log import RunLog
from src.services.generator import Generator, QwenGenerator
from src.services.search_service import SearchService
from src.shared.defaults import (ANSWER_INSTRUCTIONS, ANSWER_PROGRESS_LABEL,
                                 ANSWER_TOKENS, BAD_JSON_MESSAGE,
                                 BAD_RANGE_REASON, BAD_RESULTS_MESSAGE,
                                 BAD_TEXT_MESSAGE, BROKEN_SOURCE_MESSAGE,
                                 CHANGED_REASON, CONTEXT_LIMIT_MESSAGE,
                                 DUPLICATE_QUESTION_MESSAGE,
                                 EMPTY_ANSWER_MESSAGE, GENERATION_MODEL,
                                 GENERATION_PARAMETERS, INVALID_SOURCE_MESSAGE,
                                 MAX_CHUNK_SIZE,
                                 LOG_WARNING_TYPE, NOT_UTF8_REASON,
                                 NO_HASH_REASON, NO_QUESTIONS_MESSAGE,
                                 NO_RESULTS_FILE_MESSAGE, NO_SOURCE_MESSAGE,
                                 OUTSIDE_RANGE_REASON,
                                 PROMPT_TOKEN_LIMIT, QUESTION_BLOCK,
                                 RESULTS_FOLDER_MESSAGE,
                                 SAVE_DIRECTORY_MESSAGE, SOURCE_BLOCK,
                                 THINK_BLOCK, UNANSWERED_MESSAGE,
                                 UNREADABLE_REASON)
from src.shared.hashing import content_hash
from src.shared.models import (ActiveVersionInput, AnswerDatasetInput,
                               AnswerDatasetOutput, AnswerInput,
                               AnswerOutput, ContentHashInput, GetAnswerInput,
                               GetSearchInput, MinimalAnswer,
                               MinimalSearchResults, MinimalSource,
                               PutAnswerInput, RunLogInput, SearchInput,
                               StudentSearchResults,
                               StudentSearchResultsAndAnswer)
from src.store.storekeeper import StoreKeeper


class SourceText(NamedTuple):
    """One source that can enter the prompt.

    Attributes:
        source: The path and range.
        text: The characters of that range.
    """

    source: MinimalSource
    text: str


class AnswerService:
    """Gets or checks the sources, fits them in the prompt, generates and
    returns or writes the answers.
    """

    def __init__(self, run_log: RunLog,
                 search_log: Optional[RunLog] = None) -> None:
        """Create the search service and the cache; load no model.

        Args:
            run_log: Receives every warning.
            search_log: If given, receives the events of the search
                service instead of run_log.
        """
        self._run_log: RunLog = run_log
        self._store: StoreKeeper = StoreKeeper()
        self._cache: Cache = Cache(self._store, run_log)
        self.search: SearchService = SearchService(
            search_log if search_log is not None else run_log)
        self._generator: Optional[Generator] = None

    def answer(self, data: AnswerInput) -> AnswerOutput:
        """Answer one query with its k sources.

        Args:
            data: The query, k, the method and the processed folder.

        Returns:
            The query, the sources that could be read and the answer.

        Raises:
            FileNotFoundError: If there is no index.
            ValueError: If no query word is in the index.
            RuntimeError: If the semantic part or the model fails.
        """
        version: Optional[str] = self._active_version(data.processed_dir)
        found: List[MinimalSource] = self.search.search(SearchInput(
            k=data.k, query=data.query, method=data.method,
            processed_dir=data.processed_dir)).sources
        usable: List[SourceText] = []
        source: MinimalSource
        for source in found:
            text: Optional[str] = self._read_text(source)
            if text is not None:
                usable.append(SourceText(source=source, text=text))
        key: GetSearchInput = GetSearchInput(
            processed_dir=data.processed_dir, method=data.method,
            query=data.query, k=data.k)
        answer: str = self._respond(
            data.query, usable, key, version, len(usable) == len(found), None)
        return AnswerOutput(answer=MinimalAnswer(
            question_id=str(uuid.uuid4()), question=data.query,
            retrieved_sources=[item.source for item in usable],
            answer=answer))

    def answer_dataset(
        self, data: AnswerDatasetInput
    ) -> AnswerDatasetOutput:
        """Answer every question of a search results file and write them.

        Args:
            data: The search results file and the output folder.

        Returns:
            The counts, the path of the file and the path of the run log.

        Raises:
            FileNotFoundError: If the search results file does not exist.
            IsADirectoryError: If a path that must be a file is a folder.
            ValueError: If the file is not a StudentSearchResults.
            RuntimeError: If the model cannot be loaded.
            OSError: If the answers cannot be written.
        """
        path: str = self._prepare_output(
            data.save_directory, data.student_search_results_path)
        results: StudentSearchResults = self._read_results(
            data.student_search_results_path)
        answers: List[MinimalAnswer] = []
        if not results.search_results:
            self._record(NO_QUESTIONS_MESSAGE)
        else:
            self._load_generator()
            answers = self._answer_all(results)
        self._write(path, StudentSearchResultsAndAnswer(
            search_results=answers, k=results.k).model_dump_json())
        unanswered: int = sum(1 for item in answers if not item.answer)
        if unanswered:
            self._record(UNANSWERED_MESSAGE.format(
                unanswered=unanswered, total=len(answers),
                log=self._run_log.run_file()))
        return AnswerDatasetOutput(
            questions=len(answers), unanswered=unanswered, path=path,
            log_path=self._run_log.run_file())

    def _answer_all(
        self, results: StudentSearchResults
    ) -> List[MinimalAnswer]:
        """Answer each question once, the first time its id appears.

        Args:
            results: The search results.

        Returns:
            The answers, in the order of the file.
        """
        answers: List[MinimalAnswer] = []
        seen: Set[str] = set()
        version: Optional[str] = None
        if results.processed_dir is not None:
            version = self._active_version(results.processed_dir)
        question: MinimalSearchResults
        for question in tqdm(
                results.search_results, desc=ANSWER_PROGRESS_LABEL):
            if question.question_id in seen:
                self._record(
                    DUPLICATE_QUESTION_MESSAGE, question.question_id)
                continue
            seen.add(question.question_id)
            usable: List[SourceText] = self._check_sources(
                question, results.file_hashes)
            complete: bool = len(usable) == len(question.retrieved_sources)
            key: Optional[GetSearchInput] = None
            if (complete and version is not None
                    and version == results.index_version
                    and results.processed_dir is not None
                    and results.method is not None):
                key = GetSearchInput(
                    processed_dir=results.processed_dir,
                    method=results.method, query=question.question,
                    k=results.k)
            answers.append(MinimalAnswer(
                question_id=question.question_id, question=question.question,
                retrieved_sources=[
                    source for source in question.retrieved_sources
                    if source.last_character_index
                    - source.first_character_index <= MAX_CHUNK_SIZE],
                answer=self._respond(
                    question.question, usable, key, version, complete,
                    question.question_id)))
        return answers

    def _check_sources(
        self, question: MinimalSearchResults, file_hashes: Dict[str, str]
    ) -> List[SourceText]:
        """Keep the sources of a question that still say what was searched:
        possible width, range inside the file and unchanged file.

        Args:
            question: The question and its sources.
            file_hashes: Hash of each file when it was searched.

        Returns:
            The valid sources with their text.
        """
        valid: List[SourceText] = []
        source: MinimalSource
        for source in question.retrieved_sources:
            reason: str = BAD_RANGE_REASON
            if source.has_valid_range():
                try:
                    with open(source.file_path, "rb") as file:
                        content: bytes = file.read()
                    text: str = content.decode("utf-8")
                except (OSError, ValueError) as error:
                    reason = (NOT_UTF8_REASON
                              if isinstance(error, UnicodeDecodeError)
                              else UNREADABLE_REASON)
                else:
                    expected: Optional[str] = file_hashes.get(source.file_path)
                    if (source.first_character_index < 0
                            or source.last_character_index > len(text)):
                        reason = OUTSIDE_RANGE_REASON
                    elif expected is None:
                        reason = NO_HASH_REASON
                    elif expected != content_hash(
                            ContentHashInput(content=content)):
                        reason = CHANGED_REASON
                    else:
                        valid.append(SourceText(source=source, text=text[
                            source.first_character_index:
                            source.last_character_index]))
                        continue
            self._record(INVALID_SOURCE_MESSAGE.format(
                path=source.file_path, reason=reason), question.question_id)
        return valid

    def _read_text(self, source: MinimalSource) -> Optional[str]:
        """Read the characters of a source from the corpus.

        Args:
            source: The path and range.

        Returns:
            The text, or None, with a warning, when it cannot be read.
        """
        reason: str
        try:
            with open(source.file_path, "rb") as file:
                text: str = file.read().decode("utf-8")
        except UnicodeDecodeError:
            reason = NOT_UTF8_REASON
        except (OSError, ValueError):
            reason = UNREADABLE_REASON
        else:
            first: int = source.first_character_index
            last: int = source.last_character_index
            if 0 <= first < last <= len(text):
                return text[first:last]
            reason = OUTSIDE_RANGE_REASON
        self._record(BROKEN_SOURCE_MESSAGE.format(
            path=source.file_path, reason=reason))
        return None

    def _respond(
        self, question: str, sources: List[SourceText],
        key: Optional[GetSearchInput], version: Optional[str],
        complete: bool, question_id: Optional[str]
    ) -> str:
        """Take the answer from the cache or generate it.

        Args:
            question: Text of the question.
            sources: The usable sources, best first.
            key: The search that names the cache entry, or None to skip it.
            version: Active index version, or None.
            complete: True if no source was left out before this call.
            question_id: Identifier of the question, or None.

        Returns:
            The answer, empty without sources.
        """
        if not sources:
            self._record(NO_SOURCE_MESSAGE, question_id)
            return ""
        if key is not None:
            cached: Optional[str] = self._cache.get_answer(GetAnswerInput(
                processed_dir=key.processed_dir, method=key.method,
                query=key.query, k=key.k, model=GENERATION_MODEL,
                parameters=GENERATION_PARAMETERS)).answer
            if cached is not None:
                return cached
        generator: Generator = self._load_generator()
        content: str
        used: int
        content, used = self._fit(generator, question, sources)
        if used < len(sources):
            self._record(CONTEXT_LIMIT_MESSAGE.format(
                used=used, total=len(sources)), question_id)
        if not used:
            return ""
        answer: str = THINK_BLOCK.sub(
            "", generator.generate(ANSWER_INSTRUCTIONS, content)).strip()
        if not answer:
            self._record(EMPTY_ANSWER_MESSAGE, question_id)
        elif (complete and used == len(sources) and key is not None
                and version is not None):
            self._cache.put_answer(PutAnswerInput(
                processed_dir=key.processed_dir, method=key.method,
                query=key.query, k=key.k, model=GENERATION_MODEL,
                parameters=GENERATION_PARAMETERS, version=version,
                answer=answer))
        return answer

    @staticmethod
    def _fit(generator: Generator, question: str,
             sources: List[SourceText]) -> Tuple[str, int]:
        """Add sources in order while the prompt and the answer fit in the
        model; the first that does not fit ends the list.

        Args:
            generator: The model that counts the tokens.
            question: Text of the question.
            sources: The usable sources, best first.

        Returns:
            The content of the prompt and the number of sources in it.
        """
        limit: int = min(
            PROMPT_TOKEN_LIMIT, generator.context_tokens - ANSWER_TOKENS)
        end: str = QUESTION_BLOCK.format(question=question)
        blocks: List[str] = []
        item: SourceText
        for item in sources:
            block: str = SOURCE_BLOCK.format(
                number=len(blocks) + 1, path=item.source.file_path,
                text=item.text)
            if generator.count_tokens(
                    ANSWER_INSTRUCTIONS,
                    "\n\n".join(blocks + [block, end])) > limit:
                break
            blocks.append(block)
        return "\n\n".join(blocks + [end]), len(blocks)

    def _load_generator(self) -> Generator:
        """Load the model the first time it is needed.

        Returns:
            The generator.

        Raises:
            RuntimeError: If the model cannot be loaded.
        """
        if self._generator is None:
            self._generator = QwenGenerator()
        return self._generator

    def _active_version(self, processed_dir: str) -> Optional[str]:
        """Ask the store for the active version.

        Args:
            processed_dir: The processed folder.

        Returns:
            Its name, or None when there is none or it cannot be read.
        """
        try:
            return self._store.active_version(
                ActiveVersionInput(processed_dir=processed_dir)).version
        except OSError:
            return None

    def _record(self, message: str,
                question_id: Optional[str] = None) -> None:
        """Send one warning to the run log.

        Args:
            message: Text of the warning.
            question_id: Identifier of the question, or None.
        """
        self._run_log.record(RunLogInput(
            type=LOG_WARNING_TYPE, message=message, question_id=question_id))

    @staticmethod
    def _read_results(path: str) -> StudentSearchResults:
        """Read and validate the search results.

        Args:
            path: JSON file written by search_dataset.

        Returns:
            The search results.

        Raises:
            FileNotFoundError: If the path does not exist.
            IsADirectoryError: If the path is a folder.
            ValueError: If the content is not a StudentSearchResults.
            OSError: If the file cannot be read.
        """
        if os.path.isdir(path):
            raise IsADirectoryError(RESULTS_FOLDER_MESSAGE.format(path=path))
        if not os.path.isfile(path):
            raise FileNotFoundError(NO_RESULTS_FILE_MESSAGE.format(path=path))
        content: Any
        try:
            with open(path, "r", encoding="utf-8") as file:
                content = json.load(file)
        except json.JSONDecodeError as error:
            raise ValueError(BAD_JSON_MESSAGE.format(
                path=path, line=error.lineno, column=error.colno)) from error
        except (RecursionError, ValueError) as error:
            raise ValueError(
                BAD_TEXT_MESSAGE.format(path=path, cause=error)) from error
        try:
            return StudentSearchResults.model_validate(content)
        except ValidationError as error:
            first: Dict[str, Any] = dict(error.errors()[0])
            location: str = ".".join(str(part) for part in first["loc"])
            raise ValueError(BAD_RESULTS_MESSAGE.format(
                path=path, location=location or "file", cause=first["msg"],
                count=error.error_count())) from error

    @staticmethod
    def _prepare_output(save_directory: str, results_path: str) -> str:
        """Create the output folder and check that it can be written before
        any work.

        Args:
            save_directory: Folder of the answers file.
            results_path: File whose name the answers file takes.

        Returns:
            Path of the answers file.

        Raises:
            OSError: If the folder cannot be created or written, or the
                answers path is a folder.
        """
        path: str = os.path.join(
            save_directory, os.path.basename(results_path))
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
        """Write the answers apart and make them visible at once.

        Args:
            path: Path of the answers file.
            content: JSON of the answers.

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
