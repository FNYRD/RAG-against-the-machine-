"""Cli: entry of uv run python -m src <command>, with Python Fire."""

import os
import signal
import sys
import tempfile
import uuid
from datetime import datetime
from functools import partial
from typing import Any, Dict, List, Optional

try:
    import fire
    from fire import decorators
    from pydantic import ValidationError

    from src.logs.run_log import RunLog
    from src.shared.defaults import (
        ANSWERED_MESSAGE, DEFAULT_LOG_DIR, DEFAULT_METHOD,
        DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR, DEFAULT_REPORT_DIR,
        EMBED_LOG_NAME, INDEX_DONE_MESSAGE, INDEX_UP_TO_DATE_MESSAGE,
        INTERRUPTED_MESSAGE, LOG_ERROR_TYPE, LOG_FINAL_TYPE,
        LOG_INFO_TYPE, LOG_TIME_FORMAT, LOG_WARNING_TYPE,
        MAX_CHUNK_SIZE, NO_PERMISSION_FOLDER_MESSAGE, REBUILD_MESSAGE,
        RECALL_LINE, REPORT_PATH_MESSAGE, SAVE_DIRECTORY_MESSAGE,
        SAVED_ANSWERS_MESSAGE, SAVED_SEARCH_MESSAGE, SEARCH_FILE_NAME,
        SEARCH_SAVE_DIR, SEARCHED_MESSAGE, SERVER_NOTICE_MESSAGE,
        SKIPPED_FILE_MESSAGE, VECTORS_READY_MESSAGE)
    from src.shared.models import (
        AnswerDatasetInput, AnswerDatasetOutput, AnswerInput, AnswerOutput,
        BackgroundInput, EvaluateInput, EvaluateOutput, IndexInput,
        IndexOutput, MinimalSearchResults, MinimalSource, RunLogInput,
        SearchDatasetInput, SearchDatasetOutput, SearchInput,
        StudentSearchResults)
except KeyboardInterrupt:
    print("error: interrupted by Ctrl+C", file=sys.stderr)
    sys.exit(1)
except Exception as error:
    print(f"error: {error}", file=sys.stderr)
    sys.exit(1)


class Cli:
    """Commands of the RAG system over the vLLM codebase.

    Each command only notes what to run: the entry runs it once Fire has
    accepted the whole line. Each service is imported when its command
    runs, so Ctrl+C while the heavy libraries load ends without traceback.
    """

    def __init__(self) -> None:
        """Start with no run log and nothing to run."""
        self._run_log: Optional[RunLog] = None
        self._action: Optional["partial[None]"] = None

    @decorators.SetParseFns(raw_dir=str, processed_dir=str, log_dir=str)
    def index(self, max_chunk_size: int = MAX_CHUNK_SIZE,
              raw_dir: str = DEFAULT_RAW_DIR,
              processed_dir: str = DEFAULT_PROCESSED_DIR,
              log_dir: str = DEFAULT_LOG_DIR) -> None:
        """Index the raw folder.

        Args:
            max_chunk_size: Maximum chunk size.
            raw_dir: Folder with the corpus.
            processed_dir: Folder of the index.
            log_dir: Folder of the run log.
        """
        self._run_log = RunLog(log_dir, "index")
        self._action = partial(
            self._index, max_chunk_size, raw_dir, processed_dir, log_dir)

    @decorators.SetParseFns(str, query=str, method=str, processed_dir=str,
                            save_directory=str, log_dir=str)
    def search(self, query: str, k: int, method: str = DEFAULT_METHOD,
               processed_dir: str = DEFAULT_PROCESSED_DIR,
               save_directory: str = SEARCH_SAVE_DIR,
               log_dir: str = DEFAULT_LOG_DIR) -> None:
        """Search one query and write its sources in a JSON file.

        Args:
            query: The question.
            k: Number of sources.
            method: lexical, semantic or hybrid.
            processed_dir: Folder of the index.
            save_directory: Folder of the results file.
            log_dir: Folder of the run log.
        """
        self._run_log = RunLog(log_dir, "search")
        self._action = partial(
            self._search, query, k, method, processed_dir, save_directory)

    @decorators.SetParseFns(dataset_path=str, save_directory=str, method=str,
                            processed_dir=str, log_dir=str)
    def search_dataset(self, dataset_path: str, k: int, save_directory: str,
                       method: str = DEFAULT_METHOD,
                       processed_dir: str = DEFAULT_PROCESSED_DIR,
                       log_dir: str = DEFAULT_LOG_DIR) -> None:
        """Search every question of a dataset.

        Args:
            dataset_path: JSON file with the questions.
            k: Number of sources of each question.
            save_directory: Folder of the results file.
            method: lexical, semantic or hybrid.
            processed_dir: Folder of the index.
            log_dir: Folder of the run log.
        """
        self._run_log = RunLog(log_dir, "search_dataset")
        self._action = partial(
            self._search_dataset, dataset_path, k, save_directory, method,
            processed_dir)

    @decorators.SetParseFns(str, query=str, method=str, processed_dir=str,
                            log_dir=str)
    def answer(self, query: str, k: int, method: str = DEFAULT_METHOD,
               processed_dir: str = DEFAULT_PROCESSED_DIR,
               log_dir: str = DEFAULT_LOG_DIR) -> None:
        """Answer one query with the retrieved context.

        Args:
            query: The question.
            k: Number of sources.
            method: lexical, semantic or hybrid.
            processed_dir: Folder of the index.
            log_dir: Folder of the run log.
        """
        self._run_log = RunLog(log_dir, "answer")
        self._action = partial(
            self._answer, query, k, method, processed_dir)

    @decorators.SetParseFns(student_search_results_path=str,
                            save_directory=str, log_dir=str)
    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str,
                       log_dir: str = DEFAULT_LOG_DIR) -> None:
        """Answer every question of a search results file.

        Args:
            student_search_results_path: File written by search_dataset.
            save_directory: Folder of the answers file.
            log_dir: Folder of the run log.
        """
        self._run_log = RunLog(log_dir, "answer_dataset")
        self._action = partial(
            self._answer_dataset, student_search_results_path, save_directory)

    @decorators.SetParseFns(student_search_results_path=str, dataset_path=str,
                            report_dir=str, log_dir=str)
    def evaluate(self, student_search_results_path: str, dataset_path: str,
                 report_dir: str = DEFAULT_REPORT_DIR,
                 log_dir: str = DEFAULT_LOG_DIR) -> None:
        """Report the Recall@N of a search results file.

        Args:
            student_search_results_path: File written by search_dataset.
            dataset_path: JSON file with the answered questions.
            report_dir: Folder of the report.
            log_dir: Folder of the run log.
        """
        self._run_log = RunLog(log_dir, "evaluate")
        self._action = partial(
            self._evaluate, student_search_results_path, dataset_path,
            report_dir)

    @decorators.SetParseFns(str, str, str, processed_dir=str, version=str,
                            log_dir=str)
    def _embed(self, processed_dir: str, version: str, log_dir: str) -> None:
        """Add the vectors to a version, for the background process of index.

        Args:
            processed_dir: Folder of the index.
            version: Version that receives the vectors.
            log_dir: Folder of the run log.
        """
        self._run_log = RunLog(log_dir, EMBED_LOG_NAME)
        self._action = partial(self._add_vectors, processed_dir, version)

    def _run(self) -> None:
        """Run what the command noted; nothing for a help screen."""
        if self._action is not None:
            self._action()

    def _fail(self, message: str) -> None:
        """Send one error to the run log of the command.

        Args:
            message: Text of the error.
        """
        if self._run_log is None:
            print(f"{LOG_ERROR_TYPE}: {message}", file=sys.stderr)
        else:
            self._record(LOG_ERROR_TYPE, message)

    def _record(self, event_type: str, message: str) -> None:
        """Send one event to the run log.

        Args:
            event_type: One of the log types.
            message: Text of the event.
        """
        self._log().record(RunLogInput(type=event_type, message=message))

    def _log(self) -> RunLog:
        """Give the run log that the command created.

        Returns:
            The run log.

        Raises:
            RuntimeError: If no command created it.
        """
        if self._run_log is None:
            raise RuntimeError("no command is running")
        return self._run_log

    def _index(self, max_chunk_size: int, raw_dir: str, processed_dir: str,
               log_dir: str) -> None:
        """Build the index, record its warnings and print the final message.

        Args:
            max_chunk_size: Maximum chunk size.
            raw_dir: Folder with the corpus.
            processed_dir: Folder of the index.
            log_dir: Folder of the run log of the background process.
        """
        from src.indexing.index_builder import IndexBuilder
        built: IndexOutput = IndexBuilder().build(IndexInput(
            raw_dir=raw_dir, max_chunk_size=max_chunk_size,
            processed_dir=processed_dir, log_dir=log_dir))
        path: str
        for path in built.non_permission_dir:
            self._record(LOG_WARNING_TYPE,
                         NO_PERMISSION_FOLDER_MESSAGE.format(path=path))
        reason: str
        for path, reason in built.skipped.items():
            self._record(LOG_WARNING_TYPE, SKIPPED_FILE_MESSAGE.format(
                path=path, reason=reason))
        if built.load_failure is not None:
            self._record(LOG_WARNING_TYPE, REBUILD_MESSAGE.format(
                reason=built.load_failure))
        if built.up_to_date:
            self._record(LOG_FINAL_TYPE, INDEX_UP_TO_DATE_MESSAGE.format(
                version=built.version))
            return
        self._record(LOG_FINAL_TYPE, INDEX_DONE_MESSAGE.format(
            chunks=built.chunks, processed_dir=built.processed_dir,
            version=built.version, reprocessed=built.reprocessed,
            copied=built.copied))
        self._record(LOG_INFO_TYPE, SERVER_NOTICE_MESSAGE.format(
            version=built.version))

    def _search(self, query: str, k: int, method: str, processed_dir: str,
                save_directory: str) -> None:
        """Check the folder, search, write the file and confirm it.

        Args:
            query: The question.
            k: Number of sources.
            method: Retrieval method.
            processed_dir: Folder of the index.
            save_directory: Folder of the results file.
        """
        from src.services.search_service import SearchService
        data: SearchInput = SearchInput(
            k=k, query=query, method=method, processed_dir=processed_dir)
        self._check_folder(save_directory)
        sources: List[MinimalSource] = SearchService(
            self._log()).search(data).sources
        results: StudentSearchResults = StudentSearchResults(
            search_results=[MinimalSearchResults(
                question_id=str(uuid.uuid4()), question=data.query,
                retrieved_sources=sources)],
            k=data.k)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        path: str = self._write_search(
            save_directory, results.model_dump_json(exclude_unset=True))
        try:
            print(SAVED_SEARCH_MESSAGE.format(path=path), flush=True)
        except OSError:
            os.remove(path)
            raise

    @staticmethod
    def _check_folder(save_directory: str) -> None:
        """Create the folder of the search file and check it can be written.

        Args:
            save_directory: Folder of the results file.

        Raises:
            OSError: If it cannot be created or written.
        """
        try:
            os.makedirs(save_directory, exist_ok=True)
            with tempfile.TemporaryFile(dir=save_directory):
                pass
        except OSError as error:
            raise OSError(SAVE_DIRECTORY_MESSAGE.format(
                path=save_directory, cause=error.strerror)) from error

    @staticmethod
    def _write_search(save_directory: str, content: str) -> str:
        """Write the results apart and activate them under a free name.

        Args:
            save_directory: Folder of the results file.
            content: JSON of the results.

        Returns:
            The path of the file.

        Raises:
            OSError: If the disk cannot be written.
        """
        temporary: str = os.path.join(
            save_directory, f".search.{os.getpid()}.tmp")
        stamp: str = datetime.now().strftime(LOG_TIME_FORMAT)
        number: int = 1
        path: str
        try:
            with open(temporary, "w", encoding="utf-8") as file:
                file.write(content)
            while True:
                path = os.path.join(save_directory, SEARCH_FILE_NAME.format(
                    stamp=stamp,
                    tail="" if number == 1 else f"_{number}"))
                try:
                    with open(path, "xb"):
                        pass
                    break
                except FileExistsError:
                    number += 1
            try:
                os.replace(temporary, path)
            except BaseException:
                os.remove(path)
                raise
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)
        return path

    def _search_dataset(self, dataset_path: str, k: int, save_directory: str,
                        method: str, processed_dir: str) -> None:
        """Run search_dataset and print its summary.

        Args:
            dataset_path: JSON file with the questions.
            k: Number of sources of each question.
            save_directory: Folder of the results file.
            method: Retrieval method.
            processed_dir: Folder of the index.
        """
        from src.services.search_service import SearchService
        data: SearchDatasetInput = SearchDatasetInput(
            k=k, method=method, dataset_path=dataset_path,
            save_directory=save_directory, processed_dir=processed_dir)
        done: SearchDatasetOutput = SearchService(
            self._log()).search_dataset(data)
        print(SEARCHED_MESSAGE.format(questions=done.questions))
        print(SAVED_SEARCH_MESSAGE.format(path=done.path))

    def _answer(self, query: str, k: int, method: str,
                processed_dir: str) -> None:
        """Run answer and print the answer as JSON.

        Args:
            query: The question.
            k: Number of sources.
            method: Retrieval method.
            processed_dir: Folder of the index.
        """
        from src.services.answer_service import AnswerService
        data: AnswerInput = AnswerInput(
            k=k, query=query, method=method, processed_dir=processed_dir)
        done: AnswerOutput = AnswerService(self._log()).answer(data)
        print(done.answer.model_dump_json())

    def _answer_dataset(self, student_search_results_path: str,
                        save_directory: str) -> None:
        """Run answer_dataset and print its summary.

        Args:
            student_search_results_path: File written by search_dataset.
            save_directory: Folder of the answers file.
        """
        from src.services.answer_service import AnswerService
        data: AnswerDatasetInput = AnswerDatasetInput(
            student_search_results_path=student_search_results_path,
            save_directory=save_directory)
        done: AnswerDatasetOutput = AnswerService(
            self._log()).answer_dataset(data)
        print(ANSWERED_MESSAGE.format(
            questions=done.questions, unanswered=done.unanswered))
        print(SAVED_ANSWERS_MESSAGE.format(path=done.path))

    def _evaluate(self, student_search_results_path: str, dataset_path: str,
                  report_dir: str) -> None:
        """Run evaluate and print each Recall@N and the report path.

        Args:
            student_search_results_path: File written by search_dataset.
            dataset_path: JSON file with the answered questions.
            report_dir: Folder of the report.
        """
        from src.services.evaluation_service import EvaluationService
        data: EvaluateInput = EvaluateInput(
            student_search_results_path=student_search_results_path,
            dataset_path=dataset_path, report_dir=report_dir)
        service: EvaluationService = EvaluationService(self._log())
        try:
            done: EvaluateOutput = service.evaluate(data)
        except (OSError, ValueError):
            sys.exit(1)
        n: int
        recall: float
        for n, recall in done.recalls.items():
            print(RECALL_LINE.format(n=n, recall=recall))
        print(REPORT_PATH_MESSAGE.format(path=done.report_path))

    def _add_vectors(self, processed_dir: str, version: str) -> None:
        """Run the work of the background process and record that the
        vectors are ready.

        Args:
            processed_dir: Folder of the index.
            version: Version that receives the vectors.
        """
        from src.indexing.index_builder import IndexBuilder
        IndexBuilder().run_background(BackgroundInput(
            processed_dir=processed_dir, version=version))
        self._record(LOG_FINAL_TYPE,
                     VECTORS_READY_MESSAGE.format(version=version))


def _error_text(error: Exception) -> str:
    """Give the message of an error; for a rejected value, only the message
    of its check.

    Args:
        error: The error of the command.

    Returns:
        One line of text.
    """
    if isinstance(error, ValidationError):
        first: Dict[str, Any] = dict(error.errors()[0])
        cause: Any = first.get("ctx", {}).get("error")
        if cause is not None:
            return str(cause)
        location: str = ".".join(str(part) for part in first["loc"])
        return f"{location}: {first['msg']}"
    return str(error) or type(error).__name__


def _stop(cli: Cli, message: str) -> None:
    """Record the error and exit with 1; Ctrl+C is ignored from here on, and
    a closed stdout is replaced so that the exit prints nothing else.

    Args:
        cli: The object that holds the run log of the command.
        message: Text of the error.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        cli._fail(message)
        sys.stdout.flush()
    except OSError:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            os.dup2(devnull.fileno(), sys.stdout.fileno())
    sys.exit(1)


def _on_unraisable(unraisable: "sys.UnraisableHookArgs") -> None:
    """Stop on a Ctrl+C that lands in a destructor, where Python cannot raise
    it and would print its traceback.

    Args:
        unraisable: The error that Python could not raise.
    """
    if unraisable.exc_type is KeyboardInterrupt:
        print(f"{LOG_ERROR_TYPE}: {INTERRUPTED_MESSAGE}", file=sys.stderr,
              flush=True)
        os._exit(1)
    sys.__unraisablehook__(unraisable)


def main() -> None:
    """Read the command with Fire, run it and turn any error into exit 1."""
    sys.unraisablehook = _on_unraisable
    cli: Cli = Cli()
    try:
        fire.Fire(cli, name="src")
        cli._run()
        sys.stdout.flush()
    except KeyboardInterrupt:
        _stop(cli, INTERRUPTED_MESSAGE)
    except Exception as error:
        _stop(cli, _error_text(error))
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)


if __name__ == "__main__":
    main()
