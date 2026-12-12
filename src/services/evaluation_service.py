"""Evaluation service: the operation behind evaluate."""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

from pydantic import ValidationError

from src.logs.run_log import RunLog
from src.shared.defaults import (BAD_DATASET_MESSAGE, BAD_JSON_MESSAGE,
                                 BAD_RESULTS_MESSAGE, BAD_TEXT_MESSAGE,
                                 DATASET_FOLDER_MESSAGE,
                                 DUPLICATE_QUESTION_MESSAGE,
                                 EXTRA_QUESTION_MESSAGE, IOU_THRESHOLD,
                                 LOG_ERROR_TYPE, LOG_INFO_TYPE,
                                 LOG_WARNING_TYPE, MAX_CHUNK_SIZE,
                                 MISSING_RECALL_MESSAGE, NO_COMMON_ID_MESSAGE,
                                 NO_DATASET_MESSAGE, NO_RESULTS_FILE_MESSAGE,
                                 NO_SOURCES_MESSAGE, NO_SOURCES_WARNING,
                                 RECALL_CUTOFFS, REPORT_DIR_MESSAGE,
                                 REPORT_NAME, RESULTS_FOLDER_MESSAGE,
                                 UNANSWERED_DATASET_MESSAGE, UNKNOWN_VALUE,
                                 WIDE_SOURCE_MESSAGE)
from src.shared.models import (AnsweredQuestion, EvaluateInput,
                               EvaluateOutput, EvaluationReport,
                               MinimalSearchResults, MinimalSource,
                               RagDataset, ReportCorrectSource,
                               ReportFirstCorrect, ReportFoundSource,
                               ReportQuestion, ReportRecall, ReportTouch,
                               RunLogInput, StudentSearchResults,
                               UnansweredQuestion)


class EvaluationService:
    """Compares a search results file with the correct sources of a dataset,
    computes Recall@N and writes the report.
    """

    def __init__(self, run_log: RunLog) -> None:
        """Keep the run log; read nothing.

        Args:
            run_log: Receives every warning, explanation and error.
        """
        self._run_log: RunLog = run_log

    def evaluate(self, data: EvaluateInput) -> EvaluateOutput:
        """Evaluate one search results file and write its report.

        Args:
            data: The results file, the dataset and the report folder.

        Returns:
            The report path, the averaged Recall@N, the explanation of each
            missing one and the run log path.

        Raises:
            FileNotFoundError: If an input file does not exist.
            IsADirectoryError: If an input path is a folder.
            ValueError: If an input file is not valid, the dataset has no
                correct sources, no question_id is in both files or a
                retrieved source is too wide.
            OSError: If a file cannot be read or the report written.
        """
        try:
            return self._evaluate(data)
        except (OSError, ValueError) as error:
            self._record(LOG_ERROR_TYPE, str(error))
            raise

    def _evaluate(self, data: EvaluateInput) -> EvaluateOutput:
        """Run the steps of evaluate in order.

        Args:
            data: The results file, the dataset and the report folder.

        Returns:
            The result of evaluate.
        """
        results: StudentSearchResults = self._read_results(
            data.student_search_results_path)
        dataset: RagDataset = self._read_dataset(data.dataset_path)
        questions: List[AnsweredQuestion] = self._answered(dataset)
        self._check_widths(results)
        retrieved: Dict[str, List[MinimalSource]] = self._retrieved(results)
        known: Set[str] = {question.question_id for question in questions}
        if not known & retrieved.keys():
            raise ValueError(NO_COMMON_ID_MESSAGE)
        if not any(question.sources for question in questions):
            raise ValueError(NO_SOURCES_MESSAGE)
        question_id: str
        for question_id in retrieved:
            if question_id not in known:
                self._record(
                    LOG_WARNING_TYPE, EXTRA_QUESTION_MESSAGE, question_id)
        parts: List[ReportQuestion] = []
        question: AnsweredQuestion
        for question in questions:
            if not question.sources:
                self._record(LOG_WARNING_TYPE, NO_SOURCES_WARNING,
                             question.question_id)
            parts.append(self._score(
                question, retrieved.get(question.question_id, [])))
        recalls: Dict[int, float] = self._average(parts, results.k)
        explanations: List[str] = self._explain(results.k)
        report: EvaluationReport = EvaluationReport(
            recalls_k=[ReportRecall(Recall_N=n, recall=recall)
                       for n, recall in recalls.items()],
            questions=parts,
            index_version=results.index_version,
            max_chunk_size=results.max_chunk_size,
            method=results.method,
            student_search_results_path=data.student_search_results_path,
            dataset_path=data.dataset_path,
            date=datetime.now().isoformat(timespec="seconds"))
        path: str = self._report_path(data, results)
        self._write(path, report.model_dump_json(by_alias=True, indent=2))
        return EvaluateOutput(
            report_path=path, recalls=recalls, explanations=explanations,
            log_path=self._run_log.run_file())

    def _answered(self, dataset: RagDataset) -> List[AnsweredQuestion]:
        """Keep the first question of each question_id.

        Args:
            dataset: The dataset read from the file.

        Returns:
            The questions with correct sources, in the order of the file.

        Raises:
            ValueError: If a question has no correct sources field.
        """
        kept: Dict[str, AnsweredQuestion] = {}
        question: AnsweredQuestion | UnansweredQuestion
        for question in dataset.rag_questions:
            if not isinstance(question, AnsweredQuestion):
                raise ValueError(UNANSWERED_DATASET_MESSAGE)
            if question.question_id in kept:
                self._record(LOG_WARNING_TYPE, DUPLICATE_QUESTION_MESSAGE,
                             question.question_id)
            else:
                kept[question.question_id] = question
        return list(kept.values())

    def _retrieved(
        self, results: StudentSearchResults
    ) -> Dict[str, List[MinimalSource]]:
        """Keep the first result of each question_id.

        Args:
            results: The search results read from the file.

        Returns:
            question_id to its retrieved sources, best first.
        """
        kept: Dict[str, List[MinimalSource]] = {}
        result: MinimalSearchResults
        for result in results.search_results:
            if result.question_id in kept:
                self._record(LOG_WARNING_TYPE, DUPLICATE_QUESTION_MESSAGE,
                             result.question_id)
            else:
                kept[result.question_id] = result.retrieved_sources
        return kept

    def _score(
        self, question: AnsweredQuestion, sources: List[MinimalSource]
    ) -> ReportQuestion:
        """Compare the retrieved sources of a question with its correct ones.

        Args:
            question: The question with its correct sources.
            sources: Its retrieved sources, best first.

        Returns:
            The part of the report about the question.
        """
        correct: List[ReportCorrectSource] = []
        number: int
        source: MinimalSource
        for number, source in enumerate(question.sources, start=1):
            correct.append(ReportCorrectSource(
                id=number, file_path=source.file_path,
                first_character_index=source.first_character_index,
                last_character_index=source.last_character_index))
        positions: Dict[int, Optional[int]] = {
            expected.id: None for expected in correct}
        found: List[ReportFoundSource] = []
        position: int
        expected: ReportCorrectSource
        for position, source in enumerate(sources, start=1):
            touches: List[ReportTouch] = []
            for expected in correct:
                iou: float = self._iou(source, expected)
                if iou > 0:
                    touches.append(
                        ReportTouch(correct_id=expected.id, IoU=iou))
                if iou > IOU_THRESHOLD and positions[expected.id] is None:
                    positions[expected.id] = position
            found.append(ReportFoundSource(
                file_path=source.file_path,
                first_character_index=source.first_character_index,
                last_character_index=source.last_character_index,
                touches=touches))
        hits: int = sum(value is not None for value in positions.values())
        return ReportQuestion(
            question_id=question.question_id, question=question.question,
            correct=correct,
            first_correct=[
                ReportFirstCorrect(correct_id=key, position=value)
                for key, value in positions.items()],
            n_corrects=hits, total=len(correct),
            percent_correct=hits / len(correct) if correct else None,
            found=found)

    @staticmethod
    def _iou(found: MinimalSource, expected: ReportCorrectSource) -> float:
        """Measure how much two sources overlap.

        Args:
            found: Retrieved source.
            expected: Correct source.

        Returns:
            Shared characters divided by the characters both cover; 0 for
            different files or ranges that share nothing.
        """
        if found.file_path != expected.file_path:
            return 0.0
        shared: int = (
            min(found.last_character_index, expected.last_character_index)
            - max(found.first_character_index,
                  expected.first_character_index))
        if shared <= 0:
            return 0.0
        covered: int = (
            max(found.last_character_index, expected.last_character_index)
            - min(found.first_character_index,
                  expected.first_character_index))
        return shared / covered

    @staticmethod
    def _average(parts: List[ReportQuestion], k: int) -> Dict[int, float]:
        """Average Recall@N over the questions that have correct sources.

        Args:
            parts: The scored questions; at least one has correct sources.
            k: Number of sources asked for in the results file.

        Returns:
            N to averaged Recall@N, for each N up to k.
        """
        scored: List[ReportQuestion] = [part for part in parts if part.total]
        recalls: Dict[int, float] = {}
        n: int
        for n in RECALL_CUTOFFS:
            if n > k:
                continue
            total: float = 0.0
            part: ReportQuestion
            for part in scored:
                total += sum(
                    first.position is not None and first.position <= n
                    for first in part.first_correct) / part.total
            recalls[n] = total / len(scored)
        return recalls

    def _explain(self, k: int) -> List[str]:
        """Explain each Recall@N that k does not allow.

        Args:
            k: Number of sources asked for in the results file.

        Returns:
            One message for each N above k, also recorded in the run log.
        """
        explanations: List[str] = [
            MISSING_RECALL_MESSAGE.format(n=n, k=k)
            for n in RECALL_CUTOFFS if n > k]
        message: str
        for message in explanations:
            self._record(LOG_INFO_TYPE, message)
        return explanations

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
    def _check_widths(results: StudentSearchResults) -> None:
        """Reject a results file with a source wider than the limit.

        Args:
            results: The search results read from the file.

        Raises:
            ValueError: Naming the first source that is too wide.
        """
        result: MinimalSearchResults
        source: MinimalSource
        for result in results.search_results:
            for source in result.retrieved_sources:
                width: int = (source.last_character_index
                              - source.first_character_index)
                if width > MAX_CHUNK_SIZE:
                    raise ValueError(WIDE_SOURCE_MESSAGE.format(
                        path=source.file_path,
                        first=source.first_character_index,
                        last=source.last_character_index,
                        width=width, limit=MAX_CHUNK_SIZE))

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
        except (RecursionError, ValueError) as error:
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
    def _report_path(
        data: EvaluateInput, results: StudentSearchResults
    ) -> str:
        """Name the report after the dataset and the search.

        Args:
            data: The dataset path and the report folder.
            results: The search results read from the file.

        Returns:
            Path of the report file.
        """
        name: str = os.path.splitext(os.path.basename(data.dataset_path))[0]
        return os.path.join(data.report_dir, REPORT_NAME.format(
            dataset=name,
            index_version=results.index_version or UNKNOWN_VALUE,
            method=results.method or UNKNOWN_VALUE,
            k=results.k))

    @staticmethod
    def _write(path: str, content: str) -> None:
        """Write the report apart and make it visible at once.

        Args:
            path: Path of the report file.
            content: JSON of the report.

        Raises:
            OSError: If the folder or the file cannot be written.
        """
        folder: str = os.path.dirname(path)
        temporary: str = f"{path}.{os.getpid()}.tmp"
        try:
            os.makedirs(folder or ".", exist_ok=True)
            with open(temporary, "w", encoding="utf-8") as file:
                file.write(content)
            os.replace(temporary, path)
        except OSError as error:
            raise OSError(REPORT_DIR_MESSAGE.format(
                path=folder, cause=error.strerror)) from error
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)
