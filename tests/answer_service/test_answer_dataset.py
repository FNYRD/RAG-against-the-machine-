"""Tests of AnswerDatasetInput and AnswerService.answer_dataset (block 15).

The generator is a double (answer_doubles); search results files are written
as search_dataset (block 14) leaves them; cache, store keeper and run log are
the real blocks 10, 7 and 9.
"""
import gc
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from answer_doubles import (ACTIVE_VERSION, ANSWERS_DIR, CPU_BUILD_SNIPPET,
                            CPU_DOC, DATASET_NAME, DEFAULT_REPLY,
                            KV_DOC, PARTS_FILE, PREFILLS_SNIPPET,
                            PROCESSED_DIR, SCHEDULER, SEARCH_RESULTS_DIR,
                            Corpus, GeneratorState, ResultsWriter,
                            SearchState, messages, read_events, set_active)
from src.logs.run_log import (RunLog)
from src.services.answer_service import (AnswerService)
from src.shared.models import (
    AnswerDatasetInput,
    AnswerDatasetOutput,
    AnswerInput,
    LoadVersionInput,
    LoadVersionOutput,
    MinimalAnswer,
    MinimalSource,
    StudentSearchResultsAndAnswer,
)
from src.store.storekeeper import (StoreKeeper)

CPU_ID: str = "5b3f0a62-9d1e-4c7a-8f2b-1e6d4c9a7b01"
SCHEDULER_ID: str = "a8c4e2f1-3b5d-4e6f-9a7c-2d1b0e8f6c02"
KV_ID: str = "0e7d9c3b-6a2f-41d8-b5e4-7c9a1f3e2d03"
CPU_QUESTION: str = "How do I build the vLLM CPU backend from source?"
SCHEDULER_QUESTION: str = (
    "What does schedule_prefills do in the vLLM scheduler?")
KV_QUESTION: str = "How does PagedAttention split the KV cache?"
REGENERATED: str = "A regenerated reply, not the stored one."


def run(run_log: RunLog, path: str,
        save_directory: str = ANSWERS_DIR) -> AnswerDatasetOutput:
    """Run one answer_dataset command with a new service.

    Args:
        run_log: Run log of the command.
        path: Search results file.
        save_directory: Output folder.

    Returns:
        The data of the final message.
    """
    data: AnswerDatasetInput = AnswerDatasetInput(
        student_search_results_path=path, save_directory=save_directory)
    return AnswerService(run_log).answer_dataset(data)


def load_output(root: Path,
                save_directory: str = ANSWERS_DIR
                ) -> StudentSearchResultsAndAnswer:
    """Read the written output file through its model.

    Args:
        root: Workspace folder.
        save_directory: Output folder.

    Returns:
        The validated output.
    """
    text: str = (root / save_directory / DATASET_NAME).read_text(
        encoding="utf-8")
    return StudentSearchResultsAndAnswer.model_validate_json(text)


def answers_by_id(root: Path) -> Dict[str, MinimalAnswer]:
    """Return the answers of the output file by question_id.

    Args:
        root: Workspace folder.

    Returns:
        question_id to MinimalAnswer.
    """
    return {answer.question_id: answer
            for answer in load_output(root).search_results}


def three_questions(corpus: Corpus, results: ResultsWriter) -> str:
    """Write a valid search results file with three questions.

    Args:
        corpus: Raw corpus.
        results: Writer of search results files.

    Returns:
        The path of the file.
    """
    entries: List[Dict[str, Any]] = [
        results.entry(CPU_ID, CPU_QUESTION,
                      [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]),
        results.entry(SCHEDULER_ID, SCHEDULER_QUESTION,
                      [corpus.source(SCHEDULER, PREFILLS_SNIPPET)]),
        results.entry(KV_ID, KV_QUESTION,
                      [corpus.source(KV_DOC, "PagedAttention splits")])]
    return results.write(entries, 5,
                         corpus.hashes(CPU_DOC, SCHEDULER, KV_DOC))


def invalid_source(case: str, corpus: Corpus
                   ) -> Tuple[MinimalSource, Dict[str, str], str]:
    """Build one invalid source of spec point 4.5 case 8.

    Args:
        case: Kind of failure.
        corpus: Raw corpus.

    Returns:
        The source, the file_hashes of the file and a text of the range
        that must not reach the model ('' when the range has no text).
    """
    text: str = corpus.text(KV_DOC)
    hashes: Dict[str, str] = corpus.hashes(CPU_DOC, KV_DOC)
    if case == "zero_width":
        return corpus.span(KV_DOC, 120, 120), hashes, ""
    if case == "inverted_range":
        return corpus.span(KV_DOC, 120, 40), hashes, ""
    if case == "wider_than_2000":
        return corpus.span(KV_DOC, 0, 2001), hashes, text[:2001]
    if case == "range_past_end":
        return (corpus.span(KV_DOC, len(text) - 40, len(text) + 1), hashes,
                text[len(text) - 40:])
    if case == "changed_hash":
        corpus.write(KV_DOC, text + "## Changelog\n\nBlock size 32.\n")
        return corpus.span(KV_DOC, 0, 300), hashes, text[:300]
    if case == "missing_hash":
        return (corpus.span(KV_DOC, 0, 300), corpus.hashes(CPU_DOC),
                text[:300])
    corpus.remove(KV_DOC)
    return corpus.span(KV_DOC, 0, 300), hashes, ""


INVALID_CASES: List[str] = ["zero_width", "inverted_range", "wider_than_2000",
                            "range_past_end", "changed_hash", "missing_hash",
                            "missing_file"]
INVALID_WITH_TEXT: List[str] = ["wider_than_2000", "range_past_end",
                                "changed_hash", "missing_hash"]


def one_question_with_invalid(case: str, corpus: Corpus,
                              results: ResultsWriter) -> Tuple[str, str]:
    """Write a file whose only question has an invalid and a valid source.

    Args:
        case: Kind of failure.
        corpus: Raw corpus.
        results: Writer of search results files.

    Returns:
        The path of the file and the text that must stay out of the prompt.
    """
    source: MinimalSource
    hashes: Dict[str, str]
    hidden: str
    source, hashes, hidden = invalid_source(case, corpus)
    entry: Dict[str, Any] = results.entry(
        CPU_ID, CPU_QUESTION,
        [source, corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)])
    return results.write([entry], 5, hashes), hidden


def seed_cache(search: SearchState, run_log: RunLog,
               generator: GeneratorState,
               sources: List[MinimalSource]) -> str:
    """Store the answer of CPU_QUESTION (lexical, k = len(sources)).

    Args:
        search: Search double used by answer.
        run_log: Run log of the answer command.
        generator: Generator double, set to REGENERATED afterwards.
        sources: Sources the search returns, all valid.

    Returns:
        The stored answer.
    """
    search.sources = sources
    data: AnswerInput = AnswerInput(k=len(sources), query=CPU_QUESTION,
                                    method="lexical",
                                    processed_dir=PROCESSED_DIR)
    stored: str = AnswerService(run_log).answer(data).answer.answer
    generator.reply = REGENERATED
    return stored


def cpu_only_file(corpus: Corpus, results: ResultsWriter,
                  index_version: str = ACTIVE_VERSION) -> str:
    """Write a file with CPU_QUESTION, k=1 and its valid source.

    Args:
        corpus: Raw corpus.
        results: Writer of search results files.
        index_version: Version the search used.

    Returns:
        The path of the file.
    """
    entry: Dict[str, Any] = results.entry(
        CPU_ID, CPU_QUESTION, [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)])
    return results.write([entry], 1, corpus.hashes(CPU_DOC),
                         index_version=index_version)


# AnswerDatasetInput (outputs)

def test_dataset_input_rejects_path_objects() -> None:
    """outputs AnswerDatasetInput (strict): a Path is not converted."""
    with pytest.raises(ValueError):
        AnswerDatasetInput(
            student_search_results_path=Path(SEARCH_RESULTS_DIR),
            save_directory=ANSWERS_DIR)


def test_dataset_input_requires_save_directory() -> None:
    """definition r2: both values are required, no default."""
    with pytest.raises(ValueError):
        AnswerDatasetInput(
            student_search_results_path=f"{SEARCH_RESULTS_DIR}/x.json")


# Errors before the first question (acceptance MUST 5, outputs)

def test_missing_search_results_file_raises_file_not_found(
        answers_dir: Path, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """outputs answer_dataset: FileNotFoundError, no output file."""
    with pytest.raises(FileNotFoundError):
        run(dataset_run_log, f"{SEARCH_RESULTS_DIR}/{DATASET_NAME}")
    assert os.listdir(answers_dir) == []


def test_directory_as_search_results_raises_is_a_directory(
        workspace: Path, answers_dir: Path, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """outputs answer_dataset: IsADirectoryError, no output file."""
    (workspace / SEARCH_RESULTS_DIR).mkdir(parents=True)
    with pytest.raises(IsADirectoryError):
        run(dataset_run_log, SEARCH_RESULTS_DIR)
    assert os.listdir(answers_dir) == []


def test_malformed_json_reports_line_and_column(
        answers_dir: Path, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """outputs answer_dataset: ValueError with line and column."""
    path: str = results.write_raw(
        '{\n  "search_results": [\n    {"question_id": "' + CPU_ID + '"\n')
    with pytest.raises(ValueError, match=r"line \d+.*column \d+"):
        run(dataset_run_log, path)
    assert os.listdir(answers_dir) == []


def test_dataset_file_instead_of_search_results_is_rejected(
        answers_dir: Path, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """outputs answer_dataset: a RagDataset is not a StudentSearchResults."""
    path: str = results.write_raw(json.dumps({"rag_questions": [
        {"question_id": CPU_ID, "question": CPU_QUESTION}]}))
    with pytest.raises(ValueError):
        run(dataset_run_log, path)
    assert os.listdir(answers_dir) == []


def test_search_results_without_k_is_rejected(
        answers_dir: Path, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """outputs answer_dataset: an incomplete file raises ValueError."""
    path: str = results.write_raw(json.dumps({"search_results": []}))
    with pytest.raises(ValueError):
        run(dataset_run_log, path)


def test_search_results_with_string_k_is_rejected(
        answers_dir: Path, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """outputs answer_dataset, models (no conversion): "k": "5" raises."""
    path: str = results.write_raw(json.dumps(
        {"search_results": [], "k": "5"}))
    with pytest.raises(ValueError):
        run(dataset_run_log, path)


def test_save_directory_that_is_a_file_raises_os_error(
        workspace: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """acceptance MUST 5: unusable save_directory fails before answering."""
    (workspace / "data" / "output").mkdir(parents=True)
    (workspace / "data" / "output" / "answers").write_text(
        "not a folder", encoding="utf-8")
    path: str = three_questions(corpus, results)
    with pytest.raises(OSError):
        run(dataset_run_log, path, "data/output/answers")
    assert generator.prompts == []


def test_read_only_save_directory_raises_os_error(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """acceptance MUST 5: a folder without write permission fails first."""
    path: str = three_questions(corpus, results)
    os.chmod(answers_dir, 0o555)
    try:
        with pytest.raises(OSError):
            run(dataset_run_log, path)
    finally:
        os.chmod(answers_dir, 0o755)
    assert generator.prompts == []


def test_unloadable_model_raises_runtime_error(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """acceptance MUST 5: a model that cannot be loaded is a RuntimeError."""
    generator.fail_on_create = True
    with pytest.raises(RuntimeError):
        run(dataset_run_log, three_questions(corpus, results))


def test_unloadable_model_leaves_no_output_file(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """acceptance MUST 5: no output file when the model fails to load."""
    generator.fail_on_create = True
    with pytest.raises(RuntimeError):
        run(dataset_run_log, three_questions(corpus, results))
    assert os.listdir(answers_dir) == []


# Empty search_results (MUST NOT 3, definition k3)

def test_empty_search_results_writes_valid_empty_output(
        workspace: Path, answers_dir: Path, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """MUST NOT 3: the valid empty output is written with k copied."""
    run(dataset_run_log, results.write([], 5, {}, index_version=None))
    output: StudentSearchResultsAndAnswer = load_output(workspace)
    assert (output.search_results, output.k) == ([], 5)


def test_empty_search_results_never_loads_model(
        answers_dir: Path, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """MUST NOT 3: an unloadable model is not even tried."""
    generator.fail_on_create = True
    run(dataset_run_log, results.write([], 5, {}, index_version=None))
    assert generator.created == 0


def test_empty_search_results_counts_zero(
        answers_dir: Path, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """outputs answer_dataset: 0 questions and 0 without answer."""
    output: AnswerDatasetOutput = run(
        dataset_run_log, results.write([], 5, {}, index_version=None))
    assert (output.questions, output.unanswered) == (0, 0)


# Output file (acceptance MUST 4, constraints 5)

def test_output_path_is_save_directory_and_input_name(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """outputs answer_dataset: save_directory/<input file name>."""
    output: AnswerDatasetOutput = run(dataset_run_log,
                                      three_questions(corpus, results))
    assert Path(output.path).resolve() == (answers_dir
                                           / DATASET_NAME).resolve()


def test_output_validates_as_student_search_results_and_answer(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """constraints 5: the written JSON is a StudentSearchResultsAndAnswer."""
    run(dataset_run_log, three_questions(corpus, results))
    assert len(load_output(workspace).search_results) == 3


def test_output_copies_k(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """acceptance MUST 4: k is copied from the search results file."""
    entry: Dict[str, Any] = results.entry(
        CPU_ID, CPU_QUESTION, [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)])
    run(dataset_run_log, results.write([entry], 7, corpus.hashes(CPU_DOC)))
    assert load_output(workspace).k == 7


def test_output_answers_are_the_model_replies(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """descriptions 1, definition k5: each question gets its own answer."""
    generator.replies = {
        CPU_QUESTION: "Run python setup.py install.",
        SCHEDULER_QUESTION: "It schedules the prefill groups.",
        KV_QUESTION: "Into blocks of 16 tokens."}
    run(dataset_run_log, three_questions(corpus, results))
    found: Dict[str, str] = {
        key: value.answer for key, value in answers_by_id(workspace).items()}
    assert found == {CPU_ID: "Run python setup.py install.",
                     SCHEDULER_ID: "It schedules the prefill groups.",
                     KV_ID: "Into blocks of 16 tokens."}


def test_output_keeps_retrieved_sources_as_in_input(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """acceptance MUST 4, case 8: invalid sources stay, in their order."""
    sources: List[MinimalSource] = [
        corpus.span(KV_DOC, 120, 120),
        corpus.source(CPU_DOC, CPU_BUILD_SNIPPET),
        corpus.span(SCHEDULER, 0, len(corpus.text(SCHEDULER)) + 60)]
    entry: Dict[str, Any] = results.entry(CPU_ID, CPU_QUESTION, sources)
    run(dataset_run_log, results.write(
        [entry], 5, corpus.hashes(CPU_DOC, KV_DOC, SCHEDULER)))
    assert answers_by_id(workspace)[CPU_ID].retrieved_sources == sources


def test_source_wider_than_2000_is_removed_from_output(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """acceptance MUST 4, prohibitions 2: width 2001 is not written."""
    kept: MinimalSource = corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)
    entry: Dict[str, Any] = results.entry(
        CPU_ID, CPU_QUESTION, [corpus.span(KV_DOC, 0, 2001), kept])
    run(dataset_run_log, results.write([entry], 5,
                                       corpus.hashes(CPU_DOC, KV_DOC)))
    assert answers_by_id(workspace)[CPU_ID].retrieved_sources == [kept]


def test_source_of_exactly_2000_is_kept_in_output(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """acceptance MUST 4, prohibitions 2 (edge): width 2000 stays."""
    widest: MinimalSource = corpus.span(KV_DOC, 0, 2000)
    entry: Dict[str, Any] = results.entry(KV_ID, KV_QUESTION, [widest])
    run(dataset_run_log, results.write([entry], 5, corpus.hashes(KV_DOC)))
    assert answers_by_id(workspace)[KV_ID].retrieved_sources == [widest]


def test_duplicated_question_id_is_written_once(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """acceptance MUST 4: every question_id of the input appears once."""
    cpu: List[MinimalSource] = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    entries: List[Dict[str, Any]] = [
        results.entry(CPU_ID, CPU_QUESTION, cpu),
        results.entry(SCHEDULER_ID, SCHEDULER_QUESTION,
                      [corpus.source(SCHEDULER, PREFILLS_SNIPPET)]),
        results.entry(CPU_ID, "How do I install vLLM on CPU?", cpu)]
    run(dataset_run_log, results.write(entries, 5,
                                       corpus.hashes(CPU_DOC, SCHEDULER)))
    ids: Counter[str] = Counter(
        answer.question_id
        for answer in load_output(workspace).search_results)
    assert ids == Counter({CPU_ID: 1, SCHEDULER_ID: 1})


def test_duplicated_question_id_keeps_first_occurrence(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """acceptance MUST 4: the kept entry is the first occurrence."""
    cpu: List[MinimalSource] = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    entries: List[Dict[str, Any]] = [
        results.entry(CPU_ID, CPU_QUESTION, cpu),
        results.entry(CPU_ID, "How do I install vLLM on CPU?", cpu)]
    run(dataset_run_log, results.write(entries, 5, corpus.hashes(CPU_DOC)))
    assert answers_by_id(workspace)[CPU_ID].question == CPU_QUESTION


# Invalid sources (acceptance MUST 4, spec point 4.5 case 8)

@pytest.mark.parametrize("case", INVALID_WITH_TEXT)
def test_invalid_source_is_left_out_of_prompt(
        case: str, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """acceptance MUST 4: the text of an invalid source never reaches it."""
    path: str
    hidden: str
    path, hidden = one_question_with_invalid(case, corpus, results)
    run(dataset_run_log, path)
    assert hidden not in generator.prompts[0]["content"]


@pytest.mark.parametrize("case", INVALID_CASES)
def test_invalid_source_warns_to_run_index_and_search_dataset(
        case: str, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """acceptance MUST 4: the warning says to run index, search_dataset."""
    path: str
    path, _ = one_question_with_invalid(case, corpus, results)
    run(dataset_run_log, path)
    found: List[str] = [
        message for message in messages(dataset_run_log, "warning")
        if "index" in message and "search_dataset" in message]
    assert found


@pytest.mark.parametrize("case", INVALID_CASES)
def test_valid_source_still_answered_next_to_invalid_one(
        case: str, workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """definition k5: the valid source of the question reaches the model."""
    path: str
    path, _ = one_question_with_invalid(case, corpus, results)
    run(dataset_run_log, path)
    assert CPU_BUILD_SNIPPET in generator.prompts[0]["content"]


def test_question_without_valid_sources_is_not_sent_to_model(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """MUST NOT 1: a question whose sources all fail never calls it."""
    path: str = three_questions(corpus, results)
    corpus.remove(SCHEDULER)
    run(dataset_run_log, path)
    sent: List[str] = [prompt["content"] for prompt in generator.prompts
                       if SCHEDULER_QUESTION in prompt["content"]]
    assert sent == []


def test_question_without_valid_sources_answers_empty(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """MUST NOT 1, definition k5: its answer is ''."""
    path: str = three_questions(corpus, results)
    corpus.remove(SCHEDULER)
    run(dataset_run_log, path)
    assert answers_by_id(workspace)[SCHEDULER_ID].answer == ""


def test_question_with_no_retrieved_sources_answers_empty(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """MUST NOT 1: a question search_dataset found nothing for gets ''."""
    entries: List[Dict[str, Any]] = [
        results.entry(CPU_ID, CPU_QUESTION,
                      [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]),
        results.entry(SCHEDULER_ID, "   ", [])]
    run(dataset_run_log, results.write(entries, 5, corpus.hashes(CPU_DOC)))
    assert (answers_by_id(workspace)[SCHEDULER_ID].answer,
            len(generator.prompts)) == ("", 1)


# Counts and run log (acceptance MUST 5, definition w2)

def test_returns_number_of_questions(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """acceptance MUST 5: the number of questions processed."""
    output: AnswerDatasetOutput = run(dataset_run_log,
                                      three_questions(corpus, results))
    assert output.questions == 3


def test_unanswered_counts_every_empty_answer(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """acceptance MUST 5: no valid source and an empty reply both count."""
    path: str = three_questions(corpus, results)
    corpus.remove(SCHEDULER)
    generator.replies = {KV_QUESTION: "<think>\n\n</think>\n\n"}
    assert run(dataset_run_log, path).unanswered == 2


def test_log_path_is_the_run_log_file(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """acceptance MUST 5, definition w2: the run log path of this run."""
    path: str = three_questions(corpus, results)
    corpus.remove(SCHEDULER)
    output: AnswerDatasetOutput = run(dataset_run_log, path)
    assert output.log_path == dataset_run_log.run_file()


def test_log_path_matches_run_log_when_every_question_is_answered(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """acceptance MUST 5, outputs RunLog: nothing logged, same 'no file'."""
    output: AnswerDatasetOutput = run(dataset_run_log,
                                      three_questions(corpus, results))
    assert output.log_path == dataset_run_log.run_file()


def test_run_log_records_unanswered_count_with_log_path(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """acceptance MUST 5, definition w2: '2' unanswered and the path."""
    path: str = three_questions(corpus, results)
    corpus.remove(SCHEDULER)
    generator.replies = {KV_QUESTION: ""}
    output: AnswerDatasetOutput = run(dataset_run_log, path)
    found: List[str] = [
        str(event["message"]) for event in read_events(dataset_run_log)
        if output.log_path in str(event["message"])
        and re.search(r"\b2\b",
                      str(event["message"]).replace(output.log_path, ""))]
    assert found


def test_model_is_loaded_once_for_the_whole_dataset(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """definition k4, constraints 13: one model load per command."""
    run(dataset_run_log, three_questions(corpus, results))
    assert generator.created == 1


# No search, no index (MUST NOT 2)

def test_answer_dataset_never_calls_search_service(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, search: SearchState,
        dataset_run_log: RunLog) -> None:
    """MUST NOT 2: block 14 search service is never called."""
    run(dataset_run_log, three_questions(corpus, results))
    assert search.calls == []


def test_answer_dataset_never_loads_index(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """MUST NOT 2: StoreKeeper.load_version is never called."""
    loads: List[str] = []

    def record_load(self: StoreKeeper,
                    data: LoadVersionInput) -> LoadVersionOutput:
        """Record the load and report no index."""
        loads.append(data.processed_dir)
        return LoadVersionOutput(data=None, failure=None)

    monkeypatch.setattr(StoreKeeper, "load_version", record_load)
    run(dataset_run_log, three_questions(corpus, results))
    assert loads == []


# Ctrl+C and write failure (MUST NOT 4, definition w1)

def test_ctrl_c_leaves_no_output_file(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """MUST NOT 4: Ctrl+C on the second question writes nothing."""
    generator.interrupt_on_call = 2
    with pytest.raises(KeyboardInterrupt):
        run(dataset_run_log, three_questions(corpus, results))
    assert os.listdir(answers_dir) == []


def test_write_failure_leaves_no_partial_file(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """MUST NOT 4: the folder turns read-only before the final write."""
    def lock_folder() -> None:
        """Another process removes the write permission meanwhile."""
        os.chmod(answers_dir, 0o555)

    generator.before_reply = lock_folder
    try:
        with pytest.raises(OSError):
            run(dataset_run_log, three_questions(corpus, results))
    finally:
        os.chmod(answers_dir, 0o755)
    assert os.listdir(answers_dir) == []


# Cache in answer_dataset (acceptance MUST 3, decided 2026-12-11)

def test_dataset_uses_cache_when_index_version_is_active(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        search: SearchState, run_log: RunLog,
        dataset_run_log: RunLog) -> None:
    """acceptance MUST 3: same version, all sources valid: stored answer."""
    stored: str = seed_cache(search, run_log, generator,
                             [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)])
    run(dataset_run_log, cpu_only_file(corpus, results))
    assert answers_by_id(workspace)[CPU_ID].answer == stored


def test_dataset_ignores_cache_when_index_version_is_not_active(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        search: SearchState, run_log: RunLog,
        dataset_run_log: RunLog) -> None:
    """acceptance MUST 3: index rebuilt as v1_1000 after search_dataset."""
    set_active(workspace, "v1_1000")
    seed_cache(search, run_log, generator,
               [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)])
    run(dataset_run_log, cpu_only_file(corpus, results, ACTIVE_VERSION))
    assert answers_by_id(workspace)[CPU_ID].answer == REGENERATED


def test_dataset_ignores_cache_for_question_with_failed_source(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        search: SearchState, run_log: RunLog,
        dataset_run_log: RunLog) -> None:
    """decided 2026-12-11: a source changed after search forces a new one."""
    sources: List[MinimalSource] = [
        corpus.source(CPU_DOC, CPU_BUILD_SNIPPET),
        corpus.source(KV_DOC, "PagedAttention splits")]
    seed_cache(search, run_log, generator, sources)
    entry: Dict[str, Any] = results.entry(CPU_ID, CPU_QUESTION, sources)
    path: str = results.write([entry], 2, corpus.hashes(CPU_DOC, KV_DOC))
    corpus.write(KV_DOC, corpus.text(KV_DOC) + "## Changelog\n\nSize 32.\n")
    run(dataset_run_log, path)
    assert answers_by_id(workspace)[CPU_ID].answer == REGENERATED


def test_dataset_answer_is_stored_for_a_later_answer(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, search: SearchState, run_log: RunLog,
        dataset_run_log: RunLog) -> None:
    """cache: on a miss answer_dataset stores what it generates."""
    run(dataset_run_log, cpu_only_file(corpus, results))
    generator.reply = REGENERATED
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    data: AnswerInput = AnswerInput(k=1, query=CPU_QUESTION,
                                    method="lexical",
                                    processed_dir=PROCESSED_DIR)
    assert AnswerService(run_log).answer(data).answer.answer == DEFAULT_REPLY


# Token budget in answer_dataset (definition k5 as a3)

def test_dataset_prompt_respects_token_budget(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """acceptance MUST 2 via k5: 3201 tokens, the last source stays out."""
    sources: List[MinimalSource] = corpus.write_parts(PARTS_FILE,
                                                      [398] * 8 + [16])
    entry: Dict[str, Any] = results.entry(
        KV_ID, "Which vLLM features are listed in the design notes?",
        sources)
    run(dataset_run_log, results.write([entry], 9,
                                       corpus.hashes(PARTS_FILE)))
    assert "part09" not in generator.prompts[0]["content"]


# Paths, resources and volume (constraints 3, 16; prohibitions 3)

def test_writes_only_inside_the_given_folders(
        workspace: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """prohibitions 3, constraints 14: no hard-coded default output path."""
    (workspace / "runs" / "answers").mkdir(parents=True)
    entry: Dict[str, Any] = results.entry(
        CPU_ID, CPU_QUESTION, [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)])
    path: str = results.write([entry], 5, corpus.hashes(CPU_DOC),
                              folder="runs/inputs")
    run(dataset_run_log, path, "runs/answers")
    assert not (workspace / "data" / "output").exists()


@pytest.mark.filterwarnings("error::ResourceWarning")
@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_answer_dataset_closes_every_file(
        answers_dir: Path, corpus: Corpus, results: ResultsWriter,
        generator: GeneratorState, dataset_run_log: RunLog) -> None:
    """constraints 16: files opened with context managers, no leak."""
    path: str = three_questions(corpus, results)
    corpus.remove(SCHEDULER)
    run(dataset_run_log, path)
    gc.collect()


def test_hundred_questions_with_ten_sources_each(
        workspace: Path, answers_dir: Path, corpus: Corpus,
        results: ResultsWriter, generator: GeneratorState,
        dataset_run_log: RunLog) -> None:
    """outputs answer_dataset (volume): 100 questions, k = 10, all answered.
    """
    files: List[str] = [f"docs/features/feature_{n}.md" for n in range(10)]
    sources: Dict[str, List[MinimalSource]] = {}
    relative: str
    for relative in files:
        sources[relative] = corpus.write_parts(relative, [40] * 10)
    entries: List[Dict[str, Any]] = [
        results.entry(f"q-{n:03d}", f"Which vLLM feature is number {n}?",
                      sources[files[n % 10]]) for n in range(100)]
    run(dataset_run_log, results.write(entries, 10, corpus.hashes(*files)))
    answers: List[str] = [answer.answer for answer in
                          load_output(workspace).search_results]
    assert answers == [generator.reply] * 100
