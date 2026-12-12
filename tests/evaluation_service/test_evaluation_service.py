"""Edge-case tests of block 16: EvaluationService.evaluate (spec point 4.6)."""

# Project imports are added by the work agent. Names used here:
# EvaluationService, RunLog, EvaluateInput, EvaluateOutput, EvaluationReport,
# DEFAULT_REPORT_DIR, NO_LOG_FILE.

import gc
import json
import os
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
from pydantic import ValidationError

from src.logs.run_log import RunLog
from src.services.evaluation_service import EvaluationService
from src.shared.defaults import DEFAULT_REPORT_DIR, NO_LOG_FILE
from src.shared.models import (EvaluateInput, EvaluateOutput,
                               EvaluationReport)

QUICKSTART: str = "data/raw/vllm-0.10.1/docs/getting_started/quickstart.md"
README: str = "data/raw/vllm-0.10.1/README.md"
ENGINE: str = "data/raw/vllm-0.10.1/vllm/engine/llm_engine.py"
REQUIREMENTS: str = "data/raw/vllm-0.10.1/requirements/common.txt"
FLASH_ATTN: str = "data/raw/vllm-0.10.1/vllm/attention/backends/flash_attn.py"
DATASET_NAME: str = "dataset_docs_public.json"
RESULTS_NAME: str = "dataset_docs_public_search_results.json"
CUTOFFS: Tuple[int, ...] = (1, 3, 5, 10)
REPORT_KEYS: List[str] = [
    "recalls_k", "questions", "index_version", "max_chunk_size", "method",
    "student_search_results_path", "dataset_path", "date",
]
QUESTION_KEYS: List[str] = [
    "question_id", "question", "correct", "first_correct", "n_corrects",
    "total", "%_correct", "found",
]
NOT_ANSWERED_MESSAGE: str = "dataset_path must be an AnsweredQuestions dataset"
NO_COMMON_MESSAGE: str = "no common question_id"


# ---------------------------------------------------------------- data helpers

def span(file_path: str, first: int, last: int) -> Dict[str, Any]:
    """Return a MinimalSource as written in the JSON files."""
    return {
        "file_path": file_path,
        "first_character_index": first,
        "last_character_index": last,
    }


def answered(question_id: str, question: str,
             sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return an AnsweredQuestion of the ground-truth dataset."""
    return {
        "question_id": question_id,
        "question": question,
        "sources": sources,
        "answer": "See the vLLM documentation.",
    }


def unanswered(question_id: str, question: str) -> Dict[str, Any]:
    """Return an UnansweredQuestion."""
    return {"question_id": question_id, "question": question}


def dataset(questions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a RagDataset."""
    return {"rag_questions": questions}


def hit(question_id: str, question: str,
        retrieved: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a MinimalSearchResults entry."""
    return {
        "question_id": question_id,
        "question": question,
        "retrieved_sources": retrieved,
    }


def results(search_results: List[Dict[str, Any]], k: int,
            index_version: Optional[str] = "v1_2000",
            method: Optional[str] = "lexical",
            max_chunk_size: Optional[int] = 2000) -> Dict[str, Any]:
    """Return a StudentSearchResults as search_dataset writes it."""
    data: Dict[str, Any] = {
        "search_results": search_results,
        "k": k,
        "file_hashes": {QUICKSTART: "a" * 64},
        "processed_dir": "data/processed",
    }
    if index_version is not None:
        data["index_version"] = index_version
    if method is not None:
        data["method"] = method
    if max_chunk_size is not None:
        data["max_chunk_size"] = max_chunk_size
    return data


def fillers(count: int, file_path: str = FLASH_ATTN) -> List[Dict[str, Any]]:
    """Return retrieved sources that touch no correct source (no dataset
    question of these tests uses FLASH_ATTN)."""
    out: List[Dict[str, Any]] = []
    index: int
    for index in range(count):
        out.append(span(file_path, index * 2000, index * 2000 + 2000))
    return out


def ranked(position: int, k: int, correct: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return k retrieved sources with an exact copy of correct at position."""
    out: List[Dict[str, Any]] = fillers(k)
    out[position - 1] = dict(correct)
    return out


Q_QUICK: str = "How do I start the OpenAI-compatible server in vLLM?"
Q_ENGINE: str = "Which class schedules the requests in the LLM engine?"
Q_REQS: str = "Which tokenizer library does vLLM require?"
C_QUICK: Dict[str, Any] = span(QUICKSTART, 1200, 1900)
C_ENGINE: Dict[str, Any] = span(ENGINE, 4000, 5500)
C_REQS: Dict[str, Any] = span(REQUIREMENTS, 0, 300)


# ------------------------------------------------------------------ workspace

class Workspace:
    """Input folder, report folder, run log and service of one test."""

    def __init__(self, root: Path) -> None:
        """Create the input folder only; report and log folders stay absent."""
        self.root: Path = root
        self.inputs: Path = root / "inputs"
        self.inputs.mkdir()
        self.report_dir: Path = root / "evaluation_reports"
        self.log_dir: Path = root / "logs"
        self.run_log: RunLog = RunLog(str(self.log_dir), "evaluate")
        self.service: EvaluationService = EvaluationService(self.run_log)

    def write(self, name: str, data: Any) -> Path:
        """Write data as JSON in the input folder."""
        path: Path = self.inputs / name
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    def write_text(self, name: str, text: str) -> Path:
        """Write raw text in the input folder."""
        path: Path = self.inputs / name
        path.write_text(text, encoding="utf-8")
        return path

    def request(self, results_path: Path, dataset_path: Path,
                report_dir: Optional[Path] = None) -> EvaluateInput:
        """Build the EvaluateInput of the paths."""
        folder: Path = self.report_dir if report_dir is None else report_dir
        return EvaluateInput(
            student_search_results_path=str(results_path),
            dataset_path=str(dataset_path),
            report_dir=str(folder),
        )

    def run(self, results_data: Dict[str, Any], dataset_data: Dict[str, Any],
            dataset_name: str = DATASET_NAME,
            results_name: str = RESULTS_NAME) -> EvaluateOutput:
        """Write both files and evaluate them."""
        results_path: Path = self.write(results_name, results_data)
        dataset_path: Path = self.write(dataset_name, dataset_data)
        return self.service.evaluate(self.request(results_path, dataset_path))

    def report(self, output: EvaluateOutput) -> Dict[str, Any]:
        """Read the JSON report of a run (key order kept)."""
        loaded: Dict[str, Any] = json.loads(
            Path(output.report_path).read_text(encoding="utf-8"))
        return loaded

    def report_files(self) -> List[str]:
        """Return the names inside the report folder."""
        if not self.report_dir.is_dir():
            return []
        names: List[str] = []
        entry: Path
        for entry in self.report_dir.iterdir():
            names.append(entry.name)
        return sorted(names)

    def events(self, event_type: str) -> List[Dict[str, Any]]:
        """Return the run log events of one type."""
        log_file: str = self.run_log.run_file()
        if log_file == NO_LOG_FILE:
            return []
        out: List[Dict[str, Any]] = []
        line: str
        for line in Path(log_file).read_text(encoding="utf-8").splitlines():
            event: Dict[str, Any] = json.loads(line)
            if event["type"] == event_type:
                out.append(event)
        return out

    def warned(self, question_id: str) -> int:
        """Count the warnings recorded with a question_id."""
        count: int = 0
        event: Dict[str, Any]
        for event in self.events("warning"):
            if event["question_id"] == question_id:
                count += 1
        return count

    def assert_rejected(self, error: BaseException,
                        expected_text: Optional[str] = None) -> None:
        """Check MUST 1: message, error event in the run log, no report."""
        assert str(error) != ""
        errors: List[Dict[str, Any]] = self.events("error")
        assert errors != []
        if expected_text is not None:
            assert expected_text in str(error)
            logged: bool = False
            event: Dict[str, Any]
            for event in errors:
                if expected_text in event["message"]:
                    logged = True
            assert logged
        assert self.report_files() == []


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    """Workspace in an empty folder that is also the working directory."""
    monkeypatch.chdir(tmp_path)
    return Workspace(tmp_path)


def simple_pair(k: int = 10) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Two dataset questions, both hit at position 1."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("code-engine-002", Q_ENGINE, [C_ENGINE]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, k, C_QUICK)),
        hit("code-engine-002", Q_ENGINE, ranked(1, k, C_ENGINE)),
    ], k)
    return found, data


def touch_case() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """One question, two correct sources and five found sources (k = 5).

    correct 1: QUICKSTART [0, 2000); correct 2: QUICKSTART [3000, 3400).
    found 1: [0, 100) IoU 0.05 with correct 1 (not a hit, strict);
    found 2: [2000, 3000) adjacent to both, shares no character;
    found 3: README [0, 2000) same range, other file;
    found 4: [1900, 3100) IoU 100/3100 with 1 and 100/1500 with 2 (hit 2);
    found 5: [0, 2000) IoU 1.0 with correct 1 (hit 1).
    """
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK,
                 [span(QUICKSTART, 0, 2000), span(QUICKSTART, 3000, 3400)]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, [
            span(QUICKSTART, 0, 100),
            span(QUICKSTART, 2000, 3000),
            span(README, 0, 2000),
            span(QUICKSTART, 1900, 3100),
            span(QUICKSTART, 0, 2000),
        ]),
    ], 5)
    return found, data


def by_correct_id(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort first_correct or touches entries by correct_id."""
    return sorted(entries, key=_correct_id)


def _correct_id(entry: Dict[str, Any]) -> int:
    """Return the correct_id of an entry."""
    value: int = entry["correct_id"]
    return value


# ======================================================= outputs: construction

def test_creating_service_touches_no_disk(tmp_path: Path) -> None:
    """outputs: EvaluationService(run_log) reads nothing and does not fail."""
    log_dir: Path = tmp_path / "logs"
    EvaluationService(RunLog(str(log_dir), "evaluate"))
    assert list(tmp_path.iterdir()) == []


def test_input_model_requires_report_dir() -> None:
    """outputs: EvaluateInput, all required, no default for report_dir."""
    with pytest.raises(ValidationError):
        EvaluateInput(student_search_results_path="data/output/search_results/"
                      "DocsPublic/dataset_docs_public.json",
                      dataset_path="data/datasets/AnsweredQuestions/"
                      "dataset_docs_public.json")


def test_input_model_rejects_path_object() -> None:
    """outputs: EvaluateInput is strict, a Path is not converted to str."""
    with pytest.raises(ValidationError):
        EvaluateInput(
            student_search_results_path=Path("data/output/search_results/"
                                             "DocsPublic/dataset_docs_public.json"),
            dataset_path="data/datasets/AnsweredQuestions/dataset_docs_public.json",
            report_dir=DEFAULT_REPORT_DIR,
        )


def test_default_report_dir_value() -> None:
    """outputs: DEFAULT_REPORT_DIR; constraints 14 (default data folders)."""
    assert DEFAULT_REPORT_DIR == "data/output/evaluation_reports"


# ============================================== acceptance MUST 1: rejections

@pytest.mark.parametrize("missing", ["results", "dataset"])
def test_rejects_missing_input_file(ws: Workspace, missing: str) -> None:
    """acceptance MUST 1; outputs: FileNotFoundError (input file missing)."""
    found, data = simple_pair()
    results_path: Path = ws.write(RESULTS_NAME, found)
    dataset_path: Path = ws.write(DATASET_NAME, data)
    if missing == "results":
        results_path = ws.inputs / "dataset_code_public_search_results.json"
    else:
        dataset_path = ws.inputs / "dataset_code_public.json"
    with pytest.raises(FileNotFoundError) as info:
        ws.service.evaluate(ws.request(results_path, dataset_path))
    ws.assert_rejected(info.value)


@pytest.mark.parametrize("folder", ["results", "dataset"])
def test_rejects_input_path_that_is_folder(ws: Workspace, folder: str) -> None:
    """acceptance MUST 1; outputs: IsADirectoryError; descriptions 3 (odd inputs)."""
    found, data = simple_pair()
    results_path: Path = ws.write(RESULTS_NAME, found)
    dataset_path: Path = ws.write(DATASET_NAME, data)
    directory: Path = ws.root / "data" / "datasets" / "AnsweredQuestions"
    directory.mkdir(parents=True)
    if folder == "results":
        results_path = directory
    else:
        dataset_path = directory
    with pytest.raises(IsADirectoryError) as info:
        ws.service.evaluate(ws.request(results_path, dataset_path))
    ws.assert_rejected(info.value)


@pytest.mark.parametrize("broken", ["results", "dataset"])
def test_rejects_malformed_json_with_line_and_column(ws: Workspace,
                                                     broken: str) -> None:
    """acceptance MUST 1; outputs: ValueError with line and column; prohibitions 5."""
    found, data = simple_pair()
    results_path: Path = ws.write(RESULTS_NAME, found)
    dataset_path: Path = ws.write(DATASET_NAME, data)
    if broken == "results":
        results_path = ws.write_text(
            RESULTS_NAME, '{\n  "k": 10,\n  "search_results": [,]\n}\n')
    else:
        dataset_path = ws.write_text(
            DATASET_NAME, '{\n  "comment": "ground truth",\n'
            '  "rag_questions": [,]\n}\n')
    with pytest.raises(ValueError) as info:
        ws.service.evaluate(ws.request(results_path, dataset_path))
    assert re.search(r"line 3\D+column \d+", str(info.value)) is not None
    ws.assert_rejected(info.value)


@pytest.mark.parametrize("empty", ["results", "dataset"])
def test_rejects_empty_input_file(ws: Workspace, empty: str) -> None:
    """acceptance MUST 1 (malformed JSON); descriptions 3 (interrupted write)."""
    found, data = simple_pair()
    results_path: Path = ws.write(RESULTS_NAME, found)
    dataset_path: Path = ws.write(DATASET_NAME, data)
    if empty == "results":
        results_path = ws.write_text(RESULTS_NAME, "")
    else:
        dataset_path = ws.write_text(DATASET_NAME, "")
    with pytest.raises(ValueError) as info:
        ws.service.evaluate(ws.request(results_path, dataset_path))
    ws.assert_rejected(info.value)


def test_rejects_dataset_passed_as_results(ws: Workspace) -> None:
    """acceptance MUST 1 (wrong model); outputs: not a StudentSearchResults."""
    _, data = simple_pair()
    results_path: Path = ws.write(RESULTS_NAME, data)
    dataset_path: Path = ws.write(DATASET_NAME, data)
    with pytest.raises(ValueError) as info:
        ws.service.evaluate(ws.request(results_path, dataset_path))
    ws.assert_rejected(info.value)


def test_rejects_results_passed_as_dataset(ws: Workspace) -> None:
    """acceptance MUST 1 (wrong model); outputs: not a RagDataset."""
    found, _ = simple_pair()
    results_path: Path = ws.write(RESULTS_NAME, found)
    dataset_path: Path = ws.write(DATASET_NAME, found)
    with pytest.raises(ValueError) as info:
        ws.service.evaluate(ws.request(results_path, dataset_path))
    ws.assert_rejected(info.value)


def test_rejects_results_that_is_json_array(ws: Workspace) -> None:
    """acceptance MUST 1 (wrong model): valid JSON, wrong shape."""
    found, data = simple_pair()
    results_path: Path = ws.write(RESULTS_NAME, found["search_results"])
    dataset_path: Path = ws.write(DATASET_NAME, data)
    with pytest.raises(ValueError) as info:
        ws.service.evaluate(ws.request(results_path, dataset_path))
    ws.assert_rejected(info.value)


def test_rejects_unanswered_dataset(ws: Workspace) -> None:
    """acceptance MUST 1; spec 4.6 case 2; outputs: AnsweredQuestions message."""
    found, _ = simple_pair()
    data: Dict[str, Any] = dataset([
        unanswered("docs-quickstart-001", Q_QUICK),
        unanswered("code-engine-002", Q_ENGINE),
    ])
    with pytest.raises(ValueError) as info:
        ws.run(found, data)
    ws.assert_rejected(info.value, NOT_ANSWERED_MESSAGE)


def test_rejects_dataset_with_one_unanswered_question(ws: Workspace) -> None:
    """acceptance MUST 1; outputs: a question without sources field is an error."""
    found, _ = simple_pair()
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        unanswered("code-engine-002", Q_ENGINE),
    ])
    with pytest.raises(ValueError) as info:
        ws.run(found, data)
    ws.assert_rejected(info.value, NOT_ANSWERED_MESSAGE)


def test_rejects_files_without_common_question_id(ws: Workspace) -> None:
    """acceptance MUST 1; spec 4.6 case 3; outputs: "no common question_id"."""
    _, data = simple_pair()
    found: Dict[str, Any] = results([
        hit("code-scheduler-900", "What does the scheduler preempt?",
            ranked(1, 10, C_ENGINE)),
    ], 10)
    with pytest.raises(ValueError) as info:
        ws.run(found, data)
    ws.assert_rejected(info.value, NO_COMMON_MESSAGE)


def test_rejects_results_with_empty_search_results(ws: Workspace) -> None:
    """acceptance MUST 1 (no common id): search_dataset over nothing."""
    _, data = simple_pair()
    with pytest.raises(ValueError) as info:
        ws.run(results([], 10), data)
    ws.assert_rejected(info.value, NO_COMMON_MESSAGE)


def test_rejects_dataset_where_every_question_has_empty_sources(
        ws: Workspace) -> None:
    """acceptance MUST 1; spec 4.6 case 4: none left for the average."""
    found, _ = simple_pair()
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, []),
        answered("code-engine-002", Q_ENGINE, []),
    ])
    with pytest.raises(ValueError) as info:
        ws.run(found, data)
    ws.assert_rejected(info.value)


def test_rejects_retrieved_source_wider_than_2000(ws: Workspace) -> None:
    """acceptance MUST 1; spec 4.6 case 6; prohibitions 2: 2001 chars, named."""
    _, data = simple_pair()
    wide: Dict[str, Any] = span(README, 500, 2501)
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, [C_QUICK, wide]),
        hit("code-engine-002", Q_ENGINE, [C_ENGINE, span(ENGINE, 0, 10)]),
    ], 2)
    with pytest.raises(ValueError) as info:
        ws.run(found, data)
    ws.assert_rejected(info.value, README)


def test_rejects_wide_source_in_question_only_in_results(ws: Workspace) -> None:
    """acceptance MUST 1: the 2000 check covers every retrieved source."""
    _, data = simple_pair()
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 3, C_QUICK)),
        hit("code-engine-002", Q_ENGINE, ranked(1, 3, C_ENGINE)),
        hit("docs-extra-777", "How do I enable LoRA adapters?",
            [span(README, 0, 3000), span(README, 0, 10), span(README, 10, 20)]),
    ], 3)
    with pytest.raises(ValueError) as info:
        ws.run(found, data)
    ws.assert_rejected(info.value, README)


def test_rejects_wide_source_ranked_after_position_10(ws: Workspace) -> None:
    """acceptance MUST 1: k = 12, the wide source sits at position 12."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    retrieved: List[Dict[str, Any]] = ranked(1, 12, C_QUICK)
    retrieved[11] = span(REQUIREMENTS, 0, 2001)
    with pytest.raises(ValueError) as info:
        ws.run(results([hit("docs-quickstart-001", Q_QUICK, retrieved)], 12),
               data)
    ws.assert_rejected(info.value, REQUIREMENTS)


def test_accepts_retrieved_source_exactly_2000_wide(ws: Workspace) -> None:
    """acceptance MUST 1; constraints/prohibitions 2: 2000 is the allowed edge."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [span(QUICKSTART, 0, 2000)]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, [span(QUICKSTART, 0, 2000)]),
    ], 1)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(1.0)}


def test_rejects_report_dir_that_is_a_file(ws: Workspace) -> None:
    """acceptance MUST 1 (unusable report folder); outputs: OSError."""
    found, data = simple_pair()
    ws.report_dir.write_text("not a folder", encoding="utf-8")
    with pytest.raises(OSError) as info:
        ws.run(found, data)
    assert str(info.value) != ""
    assert ws.events("error") != []
    assert ws.report_dir.read_text(encoding="utf-8") == "not a folder"


def test_failed_publish_leaves_no_report_file(ws: Workspace,
                                              monkeypatch: pytest.MonkeyPatch
                                              ) -> None:
    """acceptance MUST NOT 2: os.replace fails, no half-written file is left."""
    found, data = simple_pair()

    def broken_replace(source: Any, target: Any) -> None:
        """Simulate a failure while making the report visible."""
        raise OSError("No space left on device")

    monkeypatch.setattr(os, "replace", broken_replace)
    with pytest.raises(OSError) as info:
        ws.run(found, data)
    ws.assert_rejected(info.value)


# ================================================ acceptance MUST 2: recall

def test_recall_at_1_ignores_hit_at_position_2(ws: Workspace) -> None:
    """acceptance MUST 2: only the first N retrieved sources count."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(2, 3, C_QUICK)),
    ], 3)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(0.0), 3: pytest.approx(1.0)}


def test_recall_hit_at_position_10_counts_only_for_recall_at_10(
        ws: Workspace) -> None:
    """acceptance MUST 2: edge of the largest cutoff."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(10, 10, C_QUICK)),
    ], 10)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(0.0), 3: pytest.approx(0.0),
                              5: pytest.approx(0.0), 10: pytest.approx(1.0)}


def test_recall_iou_exactly_threshold_is_not_hit(ws: Workspace) -> None:
    """acceptance MUST 2: IoU > 0.05 strictly; 100 of 2000 chars is 0.05."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [span(QUICKSTART, 0, 2000)]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, [span(QUICKSTART, 0, 100)]),
    ], 1)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(0.0)}


def test_recall_iou_just_above_threshold_is_hit(ws: Workspace) -> None:
    """acceptance MUST 2: 101 of 2000 chars (IoU 0.0505) is a hit."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [span(QUICKSTART, 0, 2000)]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, [span(QUICKSTART, 0, 101)]),
    ], 1)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(1.0)}


def test_recall_same_range_in_other_file_is_not_hit(ws: Workspace) -> None:
    """acceptance MUST 2: a hit needs the same file_path."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [span(QUICKSTART, 0, 800)]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, [span(README, 0, 800)]),
    ], 1)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(0.0)}


def test_recall_adjacent_chunk_is_not_hit(ws: Workspace) -> None:
    """acceptance MUST 2: the next chunk [800, 1600) shares no character."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [span(QUICKSTART, 0, 800)]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, [span(QUICKSTART, 800, 1600)]),
    ], 1)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(0.0)}


def test_recall_is_fraction_of_correct_sources(ws: Workspace) -> None:
    """acceptance MUST 2: found / correct sources, two correct and one found."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK, C_REQS]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
    ], 1)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(0.5)}


def test_recall_one_found_source_hits_two_correct_sources(ws: Workspace) -> None:
    """acceptance MUST 2: [50, 150) has IoU 1/3 with [0, 100) and [100, 200)."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK,
                 [span(QUICKSTART, 0, 100), span(QUICKSTART, 100, 200)]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, [span(QUICKSTART, 50, 150)]),
    ], 1)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(1.0)}


def test_recall_question_missing_from_results_counts_zero(ws: Workspace) -> None:
    """acceptance MUST 2: a dataset question not in the results counts 0."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("code-engine-002", Q_ENGINE, [C_ENGINE]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 5, C_QUICK)),
    ], 5)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(0.5), 3: pytest.approx(0.5),
                              5: pytest.approx(0.5)}


def test_recall_question_only_in_results_is_ignored(ws: Workspace) -> None:
    """acceptance MUST 2; spec 4.6 case 3: results-only questions do not count."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("code-engine-002", Q_ENGINE, [C_ENGINE]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
        hit("code-engine-002", Q_ENGINE, fillers(1)),
        hit("docs-extra-777", "How do I enable LoRA adapters?",
            ranked(1, 1, C_REQS)),
    ], 1)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(0.5)}


def test_recall_repeated_id_in_results_keeps_first(ws: Workspace) -> None:
    """acceptance MUST 2: a repeated question_id counts once, the first one."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
        hit("docs-quickstart-001", Q_QUICK, fillers(1)),
    ], 1)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(1.0)}


def test_recall_repeated_id_in_dataset_keeps_first(ws: Workspace) -> None:
    """acceptance MUST 2: the first dataset entry of a repeated id is used."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_REQS]),
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
    ], 1)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(0.0)}


def test_recall_question_with_empty_sources_left_out(ws: Workspace) -> None:
    """acceptance MUST 2; spec 4.6 case 4: sources [] is not in the average."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("code-engine-002", Q_ENGINE, []),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
        hit("code-engine-002", Q_ENGINE, ranked(1, 1, C_ENGINE)),
    ], 1)
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls == {1: pytest.approx(1.0)}


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 9, 10, 11])
def test_recalls_only_for_cutoffs_up_to_k(ws: Workspace, k: int) -> None:
    """acceptance MUST 2; outputs: recalls only N of 1, 3, 5, 10 with N <= k."""
    found, data = simple_pair(k)
    output: EvaluateOutput = ws.run(found, data)
    expected: List[int] = [n for n in CUTOFFS if n <= k]
    assert sorted(output.recalls) == expected


def test_recall_average_over_300_questions(ws: Workspace) -> None:
    """acceptance MUST 2: volume, 300 questions, k = 10, 2000-char sources."""
    questions: List[Dict[str, Any]] = []
    searched: List[Dict[str, Any]] = []
    positions: List[int] = []
    index: int
    for index in range(300):
        question_id: str = f"docs-question-{index:03d}"
        text: str = f"What does section {index} of the vLLM docs explain?"
        page: str = f"data/raw/vllm-0.10.1/docs/features/page_{index:03d}.md"
        correct: Dict[str, Any] = span(page, 0, 2000)
        position: int = index % 11 + 1
        positions.append(position)
        retrieved: List[Dict[str, Any]] = fillers(10)
        if position <= 10:
            retrieved[position - 1] = dict(correct)
        questions.append(answered(question_id, text, [correct]))
        searched.append(hit(question_id, text, retrieved))
    output: EvaluateOutput = ws.run(results(searched, 10), dataset(questions))
    expected: Dict[int, Any] = {}
    cutoff: int
    for cutoff in CUTOFFS:
        hits: int = len([p for p in positions if p <= cutoff])
        expected[cutoff] = pytest.approx(hits / 300)
    assert output.recalls == expected


# ================================================ acceptance MUST 3: report

def test_report_file_name_has_dataset_version_method_k(ws: Workspace) -> None:
    """acceptance MUST 3; outputs: <dataset>_<index_version>_<method>_k<k>.json."""
    found, data = simple_pair(10)
    output: EvaluateOutput = ws.run(found, data)
    assert ws.report_files() == ["dataset_docs_public_v1_2000_lexical_k10.json"]
    assert Path(output.report_path).resolve() == (
        ws.report_dir / "dataset_docs_public_v1_2000_lexical_k10.json").resolve()


@pytest.mark.parametrize("version,method,name", [
    (None, None, "dataset_docs_public_unknown_unknown_k5.json"),
    ("v1_2000", None, "dataset_docs_public_v1_2000_unknown_k5.json"),
    (None, "hybrid", "dataset_docs_public_unknown_hybrid_k5.json"),
])
def test_report_file_name_uses_unknown_when_missing(
        ws: Workspace, version: Optional[str], method: Optional[str],
        name: str) -> None:
    """acceptance MUST 3: a missing index_version or method is "unknown"."""
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 5, C_QUICK)),
    ], 5, index_version=version, method=method)
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    ws.run(found, data)
    assert ws.report_files() == [name]


def test_report_top_level_keys_in_order(ws: Workspace) -> None:
    """acceptance MUST 3; outputs: report keys in order."""
    found, data = simple_pair()
    report: Dict[str, Any] = ws.report(ws.run(found, data))
    assert list(report) == REPORT_KEYS


def test_report_recalls_k_matches_returned_recalls(ws: Workspace) -> None:
    """acceptance MUST 3: recalls_k, one {Recall_N, Recall@N} per reported N."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("code-engine-002", Q_ENGINE, [C_ENGINE]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 5, C_QUICK)),
        hit("code-engine-002", Q_ENGINE, ranked(4, 5, C_ENGINE)),
    ], 5)
    output: EvaluateOutput = ws.run(found, data)
    report: Dict[str, Any] = ws.report(output)
    assert report["recalls_k"] == [
        {"Recall_N": 1, "Recall@N": pytest.approx(0.5)},
        {"Recall_N": 3, "Recall@N": pytest.approx(0.5)},
        {"Recall_N": 5, "Recall@N": pytest.approx(1.0)},
    ]


def test_report_recall_values_are_float_and_n_int(ws: Workspace) -> None:
    """acceptance MUST 3: Recall_N int, Recall@N float (also 1.0 and 0.0)."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(3, 3, C_QUICK)),
    ], 3)
    report: Dict[str, Any] = ws.report(ws.run(found, data))
    entry: Dict[str, Any]
    for entry in report["recalls_k"]:
        assert type(entry["Recall_N"]) is int
        assert type(entry["Recall@N"]) is float


def test_report_questions_follow_dataset_order_without_results_only(
        ws: Workspace) -> None:
    """acceptance MUST 3; outputs: questions in dataset order, ids once."""
    data: Dict[str, Any] = dataset([
        answered("code-engine-002", Q_ENGINE, [C_ENGINE]),
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("code-engine-002", Q_ENGINE, [C_REQS]),
        answered("docs-requirements-003", Q_REQS, []),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 3, C_QUICK)),
        hit("docs-extra-777", "How do I enable LoRA adapters?", fillers(3)),
        hit("code-engine-002", Q_ENGINE, ranked(2, 3, C_ENGINE)),
    ], 3)
    report: Dict[str, Any] = ws.report(ws.run(found, data))
    ids: List[str] = [q["question_id"] for q in report["questions"]]
    assert ids == ["code-engine-002", "docs-quickstart-001",
                   "docs-requirements-003"]


def test_report_question_keys_in_order(ws: Workspace) -> None:
    """acceptance MUST 3; outputs: keys of each question element in order."""
    found, data = simple_pair()
    report: Dict[str, Any] = ws.report(ws.run(found, data))
    question: Dict[str, Any]
    for question in report["questions"]:
        assert list(question) == QUESTION_KEYS


def test_report_nested_entries_have_spec_keys(ws: Workspace) -> None:
    """acceptance MUST 3; outputs: correct, first_correct, found, touches keys."""
    found, data = touch_case()
    question: Dict[str, Any] = ws.report(ws.run(found, data))["questions"][0]
    assert list(question["correct"][0]) == [
        "id", "file_path", "first_character_index", "last_character_index"]
    assert list(question["first_correct"][0]) == ["correct_id", "position"]
    assert list(question["found"][0]) == [
        "file_path", "first_character_index", "last_character_index", "touches"]
    assert list(question["found"][0]["touches"][0]) == ["correct_id", "IoU"]


def test_report_question_text_and_correct_sources(ws: Workspace) -> None:
    """acceptance MUST 3: question text and correct sources with ids from 1."""
    found, data = touch_case()
    question: Dict[str, Any] = ws.report(ws.run(found, data))["questions"][0]
    assert question["question"] == Q_QUICK
    assert question["correct"] == [
        {"id": 1, "file_path": QUICKSTART, "first_character_index": 0,
         "last_character_index": 2000},
        {"id": 2, "file_path": QUICKSTART, "first_character_index": 3000,
         "last_character_index": 3400},
    ]


def test_report_correct_ids_restart_in_each_question(ws: Workspace) -> None:
    """acceptance MUST 3: id is an int from 1 within the question."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK, C_REQS]),
        answered("code-engine-002", Q_ENGINE, [C_ENGINE]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
        hit("code-engine-002", Q_ENGINE, ranked(1, 1, C_ENGINE)),
    ], 1)
    report: Dict[str, Any] = ws.report(ws.run(found, data))
    ids: List[List[int]] = []
    question: Dict[str, Any]
    for question in report["questions"]:
        ids.append([c["id"] for c in question["correct"]])
    assert ids == [[1, 2], [1]]


def test_report_first_correct_keeps_first_hit_position(ws: Workspace) -> None:
    """acceptance MUST 3: position of the first hit, 1-based, low IoU skipped."""
    found, data = touch_case()
    question: Dict[str, Any] = ws.report(ws.run(found, data))["questions"][0]
    assert by_correct_id(question["first_correct"]) == [
        {"correct_id": 1, "position": 5},
        {"correct_id": 2, "position": 4},
    ]


def test_report_first_correct_null_when_never_hit(ws: Workspace) -> None:
    """acceptance MUST 3: a correct source with no hit has position null."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK, C_REQS]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(2, 3, C_QUICK)),
    ], 3)
    question: Dict[str, Any] = ws.report(ws.run(found, data))["questions"][0]
    assert by_correct_id(question["first_correct"]) == [
        {"correct_id": 1, "position": 2},
        {"correct_id": 2, "position": None},
    ]


def test_report_counts_hit_beyond_position_10(ws: Workspace) -> None:
    """acceptance MUST 3: n_corrects uses all results (k = 12, hit at 12)."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(12, 12, C_QUICK)),
    ], 12)
    output: EvaluateOutput = ws.run(found, data)
    question: Dict[str, Any] = ws.report(output)["questions"][0]
    assert (question["n_corrects"], question["total"], question["%_correct"],
            question["first_correct"], output.recalls[10]) == (
        1, 1, pytest.approx(1.0), [{"correct_id": 1, "position": 12}],
        pytest.approx(0.0))


def test_report_percent_correct_is_fraction(ws: Workspace) -> None:
    """acceptance MUST 3: %_correct = n_corrects / total, between 0 and 1."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK, C_REQS, C_ENGINE,
                                                  span(README, 0, 400)]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, [C_QUICK, span(README, 0, 400),
                                             span(ENGINE, 9000, 9500)]),
    ], 3)
    question: Dict[str, Any] = ws.report(ws.run(found, data))["questions"][0]
    assert (question["n_corrects"], question["total"],
            question["%_correct"]) == (2, 4, pytest.approx(0.5))


def test_report_question_with_empty_sources(ws: Workspace) -> None:
    """acceptance MUST 3: sources [] gives total 0 and %_correct null."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("code-engine-002", Q_ENGINE, []),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
        hit("code-engine-002", Q_ENGINE, ranked(1, 1, C_ENGINE)),
    ], 1)
    question: Dict[str, Any] = ws.report(ws.run(found, data))["questions"][1]
    assert (question["question_id"], question["correct"],
            question["first_correct"], question["n_corrects"],
            question["total"], question["%_correct"]) == (
        "code-engine-002", [], [], 0, 0, None)


def test_report_question_missing_from_results(ws: Workspace) -> None:
    """acceptance MUST 3: a dataset question not in the results has found []."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("code-engine-002", Q_ENGINE, [C_ENGINE]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
    ], 1)
    question: Dict[str, Any] = ws.report(ws.run(found, data))["questions"][1]
    assert (question["found"], question["first_correct"],
            question["n_corrects"], question["total"],
            question["%_correct"]) == (
        [], [{"correct_id": 1, "position": None}], 0, 1, pytest.approx(0.0))


def test_report_found_lists_all_sources_in_ranking_order(ws: Workspace) -> None:
    """acceptance MUST 3: found holds every retrieved source in order."""
    found, data = touch_case()
    question: Dict[str, Any] = ws.report(ws.run(found, data))["questions"][0]
    ranges: List[Tuple[str, int, int]] = []
    entry: Dict[str, Any]
    for entry in question["found"]:
        ranges.append((entry["file_path"], entry["first_character_index"],
                       entry["last_character_index"]))
    assert ranges == [(QUICKSTART, 0, 100), (QUICKSTART, 2000, 3000),
                      (README, 0, 2000), (QUICKSTART, 1900, 3100),
                      (QUICKSTART, 0, 2000)]


def test_report_touches_include_iou_at_threshold(ws: Workspace) -> None:
    """acceptance MUST 3: touches lists sources sharing chars, also <= 0.05."""
    found, data = touch_case()
    question: Dict[str, Any] = ws.report(ws.run(found, data))["questions"][0]
    assert question["found"][0]["touches"] == [
        {"correct_id": 1, "IoU": pytest.approx(0.05)}]


def test_report_touches_exclude_adjacent_range(ws: Workspace) -> None:
    """acceptance MUST 3: [2000, 3000) shares no character with its neighbours."""
    found, data = touch_case()
    question: Dict[str, Any] = ws.report(ws.run(found, data))["questions"][0]
    assert question["found"][1]["touches"] == []


def test_report_touches_exclude_other_file(ws: Workspace) -> None:
    """acceptance MUST 3: same range in README touches nothing."""
    found, data = touch_case()
    question: Dict[str, Any] = ws.report(ws.run(found, data))["questions"][0]
    assert question["found"][2]["touches"] == []


def test_report_touches_list_every_shared_correct_source(ws: Workspace) -> None:
    """acceptance MUST 3: [1900, 3100) touches both correct sources."""
    found, data = touch_case()
    question: Dict[str, Any] = ws.report(ws.run(found, data))["questions"][0]
    assert by_correct_id(question["found"][3]["touches"]) == [
        {"correct_id": 1, "IoU": pytest.approx(100 / 3100)},
        {"correct_id": 2, "IoU": pytest.approx(100 / 1500)},
    ]


def test_report_metadata_copied_from_inputs(ws: Workspace) -> None:
    """acceptance MUST 3: index_version, max_chunk_size, method and paths."""
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 5, C_QUICK)),
    ], 5, index_version="v3_800", method="hybrid", max_chunk_size=800)
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    results_path: Path = ws.write(RESULTS_NAME, found)
    dataset_path: Path = ws.write(DATASET_NAME, data)
    report: Dict[str, Any] = ws.report(
        ws.service.evaluate(ws.request(results_path, dataset_path)))
    assert (report["index_version"], report["max_chunk_size"],
            report["method"], report["student_search_results_path"],
            report["dataset_path"]) == (
        "v3_800", 800, "hybrid", str(results_path), str(dataset_path))


def test_report_metadata_null_when_missing(ws: Workspace) -> None:
    """acceptance MUST 3: null when the results file lacks them."""
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 5, C_QUICK)),
    ], 5, index_version=None, method=None, max_chunk_size=None)
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    report: Dict[str, Any] = ws.report(ws.run(found, data))
    assert (report["index_version"], report["max_chunk_size"],
            report["method"]) == (None, None, None)


def test_report_date_is_iso_8601(ws: Workspace) -> None:
    """acceptance MUST 3: date in ISO 8601."""
    found, data = simple_pair()
    report: Dict[str, Any] = ws.report(ws.run(found, data))
    assert isinstance(datetime.fromisoformat(report["date"]), datetime)


def test_report_validates_against_its_model(ws: Workspace) -> None:
    """constraints 5: every JSON written is validated against its model."""
    found, data = touch_case()
    output: EvaluateOutput = ws.run(found, data)
    EvaluationReport.model_validate_json(
        Path(output.report_path).read_text(encoding="utf-8"))


def test_report_same_name_overwrites(ws: Workspace) -> None:
    """acceptance MUST 3: the same name overwrites, one report per name."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    ws.run(results([hit("docs-quickstart-001", Q_QUICK,
                        ranked(1, 5, C_QUICK))], 5), data,
           results_name="run_a.json")
    output: EvaluateOutput = ws.run(
        results([hit("docs-quickstart-001", Q_QUICK, fillers(5))], 5), data,
        results_name="run_b.json")
    report: Dict[str, Any] = ws.report(output)
    assert ws.report_files() == ["dataset_docs_public_v1_2000_lexical_k5.json"]
    assert report["student_search_results_path"].endswith("run_b.json")
    assert report["recalls_k"][0]["Recall@N"] == pytest.approx(0.0)


def test_report_dir_created_when_missing(ws: Workspace) -> None:
    """outputs: evaluate creates report_dir (nested default-like folder)."""
    found, data = simple_pair()
    results_path: Path = ws.write(RESULTS_NAME, found)
    dataset_path: Path = ws.write(DATASET_NAME, data)
    nested: Path = ws.root / "data" / "output" / "evaluation_reports"
    output: EvaluateOutput = ws.service.evaluate(
        ws.request(results_path, dataset_path, nested))
    assert Path(output.report_path).resolve().parent == nested.resolve()


def test_report_dir_holds_only_the_report(ws: Workspace) -> None:
    """acceptance MUST NOT 2: written apart, no temporary file left behind."""
    found, data = touch_case()
    ws.run(found, data)
    assert ws.report_files() == ["dataset_docs_public_v1_2000_lexical_k5.json"]


# ============================================ acceptance MUST 4: return value

def test_returns_evaluate_output_instance(ws: Workspace) -> None:
    """outputs: evaluate returns EvaluateOutput; constraints 12 (pydantic I/O)."""
    found, data = simple_pair()
    assert isinstance(ws.run(found, data), EvaluateOutput)


@pytest.mark.parametrize("k", [1, 3, 4, 9, 10, 11])
def test_returns_one_explanation_per_cutoff_above_k(ws: Workspace,
                                                    k: int) -> None:
    """acceptance MUST 4; spec 4.6 case 5: exact explanation text per N > k."""
    found, data = simple_pair(k)
    output: EvaluateOutput = ws.run(found, data)
    assert output.explanations == [
        f"recall@{n} needs k >= {n} (file has k = {k})"
        for n in CUTOFFS if n > k]


def test_returns_report_path_of_written_file(ws: Workspace) -> None:
    """acceptance MUST 4: report_path points to the report on disk."""
    found, data = simple_pair()
    output: EvaluateOutput = ws.run(found, data)
    assert Path(output.report_path).is_file()


def test_returns_log_path_of_run_log_file(ws: Workspace) -> None:
    """acceptance MUST 4: log_path is the run log file when one was created."""
    found, data = simple_pair(3)
    output: EvaluateOutput = ws.run(found, data)
    assert output.log_path == ws.run_log.run_file()
    assert Path(output.log_path).is_file()


def test_returns_log_path_matching_run_log_state(ws: Workspace) -> None:
    """acceptance MUST 4; outputs: log_path is the run log or "no file"."""
    found, data = simple_pair(10)
    output: EvaluateOutput = ws.run(found, data)
    assert output.log_path == ws.run_log.run_file()


# ============================================== acceptance MUST 5: run log

def test_logs_one_warning_per_question_only_in_results(ws: Workspace) -> None:
    """acceptance MUST 5: one warning, with question_id, per results-only one."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
        hit("docs-extra-777", "How do I enable LoRA adapters?", fillers(1)),
        hit("code-extra-778", "Where is the block manager?", fillers(1)),
    ], 1)
    ws.run(found, data)
    assert (ws.warned("docs-extra-777"), ws.warned("code-extra-778")) == (1, 1)


def test_logs_warning_for_repeated_id_in_results(ws: Workspace) -> None:
    """acceptance MUST 5: repeated question_id in the results file."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
        hit("docs-quickstart-001", Q_QUICK, fillers(1)),
    ], 1)
    ws.run(found, data)
    assert ws.warned("docs-quickstart-001") >= 1


def test_logs_warning_for_repeated_id_in_dataset(ws: Workspace) -> None:
    """acceptance MUST 5: repeated question_id in the dataset."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("docs-quickstart-001", Q_QUICK, [C_REQS]),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
    ], 1)
    ws.run(found, data)
    assert ws.warned("docs-quickstart-001") >= 1


def test_logs_warning_for_question_with_empty_sources(ws: Workspace) -> None:
    """acceptance MUST 5; spec 4.6 case 4: one warning for sources []."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("code-engine-002", Q_ENGINE, []),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
        hit("code-engine-002", Q_ENGINE, ranked(1, 1, C_ENGINE)),
    ], 1)
    ws.run(found, data)
    assert ws.warned("code-engine-002") == 1


def test_logs_no_warning_for_clean_question(ws: Workspace) -> None:
    """acceptance MUST 5: warnings only for the listed cases."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("code-engine-002", Q_ENGINE, []),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 1, C_QUICK)),
    ], 1)
    ws.run(found, data)
    assert ws.warned("docs-quickstart-001") == 0


def test_logs_one_info_event_per_cutoff_above_k(ws: Workspace) -> None:
    """acceptance MUST 5; spec 4.6 case 5: k = 3 gives events for 5 and 10."""
    found, data = simple_pair(3)
    ws.run(found, data)
    messages: List[str] = [e["message"] for e in ws.events("info")]
    assert (messages.count("recall@5 needs k >= 5 (file has k = 3)"),
            messages.count("recall@10 needs k >= 10 (file has k = 3)"),
            messages.count("recall@3 needs k >= 3 (file has k = 3)")) == (
        1, 1, 0)


# ================================================ acceptance MUST NOT 1, 3, 4

def test_evaluates_without_any_index_on_disk(ws: Workspace) -> None:
    """acceptance MUST NOT 1: no index, processed_dir absent, still evaluates."""
    found, data = simple_pair()
    found["processed_dir"] = str(ws.root / "data" / "processed")
    output: EvaluateOutput = ws.run(found, data)
    assert output.recalls[10] == pytest.approx(1.0)
    assert not (ws.root / "data").exists()


def test_does_not_import_moulinette(ws: Workspace) -> None:
    """acceptance MUST NOT 1; prohibitions 1: the moulinette is never loaded."""
    found, data = simple_pair()
    ws.run(found, data)
    loaded: List[str] = [name for name in sys.modules if "moulinette" in name]
    assert loaded == []


def test_writes_nothing_on_stdout_on_success(
        ws: Workspace, capsys: pytest.CaptureFixture[str]) -> None:
    """acceptance MUST NOT 3: a run with warnings and events prints no stdout."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("code-engine-002", Q_ENGINE, []),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 3, C_QUICK)),
        hit("docs-extra-777", "How do I enable LoRA adapters?", fillers(3)),
    ], 3)
    capsys.readouterr()
    ws.run(found, data)
    assert capsys.readouterr().out == ""


def test_writes_nothing_on_stdout_on_error(
        ws: Workspace, capsys: pytest.CaptureFixture[str]) -> None:
    """acceptance MUST NOT 3: a rejected run prints no stdout either."""
    found, _ = simple_pair()
    capsys.readouterr()
    with pytest.raises(ValueError):
        ws.run(found, dataset([unanswered("docs-quickstart-001", Q_QUICK)]))
    assert capsys.readouterr().out == ""


def test_does_not_modify_input_files(ws: Workspace) -> None:
    """acceptance MUST NOT 4: both input files keep bytes and mtime."""
    data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("docs-quickstart-001", Q_QUICK, [C_REQS]),
        answered("code-engine-002", Q_ENGINE, []),
    ])
    found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 3, C_QUICK)),
        hit("docs-extra-777", "How do I enable LoRA adapters?", fillers(3)),
    ], 3)
    results_path: Path = ws.write(RESULTS_NAME, found)
    dataset_path: Path = ws.write(DATASET_NAME, data)
    before: List[Tuple[bytes, int]] = [
        (results_path.read_bytes(), results_path.stat().st_mtime_ns),
        (dataset_path.read_bytes(), dataset_path.stat().st_mtime_ns)]
    ws.service.evaluate(ws.request(results_path, dataset_path))
    after: List[Tuple[bytes, int]] = [
        (results_path.read_bytes(), results_path.stat().st_mtime_ns),
        (dataset_path.read_bytes(), dataset_path.stat().st_mtime_ns)]
    assert after == before


# ======================================== constraints, prohibitions, sequences

def test_writes_only_in_report_and_log_folders(ws: Workspace) -> None:
    """prohibitions 3: no hard-coded output path, only report_dir and logs."""
    found, data = simple_pair(3)
    ws.run(found, data)
    names: List[str] = sorted(entry.name for entry in ws.root.iterdir())
    assert set(names) <= {"inputs", "evaluation_reports", "logs"}


def test_leaves_no_open_file(ws: Workspace) -> None:
    """constraints 16: files opened with context managers, no resource leak."""
    found, data = touch_case()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        ws.run(found, data)
        gc.collect()
    leaks: List[str] = [str(w.message) for w in caught
                        if issubclass(w.category, ResourceWarning)]
    assert leaks == []


def test_second_run_on_same_service_keeps_no_state(ws: Workspace) -> None:
    """acceptance MUST 2 and 3: repeated calls, no state carried between runs."""
    first_data: Dict[str, Any] = dataset([
        answered("docs-quickstart-001", Q_QUICK, [C_QUICK]),
        answered("code-engine-002", Q_ENGINE, [C_ENGINE]),
    ])
    first_found: Dict[str, Any] = results([
        hit("docs-quickstart-001", Q_QUICK, ranked(1, 3, C_QUICK)),
    ], 3)
    ws.run(first_found, first_data, results_name="docs_results.json")
    second_data: Dict[str, Any] = dataset([
        answered("docs-requirements-003", Q_REQS, [C_REQS]),
    ])
    second_found: Dict[str, Any] = results([
        hit("docs-requirements-003", Q_REQS, ranked(1, 10, C_REQS)),
    ], 10)
    output: EvaluateOutput = ws.run(second_found, second_data,
                                    dataset_name="dataset_code_public.json",
                                    results_name="code_results.json")
    report: Dict[str, Any] = ws.report(output)
    assert (output.recalls, output.explanations,
            [q["question_id"] for q in report["questions"]]) == (
        {1: pytest.approx(1.0), 3: pytest.approx(1.0), 5: pytest.approx(1.0),
         10: pytest.approx(1.0)}, [], ["docs-requirements-003"])


def test_run_after_error_on_same_service_succeeds(ws: Workspace) -> None:
    """acceptance MUST 1 and 3: an error leaves no state for the next run."""
    found, data = simple_pair()
    with pytest.raises(ValueError):
        ws.run(found, dataset([unanswered("docs-quickstart-001", Q_QUICK)]),
               dataset_name="dataset_bad.json")
    output: EvaluateOutput = ws.run(found, data)
    assert ws.report_files() == ["dataset_docs_public_v1_2000_lexical_k10.json"]
    assert output.recalls[1] == pytest.approx(1.0)
