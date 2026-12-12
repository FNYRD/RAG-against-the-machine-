"""The cli (block 17) run as the user runs it: python -m src <command>.

These tests start the real program in its own process, on a small vLLM
corpus, with the lexical method (no model needed).

Project imports added by the work agent: StudentSearchResults.
"""

import re
from pathlib import Path
from typing import Any, List, NamedTuple

import pytest

from cli_helpers import (
    ANSWERED_DATASET_PATH,
    CHUNK_SIZE_MESSAGE,
    DEFAULT_SEARCH_DIRECTORY,
    QUERY,
    RUN_LOG_NAME,
    SEARCH_SAVED_PREFIX,
    VERSION,
    ProcessRun,
    Workspace,
    error_lines,
    events_of_type,
    files_under,
    run_log_files,
    run_module,
    saved_path,
)

from src.shared.models import StudentSearchResults

INDEX_DONE: "re.Pattern[str]" = re.compile(
    r"^Ingestion complete! Indexed \d+ chunks under (?P<dir>.+) "
    r"\(version (?P<version>.+): \d+ files reprocessed, \d+ copied\)$"
)
RECALL_LINE: "re.Pattern[str]" = re.compile(r"^Recall@(\d+): \d\.\d{3}$")

ODD_INPUTS: List[List[str]] = [
    ["search", "vllm, ray", "--k", "-1"],
    ["search", "", "--k", "3"],
    ["search", QUERY, "--k", "abc"],
    ["search", QUERY, "--k", "3", "--method", "bm25"],
    ["search", QUERY, "--k", "3"],
    ["search", QUERY, "--k", "3", "--save_directory", "broken.json"],
    ["search", QUERY],
    ["serach", QUERY, "--k", "3"],
    [
        "search_dataset", "--dataset_path", "missing.json",
        "--k", "3", "--save_directory", "out",
    ],
    [
        "search_dataset", "--dataset_path", "a_folder",
        "--k", "3", "--save_directory", "out",
    ],
    [
        "search_dataset", "--dataset_path", "broken.json",
        "--k", "3", "--save_directory", "out",
    ],
    ["answer", QUERY, "--k", "0"],
    ["answer", QUERY, "--k", "3", "--method", "dense"],
    [
        "answer_dataset", "--student_search_results_path", "missing.json",
        "--save_directory", "out",
    ],
    [
        "answer_dataset", "--student_search_results_path", "broken.json",
        "--save_directory", "out",
    ],
    [
        "evaluate", "--student_search_results_path", "broken.json",
        "--dataset_path", "missing.json",
    ],
    [
        "evaluate", "--student_search_results_path", "a_folder",
        "--dataset_path", "a_folder",
    ],
    ["index", "--max_chunk_size", "0"],
    ["index", "--max_chunk_size", "3000"],
    ["index", "--raw_dir", "missing_raw"],
    ["_embed"],
]


def odd_folder(root: Path) -> Path:
    """A working folder with a malformed JSON file and an empty folder."""
    (root / "broken.json").write_text(
        '{"rag_questions": [{"question_id": "q1", "question": ',
        encoding="utf-8",
    )
    (root / "a_folder").mkdir()
    return root


def test_index_end_to_end_exits_zero(workspace: Workspace) -> None:
    """acceptance MUST 4; constraints 14: index with every default ends 0.
    """
    assert workspace.index_run.code == 0


def test_index_end_to_end_prints_only_final_message(
    workspace: Workspace,
) -> None:
    """acceptance MUST 2: stdout of index is only its final message."""
    lines: List[str] = workspace.index_run.out.splitlines()
    assert len(lines) == 1 and INDEX_DONE.match(lines[0]) is not None


def test_index_again_reports_up_to_date(workspace: Workspace) -> None:
    """outputs: index; the unchanged corpus prints the up to date line."""
    first: "re.Match[str] | None" = INDEX_DONE.match(
        workspace.index_run.out.strip()
    )
    assert first is not None
    again: ProcessRun = run_module(["index"], workspace.root)
    assert again.out == (
        "index already up to date: " + first.group("version") + "\n"
    )


def test_search_end_to_end_writes_valid_file(workspace: Workspace) -> None:
    """acceptance MUST 3; constraints 5 and 14: search with the defaults
    writes a valid StudentSearchResults in the default folder."""
    run: ProcessRun = run_module(["search", QUERY, "--k", "3"],
                                 workspace.root)
    written: Path = workspace.root / saved_path(run.out, SEARCH_SAVED_PREFIX)
    results: Any = StudentSearchResults.model_validate_json(
        written.read_text(encoding="utf-8")
    )
    folder: Path = (workspace.root / DEFAULT_SEARCH_DIRECTORY).resolve()
    assert written.resolve().parent == folder and results is not None


def test_search_end_to_end_keeps_question_and_k(
    workspace: Workspace,
) -> None:
    """acceptance MUST 3: the file holds the typed question and k."""
    run: ProcessRun = run_module(["search", QUERY, "--k", "3"],
                                 workspace.root)
    written: Path = workspace.root / saved_path(run.out, SEARCH_SAVED_PREFIX)
    results: Any = StudentSearchResults.model_validate_json(
        written.read_text(encoding="utf-8")
    )
    entry: Any = results.search_results[0]
    assert (entry.question, results.k) == (QUERY, 3)


def test_search_end_to_end_keeps_comma_query(workspace: Workspace) -> None:
    """acceptance MUST 1; descriptions 3: "vllm, ray" typed in the shell is
    the question of the file, not a tuple."""
    run: ProcessRun = run_module(["search", "vllm, ray", "--k", "3"],
                                 workspace.root)
    written: Path = workspace.root / saved_path(run.out, SEARCH_SAVED_PREFIX)
    text: str = written.read_text(encoding="utf-8")
    results: Any = StudentSearchResults.model_validate_json(text)
    entry: Any = results.search_results[0]
    assert entry.question == "vllm, ray"


def test_search_end_to_end_unmatched_query_is_one_error_line(
    workspace: Workspace,
) -> None:
    """acceptance MUST 4: a query with no indexed term is one error line."""
    run: ProcessRun = run_module(["search", "zzqxv wqkjh", "--k", "3"],
                                 workspace.root)
    assert error_lines(run.err) == [
        "error: no indexed term matches the query"
    ]


def test_search_end_to_end_unmatched_query_leaves_no_file(
    workspace: Workspace,
) -> None:
    """acceptance MUST NOT 2: a failed real search adds no file."""
    folder: Path = workspace.root / DEFAULT_SEARCH_DIRECTORY
    before: List[Path] = files_under(folder)
    run_module(["search", "zzqxv wqkjh", "--k", "3"], workspace.root)
    assert files_under(folder) == before


def test_search_without_index_is_one_error_line(tmp_path: Path) -> None:
    """acceptance MUST 4: search before any index says run index first."""
    run: ProcessRun = run_module(["search", QUERY, "--k", "3"], tmp_path)
    assert (run.code, error_lines(run.err)) == (
        1, ["error: run index first"]
    )


def test_search_dataset_end_to_end_prints_summary(
    workspace: Workspace, tmp_path: Path
) -> None:
    """acceptance MUST 2: search_dataset prints the count and the path."""
    run: ProcessRun = run_module(
        [
            "search_dataset",
            "--dataset_path", ANSWERED_DATASET_PATH,
            "--k", "3",
            "--save_directory", str(tmp_path / "results"),
        ],
        workspace.root,
    )
    assert run.out.splitlines() == [
        "Processed 1 questions",
        "Saved student_search_results to "
        + str(tmp_path / "results" / "dataset_docs_public.json"),
    ]


def test_evaluate_end_to_end_prints_recalls_and_report(
    workspace: Workspace, tmp_path: Path
) -> None:
    """acceptance MUST 2: after search_dataset with k 3, evaluate prints
    Recall@1, Recall@3 and the report path, which exists."""
    results: Path = tmp_path / "results" / "dataset_docs_public.json"
    run_module(
        [
            "search_dataset",
            "--dataset_path", ANSWERED_DATASET_PATH,
            "--k", "3",
            "--save_directory", str(tmp_path / "results"),
        ],
        workspace.root,
    )
    run: ProcessRun = run_module(
        [
            "evaluate",
            "--student_search_results_path", str(results),
            "--dataset_path", ANSWERED_DATASET_PATH,
            "--report_dir", str(tmp_path / "reports"),
        ],
        workspace.root,
    )
    lines: List[str] = run.out.splitlines()
    cutoffs: List[str] = [
        match.group(1) for match in map(RECALL_LINE.match, lines[:-1])
        if match is not None
    ]
    report: Path = workspace.root / lines[-1][len("Report: "):]
    assert (cutoffs, lines[-1].startswith("Report: "), report.exists()) == (
        ["1", "3"], True, True
    )


def test_evaluate_missing_file_is_one_error_line(tmp_path: Path) -> None:
    """acceptance MUST 4: the error of evaluate is not printed twice, even
    when the service records it too."""
    run: ProcessRun = run_module(
        [
            "evaluate",
            "--student_search_results_path", "missing_results.json",
            "--dataset_path", "missing_dataset.json",
        ],
        tmp_path,
    )
    assert len(error_lines(run.err)) == 1


def test_evaluate_missing_file_is_one_error_event(tmp_path: Path) -> None:
    """acceptance MUST 4: the run log holds the error of evaluate once."""
    run_module(
        [
            "evaluate",
            "--student_search_results_path", "missing_results.json",
            "--dataset_path", "missing_dataset.json",
        ],
        tmp_path,
    )
    assert len(events_of_type(tmp_path / "logs", "error")) == 1


def test_index_end_to_end_rejects_chunk_size_3000(tmp_path: Path) -> None:
    """prohibitions 2: index --max_chunk_size 3000 exits 1 with the message.
    """
    run: ProcessRun = run_module(["index", "--max_chunk_size", "3000"],
                                 tmp_path)
    assert (run.code, error_lines(run.err)) == (
        1, ["error: " + CHUNK_SIZE_MESSAGE]
    )


def test_index_end_to_end_without_raw_folder(tmp_path: Path) -> None:
    """acceptance MUST 4: index with no data/raw is one error line."""
    run: ProcessRun = run_module(["index"], tmp_path)
    assert (run.code, error_lines(run.err)) == (
        1, ["error: data/raw not found or empty"]
    )


class EmbedRun(NamedTuple):
    """A real _embed run whose standard input holds no vectors."""

    run: ProcessRun
    log_dir: Path


@pytest.fixture(scope="module")
def embed_without_vectors(
    tmp_path_factory: pytest.TempPathFactory,
) -> EmbedRun:
    """Run _embed as index launches it, but with an empty standard input."""
    root: Path = tmp_path_factory.mktemp("embed_cwd")
    run: ProcessRun = run_module(
        ["_embed", "data/processed", VERSION, "logs/embed"], root
    )
    return EmbedRun(run, root / "logs" / "embed")


def test_embed_entry_without_vectors_exits_one(
    embed_without_vectors: EmbedRun,
) -> None:
    """acceptance MUST 5: the real _embed entry fails with exit code 1."""
    assert embed_without_vectors.run.code == 1


def test_embed_entry_without_vectors_writes_embed_run_log(
    embed_without_vectors: EmbedRun,
) -> None:
    """acceptance MUST 5: the failure is in embed_<date>_<time>.jsonl."""
    names: List[str] = [
        path.name for path in run_log_files(embed_without_vectors.log_dir)
    ]
    commands: List[str] = [
        match.group("command") for match in map(RUN_LOG_NAME.match, names)
        if match is not None
    ]
    assert commands == ["embed"]


@pytest.mark.parametrize("args", ODD_INPUTS)
def test_no_traceback_with_odd_input(tmp_path: Path, args: List[str]) -> None:
    """acceptance MUST NOT 1; prohibitions 5; descriptions 3: odd inputs an
    evaluator types never print a traceback."""
    run: ProcessRun = run_module(args, odd_folder(tmp_path))
    assert "Traceback" not in run.out + run.err


@pytest.mark.parametrize("args", ODD_INPUTS)
def test_odd_input_exits_nonzero(tmp_path: Path, args: List[str]) -> None:
    """acceptance MUST 4; prohibitions 5: each odd input ends with 1 or 2."""
    run: ProcessRun = run_module(args, odd_folder(tmp_path))
    assert run.code in (1, 2)


class InterruptedRun(NamedTuple):
    """A run stopped with Ctrl+C while its libraries were loading."""

    code: int
    err: str
    log_dir: Path


@pytest.fixture(scope="module")
def interrupted_while_loading(
    tmp_path_factory: pytest.TempPathFactory,
) -> InterruptedRun:
    """Ctrl+C for sure before the command is read.

    A stand-in fire module, first on PYTHONPATH, raises KeyboardInterrupt
    while it is imported, as a Ctrl+C typed while the libraries load.
    """
    root: Path = tmp_path_factory.mktemp("interrupt_cwd")
    stand_ins: Path = tmp_path_factory.mktemp("interrupt_libs")
    (stand_ins / "fire.py").write_text(
        '"""Stand-in of fire: Ctrl+C while it loads."""\n'
        "raise KeyboardInterrupt\n",
        encoding="utf-8",
    )
    run: ProcessRun = run_module(
        ["search", QUERY, "--k", "3", "--log_dir", "logs_interrupted"],
        root,
        first_paths=[stand_ins],
    )
    return InterruptedRun(run.code, run.err, root / "logs_interrupted")


def test_ctrl_c_while_libraries_load_exits_one(
    interrupted_while_loading: InterruptedRun,
) -> None:
    """acceptance MUST 4: Ctrl+C before the command is read exits with 1."""
    assert interrupted_while_loading.code == 1


def test_ctrl_c_while_libraries_load_goes_only_to_stderr(
    interrupted_while_loading: InterruptedRun,
) -> None:
    """acceptance MUST 4: before the command is read the error is one line
    on stderr and no run log is created."""
    lines: List[str] = error_lines(interrupted_while_loading.err)
    assert (len(lines), interrupted_while_loading.log_dir.exists()) == (
        1, False
    )
