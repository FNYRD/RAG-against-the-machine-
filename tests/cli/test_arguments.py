"""How the cli (block 17) hands the typed arguments to the services.

Project imports: none needed in this file.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from cli_helpers import (
    COMMANDS,
    DATASET_PATH,
    DEFAULT_SEARCH_DIRECTORY,
    QUERY,
    SEARCH_FILE_NAME,
    SUCCESS_ARGS,
    VERSION,
    CliRunner,
    RunLogSpy,
    Spies,
    files_under,
    run_log_files,
)

DEFAULTS: List[Tuple[str, Dict[str, Any]]] = [
    (
        "index",
        {
            "raw_dir": "data/raw",
            "processed_dir": "data/processed",
            "max_chunk_size": 2000,
            "log_dir": "logs",
        },
    ),
    ("search", {"method": "lexical", "processed_dir": "data/processed"}),
    (
        "search_dataset",
        {"method": "lexical", "processed_dir": "data/processed"},
    ),
    ("answer", {"method": "lexical", "processed_dir": "data/processed"}),
    ("evaluate", {"report_dir": "data/output/evaluation_reports"}),
]

NUMBERS: List[Tuple[List[str], str, int]] = [
    (["search", QUERY, "--k", "5"], "k", 5),
    (
        [
            "search_dataset", "--dataset_path", DATASET_PATH,
            "--k", "10", "--save_directory", "out",
        ],
        "k",
        10,
    ),
    (["answer", QUERY, "--k", "3"], "k", 3),
    (["index", "--max_chunk_size", "500"], "max_chunk_size", 500),
]

UNCHECKED_PATHS: List[Tuple[List[str], str]] = [
    (
        [
            "search", QUERY, "--k", "5",
            "--processed_dir", "data/processed_missing",
        ],
        "search",
    ),
    (
        [
            "search_dataset",
            "--dataset_path", "data/datasets/missing.json",
            "--k", "5", "--save_directory", "out",
        ],
        "search_dataset",
    ),
    (
        [
            "answer_dataset",
            "--student_search_results_path", "data/output/missing.json",
            "--save_directory", "out",
        ],
        "answer_dataset",
    ),
    (
        [
            "evaluate",
            "--student_search_results_path", "data/output/missing.json",
            "--dataset_path", "data/datasets/missing.json",
        ],
        "evaluate",
    ),
    (["index", "--raw_dir", "data/raw_missing"], "index"),
]


@pytest.mark.parametrize("query", ["vllm, ray", "123", "a#b"])
def test_search_query_arrives_as_typed(
    cli: CliRunner, spies: Spies, query: str
) -> None:
    """acceptance MUST 1; descriptions 3: odd queries reach search as str."""
    cli.run("search", query, "--k", "5")
    assert spies.search.calls[0].query == query


@pytest.mark.parametrize("query", ["vllm, ray", "123", "a#b"])
def test_answer_query_arrives_as_typed(
    cli: CliRunner, spies: Spies, query: str
) -> None:
    """acceptance MUST 1; descriptions 3: odd queries reach answer as str."""
    cli.run("answer", query, "--k", "5")
    assert spies.answer.calls[0].query == query


def test_search_unicode_query_arrives_as_typed(
    cli: CliRunner, spies: Spies
) -> None:
    """acceptance MUST 1; descriptions 3: a non-ASCII question is kept."""
    query: str = "¿Cómo activo el prefix caching con tensor_parallel_size=2?"
    cli.run("search", query, "--k", "5")
    assert spies.search.calls[0].query == query


def test_search_processed_dir_arrives_as_typed(
    cli: CliRunner, spies: Spies
) -> None:
    """acceptance MUST 1: a path that looks like a tuple reaches search."""
    cli.run("search", QUERY, "--k", "5", "--processed_dir", "vllm, ray")
    assert spies.search.calls[0].processed_dir == "vllm, ray"


@pytest.mark.parametrize("folder", ["vllm, ray", "123", "a#b"])
def test_search_save_directory_arrives_as_typed(
    cli: CliRunner, spies: Spies, tmp_path: Path, folder: str
) -> None:
    """acceptance MUST 1 and 3: the file lands in the folder as typed."""
    cli.run("search", QUERY, "--k", "5", "--save_directory", folder)
    written: List[Path] = files_under(tmp_path / folder)
    assert len(written) == 1


def test_search_dataset_paths_arrive_as_typed(
    cli: CliRunner, spies: Spies
) -> None:
    """acceptance MUST 1: dataset, save and processed paths reach as str."""
    cli.run(
        "search_dataset",
        "--dataset_path", "vllm, ray",
        "--k", "5",
        "--save_directory", "123",
        "--processed_dir", "a#b",
    )
    data: Any = spies.search_dataset.calls[0]
    typed: Tuple[Any, Any, Any] = (
        data.dataset_path, data.save_directory, data.processed_dir
    )
    assert typed == ("vllm, ray", "123", "a#b")


def test_answer_dataset_paths_arrive_as_typed(
    cli: CliRunner, spies: Spies
) -> None:
    """acceptance MUST 1: input and save paths reach answer_dataset as str."""
    cli.run(
        "answer_dataset",
        "--student_search_results_path", "a#b",
        "--save_directory", "123",
    )
    data: Any = spies.answer_dataset.calls[0]
    typed: Tuple[Any, Any] = (
        data.student_search_results_path, data.save_directory
    )
    assert typed == ("a#b", "123")


def test_evaluate_paths_arrive_as_typed(cli: CliRunner, spies: Spies) -> None:
    """acceptance MUST 1: the three paths reach evaluate as str."""
    cli.run(
        "evaluate",
        "--student_search_results_path", "vllm, ray",
        "--dataset_path", "123",
        "--report_dir", "a#b",
    )
    data: Any = spies.evaluate.calls[0]
    typed: Tuple[Any, Any, Any] = (
        data.student_search_results_path, data.dataset_path, data.report_dir
    )
    assert typed == ("vllm, ray", "123", "a#b")


def test_index_paths_arrive_as_typed(cli: CliRunner, spies: Spies) -> None:
    """acceptance MUST 1: raw, processed and log folders reach as str."""
    cli.run(
        "index",
        "--raw_dir", "vllm, ray",
        "--processed_dir", "123",
        "--log_dir", "a#b",
    )
    data: Any = spies.build.calls[0]
    typed: Tuple[Any, Any, Any] = (
        data.raw_dir, data.processed_dir, data.log_dir
    )
    assert typed == ("vllm, ray", "123", "a#b")


def test_embed_arguments_arrive_as_typed(
    cli: CliRunner, spies: Spies
) -> None:
    """acceptance MUST 5: a numeric version and odd folder reach as str."""
    cli.run("_embed", "a#b", "123", "logs")
    data: Any = spies.run_background.calls[0]
    assert (data.processed_dir, data.version) == ("a#b", "123")


@pytest.mark.parametrize("folder", ["123", "a#b"])
def test_log_dir_arrives_as_typed(
    cli: CliRunner, spies: Spies, tmp_path: Path, folder: str
) -> None:
    """acceptance MUST 1: the run log is written in --log_dir as typed."""
    spies.search.error = FileNotFoundError("run index first")
    cli.run("search", QUERY, "--k", "5", "--log_dir", folder)
    assert len(run_log_files(tmp_path / folder)) == 1


@pytest.mark.parametrize("case", NUMBERS)
def test_number_arguments_arrive_as_int(
    cli: CliRunner, spies: Spies, case: Tuple[List[str], str, int]
) -> None:
    """outputs: Cli; only text is kept as typed, k and sizes stay int."""
    args: List[str] = case[0]
    spies_by_command: Dict[str, Any] = {
        "search": spies.search,
        "search_dataset": spies.search_dataset,
        "answer": spies.answer,
        "index": spies.build,
    }
    cli.run(*args)
    value: Any = getattr(spies_by_command[args[0]].calls[0], case[1])
    assert (type(value), value) == (int, case[2])


@pytest.mark.parametrize("case", DEFAULTS)
def test_unwritten_arguments_get_block_1_defaults(
    cli: CliRunner, spies: Spies, case: Tuple[str, Dict[str, Any]]
) -> None:
    """acceptance MUST 1: each unwritten argument gets its default."""
    command: str = case[0]
    cli.run(*SUCCESS_ARGS[command])
    data: Any = spies.for_command(command).calls[0]
    received: Dict[str, Any] = {
        name: getattr(data, name) for name in case[1]
    }
    assert received == case[1]


def test_search_default_save_directory(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3: default folder data/output/search_results/search."""
    cli.run("search", QUERY, "--k", "5")
    written: List[Path] = files_under(tmp_path / DEFAULT_SEARCH_DIRECTORY)
    names: List[str] = [item.name for item in written]
    assert len(names) == 1 and SEARCH_FILE_NAME.match(names[0]) is not None


@pytest.mark.parametrize("command", COMMANDS)
def test_default_log_dir_is_logs(
    cli: CliRunner, spies: Spies, tmp_path: Path, command: str
) -> None:
    """acceptance MUST 1 and 4: without --log_dir the run log is in logs."""
    spies.for_command(command).error = RuntimeError("disk not writable")
    cli.run(*SUCCESS_ARGS[command])
    assert len(run_log_files(tmp_path / "logs")) == 1


@pytest.mark.parametrize("command", COMMANDS)
def test_log_dir_reaches_one_run_log_per_run(
    cli: CliRunner,
    spies: Spies,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    """acceptance MUST 1: --log_dir reaches block 9 logs once per run."""
    created: RunLogSpy = RunLogSpy(monkeypatch)
    cli.run(*SUCCESS_ARGS[command], "--log_dir", "logs/run-1")
    assert created.created == [("logs/run-1", command)]


def test_embed_log_folder_reaches_one_run_log(
    cli: CliRunner, spies: Spies, monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: _embed, its run log is embed_<date>_<time> in LOG_DIR."""
    created: RunLogSpy = RunLogSpy(monkeypatch)
    cli.run("_embed", "data/processed", VERSION, "logs/embed-1")
    assert created.created == [("logs/embed-1", "embed")]


@pytest.mark.parametrize("method", ["semantic", "hybrid"])
def test_search_method_reaches_service(
    cli: CliRunner, spies: Spies, method: str
) -> None:
    """descriptions 2: the bonus methods reach the search service."""
    cli.run("search", QUERY, "--k", "5", "--method", method)
    assert spies.search.calls[0].method == method


@pytest.mark.parametrize("case", UNCHECKED_PATHS)
def test_missing_paths_are_left_to_the_service(
    cli: CliRunner, spies: Spies, case: Tuple[List[str], str]
) -> None:
    """acceptance MUST NOT 3: the cli does not check what a service checks.

    Missing dataset, results file, raw folder or processed folder still
    reach the service, which is the one that rejects them.
    """
    cli.run(*case[0])
    assert len(spies.for_command(case[1]).calls) == 1


@pytest.mark.parametrize("failing", [False, True])
def test_given_paths_leave_working_folder_untouched(
    cli: CliRunner,
    spies: Spies,
    tmp_path_factory: pytest.TempPathFactory,
    tmp_path: Path,
    failing: bool,
) -> None:
    """prohibitions 3: with every path given, nothing lands in the cwd."""
    elsewhere: Path = tmp_path_factory.mktemp("elsewhere")
    if failing:
        spies.search.error = FileNotFoundError("run index first")
    cli.run(
        "search", QUERY, "--k", "5",
        "--processed_dir", str(elsewhere / "processed"),
        "--save_directory", str(elsewhere / "search"),
        "--log_dir", str(elsewhere / "logs"),
    )
    assert list(tmp_path.iterdir()) == []
