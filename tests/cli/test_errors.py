"""Errors, Ctrl+C and rejected values in the cli (block 17), in process.

Project imports: none needed in this file.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from cli_helpers import (
    CHUNK_SIZE_MESSAGE,
    COMMANDS,
    DATASET_PATH,
    QUERY,
    SUCCESS_ARGS,
    CliRun,
    CliRunner,
    Spies,
    error_lines,
    events_of_type,
)

SERVICE_ERRORS: List[Tuple[str, str, str]] = [
    ("search", "FileNotFoundError", "run index first"),
    ("search", "RuntimeError",
     "method semantic is not available: no vectors yet"),
    ("search_dataset", "ValueError",
     "data/datasets/questions.json is not a RagDataset"),
    ("search_dataset", "OSError",
     "data/output/search_results is not a usable folder"),
    ("answer", "RuntimeError", "Qwen/Qwen3-0.6B cannot be loaded"),
    ("answer_dataset", "IsADirectoryError",
     "data/output/search_results is a folder"),
    ("evaluate", "ValueError", "no common question_id"),
    ("index", "MemoryError", "index failed: the machine ran out of memory"),
    ("index", "RuntimeError", "index verification failed: 12 chunks lost"),
    ("index", "FileNotFoundError", "data/raw not found or empty"),
]
ERROR_TYPES: Dict[str, Any] = {
    "FileNotFoundError": FileNotFoundError,
    "RuntimeError": RuntimeError,
    "ValueError": ValueError,
    "OSError": OSError,
    "IsADirectoryError": IsADirectoryError,
    "MemoryError": MemoryError,
}

REJECTED_VALUES: List[Tuple[List[str], str]] = [
    (["search", QUERY, "--k", "-1"], "k must be >= 0"),
    (
        [
            "search_dataset", "--dataset_path", DATASET_PATH,
            "--k", "-1", "--save_directory", "out",
        ],
        "k must be >= 0",
    ),
    (["answer", QUERY, "--k", "0"], "k must be >= 1 for answer"),
    (["answer", QUERY, "--k", "-1"], "k must be >= 0"),
    (["index", "--max_chunk_size", "0"], CHUNK_SIZE_MESSAGE),
    (["index", "--max_chunk_size", "2001"], CHUNK_SIZE_MESSAGE),
    (["index", "--max_chunk_size", "3000"], CHUNK_SIZE_MESSAGE),
]

MALFORMED_VALUES: List[List[str]] = [
    ["search", QUERY, "--k", "abc"],
    ["search", QUERY, "--k", "2.5"],
    ["search", "", "--k", "5"],
    ["search", "   ", "--k", "5"],
    ["search", QUERY, "--k", "5", "--method", "bm25"],
    ["answer", QUERY, "--k", "five"],
    ["answer", QUERY, "--k", "5", "--method", "dense"],
    ["index", "--max_chunk_size"],
    ["index", "--max_chunk_size", "1000.5"],
]
PYDANTIC_MARKERS: List[str] = [
    "validation error", "errors.pydantic.dev", "input_value", "Traceback"
]


def fail_service(spies: Spies, case: Tuple[str, str, str]) -> None:
    """Make the service of the command raise the error of the case."""
    spies.for_command(case[0]).error = ERROR_TYPES[case[1]](case[2])


@pytest.mark.parametrize("case", SERVICE_ERRORS)
def test_service_error_exits_one(
    cli: CliRunner, spies: Spies, case: Tuple[str, str, str]
) -> None:
    """acceptance MUST 4: every error of a service exits with 1."""
    fail_service(spies, case)
    run: CliRun = cli.run(*SUCCESS_ARGS[case[0]])
    assert run.code == 1


@pytest.mark.parametrize("case", SERVICE_ERRORS)
def test_service_error_is_one_stderr_line(
    cli: CliRunner, spies: Spies, case: Tuple[str, str, str]
) -> None:
    """acceptance MUST 4; outputs: main(), one "error: <message>" line."""
    fail_service(spies, case)
    run: CliRun = cli.run(*SUCCESS_ARGS[case[0]])
    assert error_lines(run.err) == ["error: " + case[2]]


@pytest.mark.parametrize("case", SERVICE_ERRORS)
def test_service_error_goes_to_run_log(
    cli: CliRunner, spies: Spies, tmp_path: Path, case: Tuple[str, str, str]
) -> None:
    """acceptance MUST 4: the error is one error event of the run log."""
    fail_service(spies, case)
    cli.run(*SUCCESS_ARGS[case[0]])
    messages: List[str] = [
        event["message"] for event in events_of_type(
            tmp_path / "logs", "error"
        )
    ]
    assert messages == [case[2]]


@pytest.mark.parametrize("case", SERVICE_ERRORS)
def test_service_error_keeps_stdout_empty(
    cli: CliRunner, spies: Spies, case: Tuple[str, str, str]
) -> None:
    """acceptance MUST 2: a failed command prints no result on stdout."""
    fail_service(spies, case)
    run: CliRun = cli.run(*SUCCESS_ARGS[case[0]])
    assert run.out == ""


@pytest.mark.parametrize("command", COMMANDS)
def test_ctrl_c_exits_one(cli: CliRunner, spies: Spies, command: str) -> None:
    """acceptance MUST 4: Ctrl+C during any command exits with 1."""
    spies.for_command(command).error = KeyboardInterrupt()
    run: CliRun = cli.run(*SUCCESS_ARGS[command])
    assert run.code == 1


@pytest.mark.parametrize("command", COMMANDS)
def test_ctrl_c_is_one_stderr_line(
    cli: CliRunner, spies: Spies, command: str
) -> None:
    """acceptance MUST 4; MUST NOT 1: Ctrl+C is one error line, no trace.
    """
    spies.for_command(command).error = KeyboardInterrupt()
    run: CliRun = cli.run(*SUCCESS_ARGS[command])
    assert len(error_lines(run.err)) == 1 and "Traceback" not in run.err


@pytest.mark.parametrize("command", COMMANDS)
def test_ctrl_c_goes_to_run_log(
    cli: CliRunner, spies: Spies, tmp_path: Path, command: str
) -> None:
    """acceptance MUST 4: Ctrl+C is one error event of the run log."""
    spies.for_command(command).error = KeyboardInterrupt()
    cli.run(*SUCCESS_ARGS[command])
    assert len(events_of_type(tmp_path / "logs", "error")) == 1


def test_bare_memory_error_is_a_clean_error_exit(
    cli: CliRunner, spies: Spies
) -> None:
    """acceptance MUST 4; constraints 16: an out of memory with no message
    (as numpy raises it while loading vectors) still exits 1 cleanly."""
    spies.search.error = MemoryError()
    run: CliRun = cli.run(*SUCCESS_ARGS["search"])
    assert (run.code, len(error_lines(run.err))) == (1, 1)


@pytest.mark.parametrize("case", REJECTED_VALUES)
def test_rejected_value_shows_only_spec_message(
    cli: CliRunner, spies: Spies, case: Tuple[List[str], str]
) -> None:
    """acceptance MUST 4; prohibitions 2: a value rejected by an input model
    gives only the message of the spec on stderr."""
    run: CliRun = cli.run(*case[0])
    assert run.err.splitlines() == ["error: " + case[1]]


@pytest.mark.parametrize("case", REJECTED_VALUES)
def test_rejected_value_logs_only_spec_message(
    cli: CliRunner, spies: Spies, tmp_path: Path, case: Tuple[List[str], str]
) -> None:
    """acceptance MUST 4: the run log holds only the spec message."""
    cli.run(*case[0])
    messages: List[str] = [
        event["message"] for event in events_of_type(
            tmp_path / "logs", "error"
        )
    ]
    assert messages == [case[1]]


@pytest.mark.parametrize("case", REJECTED_VALUES)
def test_rejected_value_exits_one(
    cli: CliRunner, spies: Spies, case: Tuple[List[str], str]
) -> None:
    """acceptance MUST 4; prohibitions 2: a rejected value exits with 1."""
    run: CliRun = cli.run(*case[0])
    assert run.code == 1


@pytest.mark.parametrize("size", ["1", "2000"])
def test_index_accepts_chunk_size_limits(
    cli: CliRunner, spies: Spies, size: str
) -> None:
    """prohibitions 2; outputs: index, 1 and 2000 reach the builder."""
    cli.run("index", "--max_chunk_size", size)
    assert spies.build.calls[0].max_chunk_size == int(size)


@pytest.mark.parametrize("args", MALFORMED_VALUES)
def test_malformed_value_exits_one(
    cli: CliRunner, spies: Spies, args: List[str]
) -> None:
    """acceptance MUST 4; descriptions 3: a wrong type, blank query or
    unknown method typed by an evaluator exits with 1."""
    run: CliRun = cli.run(*args)
    assert run.code == 1


@pytest.mark.parametrize("args", MALFORMED_VALUES)
def test_malformed_value_is_one_clean_line(
    cli: CliRunner, spies: Spies, args: List[str]
) -> None:
    """acceptance MUST 4; MUST NOT 1: one error line, no pydantic dump."""
    run: CliRun = cli.run(*args)
    dumped: List[str] = [mark for mark in PYDANTIC_MARKERS if mark in run.err]
    assert (len(run.err.splitlines()), dumped) == (1, [])
