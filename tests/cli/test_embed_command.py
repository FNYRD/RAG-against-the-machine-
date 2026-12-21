"""The hidden _embed command of the cli (block 17), in process.

Project imports added by the work agent: EmbedVersionOutput.
"""

import errno
import pickle
from pathlib import Path
from typing import Any, List

import pytest

from cli_helpers import (
    RUN_LOG_NAME,
    VERSION,
    CliRun,
    CliRunner,
    Spies,
    events_of_type,
    run_log_files,
)

from src.shared.models import EmbedVersionOutput

EMBED_ARGS: List[str] = ["_embed", "data/processed", VERSION, "logs/embed"]
EMBED_FAILURES: List[BaseException] = [
    RuntimeError(VERSION + " is not the active version of data/processed"),
    FileNotFoundError("embedding model all-MiniLM-L6-v2 is not available"),
    ValueError("vectors do not match the chunks of " + VERSION),
    OSError(errno.ENOSPC, "No space left on device"),
    EOFError("Ran out of input"),
    pickle.UnpicklingError("invalid load key, 'x'."),
]


def test_embed_calls_run_background_with_its_version(
    cli: CliRunner, spies: Spies
) -> None:
    """acceptance MUST 5: _embed hands folder and version to run_background.
    """
    cli.run(*EMBED_ARGS)
    data: Any = spies.run_background.calls[0]
    assert (data.processed_dir, data.version) == ("data/processed", VERSION)


def test_embed_records_vectors_ready_on_success(
    cli: CliRunner, spies: Spies
) -> None:
    """outputs: _embed records only the final line "vectors ready for
    <version>" on success, and prints nothing on stderr."""
    run: CliRun = cli.run(*EMBED_ARGS)
    assert (run.out, run.err) == ("vectors ready for " + VERSION + "\n", "")


def test_embed_exits_zero_on_success(cli: CliRunner, spies: Spies) -> None:
    """acceptance MUST 4: _embed exits 0 when the vectors are added."""
    assert cli.run(*EMBED_ARGS).code == 0


def test_embed_on_version_with_vectors_exits_zero(
    cli: CliRunner, spies: Spies
) -> None:
    """outputs: block 8 run_background ends at once when the version
    already has vectors (embedded False); that is a success."""
    spies.run_background.result = EmbedVersionOutput(
        version=VERSION, embedded=False
    )
    assert cli.run(*EMBED_ARGS).code == 0


@pytest.mark.parametrize("error", EMBED_FAILURES)
def test_embed_failure_exits_one(
    cli: CliRunner, spies: Spies, error: BaseException
) -> None:
    """acceptance MUST 5: a failure of run_background exits with 1."""
    spies.run_background.error = error
    assert cli.run(*EMBED_ARGS).code == 1


@pytest.mark.parametrize("error", EMBED_FAILURES)
def test_embed_failure_writes_embed_run_log(
    cli: CliRunner, spies: Spies, tmp_path: Path, error: BaseException
) -> None:
    """acceptance MUST 5; outputs: _embed, the failure is written in
    embed_<date>_<time>.jsonl of the received log folder."""
    spies.run_background.error = error
    cli.run(*EMBED_ARGS)
    names: List[str] = [
        path.name for path in run_log_files(tmp_path / "logs" / "embed")
    ]
    matches: List[Any] = [RUN_LOG_NAME.match(name) for name in names]
    assert [match.group("command") if match else None
            for match in matches] == ["embed"]


@pytest.mark.parametrize("error", EMBED_FAILURES)
def test_embed_failure_is_an_error_event(
    cli: CliRunner, spies: Spies, tmp_path: Path, error: BaseException
) -> None:
    """acceptance MUST 5: the run log holds the failure as one error event.
    """
    spies.run_background.error = error
    cli.run(*EMBED_ARGS)
    assert len(events_of_type(tmp_path / "logs" / "embed", "error")) == 1


def test_embed_interrupted_exits_one(cli: CliRunner, spies: Spies) -> None:
    """acceptance MUST 4 and 5: _embed goes through the same try/except, so
    an interruption exits 1."""
    spies.run_background.error = KeyboardInterrupt()
    assert cli.run(*EMBED_ARGS).code == 1
