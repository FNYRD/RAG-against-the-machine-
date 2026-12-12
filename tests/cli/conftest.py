"""Fixtures of the tests of block 17 (cli) and the automatic close."""

import sqlite3
from pathlib import Path
from typing import Iterator

import pytest

from cli_helpers import (
    CliRunner,
    ProcessRun,
    Spies,
    Workspace,
    install_spies,
    run_module,
    stop_background,
    write_answered_dataset,
    write_corpus,
)

PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)
BLOCK_ID: int = 17


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Mark the rows of block 17 as met when every test of the run passed."""
    if exitstatus == 0 and session.testscollected > 0:
        connection: sqlite3.Connection = sqlite3.connect(PROJECT_DB)
        try:
            connection.execute(
                "UPDATE blocks SET constraints = 1, prohibitions = 1, "
                "descriptions = 1 WHERE id = ?",
                (BLOCK_ID,),
            )
            connection.commit()
        finally:
            connection.close()


@pytest.fixture
def spies(monkeypatch: pytest.MonkeyPatch) -> Spies:
    """Doubles in place of every service method the cli calls."""
    return install_spies(monkeypatch)


@pytest.fixture
def cli(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> CliRunner:
    """Runner of main() whose working folder is an empty tmp_path."""
    monkeypatch.chdir(tmp_path)
    return CliRunner(monkeypatch, capsys)


@pytest.fixture(scope="session")
def workspace(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Workspace]:
    """Corpus and dataset written, then index run with every default."""
    root: Path = tmp_path_factory.mktemp("cli_workspace")
    write_corpus(root)
    write_answered_dataset(root)
    index_run: ProcessRun = run_module(["index"], root)
    yield Workspace(root, index_run)
    stop_background(root / "data" / "processed")
