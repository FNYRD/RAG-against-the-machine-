"""Fixtures and automatic close of the tests of block 8 index builder."""
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Iterator, List

import pytest

from index_builder_support import (
    Workspace,
    make_workspace,
    stop_background,
    unlock_tree,
)

PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)


@pytest.fixture
def workspace(tmp_path: Path) -> Iterator[Workspace]:
    """Give a project with an empty raw folder; stop its background."""
    space: Workspace = make_workspace(tmp_path / "project")
    yield space
    stop_background(space.processed)
    unlock_tree(tmp_path)


RAN_TESTS: List[str] = []


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Remember every test whose body really ran."""
    if report.when == "call":
        RAN_TESTS.append(report.nodeid)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Mark block 8 tested only if tests really ran and all passed."""
    collect_only: bool = bool(session.config.getoption("collectonly"))
    if (
        exitstatus == 0
        and session.testscollected > 0
        and not collect_only
        and len(RAN_TESTS) > 0
    ):
        connection: sqlite3.Connection
        with closing(sqlite3.connect(PROJECT_DB)) as connection:
            connection.execute(
                "UPDATE blocks SET constraints = 1, prohibitions = 1, "
                "descriptions = 1 WHERE id = 8"
            )
            connection.commit()
