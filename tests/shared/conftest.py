"""Automatic close of the block 1 tests (shared definitions)."""
import sqlite3
from contextlib import closing

import pytest

PROJECT_DB = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Mark block 1 as compliant only when the whole run passed.

    Runs once, at the end of the complete run, and only writes when every
    test passed and at least one test was collected.
    """
    if exitstatus == 0 and session.testscollected > 0:
        with closing(sqlite3.connect(PROJECT_DB)) as connection:
            connection.execute(
                "UPDATE blocks SET constraints = 1, prohibitions = 1, "
                "descriptions = 1 WHERE id = 1"
            )
            connection.commit()
