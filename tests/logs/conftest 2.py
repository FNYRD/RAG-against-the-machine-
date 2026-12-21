"""Pytest configuration of the tests of block 9 (run log)."""
import sqlite3
from contextlib import closing

import pytest

PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)
BLOCK_ID: int = 9


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Mark block 9 as tested in project.db only if every test passed.

    Args:
        session: The pytest session that just finished.
        exitstatus: The exit status of the whole run.
    """
    if exitstatus == 0 and session.testscollected > 0:
        with closing(sqlite3.connect(PROJECT_DB)) as connection:
            connection.execute(
                "UPDATE blocks SET constraints = 1, prohibitions = 1, "
                "descriptions = 1 WHERE id = ?",
                (BLOCK_ID,),
            )
            connection.commit()
