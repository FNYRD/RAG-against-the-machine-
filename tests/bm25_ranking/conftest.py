"""Automatic close of block 11: marks the block rows as checked."""

import sqlite3
from contextlib import closing

import pytest

PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)
BLOCK_ID: int = 11


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Update project.db once, only if every test passed and there was one.

    Args:
        session: The finished pytest session.
        exitstatus: The exit status of the whole run.
    """
    if exitstatus == 0 and session.testscollected > 0:
        connection: sqlite3.Connection
        with closing(sqlite3.connect(PROJECT_DB)) as connection:
            connection.execute(
                "UPDATE blocks SET constraints = 1, prohibitions = 1, "
                "descriptions = 1 WHERE id = ?",
                (BLOCK_ID,),
            )
            connection.commit()
