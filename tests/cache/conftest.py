"""Automatic close of block 10 (cache): marks its rows once all pass."""

import sqlite3

import pytest

PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)
BLOCK_ID: int = 10


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Mark the block rows only if every collected test passed.

    Args:
        session: The finished pytest session.
        exitstatus: The exit status of the whole run.
    """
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
