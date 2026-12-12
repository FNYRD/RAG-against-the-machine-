"""Shared setup of the block 5 tests (bm25_data_miner) and automatic close."""

import sqlite3

import pytest


PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)
BLOCK_ID: int = 5


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Mark block 5 rows as tested only if the whole run passed.

    Runs once, at the end of the complete run of this folder.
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
