"""Shared fixtures of the block 2 (path_finder) tests and the close."""

import os
import sqlite3
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Tuple

import pytest

PROJECT_DB = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)
BLOCK_ID = 2


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Mark block 2 rows as checked only if every collected test passed."""
    if exitstatus == 0 and session.testscollected > 0:
        connection = sqlite3.connect(PROJECT_DB)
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
def project_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a project root and run the test from it."""
    root = tmp_path.resolve() / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def make_files(project_root: Path) -> Callable[..., None]:
    """Return a helper that writes files relative to the project root."""

    def _make(rel_paths: Iterable[str], content: str = "# vLLM\n") -> None:
        """Write each file with the given content."""
        for rel in rel_paths:
            target = project_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    return _make


@pytest.fixture
def make_dirs(project_root: Path) -> Callable[[Iterable[str]], None]:
    """Return a helper that creates folders relative to the project root."""

    def _make(rel_paths: Iterable[str]) -> None:
        """Create each folder and its parents."""
        for rel in rel_paths:
            (project_root / rel).mkdir(parents=True, exist_ok=True)

    return _make


@pytest.fixture
def lock(project_root: Path) -> Iterator[Callable[[str], Path]]:
    """Return a helper that removes every permission of a path.

    The permissions are restored at teardown.
    """
    if os.geteuid() == 0:
        pytest.skip("root ignores read permissions")
    locked: List[Tuple[Path, int]] = []

    def _lock(rel: str) -> Path:
        """Remove every permission of one path and return it."""
        target = project_root / rel
        mode = 0o755 if target.is_dir() else 0o644
        target.chmod(0o000)
        locked.append((target, mode))
        return target

    yield _lock
    for target, mode in reversed(locked):
        target.chmod(mode)
