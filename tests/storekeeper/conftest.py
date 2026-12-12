"""Fixtures and automatic close of the block 7 (storekeeper) tests."""
import contextlib
import os
import sqlite3
import sys
from pathlib import Path
from typing import (Any, Callable, ContextManager, Dict, Iterator, List,
                    Optional, Tuple)

import pytest

TESTS_DIR: str = str(Path(__file__).resolve().parent)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

# Project imports: added by the work agent.
from src.store.storekeeper import StoreKeeper

PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)

PATH_ARGUMENTS: Dict[str, int] = {
    "open": 1, "os.remove": 1, "os.rmdir": 1, "os.mkdir": 1,
    "shutil.rmtree": 1, "os.listdir": 1, "os.scandir": 1,
    "os.rename": 2, "os.replace": 2, "shutil.move": 2,
    "shutil.copyfile": 2,
}
LISTING_EVENTS: Tuple[str, ...] = ("os.listdir", "os.scandir")
IGNORED_SUFFIXES: Tuple[str, ...] = (
    ".py", ".pyc", ".so", ".pth", ".dylib", ".pyi", ".typed",
)
PATH_RECORDER: List[Optional[List[str]]] = [None]


def _is_import_listing(event: str, path: str) -> bool:
    """Tell whether a listing is the import system scanning sys.path."""
    if event not in LISTING_EVENTS:
        return False
    entry: str
    for entry in sys.path:
        if entry and path.startswith(os.path.realpath(entry)):
            return True
    return False


def _audit(event: str, args: Tuple[Any, ...]) -> None:
    """Record the paths used while a recorder is active.

    Bare names relative to a directory descriptor (as shutil.rmtree
    uses them) and the files of the import system are left out.
    """
    recorder: Optional[List[str]] = PATH_RECORDER[0]
    if recorder is None or event not in PATH_ARGUMENTS:
        return
    value: Any
    for value in args[:PATH_ARGUMENTS[event]]:
        if not isinstance(value, (str, bytes, os.PathLike)):
            continue
        text: str = os.fsdecode(value)
        if text.endswith(IGNORED_SUFFIXES):
            continue
        if not os.path.isabs(text) and os.sep not in text:
            continue
        full: str = os.path.realpath(text)
        if not _is_import_listing(event, full):
            recorder.append(full)


sys.addaudithook(_audit)


@contextlib.contextmanager
def _recording() -> Iterator[List[str]]:
    """Record every file system path used inside the with block."""
    recorded: List[str] = []
    PATH_RECORDER[0] = recorded
    try:
        yield recorded
    finally:
        PATH_RECORDER[0] = None


@pytest.fixture
def record_paths() -> Iterator[Callable[[], ContextManager[List[str]]]]:
    """Give a context manager that records paths only while it is open."""
    try:
        yield _recording
    finally:
        PATH_RECORDER[0] = None


@pytest.fixture
def processed_dir(tmp_path: Path) -> Path:
    """Return a processed folder that does not exist yet."""
    return tmp_path / "data" / "processed"


@pytest.fixture
def store() -> "StoreKeeper":
    """Return a new StoreKeeper, as each CLI command creates one."""
    return StoreKeeper()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Mark block 7 as tested only if every test passed."""
    if exitstatus == 0 and session.testscollected > 0:
        connection: sqlite3.Connection = sqlite3.connect(PROJECT_DB)
        connection.execute(
            "UPDATE blocks SET constraints = 1, prohibitions = 1, "
            "descriptions = 1 WHERE id = 7"
        )
        connection.commit()
        connection.close()
