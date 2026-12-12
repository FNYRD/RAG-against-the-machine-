"""Fixtures and automatic close of the tests of block 15, answer service."""
import sqlite3
from pathlib import Path
from typing import Any, Union

import pytest

from answer_doubles import (ACTIVE_VERSION, ANSWERS_DIR, DEFAULT_FILES,
                            GENERATOR_TARGET, SEARCH_TARGET, Corpus,
                            GeneratorDouble, GeneratorState, ResultsWriter,
                            SearchDouble, SearchState, set_active)
from src.logs.run_log import (RunLog)
from src.services.generator import (QwenGenerator)

PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db")


def pytest_sessionfinish(session: pytest.Session,
                         exitstatus: Union[int, pytest.ExitCode]) -> None:
    """Mark block 15 rows as met only when every test of the run passed.

    Args:
        session: The pytest session.
        exitstatus: Exit status of the whole run.
    """
    if exitstatus == 0 and session.testscollected > 0:
        connection: sqlite3.Connection = sqlite3.connect(PROJECT_DB)
        try:
            connection.execute(
                "UPDATE blocks SET constraints = 1, prohibitions = 1, "
                "descriptions = 1 WHERE id = 15")
            connection.commit()
        finally:
            connection.close()


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Project root of a test: cwd, with an active index version pointer."""
    monkeypatch.chdir(tmp_path)
    set_active(tmp_path, ACTIVE_VERSION)
    return tmp_path


@pytest.fixture
def corpus(workspace: Path) -> Corpus:
    """Raw corpus with a .md doc, a .py module, the README and a long doc."""
    files: Corpus = Corpus(workspace)
    relative: str
    text: str
    for relative, text in DEFAULT_FILES.items():
        files.write(relative, text)
    return files


@pytest.fixture
def answers_dir(workspace: Path) -> Path:
    """Default --save_directory of answer_dataset, already created."""
    folder: Path = workspace / ANSWERS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@pytest.fixture
def results(workspace: Path) -> ResultsWriter:
    """Writer of search results files."""
    return ResultsWriter(workspace)


@pytest.fixture
def generator(monkeypatch: pytest.MonkeyPatch) -> GeneratorState:
    """Replace the Qwen3 generator used by the answer service."""
    state: GeneratorState = GeneratorState()

    def build(*args: Any, **kwargs: Any) -> GeneratorDouble:
        """Create the double in place of QwenGenerator()."""
        return GeneratorDouble(state)

    monkeypatch.setattr(GENERATOR_TARGET, build)
    return state


@pytest.fixture
def search(monkeypatch: pytest.MonkeyPatch) -> SearchState:
    """Replace the search service (block 14) used by answer."""
    state: SearchState = SearchState()

    def build(*args: Any, **kwargs: Any) -> SearchDouble:
        """Create the double in place of SearchService(run_log)."""
        return SearchDouble(state)

    monkeypatch.setattr(SEARCH_TARGET, build)
    return state


@pytest.fixture
def run_log(workspace: Path) -> RunLog:
    """Run log of an answer command."""
    return RunLog(log_dir=str(workspace / "logs"), command="answer")


@pytest.fixture
def dataset_run_log(workspace: Path) -> RunLog:
    """Run log of an answer_dataset command."""
    return RunLog(log_dir=str(workspace / "logs"), command="answer_dataset")
