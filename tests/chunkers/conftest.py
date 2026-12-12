"""Shared fixtures and the automatic close of the block 3 chunkers tests.

The project imports (ChunkerMachine, ChunkTextInput, Chunk) are added by
the work agent.
"""

import sqlite3
from typing import Callable, List, Set, TypeAlias

import pytest

from src.indexing.chunking.registry import ChunkerMachine
from src.shared.models import Chunk, ChunkTextInput

PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)
BLOCK_ID: int = 3
BLANKS: str = " \t\r\n"
CMAKE_COMMANDS: tuple[str, ...] = (
    "if", "elseif", "else", "endif",
    "foreach", "endforeach", "while", "endwhile",
    "function", "endfunction", "macro", "endmacro",
    "block", "endblock",
)

ContractCheck: TypeAlias = Callable[["ChunkTextInput", List["Chunk"]], None]
LinePredicate: TypeAlias = Callable[[str], bool]


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Mark block 3 rows as checked only when every collected test passed.

    Args:
        session: The pytest session that just finished.
        exitstatus: The exit status of the whole run.
    """
    if exitstatus == 0 and session.testscollected > 0:
        connection: sqlite3.Connection = sqlite3.connect(PROJECT_DB)
        connection.execute(
            "UPDATE blocks SET constraints = 1, prohibitions = 1, "
            "descriptions = 1 WHERE id = ?",
            (BLOCK_ID,),
        )
        connection.commit()
        connection.close()


def line_of(text: str, index: int) -> str:
    """Return the full line of text that holds the given index.

    Args:
        text: The whole file text.
        index: A character position inside text.

    Returns:
        The line without its line break.
    """
    start: int = text.rfind("\n", 0, index) + 1
    end: int = text.find("\n", index)
    if end == -1:
        end = len(text)
    return text[start:end].rstrip("\r")


def no_line_allowed(line: str) -> bool:
    """Allow no uncovered line (.py and plain .txt).

    Args:
        line: The line that holds an uncovered character.

    Returns:
        Always False.
    """
    return False


def md_line_allowed(line: str) -> bool:
    """Tell whether a .md line may be left out of every chunk (MUST 2.4).

    Args:
        line: The line that holds an uncovered character.

    Returns:
        True for title, admonition and code fence lines.
    """
    stripped: str = line.strip()
    return (
        stripped.startswith("#")
        or stripped.startswith("!!!")
        or stripped.startswith("???")
        or stripped.startswith("```")
    )


def cmake_line_allowed(line: str) -> bool:
    """Tell whether a CMakeLists.txt line may be left out (MUST 2.4).

    Args:
        line: The line that holds an uncovered character.

    Returns:
        True for opening, else, elseif and closing lines and lines that
        are only #.
    """
    stripped: str = line.strip()
    if stripped == "#":
        return True
    name: str = stripped.split("(", 1)[0].strip().lower()
    return "(" in stripped and name in CMAKE_COMMANDS


def check_contract(
    data: "ChunkTextInput",
    chunks: List["Chunk"],
    allowed: LinePredicate,
) -> None:
    """Assert the general chunk contract of acceptance MUST 2.

    Args:
        data: The input that was chunked.
        chunks: The chunks returned for data.
        allowed: Tells whether the line of an uncovered character may be
            left out of every chunk.
    """
    assert isinstance(chunks, list)
    covered: List[int] = [0] * len(data.text)
    previous_start: int = -1
    chunk: "Chunk"
    for chunk in chunks:
        assert isinstance(chunk, Chunk)
        first: int = chunk.source.first_character_index
        last: int = chunk.source.last_character_index
        assert chunk.text == data.text[first:last]
        assert chunk.source.file_path == data.file_path
        assert chunk.max_chunk_size == data.max_chunk_size
        assert 1 <= len(chunk.text) <= data.max_chunk_size
        assert chunk.text.strip(BLANKS) != ""
        assert first >= previous_start
        previous_start = first
        position: int
        for position in range(first, last):
            covered[position] += 1
    position_index: int
    for position_index in range(len(data.text)):
        if data.text[position_index] in BLANKS:
            continue
        times: int = covered[position_index]
        assert times <= 1, f"character {position_index} is in two chunks"
        if times == 0:
            line: str = line_of(data.text, position_index)
            assert allowed(line), f"line left out of every chunk: {line!r}"


@pytest.fixture
def machine() -> "ChunkerMachine":
    """Return a fresh ChunkerMachine."""
    return ChunkerMachine()


@pytest.fixture
def assert_full_contract() -> ContractCheck:
    """Return the contract check with no uncovered character allowed."""
    def check(data: "ChunkTextInput", chunks: List["Chunk"]) -> None:
        """Check the contract for .py and plain .txt."""
        check_contract(data, chunks, no_line_allowed)
    return check


@pytest.fixture
def assert_md_contract() -> ContractCheck:
    """Return the contract check with the .md exceptions of MUST 2.4."""
    def check(data: "ChunkTextInput", chunks: List["Chunk"]) -> None:
        """Check the contract for .md."""
        check_contract(data, chunks, md_line_allowed)
    return check


@pytest.fixture
def assert_cmake_contract() -> ContractCheck:
    """Return the contract check with the CMake exceptions of MUST 2.4."""
    def check(data: "ChunkTextInput", chunks: List["Chunk"]) -> None:
        """Check the contract for CMakeLists.txt."""
        check_contract(data, chunks, cmake_line_allowed)
    return check


@pytest.fixture
def assert_line_cuts() -> ContractCheck:
    """Return a check that every chunk starts and ends at a line edge."""
    def check(data: "ChunkTextInput", chunks: List["Chunk"]) -> None:
        """Check that no chunk cuts a line in its middle."""
        chunk: "Chunk"
        for chunk in chunks:
            first: int = chunk.source.first_character_index
            last: int = chunk.source.last_character_index
            starts_clean: bool = data.text[first] in "\r\n"
            if not starts_clean:
                line_start: int = data.text.rfind("\n", 0, first) + 1
                starts_clean = (
                    data.text[line_start:first].strip(BLANKS) == ""
                )
            assert starts_clean, f"chunk starts mid-line: {chunk.text!r}"
            ends_clean: bool = data.text[last - 1] in "\r\n"
            if not ends_clean:
                line_end: int = data.text.find("\n", last)
                if line_end == -1:
                    line_end = len(data.text)
                ends_clean = data.text[last:line_end].strip(BLANKS) == ""
            assert ends_clean, f"chunk ends mid-line: {chunk.text!r}"
    return check


def uncovered_lines(data: "ChunkTextInput", chunks: List["Chunk"]) -> Set[str]:
    """Return the stripped non-blank lines that are in no chunk.

    Args:
        data: The input that was chunked.
        chunks: The chunks returned for data.

    Returns:
        The set of stripped lines with at least one uncovered character.
    """
    covered: Set[int] = set()
    chunk: "Chunk"
    for chunk in chunks:
        covered.update(
            range(
                chunk.source.first_character_index,
                chunk.source.last_character_index,
            )
        )
    lines: Set[str] = set()
    index: int
    for index in range(len(data.text)):
        if data.text[index] not in BLANKS and index not in covered:
            lines.add(line_of(data.text, index).strip())
    return lines


@pytest.fixture
def left_out() -> Callable[["ChunkTextInput", List["Chunk"]], Set[str]]:
    """Return the helper that lists lines left out of every chunk."""
    return uncovered_lines
