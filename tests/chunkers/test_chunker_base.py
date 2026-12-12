"""Base class, shared tools and registry of block 3.

Sources: outputs (Chunker, Chunker.build_chunk, Chunker.cut_by_sentence,
ChunkerMachine) and constraints 10. The project imports (Chunker,
PyChunker, MdChunker, TxtChunker, ChunkerMachine, ChunkTextInput, Chunk)
are added by the work agent.
"""

from typing import Callable, List, TypeAlias

import pytest
from pydantic import ValidationError

from src.indexing.chunking.chunker import Chunker
from src.indexing.chunking.md_chunker import MdChunker
from src.indexing.chunking.py_chunker import PyChunker
from src.indexing.chunking.registry import ChunkerMachine
from src.indexing.chunking.txt_chunker import TxtChunker
from src.shared.models import Chunk, ChunkTextInput

ContractCheck: TypeAlias = Callable[[ChunkTextInput, List[Chunk]], None]

DOC_TEXT: str = (
    "Intro line.\n"
    "The scheduler, worker\n"
    "and executor\n"
    "cooperate in the engine loop"
)


def doc_input(size: int) -> ChunkTextInput:
    """Build a plain .txt input over DOC_TEXT.

    Args:
        size: The max_chunk_size of the input.

    Returns:
        The validated input.
    """
    return ChunkTextInput(
        text=DOC_TEXT, file_path="docs/notes.txt", max_chunk_size=size
    )


def test_chunker_is_abstract() -> None:
    """outputs: Chunker is an abstract base class."""
    with pytest.raises(TypeError):
        Chunker()  # type: ignore[abstract]


@pytest.mark.parametrize("chunker_class", [PyChunker, MdChunker, TxtChunker])
def test_every_chunker_inherits_from_chunker(
    chunker_class: type[Chunker],
) -> None:
    """outputs: the three chunkers inherit from Chunker."""
    assert issubclass(chunker_class, Chunker)


@pytest.mark.parametrize(
    "path, chunker_class",
    [
        ("vllm/engine/llm_engine.py", PyChunker),
        ("docs/getting_started/quickstart.md", MdChunker),
        ("requirements/common.txt", TxtChunker),
    ],
)
def test_registry_picks_the_chunker_of_the_extension(
    machine: ChunkerMachine, path: str, chunker_class: type[Chunker]
) -> None:
    """constraints 10: chunk_text gives what the chunker of the type gives."""
    text: str = (
        "# Engine\n\nimport torch\n\ntorch.set_grad_enabled(False)\n"
        "\nThe engine loop. It schedules requests, then runs the model.\n"
    )
    data: ChunkTextInput = ChunkTextInput(
        text=text, file_path=path, max_chunk_size=30
    )
    expected: List[Chunk] = chunker_class().find_chunks(data)
    result: List[Chunk] = machine.chunk_text(data)
    assert [c.model_dump() for c in result] == [
        c.model_dump() for c in expected
    ]


@pytest.mark.parametrize(
    "text, starts",
    [
        ("", [0]),
        ("import torch", [0]),
        ("import torch\nimport vllm", [0, 13]),
        ("import torch\n", [0, 13]),
        ("ray>=2.48.0\r\nnumba==0.61.2", [0, 13]),
        ("ray>=2.48.0\rnumba==0.61.2", [0, 12]),
        ("a\r\nb\rc\nd", [0, 3, 5, 7]),
        ("# vLLM\n\n\nFast.", [0, 7, 8, 9]),
        ("\r\n\r\n", [0, 2, 4]),
        ("\n", [0, 1]),
        ("\r", [0, 1]),
        ("x = 1\r\n", [0, 7]),
    ],
)
def test_line_finder_gives_every_line_start(
    text: str, starts: List[int]
) -> None:
    """outputs: Chunker.line_finder, \\r\\n, \\r and \\n line breaks."""
    assert Chunker.line_finder(text) == starts


def test_line_finder_only_breaks_on_cr_and_lf() -> None:
    """outputs: Chunker.line_finder, form feed or U+2028 is no break."""
    text: str = "café 你好\x00\t\x0c\x85 end\n﻿next"
    assert Chunker.line_finder(text) == [0, text.index("\n") + 1]


def test_line_finder_on_a_big_file() -> None:
    """outputs: Chunker.line_finder, one start per line of a big file."""
    line: str = "torch==2.7.1\n"
    starts: List[int] = Chunker.line_finder(line * 5000)
    assert starts == [index * len(line) for index in range(5001)]


def test_build_chunk_returns_the_slice_of_the_range() -> None:
    """outputs: Chunker.build_chunk makes one chunk of the range."""
    data: ChunkTextInput = doc_input(50)
    chunk: Chunk = Chunker.build_chunk(data, 12, 26, "belongs to: Engine")
    assert chunk.text == DOC_TEXT[12:26]
    assert chunk.header == "belongs to: Engine"
    assert chunk.source.file_path == "docs/notes.txt"
    assert chunk.max_chunk_size == 50


def test_build_chunk_accepts_range_of_exactly_max_size() -> None:
    """outputs: Chunker.build_chunk, the widest valid range."""
    data: ChunkTextInput = doc_input(10)
    chunk: Chunk = Chunker.build_chunk(data, 0, 10, None)
    assert chunk.text == DOC_TEXT[0:10]


def test_build_chunk_rejects_range_below_zero() -> None:
    """outputs: Chunker.build_chunk fails when the range starts below 0."""
    with pytest.raises(ValidationError):
        Chunker.build_chunk(doc_input(50), -1, 5, None)


def test_build_chunk_rejects_empty_range() -> None:
    """outputs: Chunker.build_chunk fails on an empty range."""
    with pytest.raises(ValidationError):
        Chunker.build_chunk(doc_input(50), 7, 7, None)


def test_build_chunk_rejects_range_wider_than_max() -> None:
    """outputs: Chunker.build_chunk fails one character above max."""
    with pytest.raises(ValidationError):
        Chunker.build_chunk(doc_input(10), 0, 11, None)


def test_build_chunk_rejects_range_after_the_text() -> None:
    """outputs: Chunker.build_chunk fails when the range ends after text."""
    end: int = len(DOC_TEXT)
    with pytest.raises(ValidationError):
        Chunker.build_chunk(doc_input(50), end - 5, end + 1, None)


def test_cut_by_sentence_with_line_ends_cuts_at_line_end() -> None:
    """outputs: Chunker.cut_by_sentence, line_ends=True before commas."""
    data: ChunkTextInput = doc_input(30)
    chunks: List[Chunk] = Chunker.cut_by_sentence(
        data, 12, len(DOC_TEXT), None, line_ends=True
    )
    assert chunks[0].text.strip() == "The scheduler, worker"


def test_cut_by_sentence_without_line_ends_cuts_at_comma() -> None:
    """outputs: Chunker.cut_by_sentence, line_ends=False skips line ends."""
    data: ChunkTextInput = doc_input(30)
    chunks: List[Chunk] = Chunker.cut_by_sentence(
        data, 12, len(DOC_TEXT), None
    )
    assert chunks[0].text.strip() == "The scheduler,"


def test_cut_by_sentence_stays_inside_the_range_with_its_header() -> None:
    """outputs: Chunker.cut_by_sentence covers only the given range."""
    data: ChunkTextInput = doc_input(30)
    chunks: List[Chunk] = Chunker.cut_by_sentence(
        data, 12, len(DOC_TEXT), "belongs to: Engine", line_ends=True
    )
    chunk: Chunk
    for chunk in chunks:
        assert chunk.source.first_character_index >= 12
        assert chunk.source.last_character_index <= len(DOC_TEXT)
        assert chunk.header == "belongs to: Engine"
        assert 1 <= len(chunk.text) <= 30
    joined: str = " ".join(c.text for c in chunks)
    assert joined.split() == DOC_TEXT[12:].split()


def test_cut_by_sentence_exact_cut_without_any_mark(
    assert_full_contract: ContractCheck,
) -> None:
    """outputs: Chunker.cut_by_sentence, last resort is max_chunk_size."""
    text: str = "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822c"
    data: ChunkTextInput = ChunkTextInput(
        text=text, file_path="requirements/hashes.txt", max_chunk_size=20
    )
    chunks: List[Chunk] = Chunker.cut_by_sentence(
        data, 0, len(text), None, line_ends=True
    )
    assert [len(c.text) for c in chunks] == [20, 20, len(text) - 40]
    assert_full_contract(data, chunks)
