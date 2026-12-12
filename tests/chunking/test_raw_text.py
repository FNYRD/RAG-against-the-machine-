"""Tests of the text Chunking.chunking gives to the chunkers (block 4).

Project names used here (imported by the work agent): Chunk, ChunkingOutput.
"""

from typing import Callable, Dict, List, Tuple
from src.shared.models import Chunk, ChunkingOutput

OldIndex = Dict[str, Tuple[str, List["Chunk"]]]
WriteFile = Callable[[str, bytes], str]
RunChunking = Callable[[List[str], OldIndex, int], "ChunkingOutput"]
ExpectedChunks = Callable[[str, bytes, int], List["Chunk"]]

CRLF_PAGE: bytes = (
    b"# Quickstart\r\n"
    b"\r\n"
    b"Install vLLM with uv pip install vllm. Then start the server with "
    b"vllm serve Qwen/Qwen3-0.6B, which listens on port 8000.\r\n"
    b"\r\n"
    b"## Offline inference\r\n"
    b"\r\n"
    b"Create an LLM object, pass it a list of prompts and read the "
    b"generated text of each output.\r\n"
)
MIXED_ENDS: bytes = (
    b"Supported models:\r\n"
    b"Qwen3-0.6B\r"
    b"Llama-3.1-8B\n"
    b"Mistral-7B\r\n"
)
MULTIBYTE_PAGE: bytes = (
    "# CPU deployment 🚀\n"
    "\n"
    "Prefix caching — the reuse of computed blocks — skips the "
    "attention of shared tokens. It needs ≥ 4 GiB per worker.\n"
    "\n"
    "Small models, like Qwen3‑0.6B, fit in memory (naïve mode “off”).\n"
).encode("utf-8")


def _slices_match(text: str, chunks: List["Chunk"]) -> bool:
    """Tell whether every chunk is the raw slice its source points to.

    Args:
        text: The decoded raw file.
        chunks: The chunks stored for that file.

    Returns:
        True when each chunk text equals its slice of the raw text.
    """
    chunk: Chunk
    for chunk in chunks:
        first: int = chunk.source.first_character_index
        last: int = chunk.source.last_character_index
        if chunk.text != text[first:last]:
            return False
    return True


def test_crlf_markdown_matches_the_chunker_on_the_raw_text(
    write_file: WriteFile,
    run_chunking: RunChunking,
    expected_chunks: ExpectedChunks,
) -> None:
    """acceptance MUST 5: \\r\\n is kept in the text given to the chunkers."""
    path: str = write_file("docs/getting_started/quickstart.md", CRLF_PAGE)
    result: ChunkingOutput = run_chunking([path], {}, 60)
    assert result.new_index[path][1] == expected_chunks(path, CRLF_PAGE, 60)


def test_crlf_chunk_positions_match_the_raw_file(
    write_file: WriteFile, run_chunking: RunChunking
) -> None:
    """acceptance MUST 5: with \\r\\n each chunk is its slice of the file."""
    path: str = write_file("docs/getting_started/quickstart.md", CRLF_PAGE)
    result: ChunkingOutput = run_chunking([path], {}, 60)
    chunks: List[Chunk] = result.new_index[path][1]
    assert len(chunks) > 1
    assert _slices_match(CRLF_PAGE.decode("utf-8"), chunks)


def test_mixed_line_ends_match_the_chunker_on_the_raw_text(
    write_file: WriteFile,
    run_chunking: RunChunking,
    expected_chunks: ExpectedChunks,
) -> None:
    """acceptance MUST 5: \\r, \\n and \\r\\n in one file are not changed."""
    path: str = write_file("docs/models/supported.txt", MIXED_ENDS)
    result: ChunkingOutput = run_chunking([path], {}, 12)
    assert result.new_index[path][1] == expected_chunks(path, MIXED_ENDS, 12)


def test_multibyte_positions_count_characters_not_bytes(
    write_file: WriteFile, run_chunking: RunChunking
) -> None:
    """acceptance MUST 5: accents, dashes and emoji keep the slices right."""
    path: str = write_file("docs/deployment/cpu.md", MULTIBYTE_PAGE)
    result: ChunkingOutput = run_chunking([path], {}, 50)
    chunks: List[Chunk] = result.new_index[path][1]
    assert len(chunks) > 1
    assert _slices_match(MULTIBYTE_PAGE.decode("utf-8"), chunks)
