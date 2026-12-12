"""Tests of Chunking.chunking at the 2000-character limit (block 4).

Project names used here (imported by the work agent): Chunk, ChunkingOutput.
"""

from typing import Callable, Dict, List, Tuple
from src.shared.models import Chunk, ChunkingOutput

OldIndex = Dict[str, Tuple[str, List["Chunk"]]]
WriteFile = Callable[[str, bytes], str]
RunChunking = Callable[[List[str], OldIndex, int], "ChunkingOutput"]
ExpectedChunks = Callable[[str, bytes, int], List["Chunk"]]

SENTENCE: str = "Each request keeps its own block table. "
CLAUSE: str = "the scheduler moves KV cache blocks between GPU and CPU, "


def _large_markdown() -> bytes:
    """Build a long design page with paragraphs around 2000 characters.

    Returns:
        About 150 KB of Markdown: paragraphs of exactly 2000 and 2001
        characters, a 2600-character paragraph with no period and long
        code blocks.
    """
    at_limit: str = (SENTENCE * 50).rstrip() + "!"
    past_limit: str = at_limit + "!"
    no_period: str = CLAUSE * 46
    parts: List[str] = ["# vLLM engine internals\n\n"]
    section: int
    for section in range(20):
        parts.append(f"## Stage {section}\n\n")
        parts.append(at_limit + "\n\n")
        parts.append(past_limit + "\n\n")
        parts.append(no_period + "\n\n")
        parts.append("```python\n")
        line: int
        for line in range(60):
            parts.append(f"block_{section}_{line} = allocate({line})\n")
        parts.append("```\n\n")
    return "".join(parts).encode("utf-8")


def _large_python() -> bytes:
    """Build a long model file with many functions and a huge literal.

    Returns:
        About 150 KB of Python, with one dict literal over 2000 characters.
    """
    parts: List[str] = ['"""Rotary embeddings of every layer."""\n\n']
    layer: int
    for layer in range(700):
        parts.append(
            f"def rotary_embedding_{layer}(positions: list) -> list:\n"
            f'    """Rotate the query and key vectors of layer {layer}."""\n'
            f"    return [p / 10000.0 ** ({layer} % 64) for p in positions]\n"
            "\n\n"
        )
    parts.append("SCALING_FACTORS = {\n")
    key: int
    for key in range(150):
        parts.append(f'    "layer_{key}": {key * 0.125},\n')
    parts.append("}\n")
    return "".join(parts).encode("utf-8")


def test_large_markdown_at_size_2000_matches_the_chunker(
    write_file: WriteFile,
    run_chunking: RunChunking,
    expected_chunks: ExpectedChunks,
) -> None:
    """acceptance MUST 2: a long page at the top max_chunk_size."""
    raw: bytes = _large_markdown()
    path: str = write_file("docs/design/engine_internals.md", raw)
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    assert result.new_index[path][1] == expected_chunks(path, raw, 2000)


def test_large_python_file_at_size_2000_matches_the_chunker(
    write_file: WriteFile,
    run_chunking: RunChunking,
    expected_chunks: ExpectedChunks,
) -> None:
    """acceptance MUST 2: a long model file at the top max_chunk_size."""
    raw: bytes = _large_python()
    path: str = write_file("vllm/model_executor/layers/rotary.py", raw)
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    assert result.new_index[path][1] == expected_chunks(path, raw, 2000)


def test_no_chunk_is_wider_than_2000_characters(
    write_file: WriteFile, run_chunking: RunChunking
) -> None:
    """prohibitions 2: no stored source spans more than 2000 characters."""
    markdown: str = write_file(
        "docs/design/engine_internals.md", _large_markdown()
    )
    python: str = write_file(
        "vllm/model_executor/layers/rotary.py", _large_python()
    )
    result: ChunkingOutput = run_chunking([markdown, python], {}, 2000)
    widths: List[int] = []
    entry: Tuple[str, List[Chunk]]
    for entry in result.new_index.values():
        chunk: Chunk
        for chunk in entry[1]:
            widths.append(
                chunk.source.last_character_index
                - chunk.source.first_character_index
            )
    assert widths != []
    assert max(widths) <= 2000
