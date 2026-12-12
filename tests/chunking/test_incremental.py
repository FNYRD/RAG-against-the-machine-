"""Tests of the incremental index of Chunking.chunking (block 4).

Project names used here (imported by the work agent): Chunk, Chunking,
ChunkInput, ChunkingOutput, MinimalSource.
"""

from pathlib import Path
from typing import Callable, Dict, List, Tuple
from src.indexing.chunking.chunking import Chunking
from src.shared.models import Chunk, ChunkInput, ChunkingOutput, MinimalSource

OldIndex = Dict[str, Tuple[str, List["Chunk"]]]
WriteFile = Callable[[str, bytes], str]
RunChunking = Callable[[List[str], OldIndex, int], "ChunkingOutput"]
ExpectedChunks = Callable[[str, bytes, int], List["Chunk"]]
HashOf = Callable[[bytes], str]

PAGE: str = "docs/design/paged_attention.md"
EDITED_PAGE: bytes = (
    b"# PagedAttention\n"
    b"\n"
    b"vLLM 0.10.1 stores the KV cache in blocks of 16 tokens.\n"
)


def _stale_chunks(path: str, raw: bytes) -> List["Chunk"]:
    """Build chunks the chunkers never make, to spot a copied entry.

    Args:
        path: The path the chunks point to.
        raw: The bytes of the file.

    Returns:
        One chunk over the title line, cut with max_chunk_size 16.
    """
    text: str = raw.decode("utf-8")
    source: MinimalSource = MinimalSource(
        file_path=path, first_character_index=0, last_character_index=16
    )
    chunk: Chunk = Chunk(
        id=f"{path}:0-16",
        text=text[0:16],
        source=source,
        max_chunk_size=16,
        header="belongs to: PagedAttention",
    )
    return [chunk]


def test_unchanged_file_keeps_exactly_the_old_chunks(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    hash_of: HashOf,
) -> None:
    """acceptance MUST 2 and descriptions 2: same hash copies old chunks."""
    raw: bytes = vllm_samples[PAGE]
    path: str = write_file(PAGE, raw)
    old_chunks: List[Chunk] = _stale_chunks(path, raw)
    old_index: OldIndex = {path: (hash_of(raw), old_chunks)}
    result: ChunkingOutput = run_chunking([path], old_index, 2000)
    assert result.new_index == {path: (hash_of(raw), old_chunks)}


def test_unchanged_file_is_not_in_new_added(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    hash_of: HashOf,
) -> None:
    """acceptance MUST 2: a path with the same hash is not in new_added."""
    raw: bytes = vllm_samples[PAGE]
    path: str = write_file(PAGE, raw)
    old_index: OldIndex = {path: (hash_of(raw), _stale_chunks(path, raw))}
    result: ChunkingOutput = run_chunking([path], old_index, 2000)
    assert result.new_added == {}


def test_changed_file_is_chunked_again(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    expected_chunks: ExpectedChunks,
    hash_of: HashOf,
) -> None:
    """acceptance MUST 2: a changed hash gives the chunks of the new text."""
    old_raw: bytes = vllm_samples[PAGE]
    path: str = write_file(PAGE, EDITED_PAGE)
    old_chunks: List[Chunk] = _stale_chunks(path, old_raw)
    old_index: OldIndex = {path: (hash_of(old_raw), old_chunks)}
    result: ChunkingOutput = run_chunking([path], old_index, 2000)
    expected: Tuple[str, List[Chunk]] = (
        hash_of(EDITED_PAGE),
        expected_chunks(path, EDITED_PAGE, 2000),
    )
    assert result.new_index[path] == expected


def test_changed_file_is_in_new_added(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    hash_of: HashOf,
) -> None:
    """acceptance MUST 2: a changed path is in new_added as in new_index."""
    old_raw: bytes = vllm_samples[PAGE]
    path: str = write_file(PAGE, EDITED_PAGE)
    old_chunks: List[Chunk] = _stale_chunks(path, old_raw)
    old_index: OldIndex = {path: (hash_of(old_raw), old_chunks)}
    result: ChunkingOutput = run_chunking([path], old_index, 2000)
    assert result.new_added == {path: result.new_index[path]}


def test_same_content_under_a_new_path_is_chunked_for_that_path(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    expected_chunks: ExpectedChunks,
    hash_of: HashOf,
) -> None:
    """acceptance MUST 2: the hash is compared only with the same path."""
    raw: bytes = vllm_samples[PAGE]
    old_path: str = write_file(PAGE, raw)
    copy_path: str = write_file("docs/design/paged_attention_copy.md", raw)
    old_chunks: List[Chunk] = _stale_chunks(old_path, raw)
    old_index: OldIndex = {old_path: (hash_of(raw), old_chunks)}
    paths: List[str] = [old_path, copy_path]
    result: ChunkingOutput = run_chunking(paths, old_index, 2000)
    expected: Tuple[str, List[Chunk]] = (
        hash_of(raw),
        expected_chunks(copy_path, raw, 2000),
    )
    assert result.new_added == {copy_path: expected}


def test_old_path_missing_from_paths_is_dropped(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    hash_of: HashOf,
) -> None:
    """acceptance MUST 5: an old path not in paths is in no index dict."""
    raw: bytes = vllm_samples[PAGE]
    removed: str = write_file(PAGE, raw)
    kept_raw: bytes = vllm_samples["requirements/cuda.txt"]
    kept: str = write_file("requirements/cuda.txt", kept_raw)
    old_chunks: List[Chunk] = _stale_chunks(removed, raw)
    old_index: OldIndex = {removed: (hash_of(raw), old_chunks)}
    result: ChunkingOutput = run_chunking([kept], old_index, 2000)
    assert removed not in result.new_index
    assert removed not in result.new_added


def test_old_path_now_empty_is_in_no_output(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    hash_of: HashOf,
) -> None:
    """acceptance MUST 3: a file emptied since the last index vanishes."""
    old_raw: bytes = vllm_samples[PAGE]
    path: str = write_file(PAGE, b"")
    old_chunks: List[Chunk] = _stale_chunks(path, old_raw)
    old_index: OldIndex = {path: (hash_of(old_raw), old_chunks)}
    result: ChunkingOutput = run_chunking([path], old_index, 2000)
    assert result == ({}, {}, {})


def test_old_path_now_deleted_is_only_in_logs(
    corpus_dir: Path,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    hash_of: HashOf,
) -> None:
    """acceptance MUST 4: a file deleted since the last index is not found."""
    old_raw: bytes = vllm_samples[PAGE]
    path: str = str(corpus_dir / PAGE)
    old_chunks: List[Chunk] = _stale_chunks(path, old_raw)
    old_index: OldIndex = {path: (hash_of(old_raw), old_chunks)}
    result: ChunkingOutput = run_chunking([path], old_index, 2000)
    assert result == ({}, {}, {path: "not found"})


def test_second_run_with_the_previous_index_adds_nothing(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
) -> None:
    """acceptance MUST 2 and descriptions 2: re-index with no change."""
    paths: List[str] = [
        write_file(relative_path, raw)
        for relative_path, raw in vllm_samples.items()
    ]
    first: ChunkingOutput = run_chunking(paths, {}, 300)
    second: ChunkingOutput = run_chunking(paths, first.new_index, 300)
    assert second == (first.new_index, {}, {})


def test_second_run_after_editing_one_file_adds_only_that_file(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
) -> None:
    """acceptance MUST 2 and descriptions 2: only the edited file is new."""
    paths: List[str] = [
        write_file(relative_path, raw)
        for relative_path, raw in vllm_samples.items()
    ]
    first: ChunkingOutput = run_chunking(paths, {}, 300)
    edited: str = write_file(PAGE, EDITED_PAGE)
    second: ChunkingOutput = run_chunking(paths, first.new_index, 300)
    assert list(second.new_added) == [edited]


def test_same_instance_keeps_no_state_between_calls(
    write_file: WriteFile, vllm_samples: Dict[str, bytes]
) -> None:
    """outputs: Chunking.chunking keeps no state from one call to the next."""
    first_path: str = write_file(PAGE, vllm_samples[PAGE])
    second_path: str = write_file(
        "requirements/cuda.txt", vllm_samples["requirements/cuda.txt"]
    )
    chunking: Chunking = Chunking()
    chunking.chunking(
        ChunkInput(paths=[first_path], old_index={}, max_chunk_size=2000)
    )
    second: ChunkingOutput = chunking.chunking(
        ChunkInput(paths=[second_path], old_index={}, max_chunk_size=2000)
    )
    assert list(second.new_index) == [second_path]
    assert list(second.new_added) == [second_path]
