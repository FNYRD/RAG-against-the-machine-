"""Tests of what Chunking.chunking delivers for new files (block 4).

Project names used here (imported by the work agent): Chunk, ChunkingOutput.
"""

import hashlib
import re
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import pytest
from src.shared.models import Chunk, ChunkingOutput

OldIndex = Dict[str, Tuple[str, List["Chunk"]]]
WriteFile = Callable[[str, bytes], str]
RunChunking = Callable[[List[str], OldIndex, int], "ChunkingOutput"]
ExpectedChunks = Callable[[str, bytes, int], List["Chunk"]]
HashOf = Callable[[bytes], str]

HEX_64: "re.Pattern[str]" = re.compile(r"[0-9a-f]{64}")
SAMPLE_PATHS: List[str] = [
    "vllm/sampling_params.py",
    "docs/design/paged_attention.md",
    "requirements/cuda.txt",
    "CMakeLists.txt",
]


def test_returns_a_chunking_output(run_chunking: RunChunking) -> None:
    """outputs: Chunking.chunking returns a ChunkingOutput."""
    result: ChunkingOutput = run_chunking([], {}, 2000)
    assert isinstance(result, ChunkingOutput)


def test_output_fields_are_new_index_new_added_and_logs(
    run_chunking: RunChunking,
) -> None:
    """outputs: ChunkingOutput is a NamedTuple of its three fields."""
    result: ChunkingOutput = run_chunking([], {}, 2000)
    assert isinstance(result, tuple)
    assert result._fields == ("new_index", "new_added", "logs")


def test_empty_path_list_gives_three_empty_dicts(
    run_chunking: RunChunking,
) -> None:
    """outputs: Chunking.chunking with no paths gives empty dicts."""
    result: ChunkingOutput = run_chunking([], {}, 2000)
    assert result == ({}, {}, {})


def test_hash_is_the_content_hash_of_the_file_bytes(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    hash_of: HashOf,
) -> None:
    """acceptance MUST 2: the stored hash is content_hash of the raw bytes."""
    raw: bytes = vllm_samples["docs/design/paged_attention.md"]
    path: str = write_file("docs/design/paged_attention.md", raw)
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    assert result.new_index[path][0] == hash_of(raw)


def test_hash_is_64_lowercase_hex_sha256(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
) -> None:
    """acceptance MUST 2 and constraints 11: sha256 in 64 lowercase hex."""
    raw: bytes = vllm_samples["vllm/sampling_params.py"]
    path: str = write_file("vllm/sampling_params.py", raw)
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    stored: str = result.new_index[path][0]
    assert HEX_64.fullmatch(stored) is not None
    assert stored == hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("relative_path", SAMPLE_PATHS)
def test_new_file_gets_the_chunks_of_the_chunker_machine(
    relative_path: str,
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    expected_chunks: ExpectedChunks,
    hash_of: HashOf,
) -> None:
    """acceptance MUST 2 and constraints 10: new files go to the registry."""
    raw: bytes = vllm_samples[relative_path]
    path: str = write_file(relative_path, raw)
    result: ChunkingOutput = run_chunking([path], {}, 120)
    expected: Tuple[str, List[Chunk]] = (
        hash_of(raw),
        expected_chunks(path, raw, 120),
    )
    assert result.new_index[path] == expected


@pytest.mark.parametrize("relative_path", SAMPLE_PATHS)
def test_new_file_is_in_new_added_with_the_same_value(
    relative_path: str,
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
) -> None:
    """acceptance MUST 2: a new path is in new_added as in new_index."""
    path: str = write_file(relative_path, vllm_samples[relative_path])
    result: ChunkingOutput = run_chunking([path], {}, 120)
    assert result.new_added == {path: result.new_index[path]}


def test_indexes_py_md_and_txt_in_one_call(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
) -> None:
    """descriptions 1: one index call takes .py, .md and .txt files."""
    paths: List[str] = [
        write_file(relative_path, vllm_samples[relative_path])
        for relative_path in SAMPLE_PATHS
    ]
    result: ChunkingOutput = run_chunking(paths, {}, 2000)
    assert sorted(result.new_index) == sorted(paths)
    assert result.logs == {}


def test_whitespace_only_file_is_indexed_with_no_chunks(
    write_file: WriteFile, run_chunking: RunChunking, hash_of: HashOf
) -> None:
    """acceptance MUST 2 and 3: a blank file is indexed with chunks []."""
    raw: bytes = b"\n\n    \n\t\n"
    path: str = write_file("vllm/model_executor/__init__.py", raw)
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    assert result.new_index == {path: (hash_of(raw), [])}


def test_max_chunk_size_one_matches_the_chunker(
    write_file: WriteFile,
    run_chunking: RunChunking,
    expected_chunks: ExpectedChunks,
) -> None:
    """acceptance MUST 2: the lowest max_chunk_size reaches the chunkers."""
    raw: bytes = b"Use --max-model-len 4096.\n"
    path: str = write_file("docs/serving/flags.txt", raw)
    result: ChunkingOutput = run_chunking([path], {}, 1)
    assert result.new_index[path][1] == expected_chunks(path, raw, 1)


def test_relative_path_is_kept_as_given_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    expected_chunks: ExpectedChunks,
) -> None:
    """prohibitions 3: a relative CLI path is used as given, not rebuilt."""
    raw: bytes = vllm_samples["docs/design/paged_attention.md"]
    write_file("docs/design/paged_attention.md", raw)
    monkeypatch.chdir(tmp_path)
    relative: str = "vllm-0.10.1/docs/design/paged_attention.md"
    result: ChunkingOutput = run_chunking([relative], {}, 2000)
    assert list(result.new_index) == [relative]
    chunks: List[Chunk] = expected_chunks(relative, raw, 2000)
    assert result.new_index[relative][1] == chunks
