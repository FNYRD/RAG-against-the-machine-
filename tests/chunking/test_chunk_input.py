"""Tests of ChunkInput, the only input of Chunking.chunking (block 4).

Project names used here (imported by the work agent): ChunkInput.
"""

from pathlib import Path
from typing import Any, List, Tuple

import pytest
from pydantic import ValidationError
from src.shared.models import ChunkInput


def test_accepts_a_path_that_does_not_exist(corpus_dir: Path) -> None:
    """acceptance MUST 1: a missing path never raises ValidationError."""
    missing: str = str(corpus_dir / "docs" / "deleted_page.md")
    data: ChunkInput = ChunkInput(
        paths=[missing], old_index={}, max_chunk_size=2000
    )
    assert data.paths == [missing]


def test_accepts_a_folder_path(corpus_dir: Path) -> None:
    """acceptance MUST 1: a folder path never raises ValidationError."""
    folder: Path = corpus_dir / "vllm" / "engine"
    folder.mkdir(parents=True)
    data: ChunkInput = ChunkInput(
        paths=[str(folder)], old_index={}, max_chunk_size=2000
    )
    assert data.paths == [str(folder)]


@pytest.mark.parametrize("size", [1, 2000])
def test_accepts_max_chunk_size_at_each_limit(size: int) -> None:
    """acceptance MUST 1: max_chunk_size 1 and 2000 are inside the range."""
    data: ChunkInput = ChunkInput(paths=[], old_index={}, max_chunk_size=size)
    assert data.max_chunk_size == size


@pytest.mark.parametrize("size", [0, 2001, -1, 3000])
def test_rejects_max_chunk_size_out_of_range(size: int) -> None:
    """acceptance MUST 1 and prohibitions 2: sizes outside 1..2000 fail."""
    with pytest.raises(ValidationError):
        ChunkInput(paths=[], old_index={}, max_chunk_size=size)


@pytest.mark.parametrize("size", ["500", 500.0, True, None])
def test_rejects_max_chunk_size_of_another_type(size: Any) -> None:
    """acceptance MUST 1: a str, a float or a bool is not converted."""
    with pytest.raises(ValidationError):
        ChunkInput(paths=[], old_index={}, max_chunk_size=size)


def test_rejects_paths_as_a_single_string(corpus_dir: Path) -> None:
    """acceptance MUST 1: one path string instead of a list fails."""
    single: str = str(corpus_dir / "README.md")
    with pytest.raises(ValidationError):
        ChunkInput(paths=single, old_index={}, max_chunk_size=2000)


def test_rejects_paths_as_a_tuple(corpus_dir: Path) -> None:
    """acceptance MUST 1: a tuple of paths is not converted to a list."""
    paths: Tuple[str, ...] = (str(corpus_dir / "README.md"),)
    with pytest.raises(ValidationError):
        ChunkInput(paths=paths, old_index={}, max_chunk_size=2000)


def test_rejects_pathlib_paths_in_the_list(corpus_dir: Path) -> None:
    """acceptance MUST 1: Path objects of a folder walk are not converted."""
    paths: List[Path] = [corpus_dir / "README.md"]
    with pytest.raises(ValidationError):
        ChunkInput(paths=paths, old_index={}, max_chunk_size=2000)


def test_rejects_old_index_none() -> None:
    """acceptance MUST 1: no previous index must be {}, never None."""
    with pytest.raises(ValidationError):
        ChunkInput(paths=[], old_index=None, max_chunk_size=2000)


def test_rejects_old_index_entry_as_a_list(corpus_dir: Path) -> None:
    """acceptance MUST 1: a [hash, chunks] list is not converted to a tuple."""
    path: str = str(corpus_dir / "README.md")
    old_hash: str = "0" * 64
    with pytest.raises(ValidationError):
        ChunkInput(
            paths=[path], old_index={path: [old_hash, []]}, max_chunk_size=2000
        )
