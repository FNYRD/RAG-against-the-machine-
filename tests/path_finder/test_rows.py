"""Tests of the constraints, prohibitions and descriptions of block 2."""

import os
import typing
from pathlib import Path
from typing import Callable, List

import pytest
from pydantic import BaseModel

from src.indexing.path_finder import find_paths
from src.shared.defaults import DEFAULT_RAW_DIR, INDEXED_EXTENSIONS
from src.shared.models import FindPathsInput

MakeFiles = Callable[..., None]
Lock = Callable[[str], Path]

VLLM = "data/raw/vllm-0.10.1"


def open_fd_count() -> int:
    """Count the file descriptors open in this process."""
    return len(os.listdir("/dev/fd"))


def run_paths(raw_dir: str) -> List[str]:
    """Return only the paths list of find_paths."""
    return find_paths(FindPathsInput(raw_dir=raw_dir))[0]


def test_find_paths_is_fully_type_hinted() -> None:
    """Constraints 2 (type hints on parameters and returns)."""
    hints = typing.get_type_hints(find_paths)
    returned = hints["return"]
    parts = typing.get_args(returned)
    assert (
        hints["data"] is FindPathsInput
        and typing.get_origin(returned) is tuple
        and [typing.get_origin(part) for part in parts] == [list, list]
        and [typing.get_args(part) for part in parts] == [(str,), (str,)]
    )


def test_find_paths_has_docstring() -> None:
    """Constraints 2 (PEP 257 docstrings)."""
    doc = find_paths.__doc__
    assert doc is not None and doc.strip() != ""


def test_input_model_has_docstring() -> None:
    """Constraints 2 (PEP 257 docstrings)."""
    doc = FindPathsInput.__doc__
    assert doc is not None and doc.strip() != ""


def test_input_model_is_pydantic_model_with_str_field() -> None:
    """Constraints 5 (data exchanged between stages are pydantic models)."""
    assert (
        issubclass(FindPathsInput, BaseModel)
        and FindPathsInput.model_fields["raw_dir"].annotation is str
    )


def test_indexed_extensions_are_the_three_chunker_types() -> None:
    """Constraints 10 (exactly .py, .md and .txt); INDEXED_EXTENSIONS."""
    assert isinstance(INDEXED_EXTENSIONS, tuple)
    assert INDEXED_EXTENSIONS == (".py", ".md", ".txt")


def test_every_indexed_extension_is_found(make_files: MakeFiles) -> None:
    """Constraints 10 (one file of each registry type is found)."""
    files = [f"{VLLM}/file{ext}" for ext in INDEXED_EXTENSIONS]
    make_files(files)
    assert run_paths("data/raw") == sorted(files)


def test_default_raw_dir_walks_only_raw_folder(make_files: MakeFiles) -> None:
    """Constraints 14 (default data/raw next to the other data folders)."""
    make_files([
        f"{VLLM}/docs/features/lora.md",
        "data/processed/v1/chunks.txt",
        "data/datasets/UnansweredQuestions/dataset_docs_public.md",
        "data/output/search_results/notes.txt",
    ])
    assert run_paths(DEFAULT_RAW_DIR) == [f"{VLLM}/docs/features/lora.md"]


def test_leaves_no_open_descriptor(make_files: MakeFiles, lock: Lock) -> None:
    """Constraints 16 (no resource leaks), on success and on failure."""
    make_files([
        f"{VLLM}/README.md",
        f"{VLLM}/locked/x.md",
        "data/empty/setup.cfg",
    ])
    lock(f"{VLLM}/locked")
    find_paths(FindPathsInput(raw_dir="data/raw"))
    before = open_fd_count()
    for _ in range(50):
        find_paths(FindPathsInput(raw_dir="data/raw"))
        with pytest.raises(FileNotFoundError):
            find_paths(FindPathsInput(raw_dir="data/empty"))
    assert open_fd_count() == before


def test_walks_raw_dir_given_instead_of_default(
    make_files: MakeFiles,
) -> None:
    """Prohibitions 3 (no hard-coded path: the given folder is used)."""
    make_files([
        "data/raw/docs/lora.md",
        "evaluator/vllm/docs/quantization.md",
    ])
    assert run_paths("evaluator/vllm") == [
        "evaluator/vllm/docs/quantization.md"
    ]


def test_missing_given_folder_raises_even_if_default_exists(
    make_files: MakeFiles,
) -> None:
    """Prohibitions 3 (data/raw never replaces the given folder)."""
    make_files(["data/raw/docs/lora.md"])
    with pytest.raises(FileNotFoundError):
        find_paths(FindPathsInput(raw_dir="evaluator/vllm"))


def test_raw_dir_under_locked_parent_raises_file_not_found(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Prohibitions 5 (a documented error, never a raw PermissionError)."""
    make_files(["data/locked/raw/docs/lora.md"])
    lock("data/locked")
    with pytest.raises(FileNotFoundError) as excinfo:
        find_paths(FindPathsInput(raw_dir="data/locked/raw"))
    assert str(excinfo.value).startswith(
        "data/locked/raw not found or empty"
    )


def test_file_inside_raw_path_raises_file_not_found(
    make_files: MakeFiles,
) -> None:
    """Prohibitions 5 (a file used as a folder: no NotADirectoryError)."""
    make_files([f"{VLLM}/README.md"])
    raw_dir = f"{VLLM}/README.md/docs"
    with pytest.raises(FileNotFoundError) as excinfo:
        find_paths(FindPathsInput(raw_dir=raw_dir))
    assert str(excinfo.value) == f"{raw_dir} not found or empty"


def test_odd_file_names_are_listed_and_sorted(make_files: MakeFiles) -> None:
    """Descriptions 3 (odd inputs: spaces, commas, accents)."""
    odd = [
        f"{VLLM}/docs/getting started.md",
        f"{VLLM}/docs/guía rápida.md",
        f"{VLLM}/docs/-flags.txt",
        f"{VLLM}/docs/a,b.py",
        f"{VLLM}/docs/(draft) notes.md",
        f"{VLLM}/my docs/lora.md",
    ]
    make_files(odd)
    assert run_paths("data/raw") == sorted(odd)
