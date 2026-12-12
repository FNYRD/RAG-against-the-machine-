"""Tests of what the store must never do: imports, paths, output, leaks."""
import ast
import gc
import inspect
import os
import sys
import warnings
from pathlib import Path
from typing import Callable, ContextManager, Dict, List, Set

import pytest

from storekeeper_kit import (
    README_PATH,
    ChunkIndex,
    add,
    base_corpus,
    build_chunks,
    build_vectors,
    drop_one_bm25_length,
    load,
    save,
    settings,
)

# Project imports: added by the work agent.
from src.shared.models import ActiveVersionInput, LoadVersionOutput
from src.store.storekeeper import StoreKeeper

ALLOWED_THIRD_PARTY: Set[str] = {"numpy", "pydantic"}


def full_flow(processed_dir: Path) -> None:
    """Run every operation of the store, the failing ones included.

    index (v1_120), background embeddings, API load, index with a new
    size (v1_80), reindex of the same settings, wrong vectors, a changed
    corpus (v2_120) whose verification fails, a damaged version, and
    the changed corpus indexed again.
    """
    store: "StoreKeeper" = StoreKeeper()
    chunks: ChunkIndex = build_chunks(base_corpus(), 120)
    save(store, processed_dir, chunks, settings(120))
    add(StoreKeeper(), processed_dir, "v1_120", build_vectors(chunks))
    load(store, processed_dir)
    save(store, processed_dir, build_chunks(base_corpus(), 80), settings(80))
    save(store, processed_dir, build_chunks(base_corpus(), 80), settings(80))
    load(store, processed_dir)
    store.active_version(ActiveVersionInput(processed_dir=str(processed_dir)))
    with pytest.raises(ValueError):
        add(store, processed_dir, "v1_80", build_vectors(chunks))
    with pytest.raises(FileNotFoundError):
        add(store, processed_dir, "v3_120", build_vectors(chunks))
    corpus: Dict[str, str] = base_corpus()
    corpus[README_PATH] += "\nNew release.\n"
    with pytest.MonkeyPatch.context() as patch:
        drop_one_bm25_length(patch)
        with pytest.raises(RuntimeError):
            save(store, processed_dir, build_chunks(corpus, 120),
                 settings(120))
    (processed_dir / "v1_80" / "bm25.json").write_text("{", "utf-8")
    load(StoreKeeper(), processed_dir)
    save(store, processed_dir, build_chunks(corpus, 120), settings(120))
    load(store, processed_dir)


def test_imports_only_standard_library_numpy_pydantic_and_shared() -> None:
    """acceptance MUST NOT 2: no block other than block 1 shared."""
    source: str = inspect.getsource(sys.modules[StoreKeeper.__module__])
    roots: Set[str] = set()
    node: ast.AST
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            roots.add(node.module or "")
        elif isinstance(node, ast.ImportFrom):
            roots.add("." * node.level + (node.module or ""))
    forbidden: List[str] = sorted(
        name for name in roots
        if name.split(".")[0] not in sys.stdlib_module_names
        and name.split(".")[0] not in ALLOWED_THIRD_PARTY
        and name != "src.shared" and not name.startswith("src.shared.")
    )
    assert forbidden == []


def test_full_flow_uses_only_the_processed_folder(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        record_paths: Callable[[], ContextManager[List[str]]]) -> None:
    """acceptance MUST NOT 3 / prohibitions 3: no path outside it."""
    processed_dir: Path = tmp_path / "evaluator" / "my_index"
    processed_dir.parent.mkdir()
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    with record_paths() as touched_paths:
        full_flow(processed_dir)
    allowed: str = os.path.realpath(processed_dir)
    outside: List[str] = sorted(
        path for path in touched_paths
        if path != allowed and not path.startswith(allowed + os.sep))
    assert outside == []


def test_full_flow_prints_nothing(
        processed_dir: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """acceptance MUST NOT 4: nothing on stdout or stderr, failures too."""
    full_flow(processed_dir)
    captured: "pytest.CaptureResult[str]" = capfd.readouterr()
    assert (captured.out, captured.err) == ("", "")


def test_full_flow_leaves_no_file_open(processed_dir: Path) -> None:
    """constraints 16: files opened with context managers, no leaks."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        full_flow(processed_dir)
        gc.collect()
    leaks: List[str] = [str(warning.message) for warning in caught
                        if issubclass(warning.category, ResourceWarning)]
    assert leaks == []


def test_load_never_raises_on_any_damaged_file(
        processed_dir: Path) -> None:
    """acceptance MUST NOT 4 / prohibitions 5: no traceback on load."""
    chunks: ChunkIndex = build_chunks(base_corpus(), 120)
    save(StoreKeeper(), processed_dir, chunks, settings(120))
    add(StoreKeeper(), processed_dir, "v1_120", build_vectors(chunks))
    failures: List[str] = []
    name: str
    for name in ("chunks.json", "bm25.json", "settings.json",
                 "vectors.npy"):
        target: Path = processed_dir / "v1_120" / name
        good: bytes = target.read_bytes()
        target.write_bytes(b"\x00\xff" + good[:7])
        output: "LoadVersionOutput" = load(StoreKeeper(), processed_dir)
        target.write_bytes(good)
        if output.data is not None or not output.failure:
            failures.append(name)
    assert failures == []
