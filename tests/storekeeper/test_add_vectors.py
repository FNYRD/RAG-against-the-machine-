"""Tests of StoreKeeper.add_vectors: checks and the atomic vectors.npy."""
import os
import shutil
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from storekeeper_kit import (
    ARG_UTILS_PATH,
    DIMENSION,
    README_PATH,
    ChunkIndex,
    VectorIndex,
    add,
    base_corpus,
    build_chunks,
    build_vectors,
    load,
    raise_on_replace_to,
    save,
    settings,
    vectors_equal,
)

# Project imports: added by the work agent.
from src.shared.models import (AddVectorsInput, AddVectorsOutput,
                               LoadVersionOutput)
from src.store.storekeeper import StoreKeeper


def lexical_version(processed_dir: Path, size: int = 120) -> ChunkIndex:
    """Save the base corpus (lexical data only) and return its chunks."""
    chunks: ChunkIndex = build_chunks(base_corpus(), size)
    save(StoreKeeper(), processed_dir, chunks, settings(size))
    return chunks


def test_returns_add_vectors_output_with_version(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.add_vectors returns AddVectorsOutput."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    output: "AddVectorsOutput" = add(store, processed_dir, "v1_120",
                                     build_vectors(chunks))
    assert isinstance(output, AddVectorsOutput)
    assert output.version == "v1_120"


def test_makes_vectors_file_visible_without_temp_file(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 4: vectors.npy visible, vectors.npy.tmp gone."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    add(store, processed_dir, "v1_120", build_vectors(chunks))
    names: set = {entry.name for entry in
                  (processed_dir / "v1_120").iterdir()}
    assert names == {"chunks.json", "bm25.json", "settings.json",
                     "vectors.npy"}


def test_vectors_file_is_moved_with_os_replace(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST 4: one os.replace makes vectors.npy visible."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    raise_on_replace_to(monkeypatch, "vectors.npy",
                        OSError(28, "No space left on device"))
    with pytest.raises(OSError):
        add(store, processed_dir, "v1_120", build_vectors(chunks))
    assert not (processed_dir / "v1_120" / "vectors.npy").exists()


def test_keyboard_interrupt_leaves_version_lexical_only(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """constraints 11: kill on the background process, no partial vectors."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    raise_on_replace_to(monkeypatch, "vectors.npy", KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        add(store, processed_dir, "v1_120", build_vectors(chunks))
    monkeypatch.undo()
    output: "LoadVersionOutput" = load(StoreKeeper(), processed_dir)
    assert (output.data.vectors, output.failure) == (None, None)


def test_missing_version_raises_file_not_found(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 4: a version that does not exist."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    with pytest.raises(FileNotFoundError):
        add(store, processed_dir, "v1_80", build_vectors(chunks))
    assert not (processed_dir / "v1_80").exists()


def test_version_deleted_by_new_generation_raises_file_not_found(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """spec point 4.1 case 17: the background process of an old run
    arrives after index already replaced its generation.
    """
    chunks: ChunkIndex = lexical_version(processed_dir)
    corpus: Dict[str, str] = base_corpus()
    corpus[README_PATH] += "\nNew release.\n"
    save(store, processed_dir, build_chunks(corpus, 120), settings(120))
    with pytest.raises(FileNotFoundError):
        add(store, processed_dir, "v1_120", build_vectors(chunks))
    assert not (processed_dir / "v2_120" / "vectors.npy").exists()


def test_writing_folder_name_raises_file_not_found(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.add_vectors (name that is not v<n>_<n>)."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    shutil.copytree(processed_dir / "v1_120", processed_dir / "v_writing")
    with pytest.raises(FileNotFoundError):
        add(store, processed_dir, "v_writing", build_vectors(chunks))
    assert not (processed_dir / "v_writing" / "vectors.npy").exists()


def test_version_outside_processed_folder_raises_file_not_found(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """prohibitions 3 / MUST NOT 3: never writes outside the folder."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    outside: Path = processed_dir.parent / "v1_120"
    shutil.copytree(processed_dir / "v1_120", outside)
    with pytest.raises(FileNotFoundError):
        add(store, processed_dir, "../v1_120", build_vectors(chunks))
    assert not (outside / "vectors.npy").exists()


def test_missing_chunk_vector_raises_value_error(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 4: one chunk id without its matrix."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    vectors: VectorIndex = build_vectors(chunks)
    first_id: str = chunks[README_PATH][1][0].id
    del vectors[README_PATH][1][first_id]
    with pytest.raises(ValueError):
        add(store, processed_dir, "v1_120", vectors)
    assert not (processed_dir / "v1_120" / "vectors.npy").exists()


def test_missing_file_entry_raises_value_error(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 4: a whole file of the version without vectors."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    vectors: VectorIndex = build_vectors(chunks)
    del vectors[ARG_UTILS_PATH]
    with pytest.raises(ValueError):
        add(store, processed_dir, "v1_120", vectors)
    assert not (processed_dir / "v1_120" / "vectors.npy").exists()


def test_extra_chunk_vector_raises_value_error(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.add_vectors (ids not exactly the version's)."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    vectors: VectorIndex = build_vectors(chunks)
    extra: NDArray[np.float32] = np.ones((1, DIMENSION), dtype=np.float32)
    vectors[README_PATH][1][f"{README_PATH}:0-1"] = extra
    with pytest.raises(ValueError):
        add(store, processed_dir, "v1_120", vectors)
    assert not (processed_dir / "v1_120" / "vectors.npy").exists()


def test_vectors_of_another_chunk_size_raise_value_error(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 4: vectors of v1_80 never land in v1_120."""
    lexical_version(processed_dir, 120)
    other_chunks: ChunkIndex = lexical_version(processed_dir, 80)
    with pytest.raises(ValueError):
        add(store, processed_dir, "v1_120", build_vectors(other_chunks))
    assert not (processed_dir / "v1_120" / "vectors.npy").exists()


def test_failed_add_keeps_previous_vectors(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 4: vectors.npy is not written on a ValueError."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    vectors: VectorIndex = build_vectors(chunks)
    add(store, processed_dir, "v1_120", vectors)
    broken: VectorIndex = build_vectors(chunks, rows=2)
    del broken[ARG_UTILS_PATH]
    with pytest.raises(ValueError):
        add(store, processed_dir, "v1_120", broken)
    loaded: VectorIndex = load(StoreKeeper(), processed_dir).data.vectors
    assert vectors_equal(vectors, loaded)


def test_second_add_replaces_vectors(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 4: a rerun of the background process replaces them."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    add(store, processed_dir, "v1_120", build_vectors(chunks))
    windows: VectorIndex = build_vectors(chunks, rows=2)
    add(store, processed_dir, "v1_120", windows)
    loaded: VectorIndex = load(StoreKeeper(), processed_dir).data.vectors
    assert vectors_equal(windows, loaded)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
def test_read_only_version_folder_raises_os_error(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.add_vectors (disk cannot be written)."""
    chunks: ChunkIndex = lexical_version(processed_dir)
    version_dir: Path = processed_dir / "v1_120"
    version_dir.chmod(0o555)
    try:
        with pytest.raises(OSError):
            add(store, processed_dir, "v1_120", build_vectors(chunks))
        assert not (version_dir / "vectors.npy").exists()
    finally:
        version_dir.chmod(0o755)


def test_reactivated_version_keeps_its_vectors(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (a): reactivating writes nothing, vectors stay."""
    chunks: ChunkIndex = lexical_version(processed_dir, 120)
    vectors: VectorIndex = build_vectors(chunks)
    add(store, processed_dir, "v1_120", vectors)
    lexical_version(processed_dir, 80)
    lexical_version(processed_dir, 120)
    output: "LoadVersionOutput" = load(StoreKeeper(), processed_dir)
    assert output.data.version == "v1_120"
    assert vectors_equal(vectors, output.data.vectors)


def test_version_with_new_settings_starts_without_vectors(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """spec point 4.1 case 17: a new version is saved lexical only."""
    chunks: ChunkIndex = lexical_version(processed_dir, 120)
    add(store, processed_dir, "v1_120", build_vectors(chunks))
    lexical_version(processed_dir, 80)
    output: "LoadVersionOutput" = load(StoreKeeper(), processed_dir)
    assert (output.data.version, output.data.vectors) == ("v1_80", None)


def test_add_vectors_input_rejects_float64_matrix(
        processed_dir: Path) -> None:
    """acceptance MUST 4: a wrong matrix raises ValidationError."""
    vectors: VectorIndex = build_vectors(build_chunks(base_corpus(), 120))
    first_id: str = next(iter(vectors[README_PATH][1]))
    vectors[README_PATH][1][first_id] = np.zeros((1, DIMENSION))
    with pytest.raises(ValidationError):
        AddVectorsInput(processed_dir=str(processed_dir), version="v1_120",
                        vectors=vectors)


@pytest.mark.parametrize("shape", [(0, DIMENSION), (1, DIMENSION - 1),
                                   (DIMENSION,), (1, 1, DIMENSION)])
def test_add_vectors_input_rejects_wrong_shape(
        processed_dir: Path, shape: tuple) -> None:
    """acceptance MUST 4: shape must be (rows >= 1, 384)."""
    vectors: VectorIndex = build_vectors(build_chunks(base_corpus(), 120))
    first_id: str = next(iter(vectors[README_PATH][1]))
    vectors[README_PATH][1][first_id] = np.zeros(shape, dtype=np.float32)
    with pytest.raises(ValidationError):
        AddVectorsInput(processed_dir=str(processed_dir), version="v1_120",
                        vectors=vectors)


def test_add_vectors_input_rejects_list_of_floats(
        processed_dir: Path) -> None:
    """outputs: AddVectorsInput (strict, no conversion to an array)."""
    vectors: VectorIndex = build_vectors(build_chunks(base_corpus(), 120))
    first_id: str = next(iter(vectors[README_PATH][1]))
    matrix: NDArray[np.float32] = vectors[README_PATH][1][first_id]
    loose: Any = vectors
    loose[README_PATH][1][first_id] = matrix.tolist()
    with pytest.raises(ValidationError):
        AddVectorsInput(processed_dir=str(processed_dir), version="v1_120",
                        vectors=vectors)


def test_add_vectors_input_requires_version(processed_dir: Path) -> None:
    """outputs: AddVectorsInput (missing field raises ValidationError)."""
    vectors: VectorIndex = build_vectors(build_chunks(base_corpus(), 120))
    with pytest.raises(ValidationError):
        AddVectorsInput(processed_dir=str(processed_dir), vectors=vectors)
