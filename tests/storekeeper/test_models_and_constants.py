"""Tests of the store input models and the store constants."""
import pickle
import re
from pathlib import Path
from typing import Any, Tuple

import pytest
from pydantic import ValidationError

from storekeeper_kit import (
    ChunkIndex,
    base_corpus,
    build_bm25,
    build_chunks,
    settings,
)

# Project imports: added by the work agent.
from src.shared import defaults
from src.shared.models import (ActiveVersionInput, LoadVersionInput,
                               SaveVersionInput)


def test_save_version_input_rejects_bm25_as_dict(tmp_path: Path) -> None:
    """outputs: SaveVersionInput (bm25 dict raises ValidationError)."""
    chunks: ChunkIndex = build_chunks(base_corpus(), 120)
    with pytest.raises(ValidationError):
        SaveVersionInput(processed_dir=str(tmp_path), chunks=chunks,
                         bm25=build_bm25(chunks)._asdict(),
                         settings=settings(120))


def test_save_version_input_rejects_bm25_as_plain_tuple(
        tmp_path: Path) -> None:
    """outputs: SaveVersionInput (plain tuple raises ValidationError)."""
    chunks: ChunkIndex = build_chunks(base_corpus(), 120)
    with pytest.raises(ValidationError):
        SaveVersionInput(processed_dir=str(tmp_path), chunks=chunks,
                         bm25=tuple(build_bm25(chunks)),
                         settings=settings(120))


def test_save_version_input_rejects_path_object(tmp_path: Path) -> None:
    """constraints 5: strict model, a Path is not converted to str."""
    chunks: ChunkIndex = build_chunks(base_corpus(), 120)
    with pytest.raises(ValidationError):
        SaveVersionInput(processed_dir=tmp_path, chunks=chunks,
                         bm25=build_bm25(chunks), settings=settings(120))


def test_save_version_input_requires_settings(tmp_path: Path) -> None:
    """outputs: SaveVersionInput (missing field raises ValidationError)."""
    chunks: ChunkIndex = build_chunks(base_corpus(), 120)
    with pytest.raises(ValidationError):
        SaveVersionInput(processed_dir=str(tmp_path), chunks=chunks,
                         bm25=build_bm25(chunks))


@pytest.mark.parametrize("value", [None, Path("data/processed"),
                                   b"data/processed"])
def test_load_version_input_rejects_non_str_folder(value: Any) -> None:
    """outputs: LoadVersionInput (processed_dir: str, strict)."""
    with pytest.raises(ValidationError):
        LoadVersionInput(processed_dir=value)


def test_load_version_input_has_no_default_folder() -> None:
    """outputs: LoadVersionInput (required, no default, pending 93)."""
    with pytest.raises(ValidationError):
        LoadVersionInput()


@pytest.mark.parametrize("value", [None, Path("data/processed"),
                                   b"data/processed"])
def test_active_version_input_rejects_non_str_folder(value: Any) -> None:
    """outputs: ActiveVersionInput (processed_dir: str, strict)."""
    with pytest.raises(ValidationError):
        ActiveVersionInput(processed_dir=value)


def test_active_version_input_has_no_default_folder() -> None:
    """outputs: ActiveVersionInput (required, no default, pending 93)."""
    with pytest.raises(ValidationError):
        ActiveVersionInput()


@pytest.mark.parametrize("constant_and_value", [
    ("POINTER_FILE", "ACTIVE"),
    ("POINTER_TEMP_FILE", "ACTIVE.tmp"),
    ("WRITING_DIR", "v_writing"),
    ("CHUNKS_FILE", "chunks.json"),
    ("BM25_FILE", "bm25.json"),
    ("SETTINGS_FILE", "settings.json"),
    ("VECTORS_FILE", "vectors.npy"),
    ("VECTORS_TEMP_FILE", "vectors.npy.tmp"),
])
def test_store_file_name_constant(
        constant_and_value: Tuple[str, str]) -> None:
    """outputs: constants of src.shared.defaults (store file names)."""
    name: str
    value: str
    name, value = constant_and_value
    assert getattr(defaults, name) == value


@pytest.mark.parametrize("folder", ["v1_120", "v11_2000", "v2_1"])
def test_version_name_matches_final_names(folder: str) -> None:
    """outputs: VERSION_NAME (regex v(\\d+)_(\\d+))."""
    match: Any = re.fullmatch(defaults.VERSION_NAME, folder)
    assert match is not None
    assert "v" + match.group(1) + "_" + match.group(2) == folder


@pytest.mark.parametrize("folder", ["v_writing", "ACTIVE", "v1_", "v_120"])
def test_version_name_rejects_other_names(folder: str) -> None:
    """outputs: VERSION_NAME (a name that is not v<n>_<n>)."""
    assert re.fullmatch(defaults.VERSION_NAME, folder) is None


def test_store_read_errors_cover_damaged_files() -> None:
    """outputs: STORE_READ_ERRORS (missing or damaged version file)."""
    assert set(defaults.STORE_READ_ERRORS) == {
        OSError, ValueError, KeyError, TypeError, AttributeError,
        IndexError, EOFError, pickle.UnpicklingError}
