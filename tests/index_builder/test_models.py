"""Tests of the input and output models of block 8 index builder.

Project imports (IndexInput, BackgroundInput, EmbedVersionInput,
EmbedVersionOutput, IndexOutput) are added by the work agent.
"""
from pathlib import Path
from typing import Dict, Tuple

import pytest
from pydantic import ValidationError

from src.shared.models import (
    BackgroundInput,
    EmbedVersionInput,
    EmbedVersionOutput,
    IndexInput,
    IndexOutput,
)

VALID_INDEX: Dict[str, object] = {
    "raw_dir": "data/raw",
    "max_chunk_size": 2000,
    "processed_dir": "data/processed",
    "log_dir": "logs",
}
RANGE_TEXT: str = "max_chunk_size must be between 1 and 2000"


def index_data(field: str, value: object) -> Dict[str, object]:
    """Return the valid CLI values with one field replaced."""
    data: Dict[str, object] = dict(VALID_INDEX)
    data[field] = value
    return data


def test_index_input_keeps_resolved_cli_values() -> None:
    """outputs: IndexInput, the four values are kept as given."""
    data: IndexInput = IndexInput.model_validate(VALID_INDEX)
    assert (
        data.raw_dir,
        data.max_chunk_size,
        data.processed_dir,
        data.log_dir,
    ) == ("data/raw", 2000, "data/processed", "logs")


@pytest.mark.parametrize(
    "field, value",
    [
        ("raw_dir", None),
        ("raw_dir", Path("data/raw")),
        ("raw_dir", b"data/raw"),
        ("raw_dir", 42),
        ("max_chunk_size", "2000"),
        ("max_chunk_size", 2000.0),
        ("max_chunk_size", True),
        ("max_chunk_size", None),
        ("processed_dir", Path("data/processed")),
        ("processed_dir", None),
        ("log_dir", Path("logs")),
        ("log_dir", None),
    ],
)
def test_index_input_rejects_wrong_type_without_converting(
    field: str, value: object
) -> None:
    """acceptance MUST 1, constraints 5, descriptions 3: odd CLI values."""
    with pytest.raises(ValidationError):
        IndexInput.model_validate(index_data(field, value))


@pytest.mark.parametrize(
    "field", ["raw_dir", "max_chunk_size", "processed_dir", "log_dir"]
)
def test_index_input_rejects_missing_field(field: str) -> None:
    """acceptance MUST 1: every field is required, none has a default."""
    data: Dict[str, object] = dict(VALID_INDEX)
    del data[field]
    with pytest.raises(ValidationError):
        IndexInput.model_validate(data)


@pytest.mark.parametrize("size", [-1, 0, 2001, 3000])
def test_index_input_out_of_range_size_carries_message(size: int) -> None:
    """acceptance MUST 1, prohibitions 2: sizes outside 1..2000."""
    with pytest.raises(ValidationError) as caught:
        IndexInput.model_validate(index_data("max_chunk_size", size))
    assert RANGE_TEXT in str(caught.value)


@pytest.mark.parametrize("size", [1, 2000])
def test_index_input_accepts_size_limits(size: int) -> None:
    """acceptance MUST 1: 1 and 2000 are the inclusive limits."""
    data: IndexInput = IndexInput.model_validate(
        index_data("max_chunk_size", size)
    )
    assert data.max_chunk_size == size


def test_index_input_ignores_unknown_cli_option() -> None:
    """outputs: IndexInput, unknown fields (e.g. --method) are ignored."""
    data: IndexInput = IndexInput.model_validate(
        index_data("method", "lexical")
    )
    assert set(data.model_dump()) == set(VALID_INDEX)


@pytest.mark.parametrize(
    "field, value",
    [
        ("processed_dir", Path("data/processed")),
        ("processed_dir", None),
        ("version", None),
        ("version", 1),
    ],
)
def test_background_input_rejects_wrong_type(
    field: str, value: object
) -> None:
    """outputs: BackgroundInput is a strict pydantic model."""
    data: Dict[str, object] = {
        "processed_dir": "data/processed",
        "version": "v1_2000",
    }
    data[field] = value
    with pytest.raises(ValidationError):
        BackgroundInput.model_validate(data)


def test_embed_version_input_accepts_empty_old_vectors() -> None:
    """outputs: EmbedVersionInput, old_vectors may be empty."""
    data: EmbedVersionInput = EmbedVersionInput(
        processed_dir="data/processed", version="v1_2000", old_vectors={}
    )
    assert data.old_vectors == {}


def test_embed_version_input_rejects_pair_given_as_list() -> None:
    """outputs: EmbedVersionInput, a (hash, matrices) pair is a tuple."""
    with pytest.raises(ValidationError):
        EmbedVersionInput.model_validate(
            {
                "processed_dir": "data/processed",
                "version": "v1_2000",
                "old_vectors": {
                    "data/raw/vllm-0.10.1/requirements/common.txt": [
                        "0" * 64,
                        {},
                    ]
                },
            }
        )


def test_embed_version_input_rejects_missing_old_vectors() -> None:
    """outputs: EmbedVersionInput, old_vectors is required."""
    with pytest.raises(ValidationError):
        EmbedVersionInput.model_validate(
            {"processed_dir": "data/processed", "version": "v1_2000"}
        )


def test_output_tuples_have_documented_fields() -> None:
    """outputs: IndexOutput and EmbedVersionOutput field names."""
    fields: Tuple[Tuple[str, ...], Tuple[str, ...]] = (
        IndexOutput._fields,
        EmbedVersionOutput._fields,
    )
    assert fields == (
        (
            "version",
            "chunks",
            "processed_dir",
            "reprocessed",
            "copied",
            "up_to_date",
            "non_permission_dir",
            "skipped",
            "load_failure",
        ),
        ("version", "embedded"),
    )
