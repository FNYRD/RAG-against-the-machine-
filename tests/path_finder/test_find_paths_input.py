"""Tests of FindPathsInput (block 2, path_finder), written to break it."""

from pathlib import Path
from typing import Any, Dict

import pytest
from pydantic import ValidationError

from src.shared.models import FindPathsInput


def build(fields: Dict[str, Any]) -> Any:
    """Create FindPathsInput from keyword fields of any type."""
    return FindPathsInput(**fields)


def test_accepts_raw_dir_text() -> None:
    """Acceptance MUST 5 (the raw folder is a text in a pydantic model)."""
    assert build({"raw_dir": "data/raw"}).raw_dir == "data/raw"


def test_accepts_str_subclass() -> None:
    """Outputs: FindPathsInput (accepts a str subclass)."""

    class RawDir(str):
        """A str subclass, as a CLI layer could pass."""

    assert build({"raw_dir": RawDir("data/raw")}).raw_dir == "data/raw"


def test_accepts_empty_text() -> None:
    """Outputs: FindPathsInput (accepts an empty str)."""
    assert build({"raw_dir": ""}).raw_dir == ""


def test_rejects_missing_raw_dir() -> None:
    """Acceptance MUST 5 (the folder is required)."""
    with pytest.raises(ValidationError):
        build({})


def test_raw_dir_has_no_default_value() -> None:
    """Acceptance MUST 5 (no default value)."""
    assert FindPathsInput.model_fields["raw_dir"].is_required()


@pytest.mark.parametrize(
    "value",
    [None, 7, True, 2.5, b"data/raw", Path("data/raw"), ["data/raw"]],
    ids=["none", "int", "bool", "float", "bytes", "path", "list"],
)
def test_rejects_other_types_without_converting(value: Any) -> None:
    """Acceptance MUST 5 (another type rejected with ValidationError)."""
    with pytest.raises(ValidationError):
        build({"raw_dir": value})


def test_ignores_unknown_fields() -> None:
    """Outputs: FindPathsInput (unknown fields are ignored)."""
    data = build({"raw_dir": "data/raw", "processed_dir": "data/processed"})
    assert data.model_dump() == {"raw_dir": "data/raw"}


def test_model_validate_json_accepts_json_string() -> None:
    """Outputs: FindPathsInput (model_validate_json accepts JSON)."""
    data = FindPathsInput.model_validate_json('{"raw_dir": "./data/raw/"}')
    assert data.raw_dir == "./data/raw/"


@pytest.mark.parametrize(
    "payload",
    [
        '{"raw_dir": 7}',
        '{"raw_dir": null}',
        '{"raw_dir": ["data/raw"]}',
        "{}",
    ],
    ids=["number", "null", "array", "missing"],
)
def test_model_validate_json_rejects_non_string(payload: str) -> None:
    """Acceptance MUST 5 (another type rejected, also from JSON)."""
    with pytest.raises(ValidationError):
        FindPathsInput.model_validate_json(payload)


def test_field_changed_after_creation_is_not_validated() -> None:
    """Outputs: FindPathsInput (a changed field is not validated)."""
    data = build({"raw_dir": "data/raw"})
    setattr(data, "raw_dir", 5)
    assert data.raw_dir == 5
