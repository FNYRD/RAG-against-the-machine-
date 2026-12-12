"""Input model and entry point failures of block 3 (acceptance MUST 1, 2).

The project imports (ChunkerMachine, ChunkTextInput) are added by the work
agent.
"""

from typing import Any, Dict

import pytest
from pydantic import ValidationError

from src.indexing.chunking.registry import ChunkerMachine
from src.shared.models import ChunkTextInput

README_TEXT: str = "# vLLM\n\nEasy, fast and cheap LLM serving.\n"


@pytest.mark.parametrize("size", [1, 2000])
def test_accepts_max_chunk_size_at_both_limits(size: int) -> None:
    """acceptance MUST 1: max_chunk_size from 1 to 2000 is accepted."""
    data: ChunkTextInput = ChunkTextInput(
        text=README_TEXT, file_path="README.md", max_chunk_size=size
    )
    assert data.max_chunk_size == size


@pytest.mark.parametrize("size", [0, 2001, -1])
def test_rejects_max_chunk_size_out_of_range(size: int) -> None:
    """acceptance MUST 1 and prohibitions 2: sizes outside 1..2000 fail."""
    with pytest.raises(ValidationError):
        ChunkTextInput(
            text=README_TEXT, file_path="README.md", max_chunk_size=size
        )


@pytest.mark.parametrize("size", ["500", 5.0, True, None])
def test_rejects_max_chunk_size_of_other_type(size: Any) -> None:
    """acceptance MUST 1: no type is converted for max_chunk_size."""
    with pytest.raises(ValidationError):
        ChunkTextInput(
            text=README_TEXT, file_path="README.md", max_chunk_size=size
        )


@pytest.mark.parametrize("text", [b"# vLLM\n", None, 42])
def test_rejects_text_of_other_type(text: Any) -> None:
    """acceptance MUST 1: the file text must be a str."""
    with pytest.raises(ValidationError):
        ChunkTextInput(text=text, file_path="README.md", max_chunk_size=500)


@pytest.mark.parametrize("path", [None, 7, b"README.md"])
def test_rejects_file_path_of_other_type(path: Any) -> None:
    """acceptance MUST 1: the file path must be a str."""
    with pytest.raises(ValidationError):
        ChunkTextInput(text=README_TEXT, file_path=path, max_chunk_size=500)


@pytest.mark.parametrize("missing", ["text", "file_path", "max_chunk_size"])
def test_rejects_missing_field(missing: str) -> None:
    """acceptance MUST 1: the three fields are required, no default."""
    fields: Dict[str, Any] = {
        "text": README_TEXT,
        "file_path": "README.md",
        "max_chunk_size": 500,
    }
    del fields[missing]
    with pytest.raises(ValidationError):
        ChunkTextInput(**fields)


def test_accepts_empty_text() -> None:
    """acceptance MUST 1: the file text may be empty."""
    data: ChunkTextInput = ChunkTextInput(
        text="", file_path="vllm/__init__.py", max_chunk_size=500
    )
    assert data.text == ""


@pytest.mark.parametrize(
    "path",
    [
        "docs/index.rst",
        "README.MD",
        "vllm/engine/llm_engine.PY",
        "requirements/common.TXT",
        "vllm/__pycache__/utils.cpython-312.pyc",
        "setup.cfg",
        "Dockerfile",
        "docs/README.md.bak",
        "csrc/attention/attention_kernels.cu",
    ],
)
def test_rejects_path_outside_indexed_extensions(path: str) -> None:
    """acceptance MUST 2: only lowercase .py, .md or .txt are cut."""
    with pytest.raises(ValidationError):
        ChunkTextInput(text=README_TEXT, file_path=path, max_chunk_size=500)


def test_rejected_path_error_is_a_value_error() -> None:
    """acceptance MUST 2: the path rejection is a ValueError."""
    with pytest.raises(ValueError):
        ChunkTextInput(
            text=README_TEXT, file_path="docs/index.rst", max_chunk_size=500
        )


@pytest.mark.parametrize("data", ["README.md", None, {"text": "x"}])
def test_chunk_text_rejects_anything_but_the_model(
    machine: ChunkerMachine, data: Any
) -> None:
    """outputs: ChunkerMachine.chunk_text raises AttributeError."""
    with pytest.raises(AttributeError):
        machine.chunk_text(data)
