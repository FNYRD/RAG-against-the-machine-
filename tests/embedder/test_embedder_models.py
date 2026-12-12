"""Tests of the input and output models and the constants of block 6.

The project imports (EmbedIndexInput, EmbedIndexOutput,
EmbedQuestionInput, EmbedQuestionOutput, Chunk, EMBEDDING_DIMENSION,
WINDOW_TOKENS and MISSING_MODEL_MESSAGE) are added by the work agent.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from pydantic import BaseModel, ValidationError

from src.shared.defaults import (EMBEDDING_DIMENSION, MISSING_MODEL_MESSAGE,
                                 WINDOW_TOKENS)
from src.shared.models import (Chunk, EmbedIndexInput, EmbedIndexOutput,
                               EmbedQuestionInput, EmbedQuestionOutput)

FileEntry = Tuple[str, List[Chunk]]
BuildFile = Callable[[str, List[Tuple[Optional[str], str]]], FileEntry]

LOADER_PATH: str = (
    "data/raw/vllm-0.10.1/vllm/model_executor/model_loader/__init__.py"
)
LOADER_TEXT: str = (
    "def get_model(*, vllm_config: VllmConfig) -> nn.Module:\n"
    "    loader = get_model_loader(vllm_config.load_config)\n"
    "    return loader.load_model(vllm_config=vllm_config)\n"
)
MISSING_MESSAGE: str = (
    "embedding model all-MiniLM-L6-v2 not available: not downloaded and "
    "no connection; run make install"
)
INDEX_FIELDS: List[str] = ["new_index", "new_added", "old_vectors"]


@pytest.fixture
def loader_file(build_file: BuildFile) -> FileEntry:
    """The model loader file of vLLM as chunking gives it: one chunk."""
    return build_file(LOADER_PATH, [("def get_model", LOADER_TEXT)])


def unit_rows(rows: int) -> NDArray[np.float32]:
    """Rows of length 1 standing for the vectors of a previous version."""
    generator: np.random.Generator = np.random.default_rng(6)
    matrix: NDArray[np.float64] = generator.standard_normal((rows, 384))
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix.astype(np.float32)


def index_fields(entry: FileEntry, matrix: Any) -> Dict[str, Any]:
    """Fields of an index run where the loader file did not change."""
    return {
        "new_index": {LOADER_PATH: entry},
        "new_added": {},
        "old_vectors": {LOADER_PATH: (entry[0], {entry[1][0].id: matrix})},
    }


def test_index_input_keeps_float32_old_matrix_unconverted(
    loader_file: FileEntry,
) -> None:
    """acceptance MUST 1: a float32 (rows, 384) matrix is kept as given."""
    matrix: NDArray[np.float32] = unit_rows(2)
    data: EmbedIndexInput = EmbedIndexInput.model_validate(
        index_fields(loader_file, matrix)
    )
    kept: Any = data.old_vectors[LOADER_PATH][1][loader_file[1][0].id]
    assert kept.dtype == np.float32 and np.array_equal(kept, matrix)


@pytest.mark.parametrize(
    "dtype", [np.float64, np.float16], ids=["float64", "float16"]
)
def test_index_input_rejects_old_matrix_not_float32(
    dtype: Any, loader_file: FileEntry
) -> None:
    """acceptance MUST 1: an old matrix of another dtype is not converted."""
    matrix: NDArray[Any] = unit_rows(1).astype(dtype)
    with pytest.raises(ValidationError):
        EmbedIndexInput.model_validate(index_fields(loader_file, matrix))


@pytest.mark.parametrize(
    "shape",
    [(0, 384), (384,), (1, 383), (2, 768), (384, 1), (1, 1, 384)],
    ids=[
        "no_rows",
        "one_dimension",
        "383_columns",
        "768_columns",
        "transposed",
        "three_dimensions",
    ],
)
def test_index_input_rejects_old_matrix_with_wrong_shape(
    shape: Tuple[int, ...], loader_file: FileEntry
) -> None:
    """acceptance MUST 1: only shape (rows, 384) with a row is accepted."""
    matrix: NDArray[np.float32] = np.zeros(shape, dtype=np.float32)
    with pytest.raises(ValidationError):
        EmbedIndexInput.model_validate(index_fields(loader_file, matrix))


def test_index_input_rejects_old_matrix_as_nested_list(
    loader_file: FileEntry,
) -> None:
    """outputs: EmbedIndexInput, a matrix that is not a numpy array fails."""
    rows: List[List[float]] = unit_rows(1).tolist()
    with pytest.raises(ValidationError):
        EmbedIndexInput.model_validate(index_fields(loader_file, rows))


def test_index_input_rejects_old_matrix_as_torch_tensor(
    loader_file: FileEntry,
) -> None:
    """outputs: EmbedIndexInput, a torch tensor is not a numpy array."""
    tensor: torch.Tensor = torch.from_numpy(unit_rows(1))
    with pytest.raises(ValidationError):
        EmbedIndexInput.model_validate(index_fields(loader_file, tensor))


@pytest.mark.parametrize("field", INDEX_FIELDS)
def test_index_input_rejects_pair_given_as_list(
    field: str, loader_file: FileEntry
) -> None:
    """outputs: EmbedIndexInput, a (hash, value) pair given as a list."""
    fields: Dict[str, Any] = index_fields(loader_file, unit_rows(1))
    fields["new_added"] = {LOADER_PATH: loader_file}
    fields[field] = {LOADER_PATH: list(fields[field][LOADER_PATH])}
    with pytest.raises(ValidationError):
        EmbedIndexInput.model_validate(fields)


@pytest.mark.parametrize("field", INDEX_FIELDS)
def test_index_input_rejects_missing_field(
    field: str, loader_file: FileEntry
) -> None:
    """outputs: EmbedIndexInput, every field is required."""
    fields: Dict[str, Any] = index_fields(loader_file, unit_rows(1))
    del fields[field]
    with pytest.raises(ValidationError):
        EmbedIndexInput.model_validate(fields)


def test_index_input_rejects_hash_as_bytes(loader_file: FileEntry) -> None:
    """acceptance MUST 1: a content hash given as bytes is not converted."""
    fields: Dict[str, Any] = index_fields(loader_file, unit_rows(1))
    fields["new_index"] = {
        LOADER_PATH: (loader_file[0].encode("ascii"), loader_file[1])
    }
    with pytest.raises(ValidationError):
        EmbedIndexInput.model_validate(fields)


def test_index_input_rejects_pair_without_chunks(
    loader_file: FileEntry,
) -> None:
    """outputs: EmbedIndexInput, an incomplete (hash,) pair is rejected."""
    fields: Dict[str, Any] = index_fields(loader_file, unit_rows(1))
    fields["new_index"] = {LOADER_PATH: (loader_file[0],)}
    with pytest.raises(ValidationError):
        EmbedIndexInput.model_validate(fields)


def test_index_input_accepts_chunk_given_as_dict(
    loader_file: FileEntry,
) -> None:
    """outputs: EmbedIndexInput, a dict with the fields of Chunk is taken."""
    fields: Dict[str, Any] = index_fields(loader_file, unit_rows(1))
    fields["new_index"] = {
        LOADER_PATH: (loader_file[0], [loader_file[1][0].model_dump()])
    }
    data: EmbedIndexInput = EmbedIndexInput.model_validate(fields)
    assert data.new_index[LOADER_PATH][1][0] == loader_file[1][0]


def test_index_input_ignores_unknown_field(loader_file: FileEntry) -> None:
    """outputs: EmbedIndexInput, unknown fields are ignored."""
    fields: Dict[str, Any] = index_fields(loader_file, unit_rows(1))
    fields["embedding_model"] = "all-MiniLM-L6-v2"
    data: EmbedIndexInput = EmbedIndexInput.model_validate(fields)
    assert "embedding_model" not in data.model_dump()


def test_index_input_accepts_every_dict_empty() -> None:
    """outputs: EmbedIndexInput, every dict may be empty."""
    data: EmbedIndexInput = EmbedIndexInput(
        new_index={}, new_added={}, old_vectors={}
    )
    assert (data.new_index, data.new_added, data.old_vectors) == ({}, {}, {})


def test_question_input_accepts_empty_question() -> None:
    """outputs: EmbedQuestionInput, the question may be empty."""
    assert EmbedQuestionInput(question="").question == ""


@pytest.mark.parametrize(
    "question",
    [None, 42, b"How do I install vLLM?"],
    ids=["none", "int", "bytes"],
)
def test_question_input_rejects_non_str_question(question: Any) -> None:
    """acceptance MUST 1: None, int or bytes raise ValidationError."""
    with pytest.raises(ValidationError):
        EmbedQuestionInput.model_validate({"question": question})


def test_question_input_rejects_missing_question() -> None:
    """outputs: EmbedQuestionInput, the question field is required."""
    with pytest.raises(ValidationError):
        EmbedQuestionInput.model_validate({})


def test_question_input_ignores_unknown_field() -> None:
    """outputs: EmbedQuestionInput, a k sent with the question is ignored."""
    data: EmbedQuestionInput = EmbedQuestionInput.model_validate(
        {"question": "How do I install vLLM?", "k": 5}
    )
    assert data.model_dump() == {"question": "How do I install vLLM?"}


def test_index_output_is_named_tuple_with_vectors_field() -> None:
    """outputs: EmbedIndexOutput, a NamedTuple with one field vectors."""
    assert issubclass(EmbedIndexOutput, tuple)
    assert EmbedIndexOutput._fields == ("vectors",)


def test_question_output_is_named_tuple_with_vectors_field() -> None:
    """outputs: EmbedQuestionOutput, a NamedTuple with one field vectors."""
    assert issubclass(EmbedQuestionOutput, tuple)
    assert EmbedQuestionOutput._fields == ("vectors",)


@pytest.mark.parametrize(
    "model", [EmbedIndexInput, EmbedQuestionInput],
    ids=["EmbedIndexInput", "EmbedQuestionInput"],
)
def test_input_models_are_pydantic(model: Type[Any]) -> None:
    """constraints 5: data exchanged between stages are pydantic models."""
    assert issubclass(model, BaseModel)


def test_embedding_dimension_is_384() -> None:
    """outputs: EMBEDDING_DIMENSION, the vector length of the model."""
    assert EMBEDDING_DIMENSION == 384


def test_window_tokens_is_254() -> None:
    """outputs: WINDOW_TOKENS, 256 of the model minus [CLS] and [SEP]."""
    assert WINDOW_TOKENS == 254


def test_missing_model_message_text() -> None:
    """outputs: MISSING_MODEL_MESSAGE, the text of FileNotFoundError."""
    assert MISSING_MODEL_MESSAGE == MISSING_MESSAGE
