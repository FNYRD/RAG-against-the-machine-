"""Tests of the cache input models (block 10, src.shared.models).

Project imports (GetSearchInput, PutSearchInput, GetAnswerInput,
PutAnswerInput, MinimalSource) are added by the work agent.
"""

from pathlib import Path
from typing import Any, Dict, List, Type

import pytest
from pydantic import BaseModel, ValidationError

from src.shared.models import (GetAnswerInput, GetSearchInput, MinimalSource,
                               PutAnswerInput, PutSearchInput)

PROCESSED_DIR: str = "data/processed"
QUERY: str = "How do I start the OpenAI-compatible server in vLLM?"
MODEL: str = "Qwen/Qwen3-0.6B"
PARAMETERS: str = "thinking=off"
VERSION: str = "v1_2000"
KEY_FIELDS: List[str] = ["method", "query", "k"]


def quickstart_sources() -> List[MinimalSource]:
    """Return two sources of the vLLM corpus.

    Returns:
        A list of two MinimalSource.
    """
    return [
        MinimalSource(
            file_path="data/raw/vllm-0.10.1/docs/getting_started/"
            "quickstart.md",
            first_character_index=0,
            last_character_index=1450,
        ),
        MinimalSource(
            file_path="data/raw/vllm-0.10.1/vllm/entrypoints/openai/"
            "api_server.py",
            first_character_index=2000,
            last_character_index=4000,
        ),
    ]


def get_search_fields() -> Dict[str, Any]:
    """Return a valid set of GetSearchInput fields.

    Returns:
        The fields as a dict.
    """
    return {
        "processed_dir": PROCESSED_DIR,
        "method": "lexical",
        "query": QUERY,
        "k": 5,
    }


def put_search_fields() -> Dict[str, Any]:
    """Return a valid set of PutSearchInput fields.

    Returns:
        The fields as a dict.
    """
    fields: Dict[str, Any] = get_search_fields()
    fields["version"] = VERSION
    fields["sources"] = quickstart_sources()
    return fields


def get_answer_fields() -> Dict[str, Any]:
    """Return a valid set of GetAnswerInput fields.

    Returns:
        The fields as a dict.
    """
    fields: Dict[str, Any] = get_search_fields()
    fields["model"] = MODEL
    fields["parameters"] = PARAMETERS
    return fields


def put_answer_fields() -> Dict[str, Any]:
    """Return a valid set of PutAnswerInput fields.

    Returns:
        The fields as a dict.
    """
    fields: Dict[str, Any] = get_answer_fields()
    fields["version"] = VERSION
    fields["answer"] = "Run `vllm serve Qwen/Qwen3-0.6B`."
    return fields


@pytest.mark.parametrize("field", KEY_FIELDS)
def test_put_search_input_rejects_missing_key_field(field: str) -> None:
    """acceptance MUST NOT 5: no search is stored without method/query/k."""
    fields: Dict[str, Any] = put_search_fields()
    del fields[field]
    with pytest.raises(ValidationError):
        PutSearchInput.model_validate(fields)


@pytest.mark.parametrize("field", KEY_FIELDS)
def test_put_answer_input_rejects_missing_key_field(field: str) -> None:
    """acceptance MUST NOT 5: no answer is stored without method/query/k."""
    fields: Dict[str, Any] = put_answer_fields()
    del fields[field]
    with pytest.raises(ValidationError):
        PutAnswerInput.model_validate(fields)


@pytest.mark.parametrize("field", KEY_FIELDS)
def test_put_search_input_rejects_none_key_field(field: str) -> None:
    """acceptance MUST NOT 5: None is not a default for method/query/k."""
    fields: Dict[str, Any] = put_search_fields()
    fields[field] = None
    with pytest.raises(ValidationError):
        PutSearchInput.model_validate(fields)


@pytest.mark.parametrize("field", KEY_FIELDS)
def test_put_answer_input_rejects_none_key_field(field: str) -> None:
    """acceptance MUST NOT 5: None is not a default for method/query/k."""
    fields: Dict[str, Any] = put_answer_fields()
    fields[field] = None
    with pytest.raises(ValidationError):
        PutAnswerInput.model_validate(fields)


@pytest.mark.parametrize("model_class", [GetSearchInput, GetAnswerInput])
@pytest.mark.parametrize("field", KEY_FIELDS)
def test_get_inputs_reject_missing_key_field(
    model_class: Type[BaseModel], field: str
) -> None:
    """outputs: src/shared/models.py, ValidationError on a missing field."""
    builders: Dict[Type[BaseModel], Dict[str, Any]] = {
        GetSearchInput: get_search_fields(),
        GetAnswerInput: get_answer_fields(),
    }
    fields: Dict[str, Any] = builders[model_class]
    del fields[field]
    with pytest.raises(ValidationError):
        model_class.model_validate(fields)


@pytest.mark.parametrize(
    "model_class",
    [GetSearchInput, PutSearchInput, GetAnswerInput, PutAnswerInput],
)
def test_every_input_rejects_missing_processed_dir(
    model_class: Type[BaseModel],
) -> None:
    """outputs: src/shared/models.py, ValidationError on a missing field."""
    builders: Dict[Type[BaseModel], Dict[str, Any]] = {
        GetSearchInput: get_search_fields(),
        PutSearchInput: put_search_fields(),
        GetAnswerInput: get_answer_fields(),
        PutAnswerInput: put_answer_fields(),
    }
    fields: Dict[str, Any] = builders[model_class]
    del fields["processed_dir"]
    with pytest.raises(ValidationError):
        model_class.model_validate(fields)


@pytest.mark.parametrize("field", ["model", "parameters"])
def test_get_answer_input_rejects_missing_model_field(field: str) -> None:
    """outputs: GetAnswerInput adds model and parameters, both required."""
    fields: Dict[str, Any] = get_answer_fields()
    del fields[field]
    with pytest.raises(ValidationError):
        GetAnswerInput.model_validate(fields)


@pytest.mark.parametrize("field", ["version", "answer"])
def test_put_answer_input_rejects_missing_stored_field(field: str) -> None:
    """outputs: PutAnswerInput adds version and answer, both required."""
    fields: Dict[str, Any] = put_answer_fields()
    del fields[field]
    with pytest.raises(ValidationError):
        PutAnswerInput.model_validate(fields)


@pytest.mark.parametrize("field", ["version", "sources"])
def test_put_search_input_rejects_missing_stored_field(field: str) -> None:
    """outputs: PutSearchInput adds version and sources, both required."""
    fields: Dict[str, Any] = put_search_fields()
    del fields[field]
    with pytest.raises(ValidationError):
        PutSearchInput.model_validate(fields)


@pytest.mark.parametrize("bad_k", ["5", 5.0, True])
def test_get_search_input_rejects_k_not_int(bad_k: object) -> None:
    """outputs: strict model; Fire can parse --k as str, float or bool."""
    fields: Dict[str, Any] = get_search_fields()
    fields["k"] = bad_k
    with pytest.raises(ValidationError):
        GetSearchInput.model_validate(fields)


def test_get_search_input_rejects_query_parsed_as_int() -> None:
    """outputs: strict model; Fire turns a query like 2000 into an int."""
    fields: Dict[str, Any] = get_search_fields()
    fields["query"] = 2000
    with pytest.raises(ValidationError):
        GetSearchInput.model_validate(fields)


def test_get_search_input_rejects_path_processed_dir() -> None:
    """outputs: strict model, processed_dir must be a str, not a Path."""
    fields: Dict[str, Any] = get_search_fields()
    fields["processed_dir"] = Path(PROCESSED_DIR)
    with pytest.raises(ValidationError):
        GetSearchInput.model_validate(fields)


def test_put_search_input_rejects_tuple_of_sources() -> None:
    """outputs: strict model, sources must be a list of MinimalSource."""
    fields: Dict[str, Any] = put_search_fields()
    fields["sources"] = tuple(quickstart_sources())
    with pytest.raises(ValidationError):
        PutSearchInput.model_validate(fields)


def test_put_search_input_rejects_none_version() -> None:
    """outputs: strict model; no active version is not a version str."""
    fields: Dict[str, Any] = put_search_fields()
    fields["version"] = None
    with pytest.raises(ValidationError):
        PutSearchInput.model_validate(fields)


def test_put_answer_input_rejects_none_answer() -> None:
    """outputs: strict model, the answer to store must be a str."""
    fields: Dict[str, Any] = put_answer_fields()
    fields["answer"] = None
    with pytest.raises(ValidationError):
        PutAnswerInput.model_validate(fields)


def test_get_answer_input_rejects_parameters_not_str() -> None:
    """outputs: strict model, parameters is a str like "thinking=off"."""
    fields: Dict[str, Any] = get_answer_fields()
    fields["parameters"] = {"thinking": False}
    with pytest.raises(ValidationError):
        GetAnswerInput.model_validate(fields)
