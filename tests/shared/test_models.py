"""Tests of the spec point 4.9 data models (block 1, acceptance MUST 1)."""
import ast
import inspect
import json
import textwrap
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Type

import pytest
from pydantic import BaseModel, ValidationError

from src.shared.models import (
    AnsweredQuestion,
    HealthStatus,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)

ARG_UTILS = "vllm-0.10.1/vllm/engine/arg_utils.py"
README = "vllm-0.10.1/README.md"
QUESTION = "How do I enable automatic prefix caching in vLLM?"
ANSWER = "Pass --enable-prefix-caching when creating the engine."


def source_data(
    file_path: str = ARG_UTILS, first: int = 120, last: int = 980
) -> Dict[str, Any]:
    """Return the fields of a MinimalSource of the vLLM corpus."""
    return {
        "file_path": file_path,
        "first_character_index": first,
        "last_character_index": last,
    }


def unanswered_data(question_id: str = "q-0001") -> Dict[str, Any]:
    """Return the fields of a dataset question without answer."""
    return {"question_id": question_id, "question": QUESTION}


def answered_data(question_id: str = "q-0002") -> Dict[str, Any]:
    """Return the fields of a complete AnsweredQuestion."""
    data = unanswered_data(question_id)
    data["sources"] = [source_data()]
    data["answer"] = ANSWER
    return data


def search_results_data() -> Dict[str, Any]:
    """Return the fields of a MinimalSearchResults."""
    return {
        "question_id": "q-0001",
        "question": QUESTION,
        "retrieved_sources": [source_data(), source_data(README, 0, 1500)],
    }


def answer_data() -> Dict[str, Any]:
    """Return the fields of a MinimalAnswer."""
    data = search_results_data()
    data["answer"] = ANSWER
    return data


def student_results_data() -> Dict[str, Any]:
    """Return the required fields of a StudentSearchResults."""
    return {"search_results": [search_results_data()], "k": 5}


def student_answer_data() -> Dict[str, Any]:
    """Return the fields of a StudentSearchResultsAndAnswer."""
    return {"search_results": [answer_data()], "k": 5}


def rag_dataset_data() -> Dict[str, Any]:
    """Return a dataset mixing an unanswered and an answered question."""
    return {"rag_questions": [unanswered_data(), answered_data()]}


def health_data() -> Dict[str, Any]:
    """Return the fields of a HealthStatus of a loaded index."""
    return {
        "index_loaded": True,
        "loaded_version": "v3",
        "active_version": "v3",
        "action_suggest": None,
    }


def with_field(
    factory: Callable[[], Dict[str, Any]], field: str, value: Any
) -> Dict[str, Any]:
    """Return the factory data with one field replaced."""
    data = factory()
    data[field] = value
    return data


def without_field(
    factory: Callable[[], Dict[str, Any]], field: str
) -> Dict[str, Any]:
    """Return the factory data with one field removed."""
    data = factory()
    del data[field]
    return data


SPEC_MODELS: List[Type[BaseModel]] = [
    UnansweredQuestion,
    AnsweredQuestion,
    RagDataset,
    MinimalSource,
    MinimalSearchResults,
    MinimalAnswer,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    HealthStatus,
]

VALID_DATA = [
    (UnansweredQuestion, unanswered_data),
    (AnsweredQuestion, answered_data),
    (RagDataset, rag_dataset_data),
    (MinimalSource, source_data),
    (MinimalSearchResults, search_results_data),
    (MinimalAnswer, answer_data),
    (StudentSearchResults, student_results_data),
    (StudentSearchResultsAndAnswer, student_answer_data),
    (HealthStatus, health_data),
]


def model_id(value: Any) -> str:
    """Name parametrized models by their class name."""
    return getattr(value, "__name__", str(value))


# --- MUST 1.7: hierarchy and model_config ---------------------------------


@pytest.mark.parametrize("model", SPEC_MODELS, ids=model_id)
def test_model_inherits_only_from_base_model_or_a_spec_model(
    model: Type[BaseModel],
) -> None:
    """acceptance MUST 1.7: no common base class."""
    for base in model.__bases__:
        assert base is BaseModel or base in SPEC_MODELS


@pytest.mark.parametrize("model", SPEC_MODELS, ids=model_id)
def test_model_declares_its_own_model_config(model: Type[BaseModel]) -> None:
    """acceptance MUST 1.7: each model declares its own model_config."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(model)))
    class_node = tree.body[0]
    assert isinstance(class_node, ast.ClassDef)
    names: List[str] = []
    for node in class_node.body:
        if isinstance(node, ast.Assign):
            names += [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                names.append(node.target.id)
    assert "model_config" in names


def test_answered_question_extends_unanswered_question() -> None:
    """outputs: AnsweredQuestion is UnansweredQuestion plus two fields."""
    assert issubclass(AnsweredQuestion, UnansweredQuestion)


def test_minimal_answer_extends_minimal_search_results() -> None:
    """outputs: MinimalAnswer is MinimalSearchResults plus answer."""
    assert issubclass(MinimalAnswer, MinimalSearchResults)


# --- constraints 5: fields of spec point 4.9 and JSON round trip -----------


@pytest.mark.parametrize(
    "model, fields",
    [
        (MinimalSource, {"file_path", "first_character_index",
                         "last_character_index"}),
        (UnansweredQuestion, {"question_id", "question"}),
        (AnsweredQuestion, {"question_id", "question", "sources", "answer"}),
        (RagDataset, {"rag_questions"}),
        (MinimalSearchResults, {"question_id", "question",
                                "retrieved_sources"}),
        (MinimalAnswer, {"question_id", "question", "retrieved_sources",
                         "answer"}),
        (StudentSearchResults, {"search_results", "k", "file_hashes",
                                "index_version", "method", "processed_dir",
                                "max_chunk_size"}),
        (StudentSearchResultsAndAnswer, {"search_results", "k"}),
        (HealthStatus, {"index_loaded", "loaded_version", "active_version",
                        "action_suggest"}),
    ],
    ids=lambda value: model_id(value) if isinstance(value, type) else "",
)
def test_model_has_the_spec_field_names(
    model: Type[BaseModel], fields: set
) -> None:
    """constraints 5: at least the fields of spec point 4.9, exact names."""
    assert fields <= set(model.model_fields)


@pytest.mark.parametrize("model, factory", VALID_DATA, ids=model_id)
def test_model_json_round_trip_gives_the_same_model(
    model: Type[BaseModel], factory: Callable[[], Dict[str, Any]]
) -> None:
    """constraints 5: every JSON written is validated against its model."""
    original = model.model_validate(factory())
    assert model.model_validate_json(original.model_dump_json()) == original


def test_full_student_search_results_round_trip() -> None:
    """constraints 5; descriptions 2: optional bonus fields survive JSON."""
    results = StudentSearchResults(
        search_results=[MinimalSearchResults(**search_results_data())],
        k=10,
        file_hashes={ARG_UTILS: "a" * 64, README: "0" * 64},
        index_version="v7",
        method="hybrid",
        processed_dir="data/processed",
        max_chunk_size=1500,
    )
    restored = StudentSearchResults.model_validate_json(
        results.model_dump_json()
    )
    assert restored == results


# --- MUST 1.1: declared types only, no conversion ---------------------------


@pytest.mark.parametrize(
    "model, data",
    [
        (MinimalSource, with_field(source_data, "first_character_index",
                                   "120")),
        (MinimalSource, with_field(source_data, "first_character_index",
                                   120.0)),
        (MinimalSource, with_field(source_data, "first_character_index",
                                   True)),
        (MinimalSource, with_field(source_data, "last_character_index",
                                   "980")),
        (MinimalSource, with_field(source_data, "last_character_index",
                                   980.5)),
        (MinimalSource, with_field(source_data, "file_path",
                                   ARG_UTILS.encode())),
        (MinimalSource, with_field(source_data, "file_path", None)),
        (MinimalSource, with_field(source_data, "file_path",
                                   Path(ARG_UTILS))),
        (UnansweredQuestion, with_field(unanswered_data, "question_id", 1)),
        (UnansweredQuestion, with_field(unanswered_data, "question_id",
                                        None)),
        (UnansweredQuestion, with_field(unanswered_data, "question", None)),
        (AnsweredQuestion, with_field(answered_data, "sources",
                                      (source_data(),))),
        (AnsweredQuestion, with_field(answered_data, "answer", None)),
        (AnsweredQuestion, with_field(answered_data, "answer", 42)),
        (RagDataset, with_field(rag_dataset_data, "rag_questions",
                                (unanswered_data(),))),
        (MinimalSearchResults, with_field(search_results_data,
                                          "retrieved_sources",
                                          (source_data(),))),
        (MinimalSearchResults, with_field(search_results_data,
                                          "question_id", 1)),
        (MinimalAnswer, with_field(answer_data, "answer", b"cached")),
        (StudentSearchResults, with_field(student_results_data, "k", True)),
        (StudentSearchResults, with_field(student_results_data, "k", "5")),
        (StudentSearchResults, with_field(student_results_data, "k", 5.0)),
        (StudentSearchResults, with_field(student_results_data,
                                          "search_results",
                                          (search_results_data(),))),
        (StudentSearchResults, with_field(student_results_data,
                                          "file_hashes", None)),
        (StudentSearchResults, with_field(student_results_data,
                                          "file_hashes", {ARG_UTILS: 1})),
        (StudentSearchResults, with_field(student_results_data,
                                          "max_chunk_size", "500")),
        (StudentSearchResults, with_field(student_results_data,
                                          "max_chunk_size", True)),
        (StudentSearchResults, with_field(student_results_data,
                                          "method", 1)),
        (StudentSearchResults, with_field(student_results_data,
                                          "index_version", 3)),
        (StudentSearchResultsAndAnswer, with_field(student_answer_data, "k",
                                                   True)),
        (HealthStatus, with_field(health_data, "index_loaded", "true")),
        (HealthStatus, with_field(health_data, "index_loaded", 1)),
        (HealthStatus, with_field(health_data, "loaded_version", 3)),
    ],
    ids=lambda value: model_id(value) if isinstance(value, type) else "",
)
def test_model_rejects_a_value_of_another_type(
    model: Type[BaseModel], data: Dict[str, Any]
) -> None:
    """acceptance MUST 1.1; outputs: rule for every pydantic model."""
    with pytest.raises(ValidationError):
        model.model_validate(data)


@pytest.mark.parametrize(
    "model, payload",
    [
        (MinimalSource, '{"file_path": "vllm-0.10.1/README.md", '
                        '"first_character_index": "5", '
                        '"last_character_index": 900}'),
        (StudentSearchResults, '{"search_results": [], "k": "5"}'),
        (StudentSearchResults, '{"search_results": [], "k": true}'),
        (HealthStatus, '{"index_loaded": "true", "loaded_version": null, '
                       '"active_version": null, "action_suggest": null}'),
    ],
    ids=lambda value: model_id(value) if isinstance(value, type) else "",
)
def test_model_validate_json_converts_no_value(
    model: Type[BaseModel], payload: str
) -> None:
    """acceptance MUST 1.1; outputs: model_validate_json converts nothing."""
    with pytest.raises(ValidationError):
        model.model_validate_json(payload)


def test_strict_false_lets_the_caller_turn_the_filter_off() -> None:
    """outputs: with strict=False the caller turns the filter off."""
    source = MinimalSource.model_validate(
        with_field(source_data, "first_character_index", "120"),
        strict=False,
    )
    assert source.first_character_index == 120


def test_field_changed_after_creation_is_not_validated() -> None:
    """outputs: a field changed after creation is not validated."""
    source = MinimalSource(**source_data())
    source.first_character_index = "120"  # type: ignore[assignment]
    assert source.first_character_index == "120"


# --- MUST 1.2: unknown fields are ignored -----------------------------------


@pytest.mark.parametrize("model, factory", VALID_DATA, ids=model_id)
def test_model_ignores_unknown_fields(
    model: Type[BaseModel], factory: Callable[[], Dict[str, Any]]
) -> None:
    """acceptance MUST 1.2: unknown fields are ignored."""
    data = factory()
    data["retrieval_score"] = 0.87
    instance = model.model_validate(data)
    assert "retrieval_score" not in instance.model_dump()
    assert not hasattr(instance, "retrieval_score")


def test_unknown_field_inside_a_nested_source_is_ignored() -> None:
    """acceptance MUST 1.2: also inside nested models of the dataset."""
    data = answered_data()
    data["sources"][0]["chunk_text"] = "def add_cli_args(parser): ..."
    question = AnsweredQuestion.model_validate(data)
    assert "chunk_text" not in question.model_dump()["sources"][0]


# --- MinimalSource and has_valid_range (MUST 1.6) ---------------------------


@pytest.mark.parametrize(
    "first, last",
    [(-50, -10), (980, 120), (0, 0), (0, 10 ** 12), (-1, 2000)],
    ids=["negative", "inverted", "empty", "huge", "negative_first"],
)
def test_minimal_source_rejects_no_range(first: int, last: int) -> None:
    """acceptance MUST 1.6: no character range is rejected."""
    source = MinimalSource(**source_data(first=first, last=last))
    assert source.first_character_index == first
    assert source.last_character_index == last


def test_minimal_source_accepts_an_empty_file_path() -> None:
    """outputs: MinimalSource accepts an empty file_path."""
    assert MinimalSource(**source_data(file_path="")).file_path == ""


@pytest.mark.parametrize(
    "first, last, max_chunk_size, expected",
    [
        (0, 0, 2000, False),
        (0, 1, 2000, True),
        (0, 1999, 2000, True),
        (0, 2000, 2000, True),
        (0, 2001, 2000, False),
        (100, 600, 500, True),
        (100, 601, 500, False),
        (100, 599, 500, True),
        (0, 2000, 3000, True),
        (0, 2001, 3000, False),
        (980, 120, 2000, False),
        (5, 6, 1, True),
        (5, 7, 1, False),
        (0, 1, 0, False),
        (0, 1, -5, False),
        (0, 10 ** 12, 2000, False),
        (-10, -5, 2000, True),
    ],
)
def test_has_valid_range_limits(
    first: int, last: int, max_chunk_size: int, expected: bool
) -> None:
    """acceptance MUST 1.6; outputs: MinimalSource.has_valid_range."""
    source = MinimalSource(**source_data(first=first, last=last))
    assert source.has_valid_range(max_chunk_size) is expected


@pytest.mark.parametrize(
    "last, expected", [(1, True), (2000, True), (2001, False)]
)
def test_has_valid_range_default_is_max_chunk_size(
    last: int, expected: bool
) -> None:
    """acceptance MUST 1.6: max_chunk_size defaults to MAX_CHUNK_SIZE."""
    source = MinimalSource(**source_data(first=0, last=last))
    assert source.has_valid_range() is expected


def test_has_valid_range_with_str_argument_raises_type_error() -> None:
    """outputs: has_valid_range does not validate, a str raises TypeError."""
    source = MinimalSource(**source_data())
    with pytest.raises(TypeError):
        source.has_valid_range("500")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "last, expected", [(500, True), (501, False)]
)
def test_has_valid_range_uses_a_float_as_a_number(
    last: int, expected: bool
) -> None:
    """outputs: has_valid_range uses a float argument as a number."""
    source = MinimalSource(**source_data(first=0, last=last))
    assert source.has_valid_range(500.5) is expected  # type: ignore


@pytest.mark.parametrize("last, expected", [(1, True), (2, False)])
def test_has_valid_range_counts_true_as_one(
    last: int, expected: bool
) -> None:
    """outputs: has_valid_range counts True as 1."""
    source = MinimalSource(**source_data(first=0, last=last))
    assert source.has_valid_range(True) is expected


# --- Questions and dataset (MUST 1.3 and 1.4) -------------------------------


def test_question_without_id_gets_a_new_uuid() -> None:
    """acceptance MUST 1.4: a question without question_id gets a uuid."""
    question = UnansweredQuestion(question=QUESTION)
    assert isinstance(question.question_id, str)
    assert str(uuid.UUID(question.question_id)) == question.question_id


def test_each_question_without_id_gets_a_different_uuid() -> None:
    """acceptance MUST 1.4: repeated creations give new uuids."""
    first = UnansweredQuestion(question=QUESTION)
    second = UnansweredQuestion(question=QUESTION)
    assert first.question_id != second.question_id


def test_answered_question_without_id_gets_a_new_uuid() -> None:
    """acceptance MUST 1.4: also for an AnsweredQuestion."""
    data = without_field(answered_data, "question_id")
    question = AnsweredQuestion.model_validate(data)
    assert str(uuid.UUID(question.question_id)) == question.question_id


def test_question_from_json_without_id_gets_a_new_uuid() -> None:
    """acceptance MUST 1.4: also when read from a dataset JSON."""
    question = UnansweredQuestion.model_validate_json(
        json.dumps({"question": QUESTION})
    )
    assert str(uuid.UUID(question.question_id)) == question.question_id


def test_given_question_id_is_kept() -> None:
    """outputs: UnansweredQuestion keeps the question_id it receives."""
    question = UnansweredQuestion(**unanswered_data("docs-17"))
    assert question.question_id == "docs-17"


def test_unanswered_question_accepts_empty_strings() -> None:
    """outputs: UnansweredQuestion accepts empty strings."""
    question = UnansweredQuestion(question_id="", question="")
    assert (question.question_id, question.question) == ("", "")


@pytest.mark.parametrize(
    "extra",
    [
        {"answer": None},
        {"answer": ""},
        {"sources": []},
        {"sources": None},
        {"sources": [source_data()], "answer": ANSWER},
    ],
    ids=["answer_none", "answer_empty", "sources_empty", "sources_none",
         "complete_answer"],
)
def test_unanswered_question_rejects_sources_or_answer(
    extra: Dict[str, Any]
) -> None:
    """outputs: UnansweredQuestion rejects sources or answer, even empty."""
    data = unanswered_data()
    data.update(extra)
    with pytest.raises(ValidationError):
        UnansweredQuestion.model_validate(data)


def test_answered_question_accepts_empty_sources_and_answer() -> None:
    """outputs: AnsweredQuestion accepts empty sources and empty answer."""
    question = AnsweredQuestion(
        question_id="q-0003", question=QUESTION, sources=[], answer=""
    )
    assert (question.sources, question.answer) == ([], "")


@pytest.mark.parametrize("field", ["sources", "answer"])
def test_answered_question_requires_sources_and_answer(field: str) -> None:
    """outputs: AnsweredQuestion requires sources and answer."""
    with pytest.raises(ValidationError):
        AnsweredQuestion.model_validate(without_field(answered_data, field))


def test_dataset_keeps_answered_and_unanswered_types() -> None:
    """acceptance MUST 1.3: each question gets its own model."""
    dataset = RagDataset.model_validate(rag_dataset_data())
    unanswered, answered = dataset.rag_questions
    assert type(unanswered) is UnansweredQuestion
    assert type(answered) is AnsweredQuestion


def test_dataset_keeps_the_sources_and_answer_of_answered_questions() -> None:
    """acceptance MUST 1.3: an answered question is not read as unanswered."""
    dataset = RagDataset.model_validate_json(json.dumps(rag_dataset_data()))
    answered = dataset.rag_questions[1]
    assert isinstance(answered, AnsweredQuestion)
    assert answered.answer == ANSWER
    assert answered.sources == [MinimalSource(**source_data())]


def test_dataset_reads_empty_sources_and_answer_as_answered() -> None:
    """acceptance MUST 1.3: sources [] and answer "" are a complete answer."""
    entry = with_field(answered_data, "sources", [])
    entry["answer"] = ""
    dataset = RagDataset.model_validate({"rag_questions": [entry]})
    assert type(dataset.rag_questions[0]) is AnsweredQuestion


def test_dataset_of_unanswered_questions_has_no_answered_question() -> None:
    """acceptance MUST 1.3: UnansweredQuestions dataset stays unanswered."""
    entries = [unanswered_data("q-%04d" % index) for index in range(50)]
    dataset = RagDataset.model_validate_json(
        json.dumps({"rag_questions": entries})
    )
    assert all(type(q) is UnansweredQuestion for q in dataset.rag_questions)


def test_dataset_accepts_model_instances() -> None:
    """acceptance MUST 1.3: instances built in code keep their model."""
    dataset = RagDataset(
        rag_questions=[
            AnsweredQuestion(**answered_data()),
            UnansweredQuestion(**unanswered_data()),
        ]
    )
    assert type(dataset.rag_questions[0]) is AnsweredQuestion
    assert type(dataset.rag_questions[1]) is UnansweredQuestion


@pytest.mark.parametrize(
    "broken",
    [
        without_field(answered_data, "sources"),
        without_field(answered_data, "answer"),
        with_field(answered_data, "answer", None),
        with_field(answered_data, "sources", None),
        with_field(answered_data, "sources",
                   [source_data(first="120")]),  # type: ignore[arg-type]
        with_field(answered_data, "sources", [{"file_path": README}]),
        with_field(answered_data, "sources", (source_data(),)),
        with_field(answered_data, "answer", 7),
    ],
    ids=["answer_only", "sources_only", "answer_none", "sources_none",
         "source_index_str", "source_incomplete", "sources_tuple",
         "answer_int"],
)
def test_dataset_with_an_incomplete_answered_question_is_rejected(
    broken: Dict[str, Any]
) -> None:
    """acceptance MUST 1.3: the whole dataset is rejected."""
    data = {"rag_questions": [unanswered_data(), broken, answered_data()]}
    with pytest.raises(ValidationError):
        RagDataset.model_validate(data)


def test_dataset_accepts_an_empty_list() -> None:
    """outputs: RagDataset accepts an empty list."""
    assert RagDataset(rag_questions=[]).rag_questions == []


def test_dataset_requires_rag_questions() -> None:
    """outputs: rule for every model, a missing required field raises."""
    with pytest.raises(ValidationError):
        RagDataset.model_validate({})


def test_dataset_accepts_repeated_question_ids() -> None:
    """outputs: RagDataset accepts repeated question_id."""
    data = {"rag_questions": [unanswered_data("q-7"), answered_data("q-7")]}
    dataset = RagDataset.model_validate(data)
    assert [q.question_id for q in dataset.rag_questions] == ["q-7", "q-7"]


def test_dataset_questions_without_id_get_distinct_uuids() -> None:
    """acceptance MUST 1.4: every question of a dataset gets its own uuid."""
    entries = [{"question": QUESTION} for _ in range(100)]
    dataset = RagDataset.model_validate({"rag_questions": entries})
    ids = [q.question_id for q in dataset.rag_questions]
    assert len(set(ids)) == 100
    assert all(str(uuid.UUID(value)) == value for value in ids)


@pytest.mark.parametrize(
    "payload",
    ['{"rag_questions": [{"question": "How', '', '[]', 'null',
     '{"rag_questions": null}'],
    ids=["truncated", "empty", "list", "null", "null_questions"],
)
def test_malformed_dataset_json_raises_validation_error(payload: str) -> None:
    """descriptions 3: odd dataset files give a ValidationError."""
    with pytest.raises(ValidationError):
        RagDataset.model_validate_json(payload)


# --- Search results, answers and status --------------------------------------


@pytest.mark.parametrize(
    "model, factory, field",
    [
        (MinimalSearchResults, search_results_data, "question_id"),
        (MinimalSearchResults, search_results_data, "question"),
        (MinimalSearchResults, search_results_data, "retrieved_sources"),
        (MinimalAnswer, answer_data, "answer"),
        (StudentSearchResults, student_results_data, "search_results"),
        (StudentSearchResults, student_results_data, "k"),
        (StudentSearchResultsAndAnswer, student_answer_data, "k"),
        (HealthStatus, health_data, "index_loaded"),
        (HealthStatus, health_data, "loaded_version"),
        (HealthStatus, health_data, "active_version"),
        (HealthStatus, health_data, "action_suggest"),
        (MinimalSource, source_data, "first_character_index"),
    ],
    ids=lambda value: model_id(value) if isinstance(value, type) else "",
)
def test_model_rejects_a_missing_required_field(
    model: Type[BaseModel], factory: Callable[[], Dict[str, Any]], field: str
) -> None:
    """outputs: a missing required field raises ValidationError."""
    with pytest.raises(ValidationError):
        model.model_validate(without_field(factory, field))


def test_student_search_results_optional_defaults() -> None:
    """acceptance MUST 1.5: file_hashes {} and the other four None."""
    results = StudentSearchResults(**student_results_data())
    assert results.file_hashes == {}
    assert results.index_version is None
    assert results.max_chunk_size is None
    assert results.method is None
    assert results.processed_dir is None


def test_student_search_results_default_hashes_are_not_shared() -> None:
    """acceptance MUST 1.5: the {} default does not leak between results."""
    first = StudentSearchResults(**student_results_data())
    first.file_hashes[ARG_UTILS] = "f" * 64
    second = StudentSearchResults(**student_results_data())
    assert second.file_hashes == {}


def test_student_search_results_accepts_the_optional_fields() -> None:
    """acceptance MUST 1.5; descriptions 2: incremental and hybrid info."""
    data = student_results_data()
    data.update(
        file_hashes={ARG_UTILS: "a" * 64},
        index_version="v2",
        max_chunk_size=2000,
        method="semantic",
        processed_dir="data/processed",
    )
    results = StudentSearchResults.model_validate(data)
    assert results.file_hashes == {ARG_UTILS: "a" * 64}
    assert (results.index_version, results.max_chunk_size) == ("v2", 2000)
    assert (results.method, results.processed_dir) == (
        "semantic", "data/processed")


@pytest.mark.parametrize(
    "field, value",
    [("k", -3), ("k", 0), ("method", "bm25"), ("max_chunk_size", 9000)],
)
def test_student_search_results_checks_no_values(
    field: str, value: Any
) -> None:
    """outputs: StudentSearchResults checks no values."""
    results = StudentSearchResults.model_validate(
        with_field(student_results_data, field, value)
    )
    assert getattr(results, field) == value


def test_student_search_results_accepts_empty_search_results() -> None:
    """outputs: search_results is a list, also an empty one."""
    results = StudentSearchResults(search_results=[], k=5)
    assert results.search_results == []


def test_minimal_answer_inside_search_results_dumps_without_answer() -> None:
    """outputs: a MinimalAnswer is accepted, the dump has no answer."""
    results = StudentSearchResults(
        search_results=[MinimalAnswer(**answer_data())], k=5
    )
    dumped = results.model_dump()
    assert "answer" not in dumped["search_results"][0]
    assert "answer" not in json.loads(results.model_dump_json())[
        "search_results"][0]


def test_search_results_and_answer_rejects_search_results_instance() -> None:
    """outputs: StudentSearchResultsAndAnswer rejects MinimalSearchResults."""
    with pytest.raises(ValidationError):
        StudentSearchResultsAndAnswer(
            search_results=[MinimalSearchResults(**search_results_data())],
            k=5,
        )


def test_search_results_and_answer_rejects_entries_without_answer() -> None:
    """outputs: search_results is List[MinimalAnswer]."""
    with pytest.raises(ValidationError):
        StudentSearchResultsAndAnswer.model_validate(
            {"search_results": [search_results_data()], "k": 5}
        )


def test_search_results_and_answer_accepts_minimal_answer_instance() -> None:
    """outputs: StudentSearchResultsAndAnswer(List[MinimalAnswer], k)."""
    results = StudentSearchResultsAndAnswer(
        search_results=[MinimalAnswer(**answer_data())], k=5
    )
    assert results.search_results[0].answer == ANSWER


def test_health_status_accepts_all_none_when_no_index() -> None:
    """outputs: HealthStatus fields may be None but are required."""
    status = HealthStatus(
        index_loaded=False,
        loaded_version=None,
        active_version=None,
        action_suggest="Run: uv run python -m src index",
    )
    assert status.index_loaded is False
    assert status.loaded_version is None
