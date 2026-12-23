"""Responses of the api container, as the chat asks for them."""

from collections.abc import Callable
from typing import Any

import pytest

API_URL: str = "http://127.0.0.1:1024"
QUESTION: str = "How does vLLM load a LoRA adapter?"
NO_SOURCE_ANSWER: str = "the answer does not match any source"
LONGEST_ANSWER_SECONDS: int = 900
MAX_SOURCE_CHARACTERS: int = 2000
Curl = Callable[..., dict[str, Any]]


def source_limits(source: dict[str, Any]) -> tuple[int, int]:
    """Give the smaller and the larger character number of one source."""
    numbers: list[int] = [
        value for value in source.values() if isinstance(value, int)
    ]
    assert len(numbers) == 2, f"no start and end character in {source}"
    return min(numbers), max(numbers)


def test_health_reports_the_index_copied_in_the_image(curl: Curl) -> None:
    """Source: outputs 1 and 4, block 18 outputs 1, constraints 6."""
    response: dict[str, Any] = curl(f"{API_URL}/health")
    assert response["status"] == 200
    assert response["json"]["index_loaded"] is True
    assert "action_suggest" in response["json"]


@pytest.mark.parametrize("method", ["lexical", "semantic", "hybrid"])
def test_search_returns_k_sources_with_each_method(
    curl: Curl, method: str
) -> None:
    """Source: acceptance MUST 1, constraints 7, descriptions 2."""
    response: dict[str, Any] = curl(
        f"{API_URL}/search",
        {"query": QUESTION, "k": "5", "method": method},
    )
    assert response["status"] == 200
    assert len(response["json"]["retrieved_sources"]) == 5


def test_search_source_has_what_the_bubble_shows(curl: Curl) -> None:
    """Source: definition, search bubble: file, start and end character."""
    response: dict[str, Any] = curl(
        f"{API_URL}/search", {"query": QUESTION, "k": "5"}
    )
    sources: list[dict[str, Any]] = response["json"]["retrieved_sources"]
    assert sources
    source: dict[str, Any]
    for source in sources:
        files: list[str] = [
            value for value in source.values() if isinstance(value, str)
        ]
        assert len(files) == 1
        assert files[0].endswith((".py", ".md", ".txt"))
        start: int
        end: int
        start, end = source_limits(source)
        assert 0 <= start < end


def test_no_source_is_wider_than_2000_characters(curl: Curl) -> None:
    """Source: prohibitions 2."""
    response: dict[str, Any] = curl(
        f"{API_URL}/search", {"query": QUESTION, "k": "200"}
    )
    sources: list[dict[str, Any]] = response["json"]["retrieved_sources"]
    assert sources
    source: dict[str, Any]
    for source in sources:
        start: int
        end: int
        start, end = source_limits(source)
        assert end - start <= MAX_SOURCE_CHARACTERS


def test_search_uses_lexical_when_no_method_is_sent(curl: Curl) -> None:
    """Source: block 18 outputs 2, method default lexical."""
    params: dict[str, str] = {"query": QUESTION, "k": "5"}
    default: dict[str, Any] = curl(f"{API_URL}/search", params)
    lexical: dict[str, Any] = curl(
        f"{API_URL}/search", {**params, "method": "lexical"}
    )
    assert (
        default["json"]["retrieved_sources"]
        == lexical["json"]["retrieved_sources"]
    )


@pytest.mark.parametrize(("k", "expected"), [("0", 0), ("1", 1)])
def test_search_respects_the_smallest_k(
    curl: Curl, k: str, expected: int
) -> None:
    """Source: block 18 outputs 2 (k = 0 is empty), definition (K from 1)."""
    response: dict[str, Any] = curl(
        f"{API_URL}/search", {"query": QUESTION, "k": k}
    )
    assert response["status"] == 200
    assert len(response["json"]["retrieved_sources"]) == expected


def test_search_accepts_k_larger_than_the_index(curl: Curl) -> None:
    """Source: definition, a valid K is any whole number of 1 or more."""
    response: dict[str, Any] = curl(
        f"{API_URL}/search", {"query": QUESTION, "k": "1000000"}
    )
    assert response["status"] == 200
    assert response["json"]["retrieved_sources"]


@pytest.mark.parametrize(
    "question",
    [
        "What do --dtype=auto & --max-model-len do? 100% #1 a+b",
        "¿Cómo configuro tensor_parallel_size en vLLM?",
        'Where is "SamplingParams" used, in <LLM> or C:\\vllm?',
    ],
    ids=["url_symbols", "accents", "quotes_and_backslash"],
)
def test_search_returns_the_question_as_it_was_written(
    curl: Curl, question: str
) -> None:
    """Source: definition, the user writes the question freely."""
    response: dict[str, Any] = curl(
        f"{API_URL}/search", {"query": question, "k": "5"}
    )
    assert response["status"] == 200
    assert response["json"]["question"] == question


def test_repeated_search_has_a_new_question_id(curl: Curl) -> None:
    """Source: block 18 outputs 2, also when the cache answers."""
    params: dict[str, str] = {"query": QUESTION, "k": "5"}
    ids: set[str] = {
        curl(f"{API_URL}/search", params)["json"]["question_id"]
        for _ in range(3)
    }
    assert len(ids) == 3


def test_repeated_search_has_the_same_sources(curl: Curl) -> None:
    """Source: constraints 13, the cache gives the result of the index."""
    params: dict[str, str] = {
        "query": QUESTION, "k": "5", "method": "hybrid",
    }
    first: dict[str, Any] = curl(f"{API_URL}/search", params)
    second: dict[str, Any] = curl(f"{API_URL}/search", params)
    assert (
        first["json"]["retrieved_sources"]
        == second["json"]["retrieved_sources"]
    )


@pytest.mark.parametrize("method", ["lexical", "semantic", "hybrid"])
def test_answer_reads_its_sources_inside_the_container(
    curl: Curl, method: str
) -> None:
    """Source: acceptance MUST 1, definition (data/raw), constraints 8.

    Without data/raw in the image no source can be read, and /answer still
    gives 200, with the fixed answer and no sources.
    """
    response: dict[str, Any] = curl(
        f"{API_URL}/answer",
        {"query": QUESTION, "k": "5", "method": method},
        max_time=LONGEST_ANSWER_SECONDS,
    )
    assert response["status"] == 200
    assert response["json"]["question"] == QUESTION
    assert response["json"]["retrieved_sources"]
    assert response["json"]["answer"].strip()
    assert response["json"]["answer"] != NO_SOURCE_ANSWER


def test_repeated_answer_has_a_new_question_id(curl: Curl) -> None:
    """Source: block 18 outputs 3, also when the cache answers."""
    params: dict[str, str] = {"query": QUESTION, "k": "5"}
    ids: set[str] = {
        curl(
            f"{API_URL}/answer", params, max_time=LONGEST_ANSWER_SECONDS
        )["json"]["question_id"]
        for _ in range(2)
    }
    assert len(ids) == 2


def test_answer_with_a_large_k_ends_before_the_grace_period(
    curl: Curl,
) -> None:
    """Source: definition, grace period longer than the longest /answer.

    The chat accepts any K of 1 or more also for answer.
    """
    response: dict[str, Any] = curl(
        f"{API_URL}/answer",
        {"query": QUESTION, "k": "100"},
        max_time=LONGEST_ANSWER_SECONDS,
    )
    assert response["status"] == 200


@pytest.mark.parametrize("route", ["search", "answer"])
@pytest.mark.parametrize(
    "wrong",
    [{"k": "-1"}, {"query": ""}, {"query": "   "}, {"method": "bm25"}],
    ids=["negative_k", "empty_query", "only_spaces", "unknown_method"],
)
def test_value_error_is_400_with_a_text(
    curl: Curl, route: str, wrong: dict[str, str]
) -> None:
    """Source: outputs 4, block 18 outputs 4."""
    params: dict[str, str] = {"query": QUESTION, "k": "5", **wrong}
    response: dict[str, Any] = curl(f"{API_URL}/{route}", params)
    assert response["status"] == 400
    assert isinstance(response["json"]["detail"], str)
    assert response["json"]["detail"].strip()


def test_answer_with_k_zero_is_400(curl: Curl) -> None:
    """Source: block 18 outputs 4, k = 0 is wrong only on /answer."""
    response: dict[str, Any] = curl(
        f"{API_URL}/answer", {"query": QUESTION, "k": "0"}
    )
    assert response["status"] == 400
    assert isinstance(response["json"]["detail"], str)


@pytest.mark.parametrize("route", ["search", "answer"])
def test_query_with_no_indexed_term_is_400(curl: Curl, route: str) -> None:
    """Source: block 18 outputs 4, message of the CLI."""
    response: dict[str, Any] = curl(
        f"{API_URL}/{route}", {"query": "the", "k": "5"}
    )
    assert response["status"] == 400
    assert response["json"] == {
        "detail": "no indexed term matches the query"
    }


@pytest.mark.parametrize("route", ["search", "answer"])
@pytest.mark.parametrize(
    "params",
    [
        {"k": "5"},
        {"query": QUESTION, "k": "five"},
        {"query": QUESTION, "k": "2.5"},
        {"query": QUESTION, "k": ""},
    ],
    ids=["missing_query", "text_k", "decimal_k", "empty_k"],
)
def test_wrong_parameter_is_422_with_a_list(
    curl: Curl, route: str, params: dict[str, str]
) -> None:
    """Source: block 18 outputs 4, detail is a list only on 422."""
    response: dict[str, Any] = curl(f"{API_URL}/{route}", params)
    assert response["status"] == 422
    assert isinstance(response["json"]["detail"], list)
    assert response["json"]["detail"]
    error: dict[str, Any]
    for error in response["json"]["detail"]:
        assert {"type", "loc", "msg", "input"} <= error.keys()


def test_search_works_after_a_series_of_errors(curl: Curl) -> None:
    """Source: acceptance MUST 5, block 18 outputs 4 (keeps serving)."""
    wrong: dict[str, str]
    for wrong in ({"k": "-1"}, {"k": "five"}, {"query": ""}):
        curl(f"{API_URL}/search", {"query": QUESTION, "k": "5", **wrong})
    response: dict[str, Any] = curl(
        f"{API_URL}/search", {"query": QUESTION, "k": "5"}
    )
    assert response["status"] == 200


def test_errors_leave_no_traceback_in_the_log(
    curl: Curl, api_log: Callable[[], str]
) -> None:
    """Source: prohibitions 5."""
    before: int = api_log().count("Traceback")
    wrong: dict[str, str]
    for wrong in ({"k": "-1"}, {"k": "five"}, {"query": "the"}):
        curl(f"{API_URL}/search", {"query": QUESTION, "k": "5", **wrong})
    assert api_log().count("Traceback") == before
