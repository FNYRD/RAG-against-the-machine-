"""Permission of the chat page to read the responses of the api container."""

from collections.abc import Callable
from typing import Any

import pytest

API_URL: str = "http://127.0.0.1:1024"
PAGE_ORIGIN: str = "http://localhost:5173"
ALLOW_HEADER: str = "access-control-allow-origin"
QUESTION: str = "How does vLLM load a LoRA adapter?"
ANSWER_SECONDS: int = 900
Curl = Callable[..., dict[str, Any]]


@pytest.mark.parametrize(
    ("route", "params"),
    [
        ("health", None),
        ("search", {"query": QUESTION, "k": "5", "method": "lexical"}),
        ("answer", {"query": QUESTION, "k": "5", "method": "lexical"}),
    ],
    ids=["health", "search", "answer"],
)
def test_chat_page_can_read_each_response(
    curl: Curl, route: str, params: dict[str, str] | None
) -> None:
    """Source: acceptance MUST 1, outputs 5."""
    response: dict[str, Any] = curl(
        f"{API_URL}/{route}",
        params,
        headers={"Origin": PAGE_ORIGIN},
        max_time=ANSWER_SECONDS,
    )
    assert response["status"] == 200
    assert response["headers"].get(ALLOW_HEADER) == PAGE_ORIGIN


@pytest.mark.parametrize("route", ["search", "answer"])
@pytest.mark.parametrize(
    ("wrong", "status"),
    [({"query": "the"}, 400), ({"k": "five"}, 422)],
    ids=["error_400", "error_422"],
)
def test_chat_page_can_read_the_message_of_an_error(
    curl: Curl, route: str, wrong: dict[str, str], status: int
) -> None:
    """Source: acceptance MUST 5.

    Without the header the browser hides the error from the chat.
    """
    response: dict[str, Any] = curl(
        f"{API_URL}/{route}",
        {"query": QUESTION, "k": "5", **wrong},
        headers={"Origin": PAGE_ORIGIN},
    )
    assert response["status"] == status
    assert response["headers"].get(ALLOW_HEADER) == PAGE_ORIGIN


def test_chat_page_can_read_the_response_to_a_20_digit_k(curl: Curl) -> None:
    """Source: acceptance MUST 5, definition (K has no upper limit).

    Whatever the server answers to this K, the chat must be able to show it.
    """
    response: dict[str, Any] = curl(
        f"{API_URL}/search",
        {"query": QUESTION, "k": "99999999999999999999"},
        headers={"Origin": PAGE_ORIGIN},
    )
    assert response["headers"].get(ALLOW_HEADER) == PAGE_ORIGIN


@pytest.mark.parametrize(
    "origin",
    ["http://127.0.0.1:5173", "http://localhost:5174"],
    ids=["loopback_address", "next_port"],
)
def test_other_origins_have_no_permission(curl: Curl, origin: str) -> None:
    """Source: outputs 5, definition (permission only for the chat page)."""
    response: dict[str, Any] = curl(
        f"{API_URL}/health", headers={"Origin": origin}
    )
    assert ALLOW_HEADER not in response["headers"]
