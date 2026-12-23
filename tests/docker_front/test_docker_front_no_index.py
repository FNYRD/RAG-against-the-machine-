"""Responses of the api container when it starts with no active index."""

import subprocess
from collections.abc import Callable, Iterator
from typing import Any

import pytest

API_URL: str = "http://127.0.0.1:1024"
PAGE_ORIGIN: str = "http://localhost:5173"
QUESTION: str = "How does vLLM load a LoRA adapter?"
ACTIVE_FILE: str = "/app/data/processed/ACTIVE"
HIDDEN_FILE: str = "/app/data/processed/ACTIVE.hidden_by_tests"
RESTART_SECONDS: int = 960
Curl = Callable[..., dict[str, Any]]
Command = Callable[..., subprocess.CompletedProcess[str]]


@pytest.fixture(scope="module", autouse=True)
def no_active_index(
    running_containers: None,
    command: Command,
    wait_ready: Callable[[], None],
) -> Iterator[None]:
    """Run the api container with no active index, then restore it.

    If the file cannot be moved back, the container is created again from
    the image, which has its own copy of the index.
    """
    in_api: tuple[str, ...] = ("docker", "compose", "exec", "-T", "api")
    restart: tuple[str, ...] = ("docker", "compose", "restart", "api")
    moved: subprocess.CompletedProcess[str] = command(
        *in_api, "mv", ACTIVE_FILE, HIDDEN_FILE
    )
    assert moved.returncode == 0, moved.stderr
    try:
        command(*restart, timeout=RESTART_SECONDS)
        wait_ready()
        yield
    finally:
        back: subprocess.CompletedProcess[str] = command(
            *in_api, "mv", HIDDEN_FILE, ACTIVE_FILE
        )
        if back.returncode == 0:
            command(*restart, timeout=RESTART_SECONDS)
        else:
            command(
                "docker", "compose", "up", "-d", "--force-recreate", "api",
                timeout=RESTART_SECONDS,
            )
        wait_ready()


def test_health_with_no_index_suggests_the_action(curl: Curl) -> None:
    """Source: block 18 outputs 1, health never fails for no index."""
    response: dict[str, Any] = curl(f"{API_URL}/health")
    assert response["status"] == 200
    assert response["json"]["index_loaded"] is False
    assert response["json"]["action_suggest"]


@pytest.mark.parametrize("route", ["search", "answer"])
def test_no_index_is_503_with_the_action(curl: Curl, route: str) -> None:
    """Source: outputs 4, block 18 outputs 4."""
    response: dict[str, Any] = curl(
        f"{API_URL}/{route}", {"query": QUESTION, "k": "5"}
    )
    assert response["status"] == 503
    assert "run index first" in response["json"]["detail"]


@pytest.mark.parametrize("route", ["search", "answer"])
def test_chat_page_can_read_the_error_of_no_index(
    curl: Curl, route: str
) -> None:
    """Source: acceptance MUST 5, the browser needs the CORS header."""
    response: dict[str, Any] = curl(
        f"{API_URL}/{route}",
        {"query": QUESTION, "k": "5"},
        headers={"Origin": PAGE_ORIGIN},
    )
    assert response["status"] == 503
    assert (
        response["headers"].get("access-control-allow-origin") == PAGE_ORIGIN
    )
