"""Stop of the containers with docker compose stop during an /answer."""

import json
import subprocess
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

API_URL: str = "http://127.0.0.1:1024"
GRACE_SECONDS: int = 900
Command = Callable[..., subprocess.CompletedProcess[str]]


def start_answer(body_file: Path) -> subprocess.Popen[str]:
    """Send one /answer in the background with a question never asked.

    A question already asked comes from the cache and would end at once.
    """
    question: str = f"How does vLLM batch requests? Note {uuid.uuid4().hex}"
    return subprocess.Popen(
        [
            "curl", "-sS", "-G", "--max-time", str(GRACE_SECONDS),
            "--data-urlencode", f"query={question}",
            "--data-urlencode", "k=5",
            "-o", str(body_file), "-w", "%{http_code}",
            f"{API_URL}/answer",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


@pytest.fixture(
    scope="module",
    params=[1, 2],
    ids=["one_answer", "one_answer_and_one_waiting"],
)
def stopped(
    request: pytest.FixtureRequest,
    running_containers: None,
    command: Command,
    api_log: Callable[[], str],
    wait_ready: Callable[[], None],
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    """Stop the containers during an /answer and start them again.

    Gives the status and body of the first answer, the exit code of the api
    container, how many times each text appears in its new log lines, and the
    services running afterwards.
    """
    folder: Path = tmp_path_factory.mktemp("stop")
    container: str = command(
        "docker", "compose", "ps", "-q", "api"
    ).stdout.strip()
    log_before: str = api_log()
    answers: list[subprocess.Popen[str]] = []
    result: dict[str, Any] = {}
    try:
        number: int
        for number in range(request.param):
            answers.append(start_answer(folder / f"answer_{number}"))
            time.sleep(1)
        assert answers[0].poll() is None, "the answer ended before the stop"
        command("docker", "compose", "stop", timeout=GRACE_SECONDS + 60)
        output: str
        error: str
        output, error = answers[0].communicate(timeout=30)
        body: Path = folder / "answer_0"
        result["status"] = output
        result["curl_error"] = error
        result["body"] = body.read_text() if body.exists() else ""
        result["exit_code"] = command(
            "docker", "inspect", "-f", "{{.State.ExitCode}}", container
        ).stdout.strip()
        log_after: str = api_log()
        result["new_in_log"] = {
            text: log_after.count(text) - log_before.count(text)
            for text in ("Traceback", "CancelledError", "server closed")
        }
    finally:
        answer: subprocess.Popen[str]
        for answer in answers:
            if answer.poll() is None:
                answer.kill()
                answer.communicate()
        command("docker", "compose", "up", "-d", timeout=600)
        wait_ready()
    result["services"] = set(
        command(
            "docker", "compose", "ps", "--status", "running", "--services"
        ).stdout.split()
    )
    return result


def test_answer_in_progress_finishes(stopped: dict[str, Any]) -> None:
    """Source: acceptance MUST 4, outputs 6."""
    assert stopped["status"] == "200", stopped["curl_error"]
    assert json.loads(stopped["body"])["answer"].strip()


def test_stop_shows_no_traceback(stopped: dict[str, Any]) -> None:
    """Source: acceptance MUST 4, outputs 6, prohibitions 5."""
    assert stopped["new_in_log"]["Traceback"] == 0
    assert stopped["new_in_log"]["CancelledError"] == 0


def test_api_exits_with_code_143(stopped: dict[str, Any]) -> None:
    """Source: outputs 6 (137 would mean that Docker killed it)."""
    assert stopped["exit_code"] == "143"


def test_stop_does_not_print_server_closed(stopped: dict[str, Any]) -> None:
    """Source: outputs 6."""
    assert stopped["new_in_log"]["server closed"] == 0


def test_one_command_starts_both_services_again(
    stopped: dict[str, Any],
) -> None:
    """Source: acceptance MUST 4, outputs 1."""
    assert {"api", "front"} <= stopped["services"]
