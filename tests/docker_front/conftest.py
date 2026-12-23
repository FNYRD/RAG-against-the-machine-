"""Shared tools of the tests of block 19, docker front.

The tests talk to the running containers with curl. If the containers are not
running every test is skipped, because Docker can never be required
(outputs 8).
"""

import json
import shutil
import sqlite3
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

TESTS_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = TESTS_DIR.parents[1]
PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)
API_URL: str = "http://127.0.0.1:1024"
PAGE_URL: str = "http://localhost:5173"
READY_SECONDS: int = 300

passed_tests: set[str] = set()
not_passed_tests: set[str] = set()
collected_files: set[str] = set()
deselected_tests: list[str] = []


def run_command(
    *args: str, timeout: float = 120
) -> subprocess.CompletedProcess[str]:
    """Run a command at the project root and capture its output."""
    return subprocess.run(
        args,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def wait_until_ready() -> None:
    """Wait until the api and the page answer 200, or fail the test."""
    limit: float = time.monotonic() + READY_SECONDS
    url: str
    for url in (f"{API_URL}/health", f"{PAGE_URL}/"):
        while True:
            result: subprocess.CompletedProcess[str] = run_command(
                "curl", "-s", "-o", "/dev/null", "-w", "%{http_code}",
                "--max-time", "5", url,
            )
            if result.stdout == "200":
                break
            if time.monotonic() > limit:
                pytest.fail(f"{url} is not ready after {READY_SECONDS} s")
            time.sleep(1)


@pytest.fixture(scope="session", autouse=True)
def running_containers() -> None:
    """Skip every test when the api and front containers are not running."""
    if shutil.which("docker") is None or shutil.which("curl") is None:
        pytest.skip("docker or curl is not installed")
    try:
        result: subprocess.CompletedProcess[str] = run_command(
            "docker", "compose", "ps", "--status", "running", "--services",
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        pytest.skip("docker does not answer")
    if not {"api", "front"} <= set(result.stdout.split()):
        pytest.skip("the containers are not running: docker compose up")
    wait_until_ready()


@pytest.fixture(scope="session")
def command() -> Callable[..., subprocess.CompletedProcess[str]]:
    """Give the function that runs a command at the project root."""
    return run_command


@pytest.fixture(scope="session")
def api_log() -> Callable[[], str]:
    """Give a function that reads the complete log of the api container.

    Docker keeps stdout and stderr apart, and a traceback goes to stderr, so
    both are read. The log keeps old runs: compare counts, before and after.
    """

    def read() -> str:
        result: subprocess.CompletedProcess[str] = run_command(
            "docker", "compose", "logs", "--no-color", "--no-log-prefix",
            "api",
        )
        assert result.returncode == 0, result.stderr
        return result.stdout + result.stderr

    return read


@pytest.fixture(scope="session")
def wait_ready()-> Callable[[], None]:
    """Give the function that waits for the two containers."""
    return wait_until_ready


@pytest.fixture
def curl(tmp_path: Path) -> Callable[..., dict[str, Any]]:
    """Give a function that sends one request with curl.

    The function returns the status, the headers (lower case names), the raw
    body and, when the body is JSON, its content under "json".
    """

    def send(
        url: str,
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        method: str = "GET",
        max_time: int = 60,
    ) -> dict[str, Any]:
        body_file: Path = tmp_path / "body"
        body_file.unlink(missing_ok=True)
        args: list[str] = [
            "curl", "-sS", "-X", method, "--max-time", str(max_time),
            "-D", "-", "-o", str(body_file),
        ]
        name: str
        value: str
        for name, value in (headers or {}).items():
            args += ["-H", f"{name}: {value}"]
        if params is not None:
            args.append("-G")
            for name, value in params.items():
                args += ["--data-urlencode", f"{name}={value}"]
        result: subprocess.CompletedProcess[str] = run_command(
            *args, url, timeout=max_time + 10
        )
        assert result.returncode == 0, f"curl failed: {result.stderr}"
        lines: list[str] = result.stdout.strip().splitlines()
        found: dict[str, str] = {}
        line: str
        for line in lines[1:]:
            name, _, value = line.partition(":")
            found[name.strip().lower()] = value.strip()
        body: bytes = body_file.read_bytes() if body_file.exists() else b""
        content: Any = None
        if "json" in found.get("content-type", ""):
            content = json.loads(body)
        return {
            "status": int(lines[0].split()[1]),
            "headers": found,
            "body": body,
            "json": content,
        }

    return send


def pytest_deselected(items: list[pytest.Item]) -> None:
    """Remember the tests left out with -k or -m: the run is not complete."""
    deselected_tests.extend(item.nodeid for item in items)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Remember which test files of this folder take part in the run."""
    collected_files.update(
        item.path.name for item in items if item.path.parent == TESTS_DIR
    )


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Remember the tests of this folder that passed and those that did not."""
    file_name: str = report.nodeid.split("::")[0].split("/")[-1]
    if file_name not in collected_files:
        return
    if report.outcome != "passed":
        not_passed_tests.add(report.nodeid)
    elif report.when == "call":
        passed_tests.add(report.nodeid)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Mark the rows of block 19 when the complete folder has passed.

    A run without containers skips everything and also ends with exit status
    0, so a skipped test must not count as passed.
    """
    folder_files: set[str] = {
        path.name for path in TESTS_DIR.glob("test_*.py")
    }
    one_test_asked: bool = any("::" in arg for arg in session.config.args)
    if (
        exitstatus != 0
        or not passed_tests
        or not_passed_tests
        or deselected_tests
        or one_test_asked
        or collected_files != folder_files
    ):
        return
    connection: sqlite3.Connection = sqlite3.connect(PROJECT_DB)
    try:
        connection.execute(
            "UPDATE blocks SET constraints = 1, prohibitions = 1, "
            "descriptions = 1 WHERE id = 19"
        )
        connection.commit()
    finally:
        connection.close()
