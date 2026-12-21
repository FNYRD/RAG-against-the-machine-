"""Fixtures and test doubles for the tests of block 18 (local HTTP API).

The doubles stand in for the dependencies of the server (block 9 RunLog,
block 14 SearchService, block 15 AnswerService) with the same names and
shapes their outputs give, so every route can be pushed to each of the
failures the services can raise.
"""

import json
import os
import queue
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pytest
import uvicorn

from src.api.routes import create_app
from src.shared.models import (ActiveIndexOutput, AnswerOutput,
                               MinimalAnswer, MinimalSource, SearchOutput)

PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)
BLOCK_ID: int = 18
TESTS_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = TESTS_DIR.parents[1]
START_TIMEOUT: float = 90.0
GATE_TIMEOUT: float = 15.0
NO_SOURCE_ANSWER: str = "the answer does not match any source"
SERVER_ERROR_TEXT: str = "something went wrong, sorry"
LISTENING_TEXT: str = "server listening on http://127.0.0.1:"
CLOSED_TEXT: str = "server closed"


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Mark block 18 rows as checked only if every collected test passed."""
    if exitstatus == 0 and session.testscollected > 0:
        connection: sqlite3.Connection = sqlite3.connect(PROJECT_DB)
        connection.execute(
            "UPDATE blocks SET constraints = 1, prohibitions = 1, "
            f"descriptions = 1 WHERE id = {BLOCK_ID}"
        )
        connection.commit()
        connection.close()


# ---------------------------------------------------------------- doubles


class FakeRunLog:
    """Double of RunLog: keeps every recorded event in memory."""

    def __init__(self, command: str) -> None:
        """Create an empty log for one server run log file."""
        self.command: str = command
        self.events: List[Any] = []

    def record(self, event: Any) -> bool:
        """Keep the event and report that it reached the file."""
        self.events.append(event)
        return True

    def run_file(self) -> str:
        """Return the fake path of the run file."""
        return f"logs/{self.command}.jsonl"

    def of_type(self, event_type: str) -> List[Any]:
        """Return the recorded events of one type."""
        return [event for event in self.events if event.type == event_type]


class FakeSearchService:
    """Double of SearchService with the behaviour its outputs describe."""

    def __init__(self, sources: List[Any]) -> None:
        """Serve the given ranked sources from one loaded index."""
        self.sources: List[Any] = sources
        self.calls: List[Any] = []
        self.active_calls: List[Any] = []
        self.errors: List[BaseException] = []
        self.active: bool = True
        self.failure: Optional[str] = None
        self.active_error: Optional[BaseException] = None

    def search(self, data: Any) -> Any:
        """Return at most k sources or raise the next queued error."""
        self.calls.append(data)
        if self.errors:
            raise self.errors.pop(0)
        return SearchOutput(sources=list(self.sources[: data.k]))

    def active_index(self, data: Any) -> Any:
        """Report the active index as configured by the test."""
        self.active_calls.append(data)
        if self.active_error is not None:
            raise self.active_error
        return ActiveIndexOutput(active=self.active, failure=self.failure)


class FakeAnswerService:
    """Double of AnswerService; answer() can be held open with a gate."""

    def __init__(self, search: FakeSearchService) -> None:
        """Keep the search service as the public attribute search."""
        self.search: FakeSearchService = search
        self.calls: List[Any] = []
        self.errors: List[BaseException] = []
        self.readable: Optional[List[Any]] = None
        self.text: str = (
            "vLLM stores the KV cache in fixed-size blocks managed by "
            "PagedAttention."
        )
        self.gate: Optional[threading.Event] = None
        self.running: int = 0
        self.max_running: int = 0
        self.started: threading.Event = threading.Event()
        self._count_lock: threading.Lock = threading.Lock()

    def answer(self, data: Any) -> Any:
        """Answer like AnswerService.answer, counting overlapping calls."""
        with self._count_lock:
            self.calls.append(data)
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        self.started.set()
        try:
            if self.gate is not None:
                self.gate.wait(GATE_TIMEOUT)
            if self.errors:
                raise self.errors.pop(0)
            pool: List[Any] = (
                self.search.sources if self.readable is None
                else self.readable
            )
            sources: List[Any] = list(pool[: data.k])
            return AnswerOutput(answer=MinimalAnswer(
                question_id=str(uuid.uuid4()),
                question=data.query,
                retrieved_sources=sources,
                answer=self.text if sources else "",
            ))
        finally:
            with self._count_lock:
                self.running -= 1


# ------------------------------------------------------------ HTTP client


@dataclass
class HttpReply:
    """Status and body of one HTTP response."""

    status: int
    text: str
    headers: Dict[str, str] = field(default_factory=dict)

    def json(self) -> Any:
        """Parse the body as JSON."""
        return json.loads(self.text)


def http_request(url: str, method: str = "GET",
                 timeout: float = 10.0) -> HttpReply:
    """Send one request and return its reply, also for error statuses."""
    request: urllib.request.Request = urllib.request.Request(
        url, method=method, data=b"" if method != "GET" else None
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return HttpReply(reply.status, reply.read().decode("utf-8"),
                             dict(reply.headers.items()))
    except urllib.error.HTTPError as error:
        text: str = error.read().decode("utf-8")
        headers: Dict[str, str] = dict(error.headers.items())
        error.close()
        return HttpReply(error.code, text, headers)


class ApiClient:
    """Client of a server running on 127.0.0.1."""

    def __init__(self, port: int) -> None:
        """Point the client to one port of 127.0.0.1."""
        self.port: int = port
        self.base: str = f"http://127.0.0.1:{port}"

    def wait_listening(self, timeout: float = START_TIMEOUT) -> "ApiClient":
        """Wait until the port accepts connections (no HTTP request sent:
        the start line is shown before the server listens)."""
        deadline: float = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                probe: socket.socket = socket.create_connection(
                    ("127.0.0.1", self.port), timeout=1.0)
            except OSError:
                time.sleep(0.1)
                continue
            probe.close()
            return self
        raise AssertionError(f"nothing listens on port {self.port}")

    def url(self, path: str, params: Optional[Dict[str, str]] = None) -> str:
        """Build the URL of a route with its query parameters."""
        if not params:
            return self.base + path
        return self.base + path + "?" + urllib.parse.urlencode(params)

    def get(self, path: str, params: Optional[Dict[str, str]] = None,
            timeout: float = 10.0) -> HttpReply:
        """GET a route."""
        return http_request(self.url(path, params), timeout=timeout)

    def send(self, method: str, path: str,
             params: Optional[Dict[str, str]] = None) -> HttpReply:
        """Send a request with another HTTP method."""
        return http_request(self.url(path, params), method=method)


# --------------------------------------------------------------- fixtures


@pytest.fixture
def sources() -> List[Any]:
    """Ranked sources of the vLLM corpus, as block 14 returns them."""
    return [
        MinimalSource(
            file_path="data/raw/vllm-0.10.1/docs/design/paged_attention.md",
            first_character_index=0, last_character_index=1840),
        MinimalSource(
            file_path="data/raw/vllm-0.10.1/vllm/core/block_manager.py",
            first_character_index=2210, last_character_index=3975),
        MinimalSource(
            file_path="data/raw/vllm-0.10.1/README.md",
            first_character_index=512, last_character_index=1320),
        MinimalSource(
            file_path="data/raw/vllm-0.10.1/requirements/cpu.txt",
            first_character_index=0, last_character_index=391),
    ]


@pytest.fixture
def search_service(sources: List[Any]) -> FakeSearchService:
    """Search service with one loaded index."""
    return FakeSearchService(sources)


@pytest.fixture
def answer_service(search_service: FakeSearchService) -> FakeAnswerService:
    """Answer service that keeps the search service."""
    return FakeAnswerService(search_service)


@pytest.fixture
def health_log() -> FakeRunLog:
    """Run log server_health."""
    return FakeRunLog("server_health")


@pytest.fixture
def answer_log() -> FakeRunLog:
    """Run log server_answer."""
    return FakeRunLog("server_answer")


@pytest.fixture
def processed_dir(tmp_path: Path) -> Path:
    """Processed folder given to the server (never the default one)."""
    folder: Path = tmp_path / "processed_custom"
    folder.mkdir()
    (folder / "active_version").write_text("v3\n", encoding="utf-8")
    return folder


@pytest.fixture
def app(answer_service: FakeAnswerService, health_log: FakeRunLog,
        answer_log: FakeRunLog, processed_dir: Path) -> Any:
    """App built by create_app with the doubles."""
    return create_app(answer_service, health_log, answer_log,
                      str(processed_dir))


@pytest.fixture
def api(app: Any, answer_service: FakeAnswerService) -> Iterator[ApiClient]:
    """Serve the app with uvicorn on 127.0.0.1 in a thread."""
    listener: socket.socket = socket.socket(socket.AF_INET,
                                            socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    port: int = listener.getsockname()[1]
    config: uvicorn.Config = uvicorn.Config(app, log_level="critical")
    server: uvicorn.Server = uvicorn.Server(config)
    thread: threading.Thread = threading.Thread(
        target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    deadline: float = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started, "test server did not start"
    yield ApiClient(port)
    if answer_service.gate is not None:
        answer_service.gate.set()
    server.should_exit = True
    thread.join(10.0)
    listener.close()


# ------------------------------------------------------ server processes


class ServerProcess:
    """A server started with its real entry point in a child process."""

    def __init__(self, args: List[str], cwd: Path) -> None:
        """Start the process and read its stdout and stderr in threads."""
        env: Dict[str, str] = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        env["PYTHONUNBUFFERED"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        self.process: subprocess.Popen[str] = subprocess.Popen(
            [sys.executable] + args, cwd=str(cwd), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.stdout: List[str] = []
        self.stderr: List[str] = []
        self.lines: "queue.Queue[str]" = queue.Queue()
        self._readers: List[threading.Thread] = [
            threading.Thread(target=self._read,
                             args=(self.process.stdout, self.stdout, True),
                             daemon=True),
            threading.Thread(target=self._read,
                             args=(self.process.stderr, self.stderr, False),
                             daemon=True),
        ]
        for reader in self._readers:
            reader.start()

    def _read(self, stream: Any, store: List[str], is_stdout: bool) -> None:
        """Keep every line of one stream."""
        for line in stream:
            store.append(line)
            self.lines.put(("out:" if is_stdout else "err:") + line)

    def wait_line(self, needle: str, timeout: float = START_TIMEOUT) -> str:
        """Wait for a line of stdout or stderr that contains needle."""
        deadline: float = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                line: str = self.lines.get(timeout=0.2)
            except queue.Empty:
                if self.process.poll() is not None and self.lines.empty():
                    break
                continue
            if needle in line:
                return line[4:]
        raise AssertionError(
            f"no line with {needle!r}; stdout={self.output()!r} "
            f"stderr={self.errors()!r}")

    def interrupt(self) -> None:
        """Send Ctrl+C (SIGINT) to the server."""
        self.process.send_signal(signal.SIGINT)

    def finish(self, timeout: float = 60.0) -> int:
        """Wait for the process to end and for its streams to be read."""
        code: int = self.process.wait(timeout)
        for reader in self._readers:
            reader.join(5.0)
        return code

    def kill(self) -> None:
        """Stop the process if a test left it running."""
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(10.0)

    def output(self) -> str:
        """Everything printed on stdout."""
        return "".join(self.stdout)

    def errors(self) -> str:
        """Everything printed on stderr."""
        return "".join(self.stderr)


@dataclass
class ServerRun:
    """Folders of one server process."""

    cwd: Path
    log_dir: Path
    processed_dir: Path


@pytest.fixture
def server_run(tmp_path: Path) -> ServerRun:
    """Empty working folder, log folder and processed folder (no index)."""
    run: ServerRun = ServerRun(tmp_path / "cwd", tmp_path / "logs_custom",
                               tmp_path / "processed_empty")
    run.cwd.mkdir()
    run.log_dir.mkdir()
    run.processed_dir.mkdir()
    return run


@pytest.fixture
def start_server(server_run: ServerRun) -> Iterator[Any]:
    """Factory that starts python -m src.api.server with its options."""
    started: List[ServerProcess] = []

    def start(port: str, script: Optional[Path] = None) -> ServerProcess:
        entry: List[str] = (
            ["-m", "src.api.server"] if script is None else [str(script)])
        process: ServerProcess = ServerProcess(
            entry + ["--port", port,
                     "--log_dir", str(server_run.log_dir),
                     "--processed_dir", str(server_run.processed_dir)],
            server_run.cwd)
        started.append(process)
        return process

    yield start
    for process in started:
        process.kill()


@pytest.fixture
def connect() -> Any:
    """Factory of clients for a server started in a child process."""
    return ApiClient


@pytest.fixture
def free_port() -> int:
    """A port of 127.0.0.1 that nobody listens on right now."""
    probe: socket.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port: int = probe.getsockname()[1]
    probe.close()
    return port


def listen_on(port: int) -> Optional[socket.socket]:
    """Occupy a port of 127.0.0.1 like another program; None if taken."""
    blocker: socket.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        blocker.bind(("127.0.0.1", port))
    except OSError:
        blocker.close()
        return None
    blocker.listen(1)
    return blocker


@pytest.fixture
def occupy() -> Iterator[Any]:
    """Factory that keeps ports busy until the test ends."""
    held: List[socket.socket] = []

    def hold(port: int) -> None:
        blocker: Optional[socket.socket] = listen_on(port)
        if blocker is not None:
            held.append(blocker)

    yield hold
    for blocker in held:
        blocker.close()
