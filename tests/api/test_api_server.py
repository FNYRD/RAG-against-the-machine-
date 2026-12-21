"""Tests of reserve_port and main (src/api/server.py), block 18.

main is run with its real entry point, python -m src.api.server, in a
child process with its own empty working folder, log folder and processed
folder (no index), as a user starts it before running index.
"""

import json
import os
import re
import shutil
import socket
import subprocess
import threading
from pathlib import Path
from typing import Any, List, Optional

import pytest

from src.api.server import reserve_port

LISTENING_TEXT: str = "server listening on http://127.0.0.1:"
LISTENING_PATTERN: re.Pattern = re.compile(
    r"server listening on http://127\.0\.0\.1:(\d+)")
CLOSED_TEXT: str = "server closed"
SLOW_SERVER: Path = Path(__file__).resolve().parent / "slow_server.py"
SLOW_MARK: str = "slow answer started"
SLOW_FINISHED: str = "slow answer finished"
QUESTION: str = "How do I enable prefix caching in vLLM?"
INVALID_PORTS: List[str] = ["abc", "70000", "1023", "65536", "1024.5"]
LAST_PORT: int = 65535


def shown_port(line: str) -> int:
    """Port of the start line of the server."""
    found: Optional[re.Match] = LISTENING_PATTERN.search(line)
    assert found is not None, line
    return int(found.group(1))


def open_descriptors() -> int:
    """Number of file descriptors open in this process."""
    return len(os.listdir("/dev/fd"))


def log_lines(log_dir: Path, command: str) -> List[Any]:
    """Every JSON line of the run log files of one command."""
    lines: List[Any] = []
    for path in sorted(log_dir.glob(f"{command}_*.jsonl")):
        for text in path.read_text(encoding="utf-8").splitlines():
            lines.append(json.loads(text))
    return lines


# ----------------------------------------------------------- reserve_port


def test_reserve_port_returns_socket_on_free_port(free_port: int) -> None:
    """outputs: reserve_port (first free socket from port)."""
    reserved: Optional[socket.socket] = reserve_port(free_port)
    assert reserved is not None
    try:
        assert reserved.getsockname()[1] == free_port
    finally:
        reserved.close()


def test_reserve_port_binds_only_loopback(free_port: int) -> None:
    """prohibitions MUST NOT 1; prohibitions 6 (only 127.0.0.1)."""
    reserved: Optional[socket.socket] = reserve_port(free_port)
    assert reserved is not None
    try:
        assert reserved.getsockname()[0] == "127.0.0.1"
    finally:
        reserved.close()


def test_reserve_port_skips_busy_port(free_port: int, occupy: Any) -> None:
    """acceptance MUST 1 (a busy port starts on the next free one)."""
    occupy(free_port)
    reserved: Optional[socket.socket] = reserve_port(free_port)
    assert reserved is not None
    try:
        assert reserved.getsockname()[1] > free_port
    finally:
        reserved.close()


def test_reserve_port_keeps_socket_open(free_port: int) -> None:
    """outputs: reserve_port (the socket is kept open: the port stays
    taken for another program)."""
    reserved: Optional[socket.socket] = reserve_port(free_port)
    assert reserved is not None
    try:
        intruder: socket.socket = socket.socket(socket.AF_INET,
                                                socket.SOCK_STREAM)
        with pytest.raises(OSError):
            intruder.bind(("127.0.0.1", reserved.getsockname()[1]))
        intruder.close()
    finally:
        reserved.close()


def test_reserve_port_last_port_busy_gives_none(occupy: Any) -> None:
    """outputs: reserve_port (None when no port up to 65535 is free)."""
    occupy(LAST_PORT)
    assert reserve_port(LAST_PORT) is None


def test_reserve_port_all_ports_to_the_end_busy_gives_none(
        occupy: Any) -> None:
    """definition: receives (adds 1 up to 65535; none free gives none)."""
    for port in range(LAST_PORT - 3, LAST_PORT + 1):
        occupy(port)
    assert reserve_port(LAST_PORT - 3) is None


def test_reserve_port_accepts_lowest_valid_port() -> None:
    """definition: receives (1024 is a valid port, the default one)."""
    reserved: Optional[socket.socket] = reserve_port(1024)
    if reserved is None:
        pytest.fail("no free port from 1024 to 65535")
    try:
        assert reserved.getsockname()[1] >= 1024
    finally:
        reserved.close()


def test_reserve_port_reuses_port_just_closed(free_port: int) -> None:
    """acceptance MUST 1 (only a busy port moves to the next one: a port
    whose last connection was closed by the server, as after Ctrl+C and a
    restart with the same --port, is free)."""
    listener: socket.socket = socket.socket(socket.AF_INET,
                                            socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", free_port))
    listener.listen(1)
    client: socket.socket = socket.create_connection(
        ("127.0.0.1", free_port))
    connection: socket.socket = listener.accept()[0]
    connection.close()
    client.recv(1)
    client.close()
    listener.close()
    reserved: Optional[socket.socket] = reserve_port(free_port)
    assert reserved is not None
    try:
        assert reserved.getsockname()[1] == free_port
    finally:
        reserved.close()


def test_reserve_port_leaks_no_socket_of_busy_ports(occupy: Any,
                                                    free_port: int) -> None:
    """constraints 16 (no resource leaks): only the returned socket stays
    open after skipping busy ports."""
    for port in range(free_port, free_port + 3):
        occupy(port)
    before: int = open_descriptors()
    reserved: Optional[socket.socket] = reserve_port(free_port)
    assert reserved is not None
    after: int = open_descriptors()
    reserved.close()
    assert after == before + 1


# --------------------------------------------------------- main: bad ports


@pytest.mark.parametrize("port", INVALID_PORTS)
def test_invalid_port_exits_with_code_1(start_server: Any,
                                        port: str) -> None:
    """acceptance MUST 1 (a not valid port exits 1)."""
    assert start_server(port).finish() == 1


@pytest.mark.parametrize("port", INVALID_PORTS)
def test_invalid_port_shows_error_line(start_server: Any, port: str) -> None:
    """acceptance MUST 1 (a not valid port shows "error: <cause>")."""
    process: Any = start_server(port)
    process.finish()
    text: str = process.output() + process.errors()
    assert any(line.startswith("error: ") for line in text.splitlines())


@pytest.mark.parametrize("port", INVALID_PORTS)
def test_invalid_port_has_no_traceback(start_server: Any, port: str) -> None:
    """prohibitions MUST NOT 2; prohibitions 5 (no traceback)."""
    process: Any = start_server(port)
    process.finish()
    assert "Traceback" not in process.output() + process.errors()


def test_invalid_port_error_line_is_on_stderr(start_server: Any) -> None:
    """outputs: run logs (a not valid port is shown as error on stderr)."""
    process: Any = start_server("abc")
    process.finish()
    assert any(line.startswith("error: ")
               for line in process.errors().splitlines())


def test_no_free_port_shows_error(start_server: Any, occupy: Any) -> None:
    """definition: receives (no free port shows "error: no free port")."""
    occupy(LAST_PORT)
    process: Any = start_server(str(LAST_PORT))
    process.finish()
    assert "error: no free port" in (process.output()
                                     + process.errors()).splitlines()


def test_no_free_port_exits_with_code_1(start_server: Any,
                                        occupy: Any) -> None:
    """outputs: main (no free port exits with code 1)."""
    occupy(LAST_PORT)
    assert start_server(str(LAST_PORT)).finish() == 1


# ------------------------------------------------------------ main: start


def test_busy_port_starts_on_next_port_and_shows_it(
        start_server: Any, occupy: Any, free_port: int) -> None:
    """acceptance MUST 1 (busy port: next free one, shown)."""
    occupy(free_port)
    process: Any = start_server(str(free_port))
    assert shown_port(process.wait_line(LISTENING_TEXT)) > free_port


def test_shown_port_answers_health(start_server: Any, occupy: Any,
                                   free_port: int, connect: Any) -> None:
    """acceptance MUST 1 (the shown port is the one served)."""
    occupy(free_port)
    process: Any = start_server(str(free_port))
    port: int = shown_port(process.wait_line(LISTENING_TEXT))
    assert connect(port).wait_listening().get("/health").status == 200


def test_restart_on_same_port_after_ctrl_c(start_server: Any,
                                           free_port: int,
                                           connect: Any) -> None:
    """acceptance MUST 1 (a port freed by the previous run is not busy:
    the restarted server keeps the same --port)."""
    first: Any = start_server(str(free_port))
    first.wait_line(LISTENING_TEXT)
    connect(free_port).wait_listening().get("/health")
    first.interrupt()
    first.finish()
    second: Any = start_server(str(free_port))
    assert shown_port(second.wait_line(LISTENING_TEXT)) == free_port


def test_health_without_index_on_started_server(
        start_server: Any, free_port: int, connect: Any) -> None:
    """outputs: GET /health (no index: index_loaded false); constraints 6
    (GET /health answers 200); constraints 18 (CUDA_VISIBLE_DEVICES empty)."""
    process: Any = start_server(str(free_port))
    port: int = shown_port(process.wait_line(LISTENING_TEXT))
    reply: Any = connect(port).wait_listening().get("/health")
    assert (reply.status, reply.json()) == (
        200, {"index_loaded": False,
              "action_suggest": "no index found: run index"})


def test_search_without_index_on_started_server(
        start_server: Any, free_port: int, connect: Any) -> None:
    """acceptance MUST 2 (503 "run index first" through the real
    search service)."""
    process: Any = start_server(str(free_port))
    port: int = shown_port(process.wait_line(LISTENING_TEXT))
    reply: Any = connect(port).wait_listening().get(
        "/search", {"query": QUESTION, "k": "5"})
    assert (reply.status, reply.json()) == (
        503, {"detail": "run index first"})


def test_nothing_recorded_at_start_without_index(
        start_server: Any, free_port: int, server_run: Any,
        connect: Any) -> None:
    """definition: processes (no previous version: nothing recorded at
    start in the server run logs)."""
    process: Any = start_server(str(free_port))
    connect(shown_port(process.wait_line(LISTENING_TEXT))).wait_listening()
    names: List[str] = [path.name for path in server_run.log_dir.iterdir()]
    assert [name for name in names if name.startswith("server_")] == []


def test_start_recorded_in_given_log_dir(start_server: Any, free_port: int,
                                         server_run: Any) -> None:
    """outputs: run logs (launch_server records the start); prohibitions 3
    (logs go to the given --log_dir)."""
    process: Any = start_server(str(free_port))
    process.wait_line(LISTENING_TEXT)
    assert log_lines(server_run.log_dir, "launch_server") != []


def test_writes_no_file_with_host_and_port(
        start_server: Any, free_port: int, server_run: Any,
        connect: Any) -> None:
    """prohibitions MUST NOT 5 (no file with the server host and port):
    only run logs are written."""
    process: Any = start_server(str(free_port))
    port: int = shown_port(process.wait_line(LISTENING_TEXT))
    connect(port).wait_listening().get("/health")
    process.interrupt()
    process.finish()
    written: List[Path] = [path for path in server_run.cwd.parent.rglob("*")
                           if path.is_file()]
    assert all(path.parent == server_run.log_dir
               and path.suffix == ".jsonl" for path in written)


def test_server_listens_only_on_loopback(start_server: Any,
                                         free_port: int,
                                         connect: Any) -> None:
    """prohibitions MUST NOT 1; prohibitions 6 (checked with lsof once
    GET /health answers)."""
    if shutil.which("lsof") is None:
        pytest.skip("lsof is not installed")
    process: Any = start_server(str(free_port))
    port: int = shown_port(process.wait_line(LISTENING_TEXT))
    connect(port).wait_listening().get("/health")
    listing: str = subprocess.run(
        ["lsof", "-nP", "-a", "-iTCP", "-sTCP:LISTEN",
         "-p", str(process.process.pid)],
        capture_output=True, text=True, timeout=30).stdout
    addresses: List[str] = [line.split()[8] for line in listing.splitlines()
                            if "(LISTEN)" in line]
    assert addresses and all(address.startswith("127.0.0.1:")
                             for address in addresses)


# ---------------------------------------------------------- main: Ctrl+C


def start_idle(start_server: Any, free_port: int, connect: Any) -> Any:
    """Start the server and wait until it listens, with no request."""
    process: Any = start_server(str(free_port))
    connect(shown_port(process.wait_line(LISTENING_TEXT))).wait_listening()
    return process


def test_ctrl_c_idle_prints_only_server_closed(start_server: Any,
                                               free_port: int,
                                               connect: Any) -> None:
    """definition: processes (idle, Ctrl+C only prints "server closed")."""
    process: Any = start_idle(start_server, free_port, connect)
    process.interrupt()
    process.finish()
    assert process.output().strip() == CLOSED_TEXT


def test_ctrl_c_idle_exits_with_code_0(start_server: Any, free_port: int,
                                       connect: Any) -> None:
    """outputs: main (after Ctrl+C it returns normally)."""
    process: Any = start_idle(start_server, free_port, connect)
    process.interrupt()
    assert process.finish() == 0


def test_ctrl_c_idle_has_no_traceback(start_server: Any, free_port: int,
                                      connect: Any) -> None:
    """acceptance MUST 5; prohibitions MUST NOT 2 (no traceback)."""
    process: Any = start_idle(start_server, free_port, connect)
    process.interrupt()
    process.finish()
    assert "Traceback" not in process.output() + process.errors()


def ctrl_c_during_answer(start_server: Any, free_port: int,
                         connect: Any) -> Any:
    """Start the slow server, send /answer, press Ctrl+C mid-request."""
    process: Any = start_server(str(free_port), SLOW_SERVER)
    port: int = shown_port(process.wait_line(LISTENING_TEXT))
    replies: List[Any] = []

    connect(port).wait_listening()

    def send() -> None:
        replies.append(connect(port).get(
            "/answer", {"query": QUESTION, "k": "3"}, timeout=60.0))

    sender: threading.Thread = threading.Thread(target=send, daemon=True)
    sender.start()
    process.wait_line(SLOW_MARK)
    process.interrupt()
    sender.join(60.0)
    process.finish()
    return process, replies


def test_ctrl_c_finishes_request_in_progress(start_server: Any,
                                             free_port: int,
                                             connect: Any) -> None:
    """acceptance MUST 5 (the request in progress is finished)."""
    replies: List[Any] = ctrl_c_during_answer(start_server, free_port,
                                              connect)[1]
    assert [reply.status for reply in replies] == [200]


def test_ctrl_c_prints_server_closed_after_request(start_server: Any,
                                                   free_port: int,
                                                   connect: Any) -> None:
    """acceptance MUST 5 (only then prints "server closed")."""
    process: Any = ctrl_c_during_answer(start_server, free_port, connect)[0]
    lines: List[str] = [line.strip() for line in process.stdout]
    assert SLOW_FINISHED in lines and CLOSED_TEXT in lines
    assert lines.index(SLOW_FINISHED) < lines.index(CLOSED_TEXT)


def test_ctrl_c_during_request_has_no_traceback(start_server: Any,
                                                free_port: int,
                                                connect: Any) -> None:
    """acceptance MUST 5; prohibitions MUST NOT 2 (no traceback)."""
    process: Any = ctrl_c_during_answer(start_server, free_port, connect)[0]
    assert "Traceback" not in process.output() + process.errors()
