"""Edge-case tests of block 9: the run log (RunLog and RunLogInput)."""
import io
import json
import os
import re
import resource
import signal
import stat
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pytest
from pydantic import ValidationError

from src.logs.run_log import RunLog
from src.shared.defaults import (DEFAULT_LOG_DIR, LOG_FILE_SUFFIX,
                                 LOG_FINAL_TYPE, LOG_TIME_FORMAT, LOG_TYPES,
                                 LOG_WRITE_FAILED_MESSAGE, NO_LOG_FILE)
from src.shared.models import RunLogInput

FILE_NAME_PATTERN: str = (
    r"^(?P<command>[a-z_]+)_"
    r"(?P<stamp>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})\.jsonl$"
)
CLI_COMMANDS: List[str] = [
    "index",
    "search",
    "search_dataset",
    "answer",
    "answer_dataset",
    "evaluate",
]
NON_FINAL_TYPES: List[str] = ["warning", "error", "info"]
SKIP_IF_ROOT: Any = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="permission bits do not stop root",
)


def make_event(
    event_type: str, message: str, question_id: Optional[str] = None
) -> "RunLogInput":
    """Build a valid run log event.

    Args:
        event_type: One of warning, error, info or final.
        message: The text of the event.
        question_id: The question the event belongs to, if any.

    Returns:
        The event model.
    """
    return RunLogInput(
        type=event_type, message=message, question_id=question_id
    )


def read_records(path: str) -> List[Dict[str, Any]]:
    """Parse every line of a run file as JSON.

    Args:
        path: Path of the run file.

    Returns:
        One dict per line, in file order.
    """
    raw: bytes = Path(path).read_bytes()
    text: str = raw.decode("utf-8")
    assert text == "" or text.endswith("\n")
    lines: List[str] = text.split("\n")[:-1] if text else []
    records: List[Dict[str, Any]] = []
    line: str
    for line in lines:
        records.append(json.loads(line))
    return records


def messages_of(path: str) -> List[str]:
    """Return the messages of the run file, in file order.

    Args:
        path: Path of the run file.

    Returns:
        The message field of every line.
    """
    record: Dict[str, Any]
    return [record["message"] for record in read_records(path)]


def floor_now() -> datetime:
    """Return the current local time without microseconds.

    Returns:
        The current time truncated to the second.
    """
    return datetime.now().replace(microsecond=0)


def failure_notice_parts() -> Tuple[str, str]:
    """Split the write failure notice around its cause placeholder.

    Returns:
        The fixed text before and after {cause}.
    """
    parts: List[str] = LOG_WRITE_FAILED_MESSAGE.split("{cause}")
    assert len(parts) == 2
    return parts[0], parts[1]


def count_notices(stderr: str) -> int:
    """Count the write failure notices printed on stderr.

    Args:
        stderr: Captured stderr text.

    Returns:
        How many stderr lines are a failure notice.
    """
    prefix: str
    suffix: str
    prefix, suffix = failure_notice_parts()
    line: str
    count: int = 0
    for line in stderr.splitlines():
        if line.startswith(prefix) and line.endswith(suffix):
            count += 1
    return count


def files_in(folder: Path) -> List[Path]:
    """List the regular files of a folder.

    Args:
        folder: The folder to list.

    Returns:
        Its regular files, sorted.
    """
    entry: Path
    return sorted(entry for entry in folder.iterdir() if entry.is_file())


def open_descriptors() -> int:
    """Count the file descriptors open in this process.

    Returns:
        The number of entries of /dev/fd.
    """
    return len(os.listdir("/dev/fd"))


@contextmanager
def file_size_limit(limit: int) -> Iterator[None]:
    """Cap the size files may grow to, like a full disk does.

    A write that would grow a file past the limit fails with an OSError
    (EFBIG) after writing what fits, leaving a half-written line.

    Args:
        limit: Largest file size allowed, in bytes.

    Yields:
        Nothing; the limit is restored on exit.
    """
    old_handler: Any = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    soft: int
    hard: int
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, old_handler)


# ---------------------------------------------------------------------------
# acceptance MUST 1: RunLogInput validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("event_type", ["warning", "error", "info", "final"])
def test_input_accepts_each_log_type(event_type: str) -> None:
    """acceptance MUST 1: the four event types are accepted."""
    event: RunLogInput = make_event(event_type, "index started")
    assert event.type == event_type


def test_log_types_constant_holds_exactly_the_four_types() -> None:
    """outputs: src.shared.defaults LOG_TYPES and LOG_FINAL_TYPE."""
    assert set(LOG_TYPES) == {"warning", "error", "info", "final"}
    assert LOG_FINAL_TYPE == "final"


@pytest.mark.parametrize(
    "event_type", ["debug", "Warning", "ERROR", "", "final ", "critical"]
)
def test_input_rejects_unknown_type(event_type: str) -> None:
    """acceptance MUST 1: a type outside the four is rejected."""
    with pytest.raises(ValidationError):
        make_event(event_type, "chunk skipped")


@pytest.mark.parametrize("message", [b"chunk skipped", 404, None, 3.5])
def test_input_rejects_non_str_message(message: Any) -> None:
    """acceptance MUST 1 / constraints 5: a message that is not a str is
    rejected, never converted."""
    with pytest.raises(ValidationError):
        RunLogInput(type="error", message=message, question_id=None)


@pytest.mark.parametrize("question_id", [7, b"q-7", ["q-7"]])
def test_input_rejects_non_str_question_id(question_id: Any) -> None:
    """outputs: RunLogInput, a question_id that is not a str or None is
    rejected."""
    with pytest.raises(ValidationError):
        RunLogInput(type="info", message="answered", question_id=question_id)


def test_input_rejects_non_str_type() -> None:
    """outputs: RunLogInput, a type that is not a str is rejected."""
    with pytest.raises(ValidationError):
        RunLogInput(type=1, message="answered", question_id=None)


def test_input_question_id_defaults_to_none() -> None:
    """outputs: RunLogInput, question_id is optional and defaults to None."""
    event: RunLogInput = RunLogInput(type="info", message="index started")
    assert event.question_id is None


def test_rejected_input_writes_nothing_between_valid_events(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 1: a rejected event adds no line to the run file."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "index")
    assert run_log.record(make_event("info", "index started")) is True
    with pytest.raises(ValidationError):
        make_event("debug", "tokenizer cache hit")
    assert run_log.record(make_event("final", "index finished")) is True
    assert messages_of(run_log.run_file()) == [
        "index started",
        "index finished",
    ]


def test_rejected_first_input_creates_no_folder(tmp_path: Path) -> None:
    """acceptance MUST 1 / MUST NOT 2: a rejected first event leaves the
    disk untouched."""
    log_dir: Path = tmp_path / "logs"
    run_log: RunLog = RunLog(str(log_dir), "search")
    with pytest.raises(ValidationError):
        RunLogInput(type="warning", message=None, question_id=None)
    assert not log_dir.exists()
    assert run_log.run_file() == NO_LOG_FILE


# ---------------------------------------------------------------------------
# acceptance MUST 2: folder and file of the run
# ---------------------------------------------------------------------------


def test_first_record_creates_log_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2: the first event creates the log folder."""
    log_dir: Path = tmp_path / "logs"
    run_log: RunLog = RunLog(str(log_dir), "index")
    run_log.record(make_event("info", "index started"))
    assert log_dir.is_dir()


def test_first_record_creates_nested_log_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2 / prohibitions 3: a log folder given by argument
    whose parents do not exist is created whole."""
    log_dir: Path = tmp_path / "output" / "runs" / "logs"
    run_log: RunLog = RunLog(str(log_dir), "index")
    assert run_log.record(make_event("info", "index started")) is True
    assert Path(run_log.run_file()).parent.resolve() == log_dir.resolve()


@pytest.mark.parametrize("command", CLI_COMMANDS)
def test_file_name_follows_command_date_time_pattern(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    """acceptance MUST 2 / constraints 4: the file of each CLI command is
    named <command>_<YYYY-MM-DD>_<HH-MM-SS>.jsonl."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), command)
    before: datetime = floor_now()
    run_log.record(make_event("info", f"{command} started"))
    after: datetime = floor_now()
    name: str = Path(run_log.run_file()).name
    match: Optional[re.Match[str]] = re.match(FILE_NAME_PATTERN, name)
    assert match is not None
    assert match.group("command") == command
    stamp: datetime = datetime.strptime(match.group("stamp"), LOG_TIME_FORMAT)
    assert before <= stamp <= after
    assert name.endswith(LOG_FILE_SUFFIX)


def test_file_name_constants() -> None:
    """outputs: src.shared.defaults LOG_FILE_SUFFIX, LOG_TIME_FORMAT and
    NO_LOG_FILE."""
    assert LOG_FILE_SUFFIX == ".jsonl"
    assert LOG_TIME_FORMAT == "%Y-%m-%d_%H-%M-%S"
    assert NO_LOG_FILE == "no file"


def test_file_name_time_is_taken_at_first_record_not_at_init(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2: the date and time of the name are those of the
    first event, not of RunLog creation."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "index")
    time.sleep(1.2)
    before: datetime = floor_now()
    run_log.record(make_event("info", "index started"))
    match: Optional[re.Match[str]] = re.match(
        FILE_NAME_PATTERN, Path(run_log.run_file()).name
    )
    assert match is not None
    stamp: datetime = datetime.strptime(match.group("stamp"), LOG_TIME_FORMAT)
    assert stamp >= before


def test_later_events_go_to_the_same_file_across_seconds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2: events recorded in later seconds still go to the
    first file; no second file appears."""
    log_dir: Path = tmp_path / "logs"
    run_log: RunLog = RunLog(str(log_dir), "answer_dataset")
    run_log.record(make_event("info", "answer_dataset started"))
    first_path: str = run_log.run_file()
    time.sleep(1.2)
    run_log.record(make_event("warning", "empty question", "q-3"))
    run_log.record(make_event("final", "answered 3 questions"))
    assert run_log.run_file() == first_path
    assert files_in(log_dir) == [Path(first_path)]
    assert len(read_records(first_path)) == 3


def test_existing_log_folder_with_earlier_run_is_reused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2 / MUST NOT 4: a log folder that already holds the
    file of an earlier run gets a new file and the old one is untouched."""
    log_dir: Path = tmp_path / "logs"
    log_dir.mkdir()
    old_file: Path = log_dir / "index_2026-12-08_10-00-00.jsonl"
    old_bytes: bytes = (
        b'{"time": "2026-12-08_10-00-00", "type": "final", '
        b'"message": "index finished", "question_id": null}\n'
    )
    old_file.write_bytes(old_bytes)
    run_log: RunLog = RunLog(str(log_dir), "index")
    assert run_log.record(make_event("info", "index started")) is True
    assert Path(run_log.run_file()) != old_file
    assert old_file.read_bytes() == old_bytes
    assert messages_of(run_log.run_file()) == ["index started"]


def test_log_dir_with_trailing_slash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """prohibitions 3: a log folder argument typed with a trailing slash
    is used as that folder."""
    log_dir: Path = tmp_path / "logs"
    run_log: RunLog = RunLog(str(log_dir) + "/", "search")
    assert run_log.record(make_event("info", "search started")) is True
    assert Path(run_log.run_file()).parent.resolve() == log_dir.resolve()


def test_file_is_written_only_inside_given_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """prohibitions 3: the folder comes from the argument; nothing is
    created in the working directory."""
    working_dir: Path = tmp_path / "repo"
    working_dir.mkdir()
    monkeypatch.chdir(working_dir)
    log_dir: Path = tmp_path / "elsewhere" / "logs"
    run_log: RunLog = RunLog(str(log_dir), "evaluate")
    run_log.record(make_event("final", "recall@5: 0.82"))
    assert list(working_dir.iterdir()) == []
    assert Path(run_log.run_file()).parent.resolve() == log_dir.resolve()


def test_default_log_dir_is_relative_to_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """outputs of block 1: DEFAULT_LOG_DIR is "logs" and the run file is
    created under it in the working directory."""
    assert DEFAULT_LOG_DIR == "logs"
    monkeypatch.chdir(tmp_path)
    run_log: RunLog = RunLog(DEFAULT_LOG_DIR, "index")
    assert run_log.record(make_event("info", "index started")) is True
    assert Path(run_log.run_file()).resolve().parent == (
        tmp_path / "logs"
    ).resolve()


# ---------------------------------------------------------------------------
# acceptance MUST 3: one whole JSON line per event
# ---------------------------------------------------------------------------


def test_each_event_adds_one_json_line_with_its_fields(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 3: one line with exactly time, type, message and
    question_id."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "answer")
    run_log.record(make_event("error", "model not found", "q-42"))
    records: List[Dict[str, Any]] = read_records(run_log.run_file())
    assert len(records) == 1
    assert set(records[0]) == {"time", "type", "message", "question_id"}
    assert records[0]["type"] == "error"
    assert records[0]["message"] == "model not found"
    assert records[0]["question_id"] == "q-42"


def test_question_id_none_is_null_in_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 3: a missing question_id is written as JSON null."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "index")
    run_log.record(RunLogInput(type="info", message="index started"))
    line: str = Path(run_log.run_file()).read_text(encoding="utf-8")
    assert json.loads(line)["question_id"] is None


def test_time_field_uses_log_time_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 3: the time of each line is the record time in
    LOG_TIME_FORMAT."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "search")
    before: datetime = floor_now()
    run_log.record(make_event("info", "search started"))
    after: datetime = floor_now()
    stamp: datetime = datetime.strptime(
        read_records(run_log.run_file())[0]["time"], LOG_TIME_FORMAT
    )
    assert before <= stamp <= after


def test_n_events_of_every_type_give_n_whole_lines_in_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 3: after n events the file has n whole lines, in
    record order."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "search_dataset")
    types: List[str] = ["info", "warning", "error", "final"]
    expected: List[str] = []
    index: int
    for index in range(200):
        message: str = f"question q-{index} searched"
        expected.append(message)
        assert run_log.record(
            make_event(types[index % 4], message, f"q-{index}")
        ) is True
    assert messages_of(run_log.run_file()) == expected


def test_multiline_message_stays_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 3 / descriptions 3: a multi-line message, like the
    text of a ValidationError, is still one line of the file."""
    message: str = (
        "1 validation error for RunLogInput\ntype\n"
        "  Input should be 'warning', 'error', 'info' or 'final'\r\n"
        "\tend"
    )
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "search_dataset")
    run_log.record(make_event("error", message))
    run_log.record(make_event("info", "next question"))
    assert messages_of(run_log.run_file()) == [message, "next question"]


def test_non_ascii_message_round_trips(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 3 / descriptions 3: a question with accents and
    symbols is kept exactly."""
    message: str = "¿Qué hace PagedAttention en vLLM? → bloques de 16 tokens ✓"
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "answer")
    assert run_log.record(make_event("info", message, "q-ñ")) is True
    record: Dict[str, Any] = read_records(run_log.run_file())[0]
    assert record["message"] == message
    assert record["question_id"] == "q-ñ"


def test_message_with_undecodable_file_name_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """acceptance MUST 3 / prohibitions 5 / descriptions 3: a warning about
    a corpus file whose name is not UTF-8 (os.listdir gives a lone
    surrogate) is written as a whole line and never raises."""
    stderr_stream: io.TextIOWrapper = io.TextIOWrapper(
        io.BytesIO(),
        encoding="utf-8",
        errors="backslashreplace",
        write_through=True,
    )
    monkeypatch.setattr(sys, "stderr", stderr_stream)
    message: str = "cannot read data/raw/vllm-0.10.1/docs/caf\udce9.md"
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "index")
    assert run_log.record(make_event("warning", message)) is True
    assert run_log.record(make_event("info", "index going on")) is True
    assert messages_of(run_log.run_file()) == [message, "index going on"]


def test_empty_message_is_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 3: an empty message (minimum str) still adds one
    whole line."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "answer")
    assert run_log.record(make_event("warning", "", "")) is True
    record: Dict[str, Any] = read_records(run_log.run_file())[0]
    assert record["message"] == ""
    assert record["question_id"] == ""


def test_message_holding_a_full_chunk_is_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 3 / prohibitions 2: a message carrying a whole
    2000-character chunk of Python code is one whole line."""
    code: str = 'def forward(self, x: "Tensor") -> "Tensor":\n    return x\n'
    message: str = (code * 50)[:2000]
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "search")
    assert run_log.record(make_event("info", message, "q-1")) is True
    assert messages_of(run_log.run_file()) == [message]


def test_concurrent_records_give_whole_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 3: several threads recording at once give exactly n
    whole lines, each event once, in each thread's order."""
    threads_count: int = 8
    per_thread: int = 100
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "answer_dataset")
    barrier: threading.Barrier = threading.Barrier(threads_count)
    results: List[bool] = []
    results_lock: threading.Lock = threading.Lock()

    def worker(worker_id: int) -> None:
        """Record per_thread events of one worker."""
        barrier.wait()
        index: int
        for index in range(per_thread):
            delivered: bool = run_log.record(
                make_event(
                    "info",
                    f"question {worker_id}-{index} answered",
                    f"q-{worker_id}-{index}",
                )
            )
            with results_lock:
                results.append(delivered)

    threads: List[threading.Thread] = [
        threading.Thread(target=worker, args=(worker_id,))
        for worker_id in range(threads_count)
    ]
    thread: threading.Thread
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [True] * (threads_count * per_thread)
    records: List[Dict[str, Any]] = read_records(run_log.run_file())
    assert len(records) == threads_count * per_thread
    seen: Dict[int, List[int]] = {}
    record: Dict[str, Any]
    for record in records:
        worker_part: str
        index_part: str
        worker_part, index_part = record["question_id"][2:].split("-")
        seen.setdefault(int(worker_part), []).append(int(index_part))
    worker_id: int
    for worker_id in range(threads_count):
        assert seen[worker_id] == list(range(per_thread))


def test_concurrent_first_events_create_a_single_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2 and 3: threads whose first events race create one
    folder and one file holding every event."""
    threads_count: int = 16
    log_dir: Path = tmp_path / "logs"
    run_log: RunLog = RunLog(str(log_dir), "search_dataset")
    barrier: threading.Barrier = threading.Barrier(threads_count)
    results: List[bool] = []
    results_lock: threading.Lock = threading.Lock()

    def worker(worker_id: int) -> None:
        """Record one first event at the same time as the others."""
        barrier.wait()
        delivered: bool = run_log.record(
            make_event("info", f"worker {worker_id} started")
        )
        with results_lock:
            results.append(delivered)

    threads: List[threading.Thread] = [
        threading.Thread(target=worker, args=(worker_id,))
        for worker_id in range(threads_count)
    ]
    thread: threading.Thread
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [True] * threads_count
    assert len(files_in(log_dir)) == 1
    assert sorted(messages_of(run_log.run_file())) == sorted(
        f"worker {worker_id} started" for worker_id in range(threads_count)
    )


def test_half_written_line_is_removed_after_failed_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 3: a write cut by a full disk leaves no partial line
    and the event is written whole on the next call."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "index")
    assert run_log.record(make_event("info", "index started")) is True
    path: Path = Path(run_log.run_file())
    before: bytes = path.read_bytes()
    long_message: str = "skipped data/raw/vllm-0.10.1/" + "x" * 400 + ".md"
    with file_size_limit(len(before) + 10):
        delivered: bool = run_log.record(make_event("warning", long_message))
    assert delivered is False
    assert path.read_bytes() == before
    assert run_log.record(make_event("final", "index finished")) is True
    assert messages_of(str(path)) == [
        "index started",
        long_message,
        "index finished",
    ]


def test_failed_first_write_leaves_no_partial_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 3 / MUST NOT 1: when the very first write is cut,
    the retry leaves only whole lines in order."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "search")
    with file_size_limit(0):
        delivered: bool = run_log.record(make_event("info", "search started"))
    assert delivered is False
    assert run_log.record(make_event("final", "3 sources found")) is True
    assert messages_of(run_log.run_file()) == [
        "search started",
        "3 sources found",
    ]


# ---------------------------------------------------------------------------
# acceptance MUST 4 / MUST NOT 3: stderr and stdout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("event_type", NON_FINAL_TYPES)
def test_non_final_event_goes_to_stderr_with_type_prefix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], event_type: str
) -> None:
    """acceptance MUST 4: a warning, error or info is printed on stderr as
    '<type>: <message>'."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "index")
    run_log.record(make_event(event_type, "file skipped: setup.cfg"))
    captured: Any = capsys.readouterr()
    assert captured.err.splitlines() == [
        f"{event_type}: file skipped: setup.cfg"
    ]


def test_stderr_line_ends_with_question_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 4: with a question_id the stderr line ends with
    ' (question_id: <id>)'."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "answer_dataset")
    run_log.record(make_event("error", "context too long", "q-17"))
    captured: Any = capsys.readouterr()
    assert captured.err.splitlines() == [
        "error: context too long (question_id: q-17)"
    ]


def test_empty_question_id_is_still_shown_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 4: an empty question_id is not None, so its suffix
    is printed."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "answer_dataset")
    run_log.record(make_event("warning", "empty question", ""))
    captured: Any = capsys.readouterr()
    assert captured.err.splitlines() == [
        "warning: empty question (question_id: )"
    ]


@pytest.mark.parametrize("event_type", NON_FINAL_TYPES)
def test_non_final_event_never_goes_to_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], event_type: str
) -> None:
    """acceptance MUST NOT 3: a warning, error or info never reaches
    stdout."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "search")
    run_log.record(make_event(event_type, "no source found", "q-2"))
    assert capsys.readouterr().out == ""


def test_final_event_goes_only_to_stdout_without_prefix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 4 / MUST NOT 3: final prints only its message on
    stdout and nothing on stderr."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "index")
    run_log.record(make_event("final", "indexed 1342 files, 15873 chunks"))
    captured: Any = capsys.readouterr()
    assert captured.out.splitlines() == ["indexed 1342 files, 15873 chunks"]
    assert captured.err == ""


def test_final_event_with_question_id_has_no_suffix_on_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 4: a final event with question_id prints only its
    message on stdout."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "answer")
    run_log.record(make_event("final", "answer written", "q-9"))
    captured: Any = capsys.readouterr()
    assert captured.out.splitlines() == ["answer written"]
    assert captured.err == ""


def test_record_returns_true_when_event_reaches_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 4 / outputs: RunLog.record delivers the bool True
    when the event reached the file."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "index")
    delivered: bool = run_log.record(make_event("info", "index started"))
    assert delivered is True


# ---------------------------------------------------------------------------
# acceptance MUST 5: run_file
# ---------------------------------------------------------------------------


def test_run_file_is_no_file_before_first_event(tmp_path: Path) -> None:
    """acceptance MUST 5: before any event run_file delivers NO_LOG_FILE."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "evaluate")
    assert run_log.run_file() == NO_LOG_FILE


def test_run_file_returns_existing_path_after_first_event(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 5: after the first event run_file is the path of
    the file that holds it."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "evaluate")
    run_log.record(make_event("info", "evaluate started"))
    path: str = run_log.run_file()
    assert isinstance(path, str)
    assert Path(path).is_file()
    assert messages_of(path) == ["evaluate started"]


def test_run_file_is_stable_over_repeated_calls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 5: repeated run_file calls give the same path."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "search")
    run_log.record(make_event("info", "search started"))
    first: str = run_log.run_file()
    assert run_log.run_file() == first
    assert run_log.run_file() == first


def test_run_file_is_no_file_while_folder_cannot_be_created(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """outputs: RunLog.run_file is NO_LOG_FILE when no event could create
    the file."""
    log_dir: Path = tmp_path / "logs"
    log_dir.write_text("not a folder\n", encoding="utf-8")
    run_log: RunLog = RunLog(str(log_dir), "index")
    run_log.record(make_event("info", "index started"))
    assert run_log.run_file() == NO_LOG_FILE


# ---------------------------------------------------------------------------
# acceptance MUST NOT 1 and 5: write failures
# ---------------------------------------------------------------------------


def test_record_does_not_raise_when_folder_is_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 1 / prohibitions 5: a log folder path taken by a
    regular file makes record deliver False, never raise."""
    log_dir: Path = tmp_path / "logs"
    log_dir.write_text("stray file\n", encoding="utf-8")
    run_log: RunLog = RunLog(str(log_dir), "index")
    assert run_log.record(make_event("error", "index failed")) is False


def test_record_does_not_raise_when_parent_is_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 1 / prohibitions 5: a log folder under a regular
    file makes record deliver False, never raise."""
    blocker: Path = tmp_path / "output"
    blocker.write_text("stray file\n", encoding="utf-8")
    run_log: RunLog = RunLog(str(blocker / "logs"), "search")
    assert run_log.record(make_event("info", "search started")) is False


def test_failed_event_still_goes_to_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 1 / MUST 4: an event that did not reach the file
    is still printed on stderr."""
    log_dir: Path = tmp_path / "logs"
    log_dir.write_text("stray file\n", encoding="utf-8")
    run_log: RunLog = RunLog(str(log_dir), "answer")
    run_log.record(make_event("error", "model not loaded", "q-1"))
    captured: Any = capsys.readouterr()
    assert "error: model not loaded (question_id: q-1)" in (
        captured.err.splitlines()
    )


def test_failure_notice_carries_a_cause(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 1: the failure warning follows
    LOG_WRITE_FAILED_MESSAGE with a non-empty cause."""
    log_dir: Path = tmp_path / "logs"
    log_dir.write_text("stray file\n", encoding="utf-8")
    run_log: RunLog = RunLog(str(log_dir), "index")
    run_log.record(make_event("info", "index started"))
    prefix: str
    suffix: str
    prefix, suffix = failure_notice_parts()
    lines: List[str] = [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith(prefix) and line.endswith(suffix)
    ]
    assert len(lines) == 1
    assert len(lines[0]) > len(prefix) + len(suffix)


@SKIP_IF_ROOT
def test_failure_notice_cause_is_permission_denied_for_read_only_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 1: the cause is the strerror of the OSError."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "index")
    run_log.record(make_event("info", "index started"))
    path: Path = Path(run_log.run_file())
    path.chmod(stat.S_IRUSR)
    try:
        run_log.record(make_event("info", "chunking data/raw"))
    finally:
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert LOG_WRITE_FAILED_MESSAGE.format(cause="Permission denied") in (
        capsys.readouterr().err.splitlines()
    )


def test_kept_events_are_written_in_order_when_folder_frees(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 1: events kept in memory are written before the
    new one, in their original order, once the write works."""
    log_dir: Path = tmp_path / "logs"
    log_dir.write_text("stray file\n", encoding="utf-8")
    run_log: RunLog = RunLog(str(log_dir), "index")
    assert run_log.record(make_event("info", "index started")) is False
    assert run_log.record(make_event("warning", "skipped a.cfg")) is False
    log_dir.unlink()
    assert run_log.record(make_event("final", "index finished")) is True
    assert messages_of(run_log.run_file()) == [
        "index started",
        "skipped a.cfg",
        "index finished",
    ]


@SKIP_IF_ROOT
def test_kept_events_are_written_in_order_after_file_turns_writable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 1 / MUST NOT 4: a mid-run failure keeps events,
    then writes them in order after the earlier lines, which stay byte for
    byte the same."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "answer_dataset")
    assert run_log.record(make_event("info", "answer_dataset started"))
    path: Path = Path(run_log.run_file())
    before: bytes = path.read_bytes()
    path.chmod(stat.S_IRUSR)
    try:
        assert run_log.record(make_event("info", "q-1 answered", "q-1")) is (
            False
        )
        assert run_log.record(make_event("error", "q-2 failed", "q-2")) is (
            False
        )
    finally:
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert run_log.record(make_event("final", "2 questions done")) is True
    assert path.read_bytes().startswith(before)
    assert messages_of(str(path)) == [
        "answer_dataset started",
        "q-1 answered",
        "q-2 failed",
        "2 questions done",
    ]


@SKIP_IF_ROOT
def test_first_event_in_read_only_folder_is_kept_and_retried(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 1 / MUST 5: an existing log folder where the
    file cannot be created gives False and no file, then the retry writes
    every event."""
    log_dir: Path = tmp_path / "logs"
    log_dir.mkdir()
    log_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    run_log: RunLog = RunLog(str(log_dir), "search_dataset")
    try:
        assert run_log.record(make_event("info", "started")) is False
        assert run_log.run_file() == NO_LOG_FILE
    finally:
        log_dir.chmod(stat.S_IRWXU)
    assert run_log.record(make_event("final", "done")) is True
    assert messages_of(run_log.run_file()) == ["started", "done"]


@SKIP_IF_ROOT
def test_final_event_during_failure_stays_off_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 3 / MUST NOT 1: a final event whose write fails
    still goes only to stdout; stderr holds just the failure notice."""
    log_dir: Path = tmp_path / "logs"
    log_dir.mkdir()
    log_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    run_log: RunLog = RunLog(str(log_dir), "index")
    try:
        delivered: bool = run_log.record(make_event("final", "index done"))
    finally:
        log_dir.chmod(stat.S_IRWXU)
    captured: Any = capsys.readouterr()
    assert delivered is False
    assert captured.out.splitlines() == ["index done"]
    assert "index done" not in captured.err
    assert count_notices(captured.err) == 1


def test_failure_notice_is_printed_once_over_many_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 5: five failed writes print one notice."""
    log_dir: Path = tmp_path / "logs"
    log_dir.write_text("stray file\n", encoding="utf-8")
    run_log: RunLog = RunLog(str(log_dir), "search_dataset")
    index: int
    for index in range(5):
        run_log.record(make_event("info", f"q-{index} searched", f"q-{index}"))
    assert count_notices(capsys.readouterr().err) == 1


@SKIP_IF_ROOT
def test_failure_notice_not_repeated_after_recovery_and_new_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 5: fail, recover, fail again: still one notice
    for the RunLog."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "answer_dataset")
    run_log.record(make_event("info", "started"))
    path: Path = Path(run_log.run_file())
    try:
        path.chmod(stat.S_IRUSR)
        assert run_log.record(make_event("info", "q-1 answered")) is False
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
        assert run_log.record(make_event("info", "q-2 answered")) is True
        path.chmod(stat.S_IRUSR)
        assert run_log.record(make_event("info", "q-3 answered")) is False
    finally:
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert count_notices(capsys.readouterr().err) == 1
    assert run_log.record(make_event("final", "done")) is True
    assert messages_of(str(path)) == [
        "started",
        "q-1 answered",
        "q-2 answered",
        "q-3 answered",
        "done",
    ]


def test_each_run_log_prints_its_own_notice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 5: the once-only notice is per RunLog, so two
    failing RunLogs print one each."""
    log_dir: Path = tmp_path / "logs"
    log_dir.write_text("stray file\n", encoding="utf-8")
    index_log: RunLog = RunLog(str(log_dir), "index")
    search_log: RunLog = RunLog(str(log_dir), "search")
    index_log.record(make_event("info", "index started"))
    search_log.record(make_event("info", "search started"))
    index_log.record(make_event("info", "index going on"))
    search_log.record(make_event("info", "search going on"))
    assert count_notices(capsys.readouterr().err) == 2


# ---------------------------------------------------------------------------
# acceptance MUST NOT 2: nothing created before the first event
# ---------------------------------------------------------------------------


def test_init_creates_nothing(tmp_path: Path) -> None:
    """acceptance MUST NOT 2: RunLog.__init__ creates no folder or file."""
    log_dir: Path = tmp_path / "logs"
    RunLog(str(log_dir), "index")
    assert not log_dir.exists()
    assert list(tmp_path.iterdir()) == []


def test_run_file_creates_nothing(tmp_path: Path) -> None:
    """acceptance MUST NOT 2: RunLog.run_file creates no folder or file."""
    log_dir: Path = tmp_path / "logs"
    run_log: RunLog = RunLog(str(log_dir), "search")
    run_log.run_file()
    run_log.run_file()
    assert not log_dir.exists()


def test_init_does_not_fail_on_unusable_log_dir(tmp_path: Path) -> None:
    """outputs: RunLog.__init__ never fails, even when the folder path is
    taken by a file; and it does not touch that file."""
    log_dir: Path = tmp_path / "logs"
    log_dir.write_text("stray file\n", encoding="utf-8")
    run_log: RunLog = RunLog(str(log_dir), "index")
    assert run_log.run_file() == NO_LOG_FILE
    assert log_dir.read_text(encoding="utf-8") == "stray file\n"


# ---------------------------------------------------------------------------
# acceptance MUST NOT 4: earlier lines never change
# ---------------------------------------------------------------------------


def test_earlier_bytes_stay_identical_after_each_event(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 4: after each event the earlier content is a
    byte-for-byte prefix of the file."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "search_dataset")
    run_log.record(make_event("info", "search_dataset started"))
    path: Path = Path(run_log.run_file())
    previous: bytes = path.read_bytes()
    index: int
    for index in range(20):
        run_log.record(
            make_event("warning", f"q-{index}: 0 sources", f"q-{index}")
        )
        current: bytes = path.read_bytes()
        assert current.startswith(previous)
        assert current.count(b"\n") == previous.count(b"\n") + 1
        previous = current


def test_earlier_bytes_stay_identical_after_retry_flush(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 4: flushing kept events after a cut write never
    rewrites what was already in the file."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "index")
    run_log.record(make_event("info", "index started"))
    run_log.record(make_event("info", "reading data/raw"))
    path: Path = Path(run_log.run_file())
    before: bytes = path.read_bytes()
    with file_size_limit(len(before) + 5):
        run_log.record(make_event("warning", "skipped vllm/.DS_Store"))
    run_log.record(make_event("final", "index finished"))
    assert path.read_bytes().startswith(before)


# ---------------------------------------------------------------------------
# constraints 16: no resource leaks
# ---------------------------------------------------------------------------


def test_records_leak_no_file_descriptors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """constraints 16: recording many events does not grow the number of
    open file descriptors."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "search_dataset")
    index: int
    for index in range(10):
        run_log.record(make_event("info", f"q-{index} searched"))
    open_after_ten: int = open_descriptors()
    for index in range(10, 110):
        run_log.record(make_event("info", f"q-{index} searched"))
    assert open_descriptors() == open_after_ten


def test_failed_writes_leak_no_file_descriptors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """constraints 16: failed writes (cut by a full disk) do not leave
    file descriptors open."""
    run_log: RunLog = RunLog(str(tmp_path / "logs"), "index")
    run_log.record(make_event("info", "index started"))
    size: int = Path(run_log.run_file()).stat().st_size
    with file_size_limit(size + 5):
        run_log.record(make_event("warning", "skipped a long path " * 10))
    open_after_first: int = open_descriptors()
    index: int
    with file_size_limit(size + 5):
        for index in range(20):
            run_log.record(
                make_event("warning", f"skipped file {index} " * 10)
            )
    assert open_descriptors() == open_after_first


# ---------------------------------------------------------------------------
# acceptance MUST 2: another run of the same command in the same second
# ---------------------------------------------------------------------------

NUMBERED_NAME_PATTERN: str = (
    r"^(?P<command>[a-z_]+)_"
    r"(?P<stamp>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})"
    r"(?:_(?P<number>\d+))?\.jsonl$"
)
EARLIER_RUN_BYTES: bytes = (
    b'{"time": "2026-12-09_10-00-00", "type": "info", '
    b'"message": "search started", "question_id": null}\n'
)


def wait_for_fresh_second() -> None:
    """Sleep until a new second has just started.

    The first events recorded right after it take a few milliseconds, so
    they all fall in that same second.
    """
    now: float = time.time()
    time.sleep(1.0 - (now - int(now)) + 0.01)


def run_name(command: str, stamp: str, number: int) -> str:
    """Build the expected file name of the n-th run of a second.

    Args:
        command: The CLI command of the run.
        stamp: The time of the first event, in LOG_TIME_FORMAT.
        number: 1 for the first run of that second (no number), 2 or more
            for the later ones.

    Returns:
        The file name, with LOG_FILE_SUFFIX.
    """
    if number == 1:
        return f"{command}_{stamp}{LOG_FILE_SUFFIX}"
    return f"{command}_{stamp}_{number}{LOG_FILE_SUFFIX}"


def stamp_of(path: str) -> str:
    """Return the time stamp written in the name of a run file.

    Args:
        path: Path of the run file, with or without a run number.

    Returns:
        The <YYYY-MM-DD>_<HH-MM-SS> part of the name.
    """
    match: Optional[re.Match[str]] = re.match(
        NUMBERED_NAME_PATTERN, Path(path).name
    )
    assert match is not None
    return match.group("stamp")


def test_second_run_in_same_second_gets_number_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2: a second RunLog of the same command whose first
    event falls in the same second gets _2 before the suffix."""
    log_dir: Path = tmp_path / "logs"
    first_log: RunLog = RunLog(str(log_dir), "index")
    second_log: RunLog = RunLog(str(log_dir), "index")
    wait_for_fresh_second()
    assert first_log.record(make_event("info", "index started")) is True
    assert second_log.record(make_event("info", "index started")) is True
    stamp: str = stamp_of(first_log.run_file())
    assert stamp_of(second_log.run_file()) == stamp
    assert Path(first_log.run_file()).name == run_name("index", stamp, 1)
    assert Path(second_log.run_file()).name == run_name("index", stamp, 2)
    assert Path(second_log.run_file()).parent.resolve() == log_dir.resolve()


def test_four_runs_in_same_second_get_consecutive_numbers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2 / constraints 4: four runs of search_dataset (a
    command with an underscore) in the same second get no number, _2, _3
    and _4, and nothing else is created."""
    log_dir: Path = tmp_path / "logs"
    run_logs: List[RunLog] = [
        RunLog(str(log_dir), "search_dataset") for _ in range(4)
    ]
    wait_for_fresh_second()
    run_log: RunLog
    for run_log in run_logs:
        assert run_log.record(
            make_event("info", "search_dataset started")
        ) is True
    stamp: str = stamp_of(run_logs[0].run_file())
    names: List[str] = [Path(run_log.run_file()).name for run_log in run_logs]
    number: int
    assert names == [
        run_name("search_dataset", stamp, number) for number in range(1, 5)
    ]
    assert [path.name for path in files_in(log_dir)] == sorted(names)


def test_interleaved_records_stay_in_each_run_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2 and 3: two runs of the same command in the same
    second recording in turns write each event only in its own file, in
    its own order."""
    log_dir: Path = tmp_path / "logs"
    first_log: RunLog = RunLog(str(log_dir), "answer_dataset")
    second_log: RunLog = RunLog(str(log_dir), "answer_dataset")
    wait_for_fresh_second()
    first_log.record(make_event("info", "run 1: answer_dataset started"))
    second_log.record(make_event("info", "run 2: answer_dataset started"))
    first_log.record(make_event("info", "run 1: q-1 answered", "q-1"))
    second_log.record(make_event("warning", "run 2: empty question", "q-1"))
    first_log.record(make_event("error", "run 1: context too long", "q-2"))
    second_log.record(make_event("final", "run 2: answered 1 question"))
    first_log.record(make_event("final", "run 1: answered 2 questions"))
    assert stamp_of(first_log.run_file()) == stamp_of(second_log.run_file())
    assert messages_of(first_log.run_file()) == [
        "run 1: answer_dataset started",
        "run 1: q-1 answered",
        "run 1: context too long",
        "run 1: answered 2 questions",
    ]
    assert messages_of(second_log.run_file()) == [
        "run 2: answer_dataset started",
        "run 2: empty question",
        "run 2: answered 1 question",
    ]
    assert len(files_in(log_dir)) == 2


def test_run_file_of_each_run_stays_its_own_after_interleaving(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2 and 5: after interleaved records, run_file of each
    run is still the path it got at its first event, and they differ."""
    log_dir: Path = tmp_path / "logs"
    first_log: RunLog = RunLog(str(log_dir), "search")
    second_log: RunLog = RunLog(str(log_dir), "search")
    wait_for_fresh_second()
    first_log.record(make_event("info", "search started"))
    first_path: str = first_log.run_file()
    second_log.record(make_event("info", "search started"))
    second_path: str = second_log.run_file()
    assert first_path != second_path
    index: int
    for index in range(5):
        first_log.record(make_event("info", f"query {index} searched"))
        second_log.record(make_event("info", f"query {index} searched"))
    assert first_log.run_file() == first_path
    assert second_log.run_file() == second_path
    assert Path(first_path).is_file()
    assert Path(second_path).is_file()


def test_second_run_does_not_cut_or_change_first_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2 / MUST NOT 4: the first events of a second run in
    the same second leave the file of the first run byte for byte the
    same."""
    log_dir: Path = tmp_path / "logs"
    first_log: RunLog = RunLog(str(log_dir), "index")
    second_log: RunLog = RunLog(str(log_dir), "index")
    wait_for_fresh_second()
    first_log.record(make_event("info", "index started"))
    first_log.record(make_event("warning", "skipped vllm/.DS_Store"))
    first_path: Path = Path(first_log.run_file())
    before: bytes = first_path.read_bytes()
    second_log.record(make_event("info", "index started"))
    second_log.record(make_event("error", "cannot read data/raw"))
    assert stamp_of(str(first_path)) == stamp_of(second_log.run_file())
    assert first_path.read_bytes() == before


@SKIP_IF_ROOT
def test_existing_read_only_file_of_same_second_is_never_opened_for_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2: a read-only file left by another run of search in
    the same second is never opened for writing: the new run delivers True
    in its own _2 file and the old file keeps its bytes."""
    log_dir: Path = tmp_path / "logs"
    log_dir.mkdir()
    wait_for_fresh_second()
    stamp: str = floor_now().strftime(LOG_TIME_FORMAT)
    existing: Path = log_dir / run_name("search", stamp, 1)
    existing.write_bytes(EARLIER_RUN_BYTES)
    existing.chmod(stat.S_IRUSR)
    run_log: RunLog = RunLog(str(log_dir), "search")
    try:
        delivered: bool = run_log.record(make_event("info", "search started"))
    finally:
        existing.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert stamp_of(run_log.run_file()) == stamp
    assert delivered is True
    assert Path(run_log.run_file()).name == run_name("search", stamp, 2)
    assert existing.read_bytes() == EARLIER_RUN_BYTES
    assert messages_of(run_log.run_file()) == ["search started"]


def test_existing_files_with_and_without_number_give_number_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2: when the plain file and the _2 file of that
    second already exist, the new run gets _3 and both stay untouched."""
    log_dir: Path = tmp_path / "logs"
    log_dir.mkdir()
    wait_for_fresh_second()
    stamp: str = floor_now().strftime(LOG_TIME_FORMAT)
    plain: Path = log_dir / run_name("search", stamp, 1)
    numbered: Path = log_dir / run_name("search", stamp, 2)
    plain.write_bytes(EARLIER_RUN_BYTES)
    numbered.write_bytes(EARLIER_RUN_BYTES)
    run_log: RunLog = RunLog(str(log_dir), "search")
    assert run_log.record(make_event("info", "search started")) is True
    assert stamp_of(run_log.run_file()) == stamp
    assert Path(run_log.run_file()).name == run_name("search", stamp, 3)
    assert plain.read_bytes() == EARLIER_RUN_BYTES
    assert numbered.read_bytes() == EARLIER_RUN_BYTES


def test_file_of_longer_command_in_same_second_gives_no_number(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2 / constraints 4: a search_dataset file of the same
    second is another command, so a search run gets the plain name."""
    log_dir: Path = tmp_path / "logs"
    log_dir.mkdir()
    wait_for_fresh_second()
    stamp: str = floor_now().strftime(LOG_TIME_FORMAT)
    other: Path = log_dir / run_name("search_dataset", stamp, 1)
    other.write_bytes(EARLIER_RUN_BYTES)
    run_log: RunLog = RunLog(str(log_dir), "search")
    assert run_log.record(make_event("info", "search started")) is True
    assert stamp_of(run_log.run_file()) == stamp
    assert Path(run_log.run_file()).name == run_name("search", stamp, 1)
    assert other.read_bytes() == EARLIER_RUN_BYTES


def test_concurrent_first_events_of_same_command_get_distinct_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2 and 3: eight runs of search whose first events race
    in the same second get eight distinct files (no number, _2 to _8), each
    holding only its own events in order."""
    runs_count: int = 8
    events_per_run: int = 5
    log_dir: Path = tmp_path / "logs"
    run_logs: List[RunLog] = [
        RunLog(str(log_dir), "search") for _ in range(runs_count)
    ]
    barrier: threading.Barrier = threading.Barrier(runs_count)
    results: List[bool] = []
    results_lock: threading.Lock = threading.Lock()

    def worker(run_id: int) -> None:
        """Record the events of one run at the same time as the others."""
        barrier.wait()
        index: int
        for index in range(events_per_run):
            delivered: bool = run_logs[run_id].record(
                make_event("info", f"run {run_id}: query {index} searched")
            )
            with results_lock:
                results.append(delivered)

    threads: List[threading.Thread] = [
        threading.Thread(target=worker, args=(run_id,))
        for run_id in range(runs_count)
    ]
    wait_for_fresh_second()
    thread: threading.Thread
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [True] * (runs_count * events_per_run)
    paths: List[str] = [run_log.run_file() for run_log in run_logs]
    path: str
    stamps: List[str] = sorted({stamp_of(path) for path in paths})
    assert len(stamps) == 1
    number: int
    assert sorted(Path(path).name for path in paths) == sorted(
        run_name("search", stamps[0], number)
        for number in range(1, runs_count + 1)
    )
    run_id: int
    index: int
    for run_id in range(runs_count):
        assert messages_of(paths[run_id]) == [
            f"run {run_id}: query {index} searched"
            for index in range(events_per_run)
        ]


def test_numbered_run_keeps_its_file_in_later_seconds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST 2: a _2 run whose later events fall in later seconds
    keeps writing to its _2 file; no new file appears."""
    log_dir: Path = tmp_path / "logs"
    first_log: RunLog = RunLog(str(log_dir), "answer_dataset")
    second_log: RunLog = RunLog(str(log_dir), "answer_dataset")
    wait_for_fresh_second()
    first_log.record(make_event("info", "answer_dataset started"))
    second_log.record(make_event("info", "answer_dataset started"))
    second_path: str = second_log.run_file()
    stamp: str = stamp_of(first_log.run_file())
    assert Path(second_path).name == run_name("answer_dataset", stamp, 2)
    time.sleep(1.2)
    assert second_log.record(make_event("info", "q-1 answered", "q-1")) is True
    assert second_log.record(make_event("final", "answered 1 question")) is (
        True
    )
    assert second_log.run_file() == second_path
    assert len(files_in(log_dir)) == 2
    assert messages_of(second_path) == [
        "answer_dataset started",
        "q-1 answered",
        "answered 1 question",
    ]
