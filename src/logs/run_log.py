"""Logs: one JSON Lines file per run, each event also on stderr."""

import json
import os
import sys
import threading
from datetime import datetime
from typing import List, Optional, TextIO

from src.shared.defaults import (LOG_FILE_SUFFIX, LOG_FINAL_TYPE,
                                 LOG_TIME_FORMAT, LOG_WRITE_FAILED_MESSAGE,
                                 NO_LOG_FILE)
from src.shared.models import RunLogInput


class RunLog:
    """Receives the log folder and the command name once and each event
    (already validated as a RunLogInput), appends it to the run file and
    writes it on stderr, delivers the confirmation or the run file path.

    Attributes:
        log_dir: Folder that holds the run files.
        command: Name of the command that makes the run.
        path: Path of the file of this run; None until the first event.
        size: Bytes of the file that were written and are whole lines.
        pending: JSON lines of the events not written in the file yet.
        warned: True once the write failure notice was printed.
        lock: Keeps the lines of several threads from mixing.
    """

    def __init__(self, log_dir: str, command: str) -> None:
        """Store the folder and the command name; create nothing on disk.

        Args:
            log_dir: Folder that holds the run files.
            command: Name of the command that makes the run.
        """
        self.log_dir: str = log_dir
        self.command: str = command
        self.path: Optional[str] = None
        self.size: int = 0
        self.pending: List[str] = []
        self.warned: bool = False
        self.lock: threading.Lock = threading.Lock()

    def record(self, event: RunLogInput) -> bool:
        """Record one event: write it on stderr (stdout for the final
        message) and in the file, after the events kept from a failed write.

        Args:
            event: The event, already validated.

        Returns:
            True if every kept event and this one reached the file, False if
            some stayed in memory.
        """
        with self.lock:
            line: str = json.dumps(
                {
                    "time": datetime.now().strftime(LOG_TIME_FORMAT),
                    "type": event.type,
                    "message": event.message,
                    "question_id": event.question_id,
                },
                ensure_ascii=False,
            )
            self.pending.append(line)
            self._echo(event)
            return self._write_pending()

    def run_file(self) -> str:
        """Deliver the path of the file of this run.

        Returns:
            The path, or NO_LOG_FILE if no event created the file.
        """
        return self.path if self.path is not None else NO_LOG_FILE

    def _open_file(self) -> str:
        """Create the log folder and the file of this run, named
        <command>_<date>_<time>.jsonl; if that name exists, a number
        (_2, _3...) goes before the suffix and the existing file is not
        touched.

        Returns:
            The path of the new file.

        Raises:
            OSError: If the folder or the file cannot be created.
        """
        stamp: str = datetime.now().strftime(LOG_TIME_FORMAT)
        os.makedirs(self.log_dir, exist_ok=True)
        number: int = 1
        while True:
            tail: str = "" if number == 1 else f"_{number}"
            path: str = os.path.join(
                self.log_dir,
                f"{self.command}_{stamp}{tail}{LOG_FILE_SUFFIX}")
            try:
                with open(path, "xb"):
                    pass
            except FileExistsError:
                number += 1
                continue
            break
        self.path = path
        self.size = 0
        return path

    def _write_pending(self) -> bool:
        """Append the kept lines to the file in order, all or none. On
        failure, cut the file back to its last whole line, warn once on
        stderr and keep the lines in memory.

        Returns:
            True if the kept lines were written, False if the write failed.
        """
        data: bytes = "".join(
            line + "\n" for line in self.pending).encode(
            "utf-8", errors="backslashreplace")
        try:
            path: str = (self.path if self.path is not None
                         else self._open_file())
            with open(path, "ab") as file:
                file.truncate(self.size)
                file.write(data)
        except OSError as error:
            if self.path is not None:
                try:
                    os.truncate(self.path, self.size)
                except OSError:
                    pass
            if not self.warned:
                self.warned = True
                cause: str = error.strerror or str(error)
                print(LOG_WRITE_FAILED_MESSAGE.format(cause=cause),
                      file=sys.stderr)
            return False
        self.size += len(data)
        self.pending = []
        return True

    def _echo(self, event: RunLogInput) -> None:
        """Print the event on stderr, or on stdout if it is the final
        message of index.

        Args:
            event: The event to print.
        """
        stream: TextIO = (sys.stdout if event.type == LOG_FINAL_TYPE
                          else sys.stderr)
        text: str = event.message
        if event.type != LOG_FINAL_TYPE:
            text = f"{event.type}: {event.message}"
            if event.question_id is not None:
                text += f" (question_id: {event.question_id})"
        print(text, file=stream)
