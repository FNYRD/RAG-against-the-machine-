"""Api server start on 127.0.0.1, called by its Makefile rule (pending 115)."""

import socket
import sys
from typing import TYPE_CHECKING, Optional, Tuple

import fire
import uvicorn
from fastapi import FastAPI
from fire import decorators
from pydantic import ValidationError

from src.api.routes import create_app
from src.logs.run_log import RunLog
from src.shared.defaults import (API_HOST, DEFAULT_LOG_DIR, DEFAULT_PORT,
                                 DEFAULT_PROCESSED_DIR, LISTENING_MESSAGE,
                                 LOG_ERROR_TYPE, LOG_INFO_TYPE, MAX_PORT,
                                 NO_FREE_PORT_MESSAGE,
                                 SERVER_CLOSED_MESSAGE,
                                 SERVER_ANSWER_LOG_NAME,
                                 SERVER_HEALTH_LOG_NAME,
                                 SERVER_LAUNCH_LOG_NAME,
                                 SERVER_SEARCH_LOG_NAME,
                                 INTERNAL_ERROR_MESSAGE)
from src.shared.models import ActiveIndexInput, RunLogInput, ServerInput

if TYPE_CHECKING:
    from src.services.answer_service import AnswerService


class ServerCommand:
    """Command line of the API server. It only notes the values: the server
    starts once Fire has accepted the whole line.

    Attributes:
        data: The checked values, or None before Fire calls start.
    """

    def __init__(self) -> None:
        """Start with no values."""
        self.data: Optional[ServerInput] = None

    @decorators.SetParseFns(log_dir=str, processed_dir=str)
    def start(self, port: int = DEFAULT_PORT,
              log_dir: str = DEFAULT_LOG_DIR,
              processed_dir: str = DEFAULT_PROCESSED_DIR) -> None:
        """Start the API server on 127.0.0.1.

        Args:
            port: Port asked for.
            log_dir: Folder of the run logs.
            processed_dir: Folder of the index.
        """
        self.data = ServerInput(
            port=port, log_dir=log_dir, processed_dir=processed_dir)


def reserve_port(port: int) -> Optional[socket.socket]:
    """Reserve the first free port from the one asked for.

    Args:
        port: The first port to try.

    Returns:
        The socket bound to the first port that could be reserved, kept
        open, or None when no port up to MAX_PORT could be reserved.
    """
    candidate: int
    for candidate in range(port, MAX_PORT + 1):
        reserved: socket.socket = socket.socket(
            socket.AF_INET, socket.SOCK_STREAM)
        try:
            reserved.setsockopt(socket.SOL_SOCKET,
                                socket.SO_REUSEADDR,
                                1)
            reserved.bind((API_HOST, candidate))
        except OSError:
            reserved.close()
            continue
        return reserved
    return None


def create_services(
        data: ServerInput) -> Tuple["AnswerService", RunLog, RunLog]:
    """Create the answer service and the three run logs of the server.
    Nothing is read or written yet.

    Args:
        data: The values of the command line.

    Returns:
        The answer service, whose search attribute is the search service,
        the run log of /health and the run log of /answer (the same object
        the answer service writes to).
    """
    from src.services.answer_service import AnswerService
    answer_log: RunLog = RunLog(data.log_dir, SERVER_ANSWER_LOG_NAME)
    service: AnswerService = AnswerService(
        answer_log, RunLog(data.log_dir, SERVER_SEARCH_LOG_NAME))
    return service, RunLog(data.log_dir, SERVER_HEALTH_LOG_NAME), answer_log


def main() -> None:
    """Read the command line with Fire and load the active index; a value
    not valid exits with 1.
    """
    data: Optional[ServerInput] = None
    try:
        command: ServerCommand = ServerCommand()
        try:
            fire.Fire(command.start, name="src.api.server")
        except ValidationError as error:
            cause: object = error.errors()[0]["ctx"]["error"]
            print(f"{LOG_ERROR_TYPE}: {cause}", file=sys.stderr)
            sys.exit(1)
        data = command.data
        if data is None:
            return
        launch_log: RunLog = RunLog(data.log_dir, SERVER_LAUNCH_LOG_NAME)
        reserved: Optional[socket.socket] = reserve_port(data.port)
        if reserved is None:
            launch_log.record(RunLogInput(
                type=LOG_ERROR_TYPE, message=NO_FREE_PORT_MESSAGE))
            sys.exit(1)
        launch_log.record(RunLogInput(
            type=LOG_INFO_TYPE,
            message=LISTENING_MESSAGE.format(
                host=API_HOST, port=reserved.getsockname()[1])))
        service: "AnswerService"
        health_log: RunLog
        answer_log: RunLog
        service, health_log, answer_log = create_services(data)
        service.search.active_index(
            ActiveIndexInput(processed_dir=data.processed_dir))
        app: FastAPI = create_app(
            service, health_log, answer_log, data.processed_dir)
        server: uvicorn.Server = uvicorn.Server(uvicorn.Config(app))
        server.run(sockets=[reserved])
    except KeyboardInterrupt:
        pass
    except Exception as error:
        if data:
            answer_log = RunLog(data.log_dir,
                                SERVER_ANSWER_LOG_NAME)
            answer_log.record(RunLogInput(
                type=LOG_ERROR_TYPE,
                message=f"{type(error).__name__}: {error}"))
        print(INTERNAL_ERROR_MESSAGE)
        sys.exit(1)
    print(SERVER_CLOSED_MESSAGE)


if __name__ == "__main__":
    main()
