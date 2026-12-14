"""Api server start on 127.0.0.1, called by its Makefile rule (pending 115)."""

import sys
from typing import TYPE_CHECKING, Optional, Tuple

import fire
from fire import decorators
from pydantic import ValidationError

from src.logs.run_log import RunLog
from src.shared.defaults import (DEFAULT_LOG_DIR, DEFAULT_PORT,
                                 DEFAULT_PROCESSED_DIR, LOG_ERROR_TYPE,
                                 SERVER_ANSWER_LOG_NAME,
                                 SERVER_HEALTH_LOG_NAME,
                                 SERVER_SEARCH_LOG_NAME)
from src.shared.models import ActiveIndexInput, ServerInput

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


def create_services(data: ServerInput) -> Tuple["AnswerService", RunLog]:
    """Create the answer service and the three run logs of the server.
    Nothing is read or written yet.

    Args:
        data: The values of the command line.

    Returns:
        The answer service, whose search attribute is the search service,
        and the run log of /health.
    """
    from src.services.answer_service import AnswerService
    service: AnswerService = AnswerService(
        RunLog(data.log_dir, SERVER_ANSWER_LOG_NAME),
        RunLog(data.log_dir, SERVER_SEARCH_LOG_NAME))
    return service, RunLog(data.log_dir, SERVER_HEALTH_LOG_NAME)


def main() -> None:
    """Read the command line with Fire and load the active index; a value
    not valid exits with 1.
    """
    command: ServerCommand = ServerCommand()
    try:
        fire.Fire(command.start, name="src.api.server")
    except ValidationError as error:
        cause: object = error.errors()[0]["ctx"]["error"]
        print(f"{LOG_ERROR_TYPE}: {cause}", file=sys.stderr)
        sys.exit(1)
    data: Optional[ServerInput] = command.data
    if data is None:
        return
    service: "AnswerService"
    health_log: RunLog
    service, health_log = create_services(data)
    service.search.active_index(
        ActiveIndexInput(processed_dir=data.processed_dir))


if __name__ == "__main__":
    main()
