"""Run the real server entry point with a slow answer (test double).

Used by the Ctrl+C tests of block 18: AnswerService.answer is replaced by
one that takes SLOW_SECONDS, so a request is in progress when the test
sends Ctrl+C; it marks its start on stderr and its end on stdout, so the
end comes before "server closed" on the same stream. Every other part (Fire options, ports, routes, logs, shutdown)
is the real server. Run as: python slow_server.py --port ... --log_dir ...
--processed_dir ...
"""

import sys
import time
import uuid
from typing import Any

from src.api.server import main
from src.services.answer_service import AnswerService
from src.shared.models import AnswerOutput, MinimalAnswer

SLOW_SECONDS: float = 4.0
STARTED_MARK: str = "slow answer started"
FINISHED_MARK: str = "slow answer finished"


def slow_answer(self: Any, data: Any) -> Any:
    """Answer after SLOW_SECONDS with no readable source."""
    print(STARTED_MARK, file=sys.stderr, flush=True)
    time.sleep(SLOW_SECONDS)
    print(FINISHED_MARK, flush=True)
    return AnswerOutput(answer=MinimalAnswer(
        question_id=str(uuid.uuid4()), question=data.query,
        retrieved_sources=[], answer=""))


if __name__ == "__main__":
    setattr(AnswerService, "answer", slow_answer)
    main()
