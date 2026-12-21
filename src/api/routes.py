"""Api server routes: GET /search, /answer and /health."""

import threading
import uuid
from typing import TYPE_CHECKING, Optional

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from src.logs.run_log import RunLog
from src.shared.defaults import (CHAT_ORIGIN, DEFAULT_METHOD,
                                 FAILED_VERSION_SUGGESTION,
                                 INTERNAL_ERROR_MESSAGE, LOG_ERROR_TYPE,
                                 LOG_WARNING_TYPE, NO_INDEX_SUGGESTION,
                                 NO_PREVIOUS_VERSION_SUGGESTION,
                                 NO_READABLE_SOURCE_ANSWER)
from src.shared.models import (ActiveIndexInput, ActiveIndexOutput,
                               AnswerInput, AnswerOutput, HealthStatus,
                               MinimalAnswer, MinimalSearchResults,
                               RunLogInput, SearchInput, SearchOutput)

if TYPE_CHECKING:
    from src.services.answer_service import AnswerService


def health_suggestion(state: ActiveIndexOutput) -> Optional[str]:
    """Choose the action /health suggests.

    Args:
        state: Whether an index can be searched and why the last load failed.

    Returns:
        None when all is well, otherwise the suggested action.
    """
    if state.active and state.failure is None:
        return None
    if state.active and state.failure is not None:
        return FAILED_VERSION_SUGGESTION.format(failure=state.failure)
    if state.failure is not None:
        return NO_PREVIOUS_VERSION_SUGGESTION.format(failure=state.failure)
    return NO_INDEX_SUGGESTION


def validation_cause(error: ValidationError) -> str:
    """Give the message of the first rule a value broke.

    Args:
        error: The error of a model that checks its values.

    Returns:
        The message of the rule, the same as in the command line.
    """
    return str(error.errors()[0]["ctx"]["error"])


def create_app(service: "AnswerService", health_log: RunLog,
               answer_log: RunLog, processed_dir: str) -> FastAPI:
    """Create the app with its routes.

    Args:
        service: The answer service, whose search attribute is the search
            service.
        health_log: Run log of /health.
        answer_log: Run log of /answer, where the failures no handler
            covers are recorded.
        processed_dir: Folder of the index.

    Returns:
        The app, ready to be served.
    """
    answer_lock: threading.Lock = threading.Lock()
    app: FastAPI = FastAPI(docs_url=None,
                           redoc_url=None,
                           openapi_url=None)

    @app.middleware("http")
    async def unexpected_error(
            request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Answer 500 with a plain message when no handler covers a failure."""
        try:
            return await call_next(request)
        except Exception as error:
            answer_log.record(RunLogInput(
                type=LOG_ERROR_TYPE,
                message=f"{type(error).__name__}: {error}"))
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": INTERNAL_ERROR_MESSAGE})

    @app.exception_handler(ValidationError)
    def not_valid_value(request: Request,
                        error: ValidationError) -> JSONResponse:
        """Answer 400 with the message of the rule a value broke; an error
        with no rule is raised again for the middleware to answer 500."""
        if "error" not in error.errors()[0].get("ctx", {}):
            raise error
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": validation_cause(error)})

    @app.exception_handler(ValueError)
    def not_valid_query(request: Request, error: ValueError) -> JSONResponse:
        """Answer 400 with the message of a query the search rejects."""
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(error)})

    @app.exception_handler(FileNotFoundError)
    def no_index(request: Request, error: FileNotFoundError) -> JSONResponse:
        """Answer 503 when there is no index."""
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(error)})

    @app.exception_handler(RuntimeError)
    def not_available(request: Request, error: RuntimeError) -> JSONResponse:
        """Answer 503 when a method or the model is not available."""
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(error)})

    @app.get("/health")
    def health() -> HealthStatus:
        """Tell whether an index is loaded and what to do if not."""
        state: ActiveIndexOutput = service.search.active_index(
            ActiveIndexInput(processed_dir=processed_dir))
        if state.failure is not None:
            health_log.record(RunLogInput(
                type=LOG_WARNING_TYPE, message=state.failure))
        return HealthStatus(
            index_loaded=state.active,
            action_suggest=health_suggestion(state))

    @app.get("/search")
    def search(query: str, k: int,
               method: str = DEFAULT_METHOD) -> MinimalSearchResults:
        """Find the sources of one query."""
        data: SearchInput = SearchInput(
            k=k, query=query, method=method, processed_dir=processed_dir)
        found: SearchOutput = service.search.search(data)
        return MinimalSearchResults(
            question_id=str(uuid.uuid4()), question=data.query,
            retrieved_sources=found.sources)

    @app.get("/answer")
    def answer(query: str, k: int,
               method: str = DEFAULT_METHOD) -> MinimalAnswer:
        """Answer one query; only one answer is written at a time."""
        data: AnswerInput = AnswerInput(
            k=k, query=query, method=method, processed_dir=processed_dir)
        with answer_lock:
            found: AnswerOutput = service.answer(data)
        result: MinimalAnswer = found.answer
        if not result.retrieved_sources:
            return result.model_copy(
                update={"answer": NO_READABLE_SOURCE_ANSWER})
        return result

    app.add_middleware(CORSMiddleware, allow_origins=[CHAT_ORIGIN])
    return app
