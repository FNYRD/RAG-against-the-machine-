"""Tests of create_app (src/api/routes.py), block 18 local HTTP API.

Every route is served by uvicorn on 127.0.0.1 with doubles of the answer
service (block 15), its search service (block 14) and the run logs
(block 9), so each failure the services can raise reaches the client.
"""

import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI

from src.api.routes import create_app

NO_SOURCE_ANSWER: str = "the answer does not match any source"
SERVER_ERROR_TEXT: str = "something went wrong, sorry"
QUESTION: str = "How does vLLM manage the KV cache with PagedAttention?"
SEARCH_KEYS: set = {"question_id", "question", "retrieved_sources"}
ANSWER_KEYS: set = SEARCH_KEYS | {"answer"}
FAILURE: str = "vectors do not match the chunks of v1_2000"


def source_dicts(sources: List[Any]) -> List[Dict[str, Any]]:
    """Sources as the JSON of a response must hold them."""
    return [source.model_dump() for source in sources]


def wait_until(flag: threading.Event, seconds: float = 5.0) -> bool:
    """Wait for an event of a double."""
    return flag.wait(seconds)


def snapshot(folder: Path) -> Dict[str, bytes]:
    """Every file of a folder with its bytes."""
    return {str(path.relative_to(folder)): path.read_bytes()
            for path in sorted(folder.rglob("*")) if path.is_file()}


# ------------------------------------------------------------- create_app


def test_create_app_returns_fastapi_app(app: Any) -> None:
    """outputs: create_app; constraints 6 (built with FastAPI)."""
    assert isinstance(app, FastAPI)


def test_unknown_route_is_not_served(api: Any) -> None:
    """acceptance MUST 1 (serve only /search, /answer and /health)."""
    assert api.get("/index", {"query": QUESTION, "k": "3"}).status == 404


def test_post_on_search_is_not_served(api: Any) -> None:
    """acceptance MUST 1 (only GET)."""
    assert api.send("POST", "/search",
                    {"query": QUESTION, "k": "3"}).status == 405


def test_post_on_answer_is_not_served(api: Any) -> None:
    """acceptance MUST 1 (only GET)."""
    assert api.send("POST", "/answer",
                    {"query": QUESTION, "k": "3"}).status == 405


def test_docs_page_is_not_served(api: Any) -> None:
    """acceptance MUST 1 (only the three routes, no /docs)."""
    assert api.get("/docs").status == 404


def test_openapi_schema_is_not_served(api: Any) -> None:
    """acceptance MUST 1 (only the three routes, no /openapi.json)."""
    assert api.get("/openapi.json").status == 404


def test_redoc_page_is_not_served(api: Any) -> None:
    """acceptance MUST 1 (only the three routes, no /redoc)."""
    assert api.get("/redoc").status == 404


# ---------------------------------------------------------------- /search


def test_search_returns_only_model_fields(api: Any) -> None:
    """acceptance MUST 1; constraints 5 (MinimalSearchResults fields)."""
    reply: Any = api.get("/search", {"query": QUESTION, "k": "2"})
    assert reply.status == 200
    assert set(reply.json()) == SEARCH_KEYS


def test_search_returns_sources_of_service_in_ranking_order(
        api: Any, sources: List[Any]) -> None:
    """descriptions 1 (the API returns the same results as the CLI)."""
    reply: Any = api.get("/search", {"query": QUESTION, "k": "3"})
    assert reply.json()["retrieved_sources"] == source_dicts(sources[:3])


def test_search_echoes_question(api: Any) -> None:
    """outputs: GET /search (question of MinimalSearchResults)."""
    assert api.get("/search", {"query": QUESTION,
                               "k": "1"}).json()["question"] == QUESTION


def test_search_question_id_is_a_uuid(api: Any) -> None:
    """outputs: GET /search (question_id is a new uuid)."""
    question_id: str = api.get("/search", {"query": QUESTION,
                                           "k": "1"}).json()["question_id"]
    assert str(uuid.UUID(question_id)) == question_id


def test_search_question_id_is_new_on_repeated_request(api: Any) -> None:
    """outputs: GET /search (a new uuid on every request, same query)."""
    first: str = api.get("/search", {"query": QUESTION,
                                     "k": "2"}).json()["question_id"]
    second: str = api.get("/search", {"query": QUESTION,
                                      "k": "2"}).json()["question_id"]
    assert first != second


def test_search_method_defaults_to_lexical(
        api: Any, search_service: Any) -> None:
    """acceptance MUST 1 (method lexical by default)."""
    api.get("/search", {"query": QUESTION, "k": "2"})
    assert search_service.calls[0].method == "lexical"


def test_search_passes_query_k_and_method(
        api: Any, search_service: Any) -> None:
    """definition: processes (/search calls block 14 with the URL values)."""
    api.get("/search", {"query": QUESTION, "k": "4", "method": "hybrid"})
    call: Any = search_service.calls[0]
    assert (call.query, call.k, call.method) == (QUESTION, 4, "hybrid")


def test_search_passes_given_processed_dir(
        api: Any, search_service: Any, processed_dir: Path) -> None:
    """prohibitions 3 (no hard-coded path: the given processed folder)."""
    api.get("/search", {"query": QUESTION, "k": "2"})
    assert search_service.calls[0].processed_dir == str(processed_dir)


def test_search_keeps_special_characters_of_query(
        api: Any, search_service: Any) -> None:
    """descriptions 3 (odd inputs: &, #, + and accents reach the service)."""
    query: str = "C++ kernels & CUDA graphs #2: ¿qué es --max_model_len?"
    reply: Any = api.get("/search", {"query": query, "k": "1"})
    assert search_service.calls[0].query == query
    assert reply.json()["question"] == query


def test_search_k_zero_gives_empty_list(api: Any) -> None:
    """acceptance MUST 1 (k = 0 gives an empty list)."""
    reply: Any = api.get("/search", {"query": QUESTION, "k": "0"})
    assert (reply.status, reply.json()["retrieved_sources"]) == (200, [])


def test_search_k_above_indexed_chunks_returns_all(
        api: Any, sources: List[Any]) -> None:
    """outputs of block 14 (at most min(k, N) sources) through /search."""
    reply: Any = api.get("/search", {"query": QUESTION, "k": "50"})
    assert reply.json()["retrieved_sources"] == source_dicts(sources)


def test_search_uses_search_service_of_answer_service(
        api: Any, search_service: Any) -> None:
    """acceptance MUST 4; prohibitions MUST NOT 3 (only the services)."""
    reply: Any = api.get("/search", {"query": QUESTION, "k": "1"})
    assert reply.status == 200 and len(search_service.calls) == 1


def test_search_missing_query_is_422(api: Any) -> None:
    """acceptance MUST 2 (422 missing parameter)."""
    assert api.get("/search", {"k": "3"}).status == 422


def test_search_missing_k_is_422(api: Any) -> None:
    """acceptance MUST 2 (422 missing parameter; k has no default)."""
    assert api.get("/search", {"query": QUESTION}).status == 422


def test_search_k_not_a_number_is_422(api: Any) -> None:
    """acceptance MUST 2 (422 wrong type)."""
    assert api.get("/search", {"query": QUESTION, "k": "five"}).status == 422


def test_search_k_decimal_is_422(api: Any) -> None:
    """acceptance MUST 2 (422 wrong type: k is a whole number)."""
    assert api.get("/search", {"query": QUESTION, "k": "2.5"}).status == 422


def test_search_k_empty_value_is_422(api: Any) -> None:
    """acceptance MUST 2 (422 wrong type: k= with no value)."""
    assert api.get("/search", {"query": QUESTION, "k": ""}).status == 422


def test_search_422_detail_names_missing_query(api: Any) -> None:
    """outputs: errors (422 detail lists the wrong parameter in loc)."""
    reply: Any = api.get("/search", {"k": "3"})
    assert reply.status == 422
    assert any("query" in item["loc"] for item in reply.json()["detail"])


def test_search_negative_k_is_400_with_cli_message(api: Any) -> None:
    """acceptance MUST 2 (400 with the message of the CLI)."""
    reply: Any = api.get("/search", {"query": QUESTION, "k": "-1"})
    assert (reply.status, reply.json()) == (400,
                                            {"detail": "k must be >= 0"})


def test_search_blank_query_is_400_with_cli_message(api: Any) -> None:
    """acceptance MUST 2 (blank query breaks spec point 4.2)."""
    reply: Any = api.get("/search", {"query": "   ", "k": "3"})
    assert (reply.status, reply.json()) == (
        400, {"detail": "query must not be empty"})


def test_search_empty_query_is_400(api: Any) -> None:
    """acceptance MUST 2 (query= present but empty is a value, not 422)."""
    reply: Any = api.get("/search", {"query": "", "k": "3"})
    assert (reply.status, reply.json()) == (
        400, {"detail": "query must not be empty"})


def test_search_unknown_method_is_400_with_cli_message(api: Any) -> None:
    """acceptance MUST 2 (unknown method breaks spec point 4.2)."""
    reply: Any = api.get("/search", {"query": QUESTION, "k": "3",
                                     "method": "bm25"})
    assert (reply.status, reply.json()) == (
        400, {"detail": "method must be lexical, semantic or hybrid"})


def test_search_method_in_capitals_is_400(api: Any) -> None:
    """acceptance MUST 2 (methods are lowercase: Lexical is unknown)."""
    reply: Any = api.get("/search", {"query": QUESTION, "k": "3",
                                     "method": "Lexical"})
    assert reply.status == 400


def test_search_no_indexed_term_is_400(
        api: Any, search_service: Any) -> None:
    """acceptance MUST 2 (400 query with no indexed term)."""
    search_service.errors.append(
        ValueError("no indexed term matches the query"))
    reply: Any = api.get("/search", {"query": "zzqx", "k": "3"})
    assert (reply.status, reply.json()) == (
        400, {"detail": "no indexed term matches the query"})


def test_search_without_index_is_503_run_index_first(
        api: Any, search_service: Any) -> None:
    """acceptance MUST 2 (503 no index, "run index first")."""
    search_service.errors.append(FileNotFoundError("run index first"))
    reply: Any = api.get("/search", {"query": QUESTION, "k": "3"})
    assert (reply.status, reply.json()) == (
        503, {"detail": "run index first"})


def test_search_semantic_part_missing_is_503_with_message(
        api: Any, search_service: Any) -> None:
    """acceptance MUST 2 (503 semantic part not available)."""
    message: str = ("method semantic is not available: "
                    "vectors do not match the chunks of v1_2000")
    search_service.errors.append(RuntimeError(message))
    reply: Any = api.get("/search", {"query": QUESTION, "k": "3",
                                     "method": "semantic"})
    assert (reply.status, reply.json()) == (503, {"detail": message})


def test_search_unexpected_failure_is_500(
        api: Any, search_service: Any) -> None:
    """acceptance MUST 2 (500 any other failure)."""
    search_service.errors.append(
        PermissionError("[Errno 13] Permission denied: 'chunks.json'"))
    reply: Any = api.get("/search", {"query": QUESTION, "k": "3"})
    assert (reply.status, reply.json()) == (500,
                                            {"detail": SERVER_ERROR_TEXT})


def test_search_500_has_no_traceback(api: Any, search_service: Any) -> None:
    """prohibitions MUST NOT 2; prohibitions 5 (no traceback)."""
    search_service.errors.append(KeyError("v3"))
    assert "Traceback" not in api.get("/search", {"query": QUESTION,
                                                  "k": "3"}).text


def test_search_500_recorded_in_answer_log(
        api: Any, search_service: Any, answer_log: Any) -> None:
    """acceptance MUST 2 (the 500 is recorded, server_answer any route)."""
    search_service.errors.append(
        PermissionError("[Errno 13] Permission denied: 'chunks.json'"))
    api.get("/search", {"query": QUESTION, "k": "3"})
    assert [(event.type, event.message) for event in answer_log.events] == [
        ("error",
         "PermissionError: [Errno 13] Permission denied: 'chunks.json'")]


def test_search_keeps_serving_after_500(
        api: Any, search_service: Any) -> None:
    """acceptance MUST 2 (the server keeps serving)."""
    search_service.errors.append(KeyError("v3"))
    api.get("/search", {"query": QUESTION, "k": "3"})
    assert api.get("/search", {"query": QUESTION, "k": "3"}).status == 200


def test_search_client_errors_are_not_recorded(
        api: Any, search_service: Any, answer_log: Any,
        health_log: Any) -> None:
    """acceptance MUST 2 (other statuses only returned to the client)."""
    search_service.errors.append(FileNotFoundError("run index first"))
    search_service.errors.append(
        ValueError("no indexed term matches the query"))
    api.get("/search", {"query": QUESTION, "k": "3"})
    api.get("/search", {"query": "zzqx", "k": "3"})
    api.get("/search", {"query": QUESTION, "k": "-1"})
    api.get("/search", {"query": QUESTION, "k": "five"})
    assert answer_log.events == [] and health_log.events == []


# ---------------------------------------------------------------- /answer


def test_answer_returns_only_model_fields(api: Any) -> None:
    """acceptance MUST 1; constraints 5 (MinimalAnswer fields)."""
    reply: Any = api.get("/answer", {"query": QUESTION, "k": "2"})
    assert reply.status == 200
    assert set(reply.json()) == ANSWER_KEYS


def test_answer_returns_sources_and_text_of_service(
        api: Any, sources: List[Any], answer_service: Any) -> None:
    """descriptions 1 (same result as the CLI answer)."""
    body: Any = api.get("/answer", {"query": QUESTION, "k": "2"}).json()
    assert (body["retrieved_sources"], body["answer"]) == (
        source_dicts(sources[:2]), answer_service.text)


def test_answer_question_id_is_new_on_repeated_request(api: Any) -> None:
    """acceptance MUST 1 (MinimalAnswer with a new question_id)."""
    first: str = api.get("/answer", {"query": QUESTION,
                                     "k": "2"}).json()["question_id"]
    second: str = api.get("/answer", {"query": QUESTION,
                                      "k": "2"}).json()["question_id"]
    assert first != second


def test_answer_passes_query_k_method_and_processed_dir(
        api: Any, answer_service: Any, processed_dir: Path) -> None:
    """definition: processes (/answer calls block 15 with the folder)."""
    api.get("/answer", {"query": QUESTION, "k": "3", "method": "semantic"})
    call: Any = answer_service.calls[0]
    assert (call.query, call.k, call.method, call.processed_dir) == (
        QUESTION, 3, "semantic", str(processed_dir))


def test_answer_method_defaults_to_lexical(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 1 (method lexical by default)."""
    api.get("/answer", {"query": QUESTION, "k": "1"})
    assert answer_service.calls[0].method == "lexical"


def test_answer_without_readable_source_gives_fixed_answer(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 1 (no source can be read: the fixed answer)."""
    answer_service.readable = []
    body: Any = api.get("/answer", {"query": QUESTION, "k": "3"}).json()
    assert body["answer"] == NO_SOURCE_ANSWER


def test_answer_without_readable_source_has_no_sources(
        api: Any, answer_service: Any) -> None:
    """outputs: GET /answer (fixed answer and no sources)."""
    answer_service.readable = []
    body: Any = api.get("/answer", {"query": QUESTION, "k": "3"}).json()
    assert body["retrieved_sources"] == []


def test_answer_empty_generation_with_sources_stays_empty(
        api: Any, answer_service: Any) -> None:
    """outputs of block 15 (an empty answer is not an error; only no source
    gives the fixed answer)."""
    answer_service.text = ""
    body: Any = api.get("/answer", {"query": QUESTION, "k": "2"}).json()
    assert body["answer"] == "" and len(body["retrieved_sources"]) == 2


def test_answer_k_zero_is_400_with_cli_message(api: Any) -> None:
    """acceptance MUST 2 (k = 0 on /answer is 400)."""
    reply: Any = api.get("/answer", {"query": QUESTION, "k": "0"})
    assert (reply.status, reply.json()) == (
        400, {"detail": "k must be >= 1 for answer"})


def test_answer_k_zero_never_reaches_model(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 2 (a rejected value does not run the answer)."""
    api.get("/answer", {"query": QUESTION, "k": "0"})
    assert answer_service.calls == []


def test_answer_negative_k_is_400_with_cli_message(api: Any) -> None:
    """acceptance MUST 2 (negative k breaks spec point 4.2)."""
    reply: Any = api.get("/answer", {"query": QUESTION, "k": "-3"})
    assert (reply.status, reply.json()) == (400,
                                            {"detail": "k must be >= 0"})


def test_answer_blank_query_is_400_with_cli_message(api: Any) -> None:
    """acceptance MUST 2 (blank query breaks spec point 4.2)."""
    reply: Any = api.get("/answer", {"query": "\t \n", "k": "3"})
    assert (reply.status, reply.json()) == (
        400, {"detail": "query must not be empty"})


def test_answer_unknown_method_is_400_with_cli_message(api: Any) -> None:
    """acceptance MUST 2 (unknown method breaks spec point 4.2)."""
    reply: Any = api.get("/answer", {"query": QUESTION, "k": "3",
                                     "method": "dense"})
    assert (reply.status, reply.json()) == (
        400, {"detail": "method must be lexical, semantic or hybrid"})


def test_answer_missing_k_is_422(api: Any) -> None:
    """acceptance MUST 2 (422 missing parameter)."""
    assert api.get("/answer", {"query": QUESTION}).status == 422


def test_answer_k_wrong_type_is_422_naming_k(api: Any) -> None:
    """outputs: errors (422 wrong type, detail lists k in loc)."""
    reply: Any = api.get("/answer", {"query": QUESTION, "k": "three"})
    assert reply.status == 422
    assert any("k" in item["loc"] for item in reply.json()["detail"])


def test_answer_no_indexed_term_is_400(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 2 (400 query with no indexed term)."""
    answer_service.errors.append(
        ValueError("no indexed term matches the query"))
    reply: Any = api.get("/answer", {"query": "zzqx", "k": "3"})
    assert (reply.status, reply.json()) == (
        400, {"detail": "no indexed term matches the query"})


def test_answer_without_index_is_503_run_index_first(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 2 (503 no index)."""
    answer_service.errors.append(FileNotFoundError("run index first"))
    reply: Any = api.get("/answer", {"query": QUESTION, "k": "3"})
    assert (reply.status, reply.json()) == (
        503, {"detail": "run index first"})


def test_answer_model_not_loadable_is_503_with_message(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 2 (503 generation model not loadable)."""
    message: str = "model Qwen/Qwen3-0.6B cannot be loaded: no weights"
    answer_service.errors.append(RuntimeError(message))
    reply: Any = api.get("/answer", {"query": QUESTION, "k": "3"})
    assert (reply.status, reply.json()) == (503, {"detail": message})


def test_answer_hybrid_part_missing_is_503_with_message(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 2 (503 semantic part of hybrid not available)."""
    message: str = ("method hybrid is not available: "
                    "the embedding model all-MiniLM-L6-v2 is not installed")
    answer_service.errors.append(RuntimeError(message))
    reply: Any = api.get("/answer", {"query": QUESTION, "k": "3",
                                     "method": "hybrid"})
    assert (reply.status, reply.json()) == (503, {"detail": message})


def test_answer_unexpected_failure_is_500(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 2 (500 any other failure)."""
    answer_service.errors.append(MemoryError("cannot allocate the prompt"))
    reply: Any = api.get("/answer", {"query": QUESTION, "k": "3"})
    assert (reply.status, reply.json()) == (500,
                                            {"detail": SERVER_ERROR_TEXT})


def test_answer_500_recorded_in_answer_log(
        api: Any, answer_service: Any, answer_log: Any) -> None:
    """acceptance MUST 2 (the 500 is recorded in the run log)."""
    answer_service.errors.append(KeyError("v3"))
    api.get("/answer", {"query": QUESTION, "k": "3"})
    assert [(event.type, event.message) for event in answer_log.events] == [
        ("error", "KeyError: 'v3'")]


def test_answer_keeps_serving_after_500(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 2; MUST 3 (the lock is free after a failure)."""
    answer_service.errors.append(KeyError("v3"))
    api.get("/answer", {"query": QUESTION, "k": "3"}, timeout=5.0)
    assert api.get("/answer", {"query": QUESTION, "k": "3"},
                   timeout=5.0).status == 200


def test_answer_keeps_serving_after_503(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 2; MUST 3 (the lock is free after a 503)."""
    answer_service.errors.append(RuntimeError("model cannot be loaded"))
    api.get("/answer", {"query": QUESTION, "k": "3"}, timeout=5.0)
    assert api.get("/answer", {"query": QUESTION, "k": "3"},
                   timeout=5.0).status == 200


def test_answer_client_errors_are_not_recorded(
        api: Any, answer_service: Any, answer_log: Any,
        health_log: Any) -> None:
    """acceptance MUST 2 (other statuses only returned to the client)."""
    answer_service.errors.append(RuntimeError("model cannot be loaded"))
    api.get("/answer", {"query": QUESTION, "k": "3"})
    api.get("/answer", {"query": QUESTION, "k": "0"})
    api.get("/answer", {"query": QUESTION})
    assert answer_log.events == [] and health_log.events == []


# ------------------------------------------------------------ concurrency


def start_answer(api: Any, replies: List[Any]) -> threading.Thread:
    """Send one /answer request in a thread and keep its reply."""
    def send() -> None:
        replies.append(api.get("/answer", {"query": QUESTION, "k": "2"},
                               timeout=30.0))
    thread: threading.Thread = threading.Thread(target=send, daemon=True)
    thread.start()
    return thread


def test_second_answer_waits_for_the_first(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 3 (one /answer at a time, the next one waits)."""
    answer_service.gate = threading.Event()
    replies: List[Any] = []
    first: threading.Thread = start_answer(api, replies)
    assert wait_until(answer_service.started)
    second: threading.Thread = start_answer(api, replies)
    time.sleep(1.0)
    calls_while_busy: int = len(answer_service.calls)
    answer_service.gate.set()
    first.join(30.0)
    second.join(30.0)
    assert calls_while_busy == 1


def test_waiting_answer_is_served_after_the_first(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 3 (no queue limit: the waiting request gets 200)."""
    answer_service.gate = threading.Event()
    replies: List[Any] = []
    first: threading.Thread = start_answer(api, replies)
    assert wait_until(answer_service.started)
    second: threading.Thread = start_answer(api, replies)
    time.sleep(0.5)
    answer_service.gate.set()
    first.join(30.0)
    second.join(30.0)
    assert [reply.status for reply in replies] == [200, 200]


def test_search_answers_while_answer_in_progress(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 3 (/search keeps answering)."""
    answer_service.gate = threading.Event()
    replies: List[Any] = []
    running: threading.Thread = start_answer(api, replies)
    assert wait_until(answer_service.started)
    reply: Any = api.get("/search", {"query": QUESTION, "k": "2"},
                         timeout=5.0)
    answer_service.gate.set()
    running.join(30.0)
    assert reply.status == 200


def test_health_answers_while_answer_in_progress(
        api: Any, answer_service: Any) -> None:
    """acceptance MUST 3 (/health keeps answering)."""
    answer_service.gate = threading.Event()
    replies: List[Any] = []
    running: threading.Thread = start_answer(api, replies)
    assert wait_until(answer_service.started)
    reply: Any = api.get("/health", timeout=5.0)
    answer_service.gate.set()
    running.join(30.0)
    assert reply.status == 200


# ---------------------------------------------------------------- /health


def test_health_with_index_loaded(api: Any) -> None:
    """outputs: GET /health (HealthStatus with the index loaded)."""
    reply: Any = api.get("/health")
    assert (reply.status, reply.json()) == (
        200, {"index_loaded": True, "action_suggest": None})


def test_health_without_index_is_200_with_action(
        api: Any, search_service: Any) -> None:
    """outputs: GET /health (never fails for a missing index)."""
    search_service.active = False
    reply: Any = api.get("/health")
    assert (reply.status, reply.json()) == (
        200, {"index_loaded": False,
              "action_suggest": "no index found: run index"})


def test_health_failed_version_keeps_previous(
        api: Any, search_service: Any) -> None:
    """acceptance MUST 4 ("still serving the previous version")."""
    search_service.failure = FAILURE
    body: Any = api.get("/health").json()
    assert body == {
        "index_loaded": True,
        "action_suggest": FAILURE + "; still serving the previous version"
                                    "; run index again"}


def test_health_failed_version_without_previous(
        api: Any, search_service: Any) -> None:
    """acceptance MUST 4 (no previous version: index_loaded false and the
    same message without "still serving the previous version")."""
    search_service.active = False
    search_service.failure = ("index version v1_2000 cannot be loaded: "
                              "chunks.json is not valid JSON")
    body: Any = api.get("/health").json()
    assert body == {"index_loaded": False,
                    "action_suggest": search_service.failure
                    + "; run index again"}


def test_health_records_failure_warning_on_every_request(
        api: Any, search_service: Any, health_log: Any) -> None:
    """acceptance MUST 2 (warning of a failed load recorded, server_health
    on every request)."""
    search_service.failure = FAILURE
    api.get("/health")
    api.get("/health")
    assert [(event.type, event.message) for event in health_log.events] == [
        ("warning", FAILURE), ("warning", FAILURE)]


def test_health_without_failure_records_nothing(
        api: Any, search_service: Any, health_log: Any) -> None:
    """acceptance MUST 2 (only the failed load warning is recorded)."""
    search_service.active = False
    api.get("/health")
    assert health_log.events == []


def test_health_asks_service_with_given_processed_dir(
        api: Any, search_service: Any, processed_dir: Path) -> None:
    """definition: processes (/health asks block 14); prohibitions 3."""
    api.get("/health")
    assert search_service.active_calls[0].processed_dir == str(processed_dir)


def test_health_comes_from_service_not_from_disk(
        api: Any, search_service: Any) -> None:
    """prohibitions MUST NOT 3 (never asks block 7 storekeeper: the
    processed folder holds no index, yet the service says it is loaded)."""
    assert api.get("/health").json()["index_loaded"] is True
    assert len(search_service.active_calls) == 1


def test_health_unexpected_failure_is_500(
        api: Any, search_service: Any) -> None:
    """acceptance MUST 2 (500 any other failure, also on /health)."""
    search_service.active_error = PermissionError("[Errno 13] processed")
    reply: Any = api.get("/health")
    assert (reply.status, reply.json()) == (500,
                                            {"detail": SERVER_ERROR_TEXT})


def test_health_500_recorded_in_answer_log(
        api: Any, search_service: Any, answer_log: Any) -> None:
    """definition: processes (500 recorded in server_answer, any route)."""
    search_service.active_error = PermissionError("[Errno 13] processed")
    api.get("/health")
    assert [(event.type, event.message) for event in answer_log.events] == [
        ("error", "PermissionError: [Errno 13] processed")]


# ----------------------------------------------------------- index safety


def test_requests_do_not_change_processed_folder(
        api: Any, processed_dir: Path, search_service: Any) -> None:
    """prohibitions MUST NOT 4 (never builds or changes the index)."""
    before: Dict[str, bytes] = snapshot(processed_dir)
    search_service.failure = FAILURE
    api.get("/search", {"query": QUESTION, "k": "3", "method": "hybrid"})
    api.get("/answer", {"query": QUESTION, "k": "3"})
    api.get("/health")
    assert snapshot(processed_dir) == before
