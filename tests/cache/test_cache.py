"""Tests of block 10 (cache): src.cache.cache.Cache.

Project imports (Cache, StoreKeeper, RunLog, RunLogInput,
ActiveVersionInput, ActiveVersionOutput, LoadVersionInput,
LoadVersionOutput, SaveVersionInput, SaveVersionOutput, AddVectorsInput,
AddVectorsOutput, GetSearchInput, PutSearchInput, GetAnswerInput,
PutAnswerInput, GetSearchOutput, GetAnswerOutput, PutSearchOutput,
PutAnswerOutput, MinimalSource) are added by the work agent.
"""

import errno
import gc
import hashlib
import json
import os
import threading
import warnings
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional

import pytest

from src.cache.cache import Cache
from src.logs.run_log import RunLog
from src.shared.models import (ActiveVersionInput, ActiveVersionOutput,
                               AddVectorsInput, AddVectorsOutput,
                               GetAnswerInput, GetAnswerOutput, GetSearchInput,
                               GetSearchOutput, LoadVersionInput,
                               LoadVersionOutput, MinimalSource,
                               PutAnswerInput, PutAnswerOutput,
                               PutSearchInput, PutSearchOutput, RunLogInput,
                               SaveVersionInput, SaveVersionOutput)
from src.store.storekeeper import StoreKeeper

VERSION: str = "v1_2000"
METHOD: str = "lexical"
QUERY: str = "How do I start the OpenAI-compatible server in vLLM?"
K: int = 5
MODEL: str = "Qwen/Qwen3-0.6B"
PARAMETERS: str = "thinking=off"
ANSWER_TEXT: str = (
    "Run `vllm serve Qwen/Qwen3-0.6B` and send requests to\n"
    "http://localhost:8000/v1/completions.\n\n"
    "```bash\nvllm serve Qwen/Qwen3-0.6B --port 8000\n```\n"
    "Source: docs/getting_started/quickstart.md — “Server”."
)
CACHE_FOLDER: str = "cache"
ENTRY_SUFFIX: str = ".json"
TEMP_SUFFIX: str = ".json.tmp"
VLLM_FILES: List[str] = [
    "data/raw/vllm-0.10.1/docs/getting_started/quickstart.md",
    "data/raw/vllm-0.10.1/vllm/engine/llm_engine.py",
    "data/raw/vllm-0.10.1/README.md",
    "data/raw/vllm-0.10.1/requirements/cpu.txt",
    "data/raw/vllm-0.10.1/vllm/entrypoints/openai/api_server.py",
]
IS_ROOT: bool = hasattr(os, "geteuid") and os.geteuid() == 0
needs_permissions: pytest.MarkDecorator = pytest.mark.skipif(
    IS_ROOT, reason="root ignores file permissions"
)


class FakeStoreKeeper(StoreKeeper):
    """StoreKeeper double whose active version is set by the test."""

    def __init__(self, version: Optional[str]) -> None:
        """Keep the version to report.

        Args:
            version: The active version name, or None for no ACTIVE.
        """
        super().__init__()
        self.version: Optional[str] = version
        self.unreadable: bool = False
        self.asked_dirs: List[str] = []
        self.forbidden_calls: List[str] = []

    def active_version(
        self, data: ActiveVersionInput
    ) -> ActiveVersionOutput:
        """Report the version set by the test, or fail as unreadable.

        Args:
            data: The processed folder asked about.

        Returns:
            The version set by the test.

        Raises:
            OSError: When the test made ACTIVE unreadable.
        """
        self.asked_dirs.append(data.processed_dir)
        if self.unreadable:
            raise OSError(errno.EACCES, "Permission denied", "ACTIVE")
        return ActiveVersionOutput(version=self.version)

    def load_version(self, data: LoadVersionInput) -> LoadVersionOutput:
        """Record a call the cache must never make.

        Args:
            data: Ignored.

        Returns:
            Never returns.

        Raises:
            AssertionError: Always.
        """
        self.forbidden_calls.append("load_version")
        raise AssertionError("the cache must not load a version")

    def save_version(self, data: SaveVersionInput) -> SaveVersionOutput:
        """Record a call the cache must never make.

        Args:
            data: Ignored.

        Returns:
            Never returns.

        Raises:
            AssertionError: Always.
        """
        self.forbidden_calls.append("save_version")
        raise AssertionError("the cache must not save a version")

    def add_vectors(self, data: AddVectorsInput) -> AddVectorsOutput:
        """Record a call the cache must never make.

        Args:
            data: Ignored.

        Returns:
            Never returns.

        Raises:
            AssertionError: Always.
        """
        self.forbidden_calls.append("add_vectors")
        raise AssertionError("the cache must not add vectors")


class RecordingRunLog(RunLog):
    """RunLog double that keeps every event in memory."""

    def __init__(self, log_dir: str, reached_file: bool = True) -> None:
        """Start with no events.

        Args:
            log_dir: The log folder (never written).
            reached_file: What record returns.
        """
        super().__init__(log_dir, "search")
        self.events: List[RunLogInput] = []
        self.reached_file: bool = reached_file

    def record(self, event: RunLogInput) -> bool:
        """Keep the event.

        Args:
            event: The event sent by the cache.

        Returns:
            reached_file.
        """
        self.events.append(event)
        return self.reached_file

    def of_type(self, event_type: str) -> List[RunLogInput]:
        """Return the events of one type.

        Args:
            event_type: warning, error, info or final.

        Returns:
            The matching events, in order.
        """
        return [event for event in self.events if event.type == event_type]


def make_sources(count: int, width: int = 1450) -> List[MinimalSource]:
    """Build sources of the vLLM corpus.

    Args:
        count: How many sources (k of the search).
        width: Characters of each source (at most 2000).

    Returns:
        The list of MinimalSource.
    """
    sources: List[MinimalSource] = []
    for position in range(count):
        first: int = position * 2000
        sources.append(
            MinimalSource(
                file_path=VLLM_FILES[position % len(VLLM_FILES)],
                first_character_index=first,
                last_character_index=first + width,
            )
        )
    return sources


def search_name(method: str, query: str, k: int) -> str:
    """Return the search entry name given by outputs.

    Args:
        method: Retrieval method.
        query: The question text.
        k: Number of sources.

    Returns:
        The 64 hexadecimal characters of the hash.
    """
    text: str = method + query + "k" + str(k)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def answer_name(
    model: str, parameters: str, method: str, query: str, k: int
) -> str:
    """Return the answer entry name given by outputs.

    Args:
        model: Generation model.
        parameters: Generation parameters.
        method: Retrieval method.
        query: The question text.
        k: Number of sources.

    Returns:
        The 64 hexadecimal characters of the hash.
    """
    text: str = model + parameters + search_name(method, query, k)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def version_dir(processed_dir: str, version: str) -> Path:
    """Return the cache folder of a version.

    Args:
        processed_dir: The processed folder.
        version: The version name.

    Returns:
        <processed_dir>/cache/<version>.
    """
    return Path(processed_dir) / CACHE_FOLDER / version


def entry_path(processed_dir: str, version: str, name: str) -> Path:
    """Return the path of an entry.

    Args:
        processed_dir: The processed folder.
        version: The version name.
        name: The hash of the entry.

    Returns:
        <processed_dir>/cache/<version>/<name>.json.
    """
    return version_dir(processed_dir, version) / (name + ENTRY_SUFFIX)


def write_entry(path: Path, content: bytes) -> None:
    """Write raw bytes at an entry path, creating its folders.

    Args:
        path: The entry path.
        content: The bytes to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def get_search(
    cache: Cache,
    processed_dir: str,
    method: str = METHOD,
    query: str = QUERY,
    k: int = K,
) -> GetSearchOutput:
    """Call Cache.get_search.

    Args:
        cache: The cache under test.
        processed_dir: The processed folder.
        method: Retrieval method.
        query: The question text.
        k: Number of sources.

    Returns:
        What Cache.get_search returns.
    """
    return cache.get_search(
        GetSearchInput(
            processed_dir=processed_dir, method=method, query=query, k=k
        )
    )


def put_search(
    cache: Cache,
    processed_dir: str,
    sources: Optional[List[MinimalSource]] = None,
    version: str = VERSION,
    method: str = METHOD,
    query: str = QUERY,
    k: int = K,
) -> PutSearchOutput:
    """Call Cache.put_search.

    Args:
        cache: The cache under test.
        processed_dir: The processed folder.
        sources: Sources to store (k sources by default).
        version: Version the result was computed on.
        method: Retrieval method.
        query: The question text.
        k: Number of sources.

    Returns:
        What Cache.put_search returns.
    """
    stored: List[MinimalSource] = (
        make_sources(k) if sources is None else sources
    )
    return cache.put_search(
        PutSearchInput(
            processed_dir=processed_dir,
            method=method,
            query=query,
            k=k,
            version=version,
            sources=stored,
        )
    )


def get_answer(
    cache: Cache,
    processed_dir: str,
    model: str = MODEL,
    parameters: str = PARAMETERS,
    method: str = METHOD,
    query: str = QUERY,
    k: int = K,
) -> GetAnswerOutput:
    """Call Cache.get_answer.

    Args:
        cache: The cache under test.
        processed_dir: The processed folder.
        model: Generation model.
        parameters: Generation parameters.
        method: Retrieval method.
        query: The question text.
        k: Number of sources.

    Returns:
        What Cache.get_answer returns.
    """
    return cache.get_answer(
        GetAnswerInput(
            processed_dir=processed_dir,
            method=method,
            query=query,
            k=k,
            model=model,
            parameters=parameters,
        )
    )


def put_answer(
    cache: Cache,
    processed_dir: str,
    answer: str = ANSWER_TEXT,
    version: str = VERSION,
    model: str = MODEL,
    parameters: str = PARAMETERS,
    method: str = METHOD,
    query: str = QUERY,
    k: int = K,
) -> PutAnswerOutput:
    """Call Cache.put_answer.

    Args:
        cache: The cache under test.
        processed_dir: The processed folder.
        answer: Answer text to store.
        version: Version the answer was computed on.
        model: Generation model.
        parameters: Generation parameters.
        method: Retrieval method.
        query: The question text.
        k: Number of sources.

    Returns:
        What Cache.put_answer returns.
    """
    return cache.put_answer(
        PutAnswerInput(
            processed_dir=processed_dir,
            method=method,
            query=query,
            k=k,
            model=model,
            parameters=parameters,
            version=version,
            answer=answer,
        )
    )


def snapshot(root: Path, skip: Path) -> Dict[str, bytes]:
    """Return every path under root (outside skip) with its content.

    Args:
        root: Folder to walk.
        skip: Folder left out (the cache folder).

    Returns:
        Relative path to file bytes (b"<dir>" for folders).
    """
    found: Dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if path == skip or skip in path.parents:
            continue
        key: str = str(path.relative_to(root))
        found[key] = b"<dir>" if path.is_dir() else path.read_bytes()
    return found


def write_store_version(processed_dir: str, version: str) -> None:
    """Write the files of a store version, as block 7 leaves them.

    Args:
        processed_dir: The processed folder.
        version: The version name.
    """
    folder: Path = Path(processed_dir) / version
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("chunks.json", "bm25.json", "settings.json"):
        (folder / name).write_text("{}", encoding="utf-8")


@pytest.fixture
def processed_dir(tmp_path: Path) -> str:
    """Return a processed folder that exists, as after index."""
    folder: Path = tmp_path / "data" / "processed"
    folder.mkdir(parents=True)
    return str(folder)


@pytest.fixture
def keeper() -> FakeStoreKeeper:
    """Return a store double with v1_2000 active."""
    return FakeStoreKeeper(VERSION)


@pytest.fixture
def run_log(tmp_path: Path) -> RecordingRunLog:
    """Return a log double."""
    return RecordingRunLog(str(tmp_path / "logs"))


@pytest.fixture
def cache(keeper: FakeStoreKeeper, run_log: RecordingRunLog) -> Cache:
    """Return the cache under test."""
    return Cache(keeper, run_log)


@pytest.fixture
def set_mode() -> Iterator[Callable[[Path, int], None]]:
    """Change permissions and restore them at teardown."""
    changed: List[Path] = []

    def apply(path: Path, mode: int) -> None:
        changed.append(path)
        os.chmod(path, mode)

    yield apply
    for path in reversed(changed):
        if os.path.lexists(path):
            os.chmod(path, 0o700)


# ---------------------------------------------------------------- creation


def test_creating_cache_asks_nothing_of_the_store(tmp_path: Path) -> None:
    """outputs: Cache, creating it never fails and reads nothing."""
    store: FakeStoreKeeper = FakeStoreKeeper(VERSION)
    Cache(store, RecordingRunLog(str(tmp_path / "logs")))
    assert store.asked_dirs == []


def test_creating_cache_writes_nothing(tmp_path: Path) -> None:
    """outputs: Cache, creating it never fails and reads nothing."""
    Cache(FakeStoreKeeper(VERSION), RecordingRunLog(str(tmp_path / "logs")))
    assert list(tmp_path.iterdir()) == []


def test_creating_cache_sends_no_event(tmp_path: Path) -> None:
    """outputs: Cache, creating it never fails and reads nothing."""
    log: RecordingRunLog = RecordingRunLog(str(tmp_path / "logs"))
    Cache(FakeStoreKeeper(VERSION), log)
    assert log.events == []


def test_get_asks_store_about_the_given_processed_folder(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """definition processes: asks block 7 about that processed folder."""
    get_search(cache, processed_dir)
    assert keeper.asked_dirs == [processed_dir]


# ------------------------------------------- MUST 2: stored result returned


def test_get_search_returns_sources_stored(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 2: a stored search comes back equal."""
    sources: List[MinimalSource] = make_sources(K)
    put_search(cache, processed_dir, sources)
    assert get_search(cache, processed_dir).sources == sources


def test_get_search_returns_minimal_source_items(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 2: a search hit is a List[MinimalSource]."""
    put_search(cache, processed_dir)
    sources: Optional[List[MinimalSource]] = get_search(
        cache, processed_dir
    ).sources
    assert sources is not None
    assert all(isinstance(item, MinimalSource) for item in sources)


def test_get_search_returns_get_search_output(
    cache: Cache, processed_dir: str
) -> None:
    """outputs: Cache.get_search returns GetSearchOutput."""
    put_search(cache, processed_dir)
    assert isinstance(get_search(cache, processed_dir), GetSearchOutput)


def test_get_search_miss_returns_output_with_none(
    cache: Cache, processed_dir: str
) -> None:
    """outputs: Cache.get_search, None when there is no entry."""
    output: GetSearchOutput = get_search(cache, processed_dir)
    assert isinstance(output, GetSearchOutput) and output.sources is None


def test_get_answer_miss_returns_output_with_none(
    cache: Cache, processed_dir: str
) -> None:
    """outputs: Cache.get_answer, None when there is no entry."""
    output: GetAnswerOutput = get_answer(cache, processed_dir)
    assert isinstance(output, GetAnswerOutput) and output.answer is None


def test_get_search_returns_empty_list_stored_not_none(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 2: a search that found nothing is a hit, not None."""
    put_search(cache, processed_dir, [])
    assert get_search(cache, processed_dir).sources == []


def test_get_answer_returns_text_stored(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 2: the same answer text (code, newlines, unicode)."""
    put_answer(cache, processed_dir)
    assert get_answer(cache, processed_dir).answer == ANSWER_TEXT


def test_get_answer_returns_empty_text_stored_not_none(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 2: an empty answer (accepted by models) is a hit."""
    put_answer(cache, processed_dir, "")
    assert get_answer(cache, processed_dir).answer == ""


def test_put_search_returns_stored_true(
    cache: Cache, processed_dir: str
) -> None:
    """outputs: Cache.put_search returns PutSearchOutput(stored=True)."""
    output: PutSearchOutput = put_search(cache, processed_dir)
    assert isinstance(output, PutSearchOutput) and output.stored is True


def test_put_answer_returns_stored_true(
    cache: Cache, processed_dir: str
) -> None:
    """outputs: Cache.put_answer returns PutAnswerOutput(stored=True)."""
    output: PutAnswerOutput = put_answer(cache, processed_dir)
    assert isinstance(output, PutAnswerOutput) and output.stored is True


def test_hundred_sources_of_2000_characters_come_back_equal(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 2 with prohibitions 2: k = 100, 2000-wide sources."""
    sources: List[MinimalSource] = make_sources(100, 2000)
    put_search(cache, processed_dir, sources, k=100)
    assert get_search(cache, processed_dir, k=100).sources == sources


def test_hundred_dataset_questions_are_all_served(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 2: search_dataset stores one entry per question."""
    for number in range(100):
        put_search(
            cache, processed_dir, make_sources(1 + number % 10),
            query=f"Question {number}: what does vLLM do?",
            k=1 + number % 10,
        )
    for number in range(100):
        served: Optional[List[MinimalSource]] = get_search(
            cache, processed_dir,
            query=f"Question {number}: what does vLLM do?",
            k=1 + number % 10,
        ).sources
        assert served == make_sources(1 + number % 10)


def test_query_with_lone_surrogate_is_stored_and_served(
    cache: Cache, processed_dir: str
) -> None:
    """descriptions 3 (odd inputs): a dataset JSON can carry \\ud800."""
    query: str = "What is PagedAttention? \ud800"
    put_search(cache, processed_dir, query=query)
    assert get_search(cache, processed_dir, query=query).sources == (
        make_sources(K)
    )


def test_query_with_newlines_and_quotes_is_served(
    cache: Cache, processed_dir: str
) -> None:
    """descriptions 3 (odd inputs): multi-line query with quotes."""
    query: str = 'Explain "--tensor-parallel-size"\nand ‘tp’ in vLLM'
    put_search(cache, processed_dir, query=query)
    assert get_search(cache, processed_dir, query=query).sources == (
        make_sources(K)
    )


# ------------------------------------------------- MUST 2: log events


def test_search_hit_sends_exactly_one_info_event(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str
) -> None:
    """acceptance MUST 2: each hit sends exactly one info event."""
    put_search(cache, processed_dir)
    get_search(cache, processed_dir)
    assert len(run_log.of_type("info")) == 1


def test_search_hit_info_names_the_version(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str
) -> None:
    """definition delivers: info "served from cache: v1_2000"."""
    put_search(cache, processed_dir)
    get_search(cache, processed_dir)
    assert run_log.of_type("info")[0].message == (
        "served from cache: v1_2000"
    )


def test_search_hit_sends_no_warning(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str
) -> None:
    """acceptance MUST 2: a hit sends only its info event."""
    put_search(cache, processed_dir)
    get_search(cache, processed_dir)
    assert run_log.of_type("warning") == []


def test_answer_hit_sends_exactly_one_info_event(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str
) -> None:
    """acceptance MUST 2: each answer hit sends exactly one info event."""
    put_answer(cache, processed_dir)
    get_answer(cache, processed_dir)
    assert len(run_log.of_type("info")) == 1


def test_three_hits_send_three_info_events(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str
) -> None:
    """acceptance MUST 2: each hit (repeated calls) sends one info event."""
    put_search(cache, processed_dir)
    for _ in range(3):
        get_search(cache, processed_dir)
    assert len(run_log.of_type("info")) == 3


def test_miss_sends_no_event(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str
) -> None:
    """outputs: Cache.get_search, a plain miss sends no event."""
    get_search(cache, processed_dir)
    get_answer(cache, processed_dir)
    assert run_log.events == []


def test_successful_puts_send_no_event(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str
) -> None:
    """outputs: Cache.put_search, a successful put sends no event."""
    put_search(cache, processed_dir)
    put_answer(cache, processed_dir)
    assert run_log.events == []


def test_hit_is_served_when_log_file_cannot_be_written(
    keeper: FakeStoreKeeper, tmp_path: Path, processed_dir: str
) -> None:
    """acceptance MUST NOT 2: RunLog.record returning False breaks nothing."""
    cache: Cache = Cache(
        keeper, RecordingRunLog(str(tmp_path / "logs"), reached_file=False)
    )
    put_search(cache, processed_dir)
    assert get_search(cache, processed_dir).sources == make_sources(K)


# ------------------------------------------- MUST 1: same key and version


@pytest.mark.parametrize(
    ("stored_k", "asked_k"), [(5, 10), (5, 50), (50, 5), (1, 10), (10, 1)]
)
def test_get_search_with_other_k_gives_none(
    cache: Cache, processed_dir: str, stored_k: int, asked_k: int
) -> None:
    """acceptance MUST 1: a search stored with k=5 gives None for k=10."""
    put_search(cache, processed_dir, make_sources(stored_k), k=stored_k)
    assert get_search(cache, processed_dir, k=asked_k).sources is None


@pytest.mark.parametrize(
    ("stored_method", "asked_method"),
    [("lexical", "semantic"), ("semantic", "hybrid"), ("hybrid", "lexical")],
)
def test_get_search_with_other_method_gives_none(
    cache: Cache, processed_dir: str, stored_method: str, asked_method: str
) -> None:
    """acceptance MUST 1: same query and k, other method gives None."""
    put_search(cache, processed_dir, method=stored_method)
    assert get_search(
        cache, processed_dir, method=asked_method
    ).sources is None


def test_get_search_with_other_query_text_gives_none(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 1: the query must be the same text."""
    put_search(cache, processed_dir)
    assert get_search(
        cache, processed_dir, query=QUERY.lower()
    ).sources is None


def test_get_answer_with_other_model_gives_none(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 1 and constraints 8: another model is another key."""
    put_answer(cache, processed_dir)
    assert get_answer(
        cache, processed_dir, model="Qwen/Qwen3-1.7B"
    ).answer is None


def test_get_answer_with_other_parameters_gives_none(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 1: thinking=on is not thinking=off."""
    put_answer(cache, processed_dir)
    assert get_answer(
        cache, processed_dir, parameters="thinking=on"
    ).answer is None


def test_get_answer_with_other_k_gives_none(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 1: an answer stored with k=5 gives None for k=10."""
    put_answer(cache, processed_dir)
    assert get_answer(cache, processed_dir, k=10).answer is None


def test_get_answer_with_other_method_gives_none(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 1: an answer over lexical is not one over hybrid."""
    put_answer(cache, processed_dir)
    assert get_answer(cache, processed_dir, method="hybrid").answer is None


def test_answers_of_two_models_are_kept_apart(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 1 and constraints 8: each model gets its answer."""
    put_answer(cache, processed_dir, "Answer of Qwen3-0.6B.")
    put_answer(
        cache, processed_dir, "Answer of Qwen3-1.7B.", model="Qwen/Qwen3-1.7B"
    )
    assert get_answer(cache, processed_dir).answer == "Answer of Qwen3-0.6B."


def test_answer_entry_is_not_served_as_search(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 1: answer of a call gives None for its search."""
    put_answer(cache, processed_dir)
    assert get_search(cache, processed_dir).sources is None


def test_answer_entry_gives_no_warning_on_search_miss(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str
) -> None:
    """outputs: the search of an answered call is a plain miss."""
    put_answer(cache, processed_dir)
    get_search(cache, processed_dir)
    assert run_log.events == []


def test_search_entry_is_not_served_as_answer(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 1: a stored search gives None for its answer."""
    put_search(cache, processed_dir)
    assert get_answer(cache, processed_dir).answer is None


# ----------------------------------------- MUST NOT 1: other versions


def test_get_search_after_reindex_gives_none(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST NOT 1 and spec 4.8: v2 never serves a v1 result."""
    put_search(cache, processed_dir)
    keeper.version = "v2_2000"
    assert get_search(cache, processed_dir).sources is None


def test_get_answer_after_reindex_gives_none(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST NOT 1: v2 never serves a v1 answer."""
    put_answer(cache, processed_dir)
    keeper.version = "v2_2000"
    assert get_answer(cache, processed_dir).answer is None


def test_get_search_of_other_chunk_size_gives_none(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST NOT 1: same generation, v1_500 is another version."""
    put_search(cache, processed_dir)
    keeper.version = "v1_500"
    assert get_search(cache, processed_dir).sources is None


def test_get_search_of_longer_generation_name_gives_none(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST NOT 1: v12_2000 must not read v1_2000 entries."""
    put_search(cache, processed_dir)
    keeper.version = "v12_2000"
    assert get_search(cache, processed_dir).sources is None


def test_get_search_of_entry_written_in_old_folder_gives_none(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST NOT 1: a valid entry left in cache/v1_2000."""
    keeper.version = "v2_2000"
    sources: List[MinimalSource] = make_sources(K)
    write_entry(
        entry_path(processed_dir, VERSION, search_name(METHOD, QUERY, K)),
        json.dumps([item.model_dump() for item in sources]).encode("utf-8"),
    )
    assert get_search(cache, processed_dir).sources is None


def test_reactivated_version_without_put_is_served_again(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """outputs: only put cleans; index 2000, 500, 2000 reuses v1_2000."""
    put_search(cache, processed_dir)
    keeper.version = "v1_500"
    get_search(cache, processed_dir)
    keeper.version = VERSION
    assert get_search(cache, processed_dir).sources == make_sources(K)


def test_reactivated_version_after_put_elsewhere_gives_none(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST 5: a put in v1_500 removed cache/v1_2000."""
    put_search(cache, processed_dir)
    keeper.version = "v1_500"
    put_search(cache, processed_dir, version="v1_500", k=3)
    keeper.version = VERSION
    assert get_search(cache, processed_dir).sources is None


# --------------------------------- no active version or a bad pointer


def test_get_with_no_active_version_gives_none(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """outputs: Cache.get_search, None when there is no active version."""
    put_search(cache, processed_dir)
    keeper.version = None
    assert get_search(cache, processed_dir).sources is None


def test_get_with_no_active_version_sends_no_event(
    cache: Cache,
    keeper: FakeStoreKeeper,
    run_log: RecordingRunLog,
    processed_dir: str,
) -> None:
    """outputs: a missing ACTIVE is not a cache failure (0 events)."""
    keeper.version = None
    get_search(cache, processed_dir)
    get_answer(cache, processed_dir)
    assert run_log.events == []


@pytest.mark.parametrize("pointer", ["v_writing", "", "v1", "ACTIVE.tmp"])
def test_get_with_non_version_pointer_gives_none(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str, pointer: str
) -> None:
    """outputs: Cache.get_search, a pointer that is not a version name."""
    keeper.version = pointer
    write_entry(
        entry_path(processed_dir, pointer, search_name(METHOD, QUERY, K)),
        json.dumps(
            [item.model_dump() for item in make_sources(K)]
        ).encode("utf-8"),
    )
    assert get_search(cache, processed_dir).sources is None


def test_get_with_unreadable_pointer_gives_none(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """outputs: Cache.get_search, ACTIVE that cannot be read gives None."""
    put_search(cache, processed_dir)
    keeper.unreadable = True
    assert get_search(cache, processed_dir).sources is None


def test_get_with_unreadable_pointer_sends_one_warning(
    cache: Cache,
    keeper: FakeStoreKeeper,
    run_log: RecordingRunLog,
    processed_dir: str,
) -> None:
    """outputs: Cache.get_answer, unreadable ACTIVE gives one warning."""
    keeper.unreadable = True
    get_answer(cache, processed_dir)
    assert len(run_log.of_type("warning")) == 1


def test_put_with_no_active_version_stores_nothing(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """outputs: Cache.put_search, stored False without an active version."""
    keeper.version = None
    assert put_search(cache, processed_dir).stored is False


def test_put_with_no_active_version_creates_no_cache_folder(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST NOT 3: nothing written when nothing is stored."""
    keeper.version = None
    put_answer(cache, processed_dir)
    assert not (Path(processed_dir) / CACHE_FOLDER).exists()


@pytest.mark.parametrize("pointer", ["v_writing", "", "v1"])
def test_put_with_non_version_pointer_stores_nothing(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str, pointer: str
) -> None:
    """outputs: Cache.put_search, a non-version pointer stores nothing."""
    keeper.version = pointer
    assert put_search(cache, processed_dir, version=pointer).stored is False


def test_put_with_non_version_pointer_keeps_cache_folders(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """outputs (ANSWER 4): v_writing in ACTIVE removes no cache folder."""
    put_search(cache, processed_dir)
    keeper.version = "v_writing"
    put_search(cache, processed_dir, version="v_writing")
    assert version_dir(processed_dir, VERSION).is_dir()


def test_put_with_non_version_pointer_sends_no_warning(
    cache: Cache,
    keeper: FakeStoreKeeper,
    run_log: RecordingRunLog,
    processed_dir: str,
) -> None:
    """outputs (ANSWER 4): a non-version pointer sends 0 warnings."""
    keeper.version = "v_writing"
    put_search(cache, processed_dir, version="v_writing")
    assert run_log.of_type("warning") == []


def test_put_with_unreadable_pointer_stores_nothing(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST NOT 2: unreadable ACTIVE, stored False, no raise."""
    keeper.unreadable = True
    assert put_answer(cache, processed_dir).stored is False


def test_put_with_unreadable_pointer_keeps_cache_folders(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST 5: the active folder is kept even if ACTIVE fails."""
    put_search(cache, processed_dir)
    keeper.unreadable = True
    put_search(cache, processed_dir, k=10)
    assert entry_path(
        processed_dir, VERSION, search_name(METHOD, QUERY, K)
    ).is_file()


def test_put_with_unreadable_pointer_sends_one_warning(
    cache: Cache,
    keeper: FakeStoreKeeper,
    run_log: RecordingRunLog,
    processed_dir: str,
) -> None:
    """outputs (ANSWER 4): unreadable ACTIVE in put sends one warning."""
    keeper.unreadable = True
    put_search(cache, processed_dir)
    assert len(run_log.of_type("warning")) == 1


# --------------------------------------------- outputs: entry layout


def test_search_entry_name_is_hash_of_method_query_k(
    cache: Cache, processed_dir: str
) -> None:
    """outputs: cache/<version>/<sha256(method+query+"k"+k)>.json."""
    put_search(cache, processed_dir)
    names: List[str] = sorted(
        path.name for path in version_dir(processed_dir, VERSION).iterdir()
    )
    assert names == [search_name(METHOD, QUERY, K) + ENTRY_SUFFIX]


def test_answer_entry_name_is_hash_of_model_parameters_search(
    cache: Cache, processed_dir: str
) -> None:
    """outputs: answer hash = sha256(model + parameters + search hash)."""
    put_answer(cache, processed_dir)
    names: List[str] = sorted(
        path.name for path in version_dir(processed_dir, VERSION).iterdir()
    )
    assert names == [
        answer_name(MODEL, PARAMETERS, METHOD, QUERY, K) + ENTRY_SUFFIX
    ]


def test_search_entry_holds_list_of_minimal_sources(
    cache: Cache, processed_dir: str
) -> None:
    """outputs: a search entry is the list of MinimalSource as JSON."""
    sources: List[MinimalSource] = make_sources(K)
    put_search(cache, processed_dir, sources)
    path: Path = entry_path(
        processed_dir, VERSION, search_name(METHOD, QUERY, K)
    )
    assert json.loads(path.read_text(encoding="utf-8")) == [
        item.model_dump() for item in sources
    ]


def test_answer_entry_holds_answer_field(
    cache: Cache, processed_dir: str
) -> None:
    """outputs: an answer entry is {"answer": text}."""
    put_answer(cache, processed_dir)
    name: str = answer_name(MODEL, PARAMETERS, METHOD, QUERY, K)
    path: Path = entry_path(processed_dir, VERSION, name)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "answer": ANSWER_TEXT
    }


def test_entry_written_by_hand_is_served(
    cache: Cache, processed_dir: str
) -> None:
    """outputs: get reads cache/<version>/<hash>.json of the format given."""
    sources: List[MinimalSource] = make_sources(3)
    write_entry(
        entry_path(processed_dir, VERSION, search_name(METHOD, QUERY, 3)),
        json.dumps([item.model_dump() for item in sources]).encode("utf-8"),
    )
    assert get_search(cache, processed_dir, k=3).sources == sources


# --------------------------------------------- MUST 3: corrupt entries

CORRUPT_SEARCH: List[bytes] = [
    b"",
    b'[{"file_path": "data/raw/vllm-0.10.1/README.md", "first_char',
    b"\xff\xfe\x00\x81 not utf-8",
    b"null",
    b'"data/raw/vllm-0.10.1/README.md"',
    b'{"answer": "Run vllm serve."}',
    b"[1, 2, 3]",
    b'[{"file_path": "data/raw/vllm-0.10.1/README.md"}]',
    b'[{"file_path": "data/raw/vllm-0.10.1/README.md", '
    b'"first_character_index": "0", "last_character_index": 120}]',
    b'[{"file_path": "data/raw/vllm-0.10.1/README.md", '
    b'"first_character_index": 0.0, "last_character_index": 120}]',
]
CORRUPT_ANSWER: List[bytes] = [
    b"",
    b'{"answer": "Run vllm se',
    b"\xff\xfe\x00\x81 not utf-8",
    b"null",
    b'{"answer": 5}',
    b'{"answer": null}',
    b'{"text": "Run vllm serve."}',
    b'["Run vllm serve."]',
    b'"Run vllm serve."',
]


@pytest.mark.parametrize("content", CORRUPT_SEARCH)
def test_corrupt_search_entry_gives_none(
    cache: Cache, processed_dir: str, content: bytes
) -> None:
    """acceptance MUST 3: corrupt or wrong-shape search entry gives None."""
    write_entry(
        entry_path(processed_dir, VERSION, search_name(METHOD, QUERY, K)),
        content,
    )
    assert get_search(cache, processed_dir).sources is None


@pytest.mark.parametrize("content", CORRUPT_SEARCH)
def test_corrupt_search_entry_sends_exactly_one_warning(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str, content: bytes
) -> None:
    """acceptance MUST 3: exactly one warning and no info event."""
    write_entry(
        entry_path(processed_dir, VERSION, search_name(METHOD, QUERY, K)),
        content,
    )
    get_search(cache, processed_dir)
    assert [event.type for event in run_log.events] == ["warning"]


@pytest.mark.parametrize("content", CORRUPT_ANSWER)
def test_corrupt_answer_entry_gives_none(
    cache: Cache, processed_dir: str, content: bytes
) -> None:
    """acceptance MUST 3: corrupt or wrong-shape answer entry gives None."""
    write_entry(
        entry_path(
            processed_dir,
            VERSION,
            answer_name(MODEL, PARAMETERS, METHOD, QUERY, K),
        ),
        content,
    )
    assert get_answer(cache, processed_dir).answer is None


@pytest.mark.parametrize("content", CORRUPT_ANSWER)
def test_corrupt_answer_entry_sends_exactly_one_warning(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str, content: bytes
) -> None:
    """acceptance MUST 3: exactly one warning and no info event."""
    write_entry(
        entry_path(
            processed_dir,
            VERSION,
            answer_name(MODEL, PARAMETERS, METHOD, QUERY, K),
        ),
        content,
    )
    get_answer(cache, processed_dir)
    assert [event.type for event in run_log.events] == ["warning"]


def test_corrupt_entry_warning_has_a_message(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str
) -> None:
    """constraints 16: a failure gives a clear (non-empty) message."""
    write_entry(
        entry_path(processed_dir, VERSION, search_name(METHOD, QUERY, K)),
        b"[{",
    )
    get_search(cache, processed_dir)
    assert run_log.of_type("warning")[0].message.strip() != ""


@needs_permissions
def test_unreadable_entry_gives_none(
    cache: Cache,
    processed_dir: str,
    set_mode: Callable[[Path, int], None],
) -> None:
    """acceptance MUST 3 and case 1: an entry without read permission."""
    put_search(cache, processed_dir)
    set_mode(
        entry_path(processed_dir, VERSION, search_name(METHOD, QUERY, K)),
        0o000,
    )
    assert get_search(cache, processed_dir).sources is None


@needs_permissions
def test_unreadable_entry_sends_exactly_one_warning(
    cache: Cache,
    run_log: RecordingRunLog,
    processed_dir: str,
    set_mode: Callable[[Path, int], None],
) -> None:
    """acceptance MUST 3: an unreadable entry sends exactly one warning."""
    put_answer(cache, processed_dir)
    set_mode(
        entry_path(
            processed_dir,
            VERSION,
            answer_name(MODEL, PARAMETERS, METHOD, QUERY, K),
        ),
        0o000,
    )
    get_answer(cache, processed_dir)
    assert [event.type for event in run_log.events] == ["warning"]


def test_corrupt_entry_is_computed_again_and_served(
    cache: Cache, processed_dir: str
) -> None:
    """definition processes case 1: ignored, recomputed, stored again."""
    write_entry(
        entry_path(processed_dir, VERSION, search_name(METHOD, QUERY, K)),
        b"",
    )
    get_search(cache, processed_dir)
    put_search(cache, processed_dir)
    assert get_search(cache, processed_dir).sources == make_sources(K)


def test_each_read_of_corrupt_entry_sends_its_warning(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str
) -> None:
    """acceptance MUST 3: repeated reads, one warning each, no raise."""
    write_entry(
        entry_path(processed_dir, VERSION, search_name(METHOD, QUERY, K)),
        b"{",
    )
    get_search(cache, processed_dir)
    get_search(cache, processed_dir)
    assert len(run_log.of_type("warning")) == 2


# --------------------------------------- MUST 4: atomic write, failures


def test_put_leaves_no_temporary_file(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 4: the .json.tmp is replaced, not left behind."""
    put_search(cache, processed_dir)
    put_answer(cache, processed_dir)
    leftovers: List[Path] = list(
        version_dir(processed_dir, VERSION).glob("*" + TEMP_SUFFIX)
    )
    assert leftovers == []


def test_leftover_temporary_file_is_not_served(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 4: a .json.tmp left by kill -9 is not an entry."""
    name: str = search_name(METHOD, QUERY, K)
    write_entry(
        version_dir(processed_dir, VERSION) / (name + TEMP_SUFFIX),
        json.dumps(
            [item.model_dump() for item in make_sources(K)]
        ).encode("utf-8"),
    )
    assert get_search(cache, processed_dir).sources is None


def test_put_over_leftover_temporary_file_stores(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 4: a half-written .json.tmp does not block a put."""
    name: str = search_name(METHOD, QUERY, K)
    write_entry(
        version_dir(processed_dir, VERSION) / (name + TEMP_SUFFIX),
        b'[{"file_path": "data/raw/vllm',
    )
    put_search(cache, processed_dir)
    assert get_search(cache, processed_dir).sources == make_sources(K)


def test_failed_replace_returns_stored_false(
    cache: Cache, processed_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """acceptance MUST 4: a disk failure gives stored False, no raise."""

    def disk_full(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", disk_full)
    assert put_search(cache, processed_dir).stored is False


def test_failed_replace_leaves_no_final_file(
    cache: Cache, processed_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """acceptance MUST 4: a failure leaves no file under the final name."""

    def disk_full(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", disk_full)
    put_answer(cache, processed_dir)
    name: str = answer_name(MODEL, PARAMETERS, METHOD, QUERY, K)
    assert not entry_path(processed_dir, VERSION, name).exists()


def test_failed_replace_sends_exactly_one_warning(
    cache: Cache,
    run_log: RecordingRunLog,
    processed_dir: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """acceptance MUST 4: a failed write sends exactly one warning."""

    def disk_full(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", disk_full)
    put_search(cache, processed_dir)
    assert [event.type for event in run_log.events] == ["warning"]


def test_failed_overwrite_keeps_previous_entry(
    cache: Cache, processed_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """acceptance MUST 4: a failure never damages the entry already there."""
    put_answer(cache, processed_dir, "First answer.")

    def disk_full(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", disk_full)
    put_answer(cache, processed_dir, "Second answer.")
    monkeypatch.undo()
    assert get_answer(cache, processed_dir).answer == "First answer."


def test_get_after_failed_put_is_a_plain_miss(
    cache: Cache,
    run_log: RecordingRunLog,
    processed_dir: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """definition processes case 2: the result is just not stored."""

    def disk_full(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", disk_full)
    put_search(cache, processed_dir)
    monkeypatch.undo()
    assert get_search(cache, processed_dir).sources is None


def test_keyboard_interrupt_is_raised_again(
    cache: Cache, processed_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: Cache.put_search, KeyboardInterrupt is raised again."""

    def ctrl_c(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        put_search(cache, processed_dir)


def test_keyboard_interrupt_leaves_no_file_in_version_folder(
    cache: Cache, processed_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: KeyboardInterrupt removes the temporary file (no final)."""

    def ctrl_c(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        put_answer(cache, processed_dir)
    folder: Path = version_dir(processed_dir, VERSION)
    remaining: List[Path] = list(folder.iterdir()) if folder.is_dir() else []
    assert remaining == []


def test_put_after_keyboard_interrupt_still_stores(
    cache: Cache, processed_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: the threading.Lock is released after Ctrl+C (no hang)."""

    def ctrl_c(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        put_search(cache, processed_dir)
    monkeypatch.undo()
    results: List[bool] = []

    def worker() -> None:
        results.append(put_search(cache, processed_dir).stored)

    thread: threading.Thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=10)
    assert results == [True]


@needs_permissions
def test_unwritable_processed_folder_returns_stored_false(
    cache: Cache,
    processed_dir: str,
    set_mode: Callable[[Path, int], None],
) -> None:
    """acceptance MUST 4 and case 2: cache folder cannot be created."""
    set_mode(Path(processed_dir), 0o500)
    assert put_search(cache, processed_dir).stored is False


@needs_permissions
def test_unwritable_processed_folder_sends_one_warning(
    cache: Cache,
    run_log: RecordingRunLog,
    processed_dir: str,
    set_mode: Callable[[Path, int], None],
) -> None:
    """acceptance MUST 4: an unwritable folder sends exactly one warning."""
    set_mode(Path(processed_dir), 0o500)
    put_answer(cache, processed_dir)
    assert [event.type for event in run_log.events] == ["warning"]


@needs_permissions
def test_unwritable_version_folder_returns_stored_false(
    cache: Cache,
    processed_dir: str,
    set_mode: Callable[[Path, int], None],
) -> None:
    """acceptance MUST 4 and case 2: cache/<version> is read-only."""
    put_search(cache, processed_dir, k=3)
    set_mode(version_dir(processed_dir, VERSION), 0o500)
    assert put_answer(cache, processed_dir).stored is False


@needs_permissions
def test_unwritable_version_folder_keeps_serving_old_entries(
    cache: Cache,
    processed_dir: str,
    set_mode: Callable[[Path, int], None],
) -> None:
    """acceptance MUST NOT 2: a failed write never breaks a later hit."""
    put_search(cache, processed_dir, k=3)
    set_mode(version_dir(processed_dir, VERSION), 0o500)
    put_search(cache, processed_dir)
    assert get_search(cache, processed_dir, k=3).sources == make_sources(3)


def test_stale_put_search_is_not_stored(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST 4: the index changed during the search (v1 -> v2)."""
    keeper.version = "v2_2000"
    assert put_search(cache, processed_dir).stored is False


def test_stale_put_answer_is_not_stored(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST 4: the index changed during generation (v1 -> v2)."""
    keeper.version = "v2_2000"
    assert put_answer(cache, processed_dir).stored is False


def test_stale_put_creates_no_folder_for_old_version(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST 4 and constraints 13: no entry of a dead version."""
    keeper.version = "v2_2000"
    put_search(cache, processed_dir)
    assert not version_dir(processed_dir, VERSION).exists()


def test_stale_put_is_not_served_after_switching_back(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST 4: a refused stale put leaves nothing to serve."""
    keeper.version = "v2_2000"
    put_search(cache, processed_dir, version="v1_2000")
    keeper.version = VERSION
    assert get_search(cache, processed_dir).sources is None


# --------------------------------------------- MUST 5: cleaning


def test_put_removes_cache_folders_of_other_versions(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST 5 and constraints 13: only v12_2000 is left."""
    name: str = search_name(METHOD, QUERY, K)
    for old in ("v1_2000", "v1_200", "v12_200", "v2_2000"):
        write_entry(entry_path(processed_dir, old, name), b"[]")
    keeper.version = "v12_2000"
    put_search(cache, processed_dir, version="v12_2000")
    remaining: List[str] = sorted(
        path.name for path in (Path(processed_dir) / CACHE_FOLDER).iterdir()
    )
    assert remaining == ["v12_2000"]


def test_put_answer_removes_cache_folders_of_other_versions(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST 5: put_answer also cleans the old versions."""
    put_search(cache, processed_dir)
    keeper.version = "v2_2000"
    put_answer(cache, processed_dir, version="v2_2000")
    assert not version_dir(processed_dir, VERSION).exists()


def test_put_keeps_entries_of_active_version(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST 5: the folder of the active version is kept."""
    put_search(cache, processed_dir, k=3)
    put_search(cache, processed_dir, k=10)
    assert get_search(cache, processed_dir, k=3).sources == make_sources(3)


def test_stale_put_removes_old_version_folder(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """outputs: Cache.put_search removes the others first, then decides."""
    put_search(cache, processed_dir)
    keeper.version = "v2_2000"
    put_search(cache, processed_dir, k=10)
    assert not version_dir(processed_dir, VERSION).exists()


def test_failed_put_still_removes_old_version_folder(
    cache: Cache,
    keeper: FakeStoreKeeper,
    processed_dir: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """acceptance MUST 5: after a put (even a failed write) v1 is gone."""
    put_search(cache, processed_dir)
    keeper.version = "v2_2000"

    def disk_full(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", disk_full)
    put_search(cache, processed_dir, version="v2_2000")
    assert not version_dir(processed_dir, VERSION).exists()


@needs_permissions
def test_failed_cleanup_still_stores_entry(
    cache: Cache,
    keeper: FakeStoreKeeper,
    processed_dir: str,
    set_mode: Callable[[Path, int], None],
) -> None:
    """acceptance MUST NOT 2 (clean): a v1 folder that cannot be removed."""
    put_search(cache, processed_dir)
    set_mode(version_dir(processed_dir, VERSION), 0o500)
    keeper.version = "v2_2000"
    assert put_search(cache, processed_dir, version="v2_2000").stored is True


@needs_permissions
def test_failed_cleanup_entry_is_served(
    cache: Cache,
    keeper: FakeStoreKeeper,
    processed_dir: str,
    set_mode: Callable[[Path, int], None],
) -> None:
    """acceptance MUST NOT 2 (clean): the new entry is served anyway."""
    put_search(cache, processed_dir)
    set_mode(version_dir(processed_dir, VERSION), 0o500)
    keeper.version = "v2_2000"
    put_search(cache, processed_dir, version="v2_2000")
    assert get_search(cache, processed_dir).sources == make_sources(K)


@needs_permissions
def test_failed_cleanup_sends_no_warning(
    cache: Cache,
    keeper: FakeStoreKeeper,
    run_log: RecordingRunLog,
    processed_dir: str,
    set_mode: Callable[[Path, int], None],
) -> None:
    """outputs (ANSWER 5): a failed removal is ignored, 0 warnings."""
    put_search(cache, processed_dir)
    set_mode(version_dir(processed_dir, VERSION), 0o500)
    keeper.version = "v2_2000"
    put_search(cache, processed_dir, version="v2_2000")
    assert run_log.of_type("warning") == []


def test_put_with_ds_store_in_cache_folder_still_stores(
    cache: Cache, processed_dir: str
) -> None:
    """acceptance MUST NOT 2 (clean): macOS leaves cache/.DS_Store."""
    write_entry(Path(processed_dir) / CACHE_FOLDER / ".DS_Store", b"\x00\x01")
    put_search(cache, processed_dir)
    assert get_search(cache, processed_dir).sources == make_sources(K)


# ------------------------------------- MUST NOT 3: only the cache folder


def test_put_and_get_touch_nothing_outside_cache_folder(
    cache: Cache, keeper: FakeStoreKeeper, tmp_path: Path, processed_dir: str
) -> None:
    """acceptance MUST NOT 3: store files and siblings stay identical."""
    write_store_version(processed_dir, "v1_2000")
    write_store_version(processed_dir, "v2_2000")
    (Path(processed_dir) / "ACTIVE").write_text("v1_2000", encoding="utf-8")
    skip: Path = Path(processed_dir) / CACHE_FOLDER
    before: Dict[str, bytes] = snapshot(tmp_path, skip)
    put_search(cache, processed_dir)
    put_answer(cache, processed_dir)
    get_search(cache, processed_dir)
    keeper.version = "v2_2000"
    put_search(cache, processed_dir, version="v2_2000")
    get_answer(cache, processed_dir)
    assert snapshot(tmp_path, skip) == before


def test_cleanup_keeps_store_version_folder(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST NOT 3: cleaning cache/v1_2000 keeps v1_2000/."""
    write_store_version(processed_dir, VERSION)
    put_search(cache, processed_dir)
    keeper.version = "v2_2000"
    put_search(cache, processed_dir, version="v2_2000")
    assert (Path(processed_dir) / VERSION / "chunks.json").is_file()


def test_get_on_missing_processed_folder_creates_nothing(
    tmp_path: Path, run_log: RecordingRunLog
) -> None:
    """acceptance MUST NOT 3: real StoreKeeper, folder not indexed yet."""
    cache: Cache = Cache(StoreKeeper(), run_log)
    missing: str = str(tmp_path / "data" / "processed")
    get_search(cache, missing)
    assert not (tmp_path / "data").exists()


def test_put_on_missing_processed_folder_creates_nothing(
    tmp_path: Path, run_log: RecordingRunLog
) -> None:
    """acceptance MUST NOT 3: real StoreKeeper, no ACTIVE, no folder."""
    cache: Cache = Cache(StoreKeeper(), run_log)
    missing: str = str(tmp_path / "data" / "processed")
    put_search(cache, missing)
    assert not (tmp_path / "data").exists()


def test_entries_go_under_the_given_processed_folder(
    cache: Cache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """prohibitions 3: a non-default folder, nothing under data/processed."""
    monkeypatch.chdir(tmp_path)
    custom: Path = tmp_path / "exam" / "processed_custom"
    custom.mkdir(parents=True)
    put_search(cache, str(custom))
    assert not (tmp_path / "data").exists()


def test_relative_default_processed_folder_is_used(
    cache: Cache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """prohibitions 3: the CLI default data/processed is relative."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    put_search(cache, "data/processed")
    assert entry_path(
        str(tmp_path / "data" / "processed"),
        VERSION,
        search_name(METHOD, QUERY, K),
    ).is_file()


# ------------------------- MUST NOT 4 and real StoreKeeper (block 7)


def test_cache_never_calls_store_writers(
    cache: Cache, keeper: FakeStoreKeeper, processed_dir: str
) -> None:
    """acceptance MUST NOT 4: never load, save or add vectors."""
    put_search(cache, processed_dir)
    get_search(cache, processed_dir)
    keeper.version = "v2_2000"
    put_answer(cache, processed_dir, version="v2_2000")
    get_answer(cache, processed_dir)
    assert keeper.forbidden_calls == []


def test_active_pointer_is_unchanged_by_the_cache(
    run_log: RecordingRunLog, processed_dir: str
) -> None:
    """acceptance MUST NOT 4: ACTIVE keeps its bytes, no ACTIVE.tmp."""
    pointer: Path = Path(processed_dir) / "ACTIVE"
    pointer.write_text("v2_2000", encoding="utf-8")
    write_entry(
        entry_path(processed_dir, VERSION, search_name(METHOD, QUERY, K)),
        b"[]",
    )
    cache: Cache = Cache(StoreKeeper(), run_log)
    put_search(cache, processed_dir, version="v2_2000")
    get_search(cache, processed_dir)
    put_answer(cache, processed_dir, version="v1_2000")
    assert sorted(
        path.name for path in Path(processed_dir).iterdir()
    ) == ["ACTIVE", CACHE_FOLDER] and pointer.read_bytes() == b"v2_2000"


def test_real_store_keeper_serves_active_version(
    run_log: RecordingRunLog, processed_dir: str
) -> None:
    """acceptance MUST 1 with block 7: ACTIVE written by hand, v1_2000."""
    (Path(processed_dir) / "ACTIVE").write_text(VERSION, encoding="utf-8")
    cache: Cache = Cache(StoreKeeper(), run_log)
    put_search(cache, processed_dir)
    assert get_search(cache, processed_dir).sources == make_sources(K)


def test_real_store_keeper_pointer_with_newline_uses_clean_name(
    run_log: RecordingRunLog, processed_dir: str
) -> None:
    """outputs (ANSWER 3): ACTIVE "v1_2000\\n" stores in cache/v1_2000."""
    (Path(processed_dir) / "ACTIVE").write_text(
        VERSION + "\n", encoding="utf-8"
    )
    cache: Cache = Cache(StoreKeeper(), run_log)
    put_search(cache, processed_dir)
    assert entry_path(
        processed_dir, VERSION, search_name(METHOD, QUERY, K)
    ).is_file()


def test_real_store_keeper_reindex_gives_none(
    run_log: RecordingRunLog, processed_dir: str
) -> None:
    """acceptance MUST NOT 1 with block 7: ACTIVE moves to v2_2000."""
    pointer: Path = Path(processed_dir) / "ACTIVE"
    pointer.write_text(VERSION, encoding="utf-8")
    cache: Cache = Cache(StoreKeeper(), run_log)
    put_answer(cache, processed_dir)
    pointer.write_text("v2_2000", encoding="utf-8")
    assert get_answer(cache, processed_dir).answer is None


@needs_permissions
def test_real_store_keeper_unreadable_pointer_gives_none_and_warning(
    run_log: RecordingRunLog,
    processed_dir: str,
    set_mode: Callable[[Path, int], None],
) -> None:
    """outputs: ACTIVE that cannot be read (OSError of block 7)."""
    pointer: Path = Path(processed_dir) / "ACTIVE"
    pointer.write_text(VERSION, encoding="utf-8")
    cache: Cache = Cache(StoreKeeper(), run_log)
    put_search(cache, processed_dir)
    set_mode(pointer, 0o000)
    result: Optional[List[MinimalSource]] = get_search(
        cache, processed_dir
    ).sources
    assert result is None and run_log.of_type("warning") != []


# --------------------------------------------- outputs: threading.Lock


def test_concurrent_puts_of_same_entry_all_store(
    cache: Cache, run_log: RecordingRunLog, processed_dir: str
) -> None:
    """outputs: put under a threading.Lock; API serves same query twice."""
    barrier: threading.Barrier = threading.Barrier(8)
    results: List[bool] = []
    results_lock: threading.Lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        stored: bool = put_search(cache, processed_dir).stored
        with results_lock:
            results.append(stored)

    threads: List[threading.Thread] = [
        threading.Thread(target=worker, daemon=True) for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert results == [True] * 8 and run_log.events == []


def test_concurrent_puts_of_same_entry_leave_one_valid_entry(
    cache: Cache, processed_dir: str
) -> None:
    """outputs: concurrent puts leave one readable entry and no .tmp."""
    barrier: threading.Barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait()
        put_search(cache, processed_dir)

    threads: List[threading.Thread] = [
        threading.Thread(target=worker, daemon=True) for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    names: List[str] = sorted(
        path.name for path in version_dir(processed_dir, VERSION).iterdir()
    )
    assert names == [search_name(METHOD, QUERY, K) + ENTRY_SUFFIX]


def test_concurrent_puts_of_distinct_questions_are_all_served(
    cache: Cache, processed_dir: str
) -> None:
    """outputs: threading.Lock; concurrent API requests, distinct keys."""
    barrier: threading.Barrier = threading.Barrier(8)

    def worker(number: int) -> None:
        barrier.wait()
        put_search(cache, processed_dir, query=f"{QUERY} #{number}")

    threads: List[threading.Thread] = [
        threading.Thread(target=worker, args=(number,), daemon=True)
        for number in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    served: List[Optional[List[MinimalSource]]] = [
        get_search(cache, processed_dir, query=f"{QUERY} #{number}").sources
        for number in range(8)
    ]
    assert served == [make_sources(K)] * 8


# ------------------------------------- constraints 16: no resource leaks


def test_corrupt_read_leaves_no_open_file(
    cache: Cache, processed_dir: str
) -> None:
    """constraints 16: files opened with a context manager (error path)."""
    write_entry(
        entry_path(processed_dir, VERSION, search_name(METHOD, QUERY, K)),
        b"[{",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        get_search(cache, processed_dir)
        gc.collect()
    leaks: List[warnings.WarningMessage] = [
        item for item in caught if issubclass(item.category, ResourceWarning)
    ]
    assert leaks == []


def test_put_and_hit_leave_no_open_file(
    cache: Cache, processed_dir: str
) -> None:
    """constraints 16: files opened with a context manager (normal path)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        put_answer(cache, processed_dir)
        get_answer(cache, processed_dir)
        gc.collect()
    leaks: List[warnings.WarningMessage] = [
        item for item in caught if issubclass(item.category, ResourceWarning)
    ]
    assert leaks == []
