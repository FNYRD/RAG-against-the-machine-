"""Doubles and data builders for the tests of block 15, the answer service.

The generator double counts one token for each word "vLLM" in what it
receives, so the token cost of a source is set by how many times it names
vLLM, and labels or separators added by the service never change the count.
"""
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Pattern
from src.logs.run_log import (RunLog)
from src.services.generator import (QwenGenerator)
from src.shared.defaults import (NO_LOG_FILE, POINTER_FILE)
from src.shared.models import (MinimalSource, SearchInput, SearchOutput)

CORPUS_ROOT: str = "data/raw/vllm-0.10.1"
PROCESSED_DIR: str = "data/processed"
ACTIVE_VERSION: str = "v1_2000"
SEARCH_RESULTS_DIR: str = "data/output/search_results/UnansweredQuestions"
ANSWERS_DIR: str = (
    "data/output/search_results_and_answer/UnansweredQuestions")
DATASET_NAME: str = "dataset_docs_public.json"
MODEL_CONTEXT: int = 40960
TOKEN_PATTERN: Pattern[str] = re.compile(r"\bvLLM\b")
DEFAULT_REPLY: str = (
    "PagedAttention stores the KV cache in fixed-size blocks.")
LOAD_FAILURE: str = "Qwen/Qwen3-0.6B cannot be loaded: no weights found"
GENERATOR_TARGET: str = "src.services.answer_service.QwenGenerator"
SEARCH_TARGET: str = "src.services.answer_service.SearchService"

CPU_DOC: str = "docs/getting_started/installation/cpu.md"
CPU_DOC_TEXT: str = (
    "# CPU\n\n"
    "vLLM supports basic model inference and serving on x86 CPU "
    "platforms.\n\n"
    "## Requirements\n\n"
    "- OS: Linux\n"
    "- Compiler: gcc/g++ >= 12.3.0 (optional, recommended)\n\n"
    "## Build wheel from source\n\n"
    "First, install the recommended compiler. Then build and install "
    "the CPU backend:\n"
    "VLLM_TARGET_DEVICE=cpu python setup.py install\n"
)
CPU_BUILD_SNIPPET: str = (
    "First, install the recommended compiler. Then build and install "
    "the CPU backend:\n"
    "VLLM_TARGET_DEVICE=cpu python setup.py install"
)
CPU_REQUIREMENTS_SNIPPET: str = (
    "- OS: Linux\n"
    "- Compiler: gcc/g++ >= 12.3.0 (optional, recommended)"
)

SCHEDULER: str = "vllm/core/scheduler.py"
PREFILLS_SNIPPET: str = (
    "def schedule_prefills(budget: int) -> int:\n"
    '    """Schedule sequence groups that are in the prefill stage."""\n'
    "    return budget"
)
SWAPPED_SNIPPET: str = (
    "def schedule_swapped(budget: int) -> int:\n"
    '    """Schedule sequence groups that were swapped out to CPU."""\n'
    "    return budget"
)
SCHEDULER_TEXT: str = (
    "class SchedulerOutputs:\n"
    '    """The scheduling decision made from a scheduler."""\n\n\n'
    + PREFILLS_SNIPPET + "\n\n\n" + SWAPPED_SNIPPET + "\n"
)

README: str = "README.md"
README_SNIPPET: str = "originally developed at UC Berkeley."
README_TEXT: str = (
    '<p align="center">\n'
    "| 📄 Documentation | 🚀 Quick Start | 💬 Slack |\n"
    "</p>\n\n"
    "vLLM is a fast and easy-to-use library for LLM inference and "
    "serving — " + README_SNIPPET + "\n"
)

KV_DOC: str = "docs/design/paged_attention.md"
KV_DOC_TEXT: str = "".join(
    f"## Block table {number}\n\n"
    "PagedAttention splits the KV cache of each sequence into blocks of "
    f"16 tokens and the block table {number} maps them to physical "
    "blocks.\n\n"
    for number in range(1, 21)
)

PARTS_FILE: str = "docs/design/feature_notes.txt"

DEFAULT_FILES: Dict[str, str] = {
    CPU_DOC: CPU_DOC_TEXT,
    SCHEDULER: SCHEDULER_TEXT,
    README: README_TEXT,
    KV_DOC: KV_DOC_TEXT,
}


def token_part(number: int, tokens: int) -> str:
    """Return the text of a source that costs exactly ``tokens`` tokens.

    Args:
        number: Label of the part, unique inside one file (part01...).
        tokens: How many "vLLM" words, so how many tokens, it holds.

    Returns:
        The labelled text.
    """
    return f"part{number:02d} " + "vLLM " * tokens


def set_active(root: Path, version: str) -> None:
    """Make ``version`` the active index version of the processed folder.

    Args:
        root: Workspace folder that holds the processed folder.
        version: Name written in the pointer file.
    """
    processed: Path = root / PROCESSED_DIR
    (processed / version).mkdir(parents=True, exist_ok=True)
    (processed / POINTER_FILE).write_text(version, encoding="utf-8")


class Corpus:
    """Files of the raw vLLM corpus inside the test workspace."""

    def __init__(self, root: Path) -> None:
        """Keep the workspace folder (the current working directory).

        Args:
            root: Workspace folder.
        """
        self.root: Path = root

    def path(self, relative: str) -> str:
        """Return the file_path that index writes for a corpus file.

        Args:
            relative: Path inside vllm-0.10.1.

        Returns:
            The path relative to the workspace.
        """
        return f"{CORPUS_ROOT}/{relative}"

    def write(self, relative: str, text: str) -> str:
        """Write a corpus file in UTF-8 and return its file_path.

        Args:
            relative: Path inside vllm-0.10.1.
            text: Content of the file.

        Returns:
            The file_path of the file.
        """
        file_path: str = self.path(relative)
        target: Path = self.root / file_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return file_path

    def remove(self, relative: str) -> None:
        """Delete a corpus file, as after a change of the corpus.

        Args:
            relative: Path inside vllm-0.10.1.
        """
        (self.root / self.path(relative)).unlink()

    def text(self, relative: str) -> str:
        """Return the text of a corpus file.

        Args:
            relative: Path inside vllm-0.10.1.

        Returns:
            The decoded text.
        """
        return (self.root / self.path(relative)).read_text(encoding="utf-8")

    def span(self, relative: str, first: int, last: int) -> MinimalSource:
        """Return a source with the given character range.

        Args:
            relative: Path inside vllm-0.10.1.
            first: First character index.
            last: Last character index.

        Returns:
            The source.
        """
        return MinimalSource(file_path=self.path(relative),
                             first_character_index=first,
                             last_character_index=last)

    def source(self, relative: str, snippet: str) -> MinimalSource:
        """Return the source whose range covers ``snippet`` in the file.

        Args:
            relative: Path inside vllm-0.10.1.
            snippet: Text of the file that the range covers.

        Returns:
            The source, with character (not byte) indexes.
        """
        start: int = self.text(relative).index(snippet)
        return self.span(relative, start, start + len(snippet))

    def whole(self, relative: str) -> MinimalSource:
        """Return the source that covers the whole file.

        Args:
            relative: Path inside vllm-0.10.1.

        Returns:
            The source from 0 to the number of characters.
        """
        return self.span(relative, 0, len(self.text(relative)))

    def file_hash(self, relative: str) -> str:
        """Return the SHA-256 of the bytes of a corpus file.

        Args:
            relative: Path inside vllm-0.10.1.

        Returns:
            64 lowercase hexadecimal characters.
        """
        content: bytes = (self.root / self.path(relative)).read_bytes()
        return hashlib.sha256(content).hexdigest()

    def hashes(self, *relatives: str) -> Dict[str, str]:
        """Return the file_hashes that search_dataset writes for the files.

        Args:
            relatives: Paths inside vllm-0.10.1.

        Returns:
            file_path to SHA-256.
        """
        result: Dict[str, str] = {}
        relative: str
        for relative in relatives:
            result[self.path(relative)] = self.file_hash(relative)
        return result

    def write_parts(self, relative: str,
                    token_counts: List[int]) -> List[MinimalSource]:
        """Write a file of labelled parts and return one source per part.

        Args:
            relative: Path inside vllm-0.10.1.
            token_counts: Tokens of each part, in ranking order.

        Returns:
            The sources, in the same order.
        """
        parts: List[str] = [token_part(index + 1, count)
                            for index, count in enumerate(token_counts)]
        self.write(relative, "\n".join(parts) + "\n")
        return [self.source(relative, part) for part in parts]


class ResultsWriter:
    """Writes search results files as search_dataset leaves them."""

    def __init__(self, root: Path) -> None:
        """Keep the workspace folder.

        Args:
            root: Workspace folder.
        """
        self.root: Path = root

    def entry(self, question_id: str, question: str,
              sources: List[MinimalSource]) -> Dict[str, Any]:
        """Return one MinimalSearchResults as JSON data.

        Args:
            question_id: Id of the question.
            question: Text of the question.
            sources: Retrieved sources in ranking order.

        Returns:
            The entry.
        """
        return {"question_id": question_id, "question": question,
                "retrieved_sources": [source.model_dump()
                                      for source in sources]}

    def write_raw(self, text: str, folder: str = SEARCH_RESULTS_DIR,
                  name: str = DATASET_NAME) -> str:
        """Write any text as the search results file.

        Args:
            text: Content of the file.
            folder: Folder relative to the workspace.
            name: File name.

        Returns:
            The path of the file relative to the workspace.
        """
        target: Path = self.root / folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return f"{folder}/{name}"

    def write(self, entries: List[Dict[str, Any]], k: int,
              file_hashes: Dict[str, str],
              index_version: Optional[str] = ACTIVE_VERSION,
              folder: str = SEARCH_RESULTS_DIR) -> str:
        """Write a StudentSearchResults file of the lexical method.

        Args:
            entries: Entries made with ``entry``.
            k: k of the search.
            file_hashes: file_path to SHA-256 at search time.
            index_version: Version the search used.
            folder: Folder relative to the workspace.

        Returns:
            The path of the file relative to the workspace.
        """
        data: Dict[str, Any] = {
            "search_results": entries, "k": k, "file_hashes": file_hashes,
            "index_version": index_version, "method": "lexical",
            "processed_dir": PROCESSED_DIR, "max_chunk_size": 2000}
        return self.write_raw(json.dumps(data, ensure_ascii=False, indent=2),
                              folder)


def read_events(run_log: RunLog) -> List[Dict[str, Any]]:
    """Return the events written in the run log file of the run.

    Args:
        run_log: Run log given to the service.

    Returns:
        One dict per JSON line, empty if no file was created.
    """
    path: str = run_log.run_file()
    if path == NO_LOG_FILE or not Path(path).is_file():
        return []
    lines: List[str] = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def messages(run_log: RunLog, kind: str) -> List[str]:
    """Return the messages of the events of one type.

    Args:
        run_log: Run log given to the service.
        kind: warning, error, info or final.

    Returns:
        The messages in order.
    """
    return [str(event["message"]) for event in read_events(run_log)
            if event["type"] == kind]


@dataclass
class GeneratorState:
    """How the generator double behaves and what it received."""

    context_tokens: int = MODEL_CONTEXT
    reply: str = DEFAULT_REPLY
    replies: Dict[str, str] = field(default_factory=dict)
    fail_on_create: bool = False
    interrupt_on_call: Optional[int] = None
    before_reply: Optional[Callable[[], None]] = None
    created: int = 0
    prompts: List[Dict[str, str]] = field(default_factory=list)


class GeneratorDouble:
    """Stands for QwenGenerator: same attributes and methods."""

    def __init__(self, state: GeneratorState) -> None:
        """Load the fake model, or fail as an unloadable one.

        Args:
            state: Shared behaviour and records.

        Raises:
            RuntimeError: When the state asks for a load failure.
        """
        if state.fail_on_create:
            raise RuntimeError(LOAD_FAILURE)
        state.created += 1
        self.state: GeneratorState = state
        self.context_tokens: int = state.context_tokens

    def count_tokens(self, instructions: str, content: str) -> int:
        """Count one token per "vLLM" word.

        Args:
            instructions: System message.
            content: User message.

        Returns:
            The number of tokens.
        """
        return (len(TOKEN_PATTERN.findall(instructions))
                + len(TOKEN_PATTERN.findall(content)))

    def generate(self, instructions: str, content: str) -> str:
        """Record the prompt and return the reply of its question.

        Args:
            instructions: System message.
            content: User message (sources, then question).

        Returns:
            The reply set for the question found in content, or the default.

        Raises:
            KeyboardInterrupt: On the call the state names (Ctrl+C).
        """
        self.state.prompts.append({"instructions": instructions,
                                   "content": content})
        if self.state.interrupt_on_call == len(self.state.prompts):
            raise KeyboardInterrupt
        if self.state.before_reply is not None:
            self.state.before_reply()
        question: str
        reply: str
        for question, reply in self.state.replies.items():
            if question in content:
                return reply
        return self.state.reply


@dataclass
class SearchState:
    """What the search service double returns and what it received."""

    sources: List[MinimalSource] = field(default_factory=list)
    error: Optional[Exception] = None
    during_search: Optional[Callable[[], None]] = None
    created: int = 0
    calls: List[SearchInput] = field(default_factory=list)


class SearchDouble:
    """Stands for SearchService (block 14): same search method."""

    def __init__(self, state: SearchState) -> None:
        """Keep the shared state.

        Args:
            state: Shared behaviour and records.
        """
        state.created += 1
        self.state: SearchState = state

    def search(self, data: SearchInput) -> SearchOutput:
        """Return at most k of the ranked sources, or raise the set error.

        Args:
            data: The search input built by the answer service.

        Returns:
            The sources in ranking order.

        Raises:
            Exception: The error set in the state.
        """
        self.state.calls.append(data)
        if self.state.during_search is not None:
            self.state.during_search()
        if self.state.error is not None:
            raise self.state.error
        return SearchOutput(sources=list(self.state.sources[:data.k]))
