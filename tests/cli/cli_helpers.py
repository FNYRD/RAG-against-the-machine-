"""Helpers of the tests of block 17 (cli): runners, doubles and readers.

Project imports are added by the work agent: main, RunLog, SearchService,
AnswerService, EvaluationService, IndexBuilder, MinimalSource,
MinimalAnswer, SearchOutput, SearchDatasetOutput, AnswerOutput,
AnswerDatasetOutput, EvaluateOutput, IndexOutput, EmbedVersionOutput.
"""

import json
import os
import re
import signal
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import pytest

from src.__main__ import main
from src.indexing.index_builder import IndexBuilder
from src.logs.run_log import RunLog
from src.services.answer_service import AnswerService
from src.services.evaluation_service import EvaluationService
from src.services.search_service import SearchService
from src.shared.models import (AnswerDatasetOutput, AnswerOutput,
                               EmbedVersionOutput, EvaluateOutput,
                               IndexOutput, MinimalAnswer, MinimalSource,
                               RunLogInput, SearchDatasetOutput,
                               SearchOutput)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
PROCESS_TIMEOUT: float = 600.0

COMMANDS: Tuple[str, ...] = (
    "index",
    "search",
    "search_dataset",
    "answer",
    "answer_dataset",
    "evaluate",
)

QUERY: str = "How do I enable automatic prefix caching in vLLM?"
VERSION: str = "20261212-101500"
DATASET_PATH: str = (
    "data/datasets/UnansweredQuestions/dataset_docs_public.json"
)
ANSWERED_DATASET_PATH: str = (
    "data/datasets/AnsweredQuestions/dataset_docs_public.json"
)
SEARCH_RESULTS_PATH: str = (
    "data/output/search_results/UnansweredQuestions/dataset_docs_public.json"
)
SEARCH_SAVE_DIRECTORY: str = "data/output/search_results/UnansweredQuestions"
ANSWER_SAVE_DIRECTORY: str = (
    "data/output/search_results_and_answer/UnansweredQuestions"
)
ANSWER_RESULTS_PATH: str = ANSWER_SAVE_DIRECTORY + "/dataset_docs_public.json"
REPORT_PATH: str = (
    "data/output/evaluation_reports/"
    "dataset_docs_public_20261212-101500_lexical_k5.json"
)
DEFAULT_SEARCH_DIRECTORY: str = "data/output/search_results/search"
CHUNK_SIZE_MESSAGE: str = "max_chunk_size must be between 1 and 2000"
CORPUS_DOC_PATH: str = (
    "data/raw/vllm-0.10.1/docs/features/automatic_prefix_caching.md"
)

SOURCE_DOCS: MinimalSource = MinimalSource(
    file_path=CORPUS_DOC_PATH,
    first_character_index=0,
    last_character_index=450,
)
SOURCE_CODE: MinimalSource = MinimalSource(
    file_path="data/raw/vllm-0.10.1/vllm/engine/arg_utils.py",
    first_character_index=1200,
    last_character_index=3150,
)

SUCCESS_ARGS: Dict[str, List[str]] = {
    "index": ["index"],
    "search": ["search", QUERY, "--k", "5"],
    "search_dataset": [
        "search_dataset",
        "--dataset_path", DATASET_PATH,
        "--k", "5",
        "--save_directory", SEARCH_SAVE_DIRECTORY,
    ],
    "answer": ["answer", QUERY, "--k", "5"],
    "answer_dataset": [
        "answer_dataset",
        "--student_search_results_path", SEARCH_RESULTS_PATH,
        "--save_directory", ANSWER_SAVE_DIRECTORY,
    ],
    "evaluate": [
        "evaluate",
        "--student_search_results_path", SEARCH_RESULTS_PATH,
        "--dataset_path", ANSWERED_DATASET_PATH,
    ],
}

RUN_LOG_NAME: "re.Pattern[str]" = re.compile(
    r"^(?P<command>[a-z_]+)_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}"
    r"(_\d+)?\.jsonl$"
)
SEARCH_FILE_NAME: "re.Pattern[str]" = re.compile(
    r"^search_(?P<stamp>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})"
    r"(?P<suffix>_\d+)?\.json$"
)
SEARCH_STAMP_FORMAT: str = "%Y-%m-%d_%H-%M-%S"
SEARCH_SAVED_PREFIX: str = "Saved student_search_results to "


class CliRun(NamedTuple):
    """Result of one in-process run of main()."""

    code: int
    out: str
    err: str


class ProcessRun(NamedTuple):
    """Result of one run of python -m src in its own process."""

    code: int
    out: str
    err: str


class Workspace(NamedTuple):
    """A project folder with the vLLM corpus indexed with the defaults."""

    root: Path
    index_run: ProcessRun


def exit_code_of(error: SystemExit) -> int:
    """Turn the code of a SystemExit into the exit code of the process."""
    if error.code is None:
        return 0
    if isinstance(error.code, int):
        return error.code
    return 1


class CliRunner:
    """Runs main() as uv run python -m src would, inside this process."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Keep the fixtures that set argv and read the output."""
        self._monkeypatch: pytest.MonkeyPatch = monkeypatch
        self._capsys: pytest.CaptureFixture[str] = capsys

    def run(self, *args: str) -> CliRun:
        """Run main() with these command line words and return its result."""
        self._capsys.readouterr()
        argv: List[str] = ["src"]
        argv.extend(args)
        self._monkeypatch.setattr(sys, "argv", argv)
        code: int = 0
        try:
            main()
        except SystemExit as error:
            code = exit_code_of(error)
        captured: Any = self._capsys.readouterr()
        return CliRun(code, captured.out, captured.err)


class Spy:
    """Double of one service method: records each input, returns a result."""

    def __init__(self, result: Any) -> None:
        """Start with no calls, the given result and no error."""
        self.calls: List[Any] = []
        self.result: Any = result
        self.error: Optional[BaseException] = None

    def handle(self, data: Any) -> Any:
        """Record the input, then raise the error or return the result."""
        self.calls.append(data)
        if self.error is not None:
            raise self.error
        return self.result


class RecordingSpy(Spy):
    """Double of EvaluationService.evaluate: like the real service, it
    records its error as an error event of its run log before raising."""

    def __init__(self, result: Any) -> None:
        """Start as a Spy, with no run log received yet."""
        super().__init__(result)
        self.run_log: Any = None

    def handle(self, data: Any) -> Any:
        """Record the input; on an error, log it as the service does."""
        self.calls.append(data)
        if self.error is not None:
            if isinstance(self.error, Exception) and self.run_log is not None:
                self.run_log.record(
                    RunLogInput(
                        type="error",
                        message=str(self.error),
                        question_id=None,
                    )
                )
            raise self.error
        return self.result


class Spies:
    """The doubles of every service method the cli calls."""

    def __init__(self) -> None:
        """Create each double with a realistic result of its service."""
        self.build: Spy = Spy(index_output())
        self.search: Spy = Spy(
            SearchOutput(sources=[SOURCE_DOCS, SOURCE_CODE])
        )
        self.search_dataset: Spy = Spy(
            SearchDatasetOutput(
                questions=3,
                path=SEARCH_SAVE_DIRECTORY + "/dataset_docs_public.json",
            )
        )
        self.answer: Spy = Spy(AnswerOutput(answer=minimal_answer("")))
        self.answer_dataset: Spy = Spy(
            AnswerDatasetOutput(
                questions=3,
                unanswered=1,
                path=ANSWER_RESULTS_PATH,
                log_path="logs/answer_dataset_2026-12-12_10-15-00.jsonl",
            )
        )
        self.evaluate: RecordingSpy = RecordingSpy(
            EvaluateOutput(
                report_path=REPORT_PATH,
                recalls={1: 0.5, 3: 2.0 / 3.0, 5: 1.0},
                explanations=["recall@10 needs k >= 10 (file has k = 5)"],
                log_path="no file",
            )
        )
        self.run_background: Spy = Spy(
            EmbedVersionOutput(version=VERSION, embedded=True)
        )

    def for_command(self, command: str) -> Spy:
        """Return the double of the service method behind a command."""
        table: Dict[str, Spy] = {
            "index": self.build,
            "search": self.search,
            "search_dataset": self.search_dataset,
            "answer": self.answer,
            "answer_dataset": self.answer_dataset,
            "evaluate": self.evaluate,
            "_embed": self.run_background,
        }
        return table[command]

    def all_calls(self) -> List[Any]:
        """Every input received by any double."""
        calls: List[Any] = []
        for command in COMMANDS + ("_embed",):
            calls.extend(self.for_command(command).calls)
        return calls


def patch_method(
    monkeypatch: pytest.MonkeyPatch, owner: type, name: str, spy: Spy
) -> None:
    """Replace owner.name by a method that hands its input to the spy."""
    def fake(service: Any, data: Any) -> Any:
        """Forward the input of the service method to the spy."""
        return spy.handle(data)

    monkeypatch.setattr(owner, name, fake)


def install_spies(monkeypatch: pytest.MonkeyPatch) -> Spies:
    """Put a double in place of every service method the cli calls."""
    spies: Spies = Spies()
    patch_method(monkeypatch, IndexBuilder, "build", spies.build)
    patch_method(
        monkeypatch, IndexBuilder, "run_background", spies.run_background
    )
    patch_method(monkeypatch, SearchService, "search", spies.search)
    patch_method(
        monkeypatch, SearchService, "search_dataset", spies.search_dataset
    )
    patch_method(monkeypatch, AnswerService, "answer", spies.answer)
    patch_method(
        monkeypatch, AnswerService, "answer_dataset", spies.answer_dataset
    )
    patch_method(monkeypatch, EvaluationService, "evaluate", spies.evaluate)
    original_init: Any = EvaluationService.__init__

    def evaluation_init(service: Any, run_log: Any) -> None:
        """Create the service as usual and hand its run log to the double."""
        original_init(service, run_log)
        spies.evaluate.run_log = run_log

    monkeypatch.setattr(EvaluationService, "__init__", evaluation_init)
    return spies


def index_output(
    up_to_date: bool = False,
    non_permission_dir: Optional[List[str]] = None,
    skipped: Optional[Dict[str, str]] = None,
    load_failure: Optional[str] = None,
) -> Any:
    """An IndexOutput of a build of the vLLM corpus in data/processed."""
    return IndexOutput(
        version=VERSION,
        chunks=5241,
        processed_dir="data/processed",
        reprocessed=0 if up_to_date else 12,
        copied=1442 if up_to_date else 1430,
        up_to_date=up_to_date,
        non_permission_dir=non_permission_dir or [],
        skipped=skipped or {},
        load_failure=load_failure,
    )


def minimal_answer(answer: str) -> Any:
    """A MinimalAnswer about prefix caching with the given answer text."""
    return MinimalAnswer(
        question_id="5f0c2b7e-8d1a-4c3e-9b2f-1a6d7e8f9a0b",
        question=QUERY,
        retrieved_sources=[SOURCE_DOCS],
        answer=answer,
    )


class RunLogSpy:
    """Counts the RunLog objects created, with their folder and command."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Wrap RunLog.__init__ so each creation is recorded."""
        self.created: List[Tuple[str, str]] = []
        original: Any = RunLog.__init__
        spy: RunLogSpy = self

        def spy_init(run_log: Any, log_dir: str, command: str) -> None:
            """Record the creation, then create the RunLog as usual."""
            spy.created.append((log_dir, command))
            original(run_log, log_dir, command)

        monkeypatch.setattr(RunLog, "__init__", spy_init)


class ReplaceSpy:
    """Records os.replace calls; can fail those that land in one folder."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Wrap os.replace, with no failure planned."""
        self.calls: List[Tuple[str, str]] = []
        self.error: Optional[BaseException] = None
        self.failing_folder: Optional[Path] = None
        self._real: Any = os.replace
        monkeypatch.setattr(os, "replace", self.replace)

    def replace(self, src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        """Record the call, fail it if planned, else do the real replace."""
        source: str = os.fsdecode(src)
        target: str = os.fsdecode(dst)
        self.calls.append((source, target))
        if self.error is not None and self.failing_folder is not None:
            if Path(target).resolve().parent == self.failing_folder.resolve():
                raise self.error
        self._real(src, dst, *args, **kwargs)


def files_under(folder: Path) -> List[Path]:
    """Every file under folder, hidden ones included; [] if it is missing."""
    if not folder.exists():
        return []
    found: List[Path] = [item for item in folder.rglob("*") if item.is_file()]
    return sorted(found)


def run_log_files(log_dir: Path) -> List[Path]:
    """The run log files of a log folder; [] if it is missing."""
    if not log_dir.exists():
        return []
    return sorted(log_dir.glob("*.jsonl"))


def run_log_events(log_dir: Path) -> List[Dict[str, Any]]:
    """Every event of every run log of a log folder."""
    events: List[Dict[str, Any]] = []
    for log_file in run_log_files(log_dir):
        text: str = log_file.read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.strip():
                events.append(json.loads(line))
    return events


def events_of_type(log_dir: Path, event_type: str) -> List[Dict[str, Any]]:
    """The events of one type in the run logs of a log folder."""
    events: List[Dict[str, Any]] = run_log_events(log_dir)
    return [event for event in events if event["type"] == event_type]


def error_lines(err: str) -> List[str]:
    """The lines of stderr that report an error."""
    return [line for line in err.splitlines() if line.startswith("error:")]


def saved_path(out: str, prefix: str) -> Path:
    """The path printed after prefix on stdout."""
    for line in out.splitlines():
        if line.startswith(prefix):
            return Path(line[len(prefix):])
    raise AssertionError("no line starting with " + repr(prefix))


def taken_search_stems(before: int, after: int) -> List[str]:
    """search_<date>_<time> names for every second around now.

    Local time and UTC are both covered, so the name the cli picks for a
    run made right now is always among them.
    """
    stems: List[str] = []
    moments: List[datetime] = [datetime.now(), datetime.now(timezone.utc)]
    for moment in moments:
        for offset in range(-before, after + 1):
            shifted: datetime = moment + timedelta(seconds=offset)
            stem: str = "search_" + shifted.strftime(SEARCH_STAMP_FORMAT)
            if stem not in stems:
                stems.append(stem)
    return stems


def module_env(first_paths: Sequence[Path] = ()) -> Dict[str, str]:
    """Environment where python -m src finds the project from any folder.

    first_paths go before the project, so a stand-in module placed there
    is imported instead of the installed library.
    """
    env: Dict[str, str] = dict(os.environ)
    paths: List[str] = [str(path) for path in first_paths]
    paths.append(str(REPO_ROOT))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def module_command(args: Sequence[str]) -> List[str]:
    """The command line of python -m src with these words."""
    command: List[str] = [sys.executable, "-m", "src"]
    command.extend(args)
    return command


def run_module(
    args: Sequence[str],
    cwd: Path,
    stdin_text: str = "",
    first_paths: Sequence[Path] = (),
) -> ProcessRun:
    """Run python -m src with these words in cwd, as the user would."""
    completed: "subprocess.CompletedProcess[str]" = subprocess.run(
        module_command(args),
        cwd=cwd,
        env=module_env(first_paths),
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=PROCESS_TIMEOUT,
    )
    return ProcessRun(completed.returncode, completed.stdout, completed.stderr)


def stop_background(processed_dir: Path) -> None:
    """Stop the background _embed process named in EMBEDDING.pid, if any."""
    pid_file: Path = processed_dir / "EMBEDDING.pid"
    if not pid_file.exists():
        return
    try:
        pid: int = int(pid_file.read_text(encoding="utf-8").strip())
    except ValueError:
        return
    listing: "subprocess.CompletedProcess[str]" = subprocess.run(
        ["ps", "-p", str(pid), "-o", "command="],
        capture_output=True,
        text=True,
    )
    if "_embed" not in listing.stdout:
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return


PREFIX_CACHING_MD: str = """# Automatic Prefix Caching

Automatic Prefix Caching (APC) caches the KV cache of existing queries, so
that a new query can directly reuse the KV cache if it shares the same
prefix with one of the existing queries.

## Enabling APC

Set `enable_prefix_caching=True` in the vLLM engine to enable APC:

```python
from vllm import LLM
llm = LLM(model="Qwen/Qwen3-0.6B", enable_prefix_caching=True)
```

## Limits

APC only reduces the time of processing the queries (the prefilling phase)
and does not reduce the time of generating new tokens (the decoding phase).
"""

ARG_UTILS_PY: str = '''"""Engine arguments of vLLM."""
from dataclasses import dataclass


@dataclass
class EngineArgs:
    """Arguments for the vLLM engine."""

    model: str = "Qwen/Qwen3-0.6B"
    tensor_parallel_size: int = 1
    enable_prefix_caching: bool = False

    def create_engine_config(self) -> dict:
        """Build the engine configuration from the arguments."""
        return {"model": self.model, "tp": self.tensor_parallel_size}
'''

RELEASE_TXT: str = """vLLM 0.10.1 release notes.
Ray is used for distributed serving across nodes; set tensor_parallel_size
to split the model across GPUs. The vllm serve command starts the server.
"""

CORPUS_FILES: Dict[str, str] = {
    CORPUS_DOC_PATH: PREFIX_CACHING_MD,
    "data/raw/vllm-0.10.1/vllm/engine/arg_utils.py": ARG_UTILS_PY,
    "data/raw/vllm-0.10.1/RELEASE.txt": RELEASE_TXT,
}


def write_corpus(root: Path) -> None:
    """Write a small vLLM corpus under root/data/raw."""
    for relative, text in CORPUS_FILES.items():
        target: Path = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def write_answered_dataset(root: Path) -> Path:
    """Write an AnsweredQuestions dataset about the corpus; return it."""
    dataset: Dict[str, Any] = {
        "rag_questions": [
            {
                "question_id": "q-prefix-caching-1",
                "question": QUERY,
                "sources": [
                    {
                        "file_path": CORPUS_DOC_PATH,
                        "first_character_index": 0,
                        "last_character_index": 300,
                    }
                ],
                "answer": "Set enable_prefix_caching=True in the engine.",
            }
        ]
    }
    target: Path = root / ANSWERED_DATASET_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dataset), encoding="utf-8")
    return target
