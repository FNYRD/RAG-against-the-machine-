"""Tests of loading the model when an Embedder is created (block 6).

The project imports (Embedder, EmbedIndexInput and EmbedQuestionInput)
are added by the work agent.
"""

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import pytest
import torch
from sentence_transformers import SentenceTransformer

from src.indexing.embedder import Embedder
from src.shared.models import Chunk, EmbedIndexInput, EmbedQuestionInput

FileEntry = Tuple[str, List[Chunk]]
BuildFile = Callable[[str, List[Tuple[Optional[str], str]]], FileEntry]
EncodeCall = Tuple[List[str], str, Optional[str], Set[str]]
Action = Callable[[], object]

QUESTION: str = "How do I enable chunked prefill in the vLLM engine?"
INSTALL_PATH: str = (
    "data/raw/vllm-0.10.1/docs/getting_started/installation/README.md"
)
INSTALL_TEXT: str = (
    "vLLM supports the following hardware platforms: NVIDIA CUDA, "
    "AMD ROCm, Intel XPU and CPU.\n"
)
MISSING_MESSAGE: str = (
    "embedding model all-MiniLM-L6-v2 not available: not downloaded and "
    "no connection; run make install"
)
OUTCOME_MARKER: str = "OUTCOME "
UNREACHABLE: str = "http://127.0.0.1:9"
MISSING_MODEL_SCRIPT: str = (
    "import importlib\n"
    "import json\n"
    "import sys\n"
    "embedder_module = importlib.import_module(sys.argv[1])\n"
    "try:\n"
    "    embedder_module.Embedder()\n"
    "except BaseException as error:\n"
    "    outcome = {'type': type(error).__name__,\n"
    "               'module': type(error).__module__,\n"
    "               'message': str(error)}\n"
    "else:\n"
    "    outcome = {'type': None, 'module': None, 'message': None}\n"
    f"print({OUTCOME_MARKER!r} + json.dumps(outcome))\n"
)
NO_CACHE_VARIABLES: Tuple[str, ...] = (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "TRANSFORMERS_CACHE",
    "HF_HUB_CACHE",
    "NO_PROXY",
    "no_proxy",
)


def no_accelerator() -> bool:
    """Stand-in of torch on the CPU-only campus machine."""
    return False


def project_root() -> Path:
    """Folder that holds src/, found from the module of Embedder."""
    return Path(inspect.getfile(Embedder)).resolve().parents[2]


@pytest.fixture(scope="module")
def missing_model_outcome(
    tmp_path_factory: pytest.TempPathFactory,
) -> Dict[str, Optional[str]]:
    """Creates an Embedder in a process with an empty cache and no network.

    The library cache points to an empty folder and every request of the
    library goes to a closed local port, as on a machine where make install
    was not run and there is no connection.
    """
    empty_home: Path = tmp_path_factory.mktemp("no_model_cache")
    environment: Dict[str, str] = dict(os.environ)
    for name in NO_CACHE_VARIABLES:
        environment.pop(name, None)
    environment.update(
        {
            "HF_HOME": str(empty_home / "huggingface"),
            "SENTENCE_TRANSFORMERS_HOME": str(empty_home / "sentence"),
            "TORCH_HOME": str(empty_home / "torch"),
            "HF_ENDPOINT": UNREACHABLE,
            "HTTP_PROXY": UNREACHABLE,
            "HTTPS_PROXY": UNREACHABLE,
            "http_proxy": UNREACHABLE,
            "https_proxy": UNREACHABLE,
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_ETAG_TIMEOUT": "2",
            "HF_HUB_DOWNLOAD_TIMEOUT": "2",
            "PYTHONPATH": str(project_root()),
        }
    )
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", MISSING_MODEL_SCRIPT, Embedder.__module__],
        cwd=project_root(),
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    lines: List[str] = [
        line
        for line in completed.stdout.splitlines()
        if line.startswith(OUTCOME_MARKER)
    ]
    assert lines, completed.stdout + completed.stderr
    outcome: Dict[str, Optional[str]] = json.loads(
        lines[-1][len(OUTCOME_MARKER):]
    )
    return outcome


def test_missing_model_raises_file_not_found_error(
    missing_model_outcome: Dict[str, Optional[str]],
) -> None:
    """acceptance MUST 5: no model in cache and no connection."""
    assert missing_model_outcome["type"] == "FileNotFoundError"


def test_missing_model_error_says_run_make_install(
    missing_model_outcome: Dict[str, Optional[str]],
) -> None:
    """acceptance MUST 5: the message of the missing model error."""
    assert missing_model_outcome["message"] == MISSING_MESSAGE


def test_missing_model_error_is_not_a_library_exception(
    missing_model_outcome: Dict[str, Optional[str]],
) -> None:
    """constraints 16: the library error is caught and replaced.

    Exceptions of the hub library such as LocalEntryNotFoundError subclass
    FileNotFoundError, so the class must be the built-in one.
    """
    assert missing_model_outcome["module"] == "builtins"


def test_model_is_loaded_once_per_embedder(
    model_loads: List[str],
    build_file: BuildFile,
    reference_model: SentenceTransformer,
) -> None:
    """outputs: Embedder(), constraints 13: loaded once, kept for calls."""
    entry: FileEntry = build_file(INSTALL_PATH, [("Installation",
                                                  INSTALL_TEXT)])
    loads_before: int = len(model_loads)
    embedder: Embedder = Embedder()
    embedder.embed_question(EmbedQuestionInput(question=QUESTION))
    embedder.embed_index(
        EmbedIndexInput(
            new_index={INSTALL_PATH: entry},
            new_added={INSTALL_PATH: entry},
            old_vectors={},
        )
    )
    embedder.embed_question(EmbedQuestionInput(question=QUESTION))
    assert len(model_loads) - loads_before == 1


def test_loading_from_cache_opens_no_connection(
    connections_during: Callable[[Action], List[str]],
    reference_model: SentenceTransformer,
) -> None:
    """outputs: Embedder(), loaded first from the cache without network."""

    def load() -> None:
        Embedder()

    assert connections_during(load) == []


def test_loading_writes_nothing_to_stdout_or_stderr(
    capfd: pytest.CaptureFixture[str],
    reference_model: SentenceTransformer,
) -> None:
    """outputs: Embedder(), writes nothing to stdout or stderr."""
    capfd.readouterr()
    Embedder()
    captured: Any = capfd.readouterr()
    assert (captured.out, captured.err) == ("", "")


def test_loading_opens_no_file_outside_library_cache(
    opened_outside_library: Callable[[Action], List[str]],
    reference_model: SentenceTransformer,
) -> None:
    """prohibitions 4: no model weights saved into the repository."""

    def load() -> None:
        Embedder()

    assert opened_outside_library(load) == []


def test_model_runs_on_cpu(
    embedder: Embedder,
    encode_calls: List[EncodeCall],
    build_file: BuildFile,
) -> None:
    """acceptance MUST NOT 4: the model never runs on another device."""
    entry: FileEntry = build_file(INSTALL_PATH, [("Installation",
                                                  INSTALL_TEXT)])
    embedder.embed_question(EmbedQuestionInput(question=QUESTION))
    embedder.embed_index(
        EmbedIndexInput(
            new_index={INSTALL_PATH: entry},
            new_added={INSTALL_PATH: entry},
            old_vectors={},
        )
    )
    assert encode_calls, "the texts did not reach the model"
    assert all(
        call[1] == "cpu" and call[2] in (None, "cpu") and call[3] == {"cpu"}
        for call in encode_calls
    )


def test_works_on_machine_without_gpu(
    monkeypatch: pytest.MonkeyPatch,
    reference_model: SentenceTransformer,
) -> None:
    """constraints 18 and 7: runs on the CPU-only campus machine."""
    monkeypatch.setattr(torch.cuda, "is_available", no_accelerator)
    monkeypatch.setattr(torch.backends.mps, "is_available", no_accelerator)
    embedder: Embedder = Embedder()
    vectors: Any = embedder.embed_question(
        EmbedQuestionInput(question=QUESTION)
    ).vectors
    assert vectors.shape == (1, 384)
