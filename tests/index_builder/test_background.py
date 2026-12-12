"""Tests of the background embedding process of block 8 index builder.

Project imports (IndexBuilder, IndexOutput, BackgroundInput,
EmbedVersionInput, EmbedVersionOutput, VersionData, LoadVersionOutput,
BACKGROUND_PID_FILE,
EMBEDDING_MODEL, EMBEDDING_DIMENSION, VECTORS_FILE) are added by the work
agent.
"""
import io
import os
import pickle
import signal
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pytest
from numpy.typing import NDArray

from src.indexing.index_builder import (
    IndexBuilder,
)
from src.shared.defaults import (
    BACKGROUND_PID_FILE,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    VECTORS_FILE,
)
from src.shared.models import (
    BackgroundInput,
    EmbedVersionInput,
    EmbedVersionOutput,
    IndexOutput,
    LoadVersionOutput,
    VersionData,
)
from index_builder_support import (
    FULL_SIZE,
    Workspace,
    chunk_ids,
    load_active,
    loaded_data,
    read_pid,
    runs_background,
    stop_background,
    vector_ids,
    wait_for_background,
    wait_until_stopped,
)

STRANGER_WAIT: float = 3.0
STOP_WAIT: float = 3.0
MODEL_ENV: Tuple[str, ...] = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "SENTENCE_TRANSFORMERS_HOME",
    "TRANSFORMERS_CACHE",
    "XDG_CACHE_HOME",
)


def build(space: Workspace, max_chunk_size: int = FULL_SIZE) -> "IndexOutput":
    """Run one CLI-like build of the project with a new IndexBuilder."""
    return IndexBuilder().build(space.index_input(max_chunk_size))


def lexical_build(space: Workspace) -> "IndexOutput":
    """Write the corpus, build it and stop its background process."""
    space.write_corpus()
    output: IndexOutput = build(space)
    stop_background(space.processed)
    return output


def write_pid(space: Workspace, pid: int) -> None:
    """Write pid to EMBEDDING.pid of the processed folder."""
    (space.processed / BACKGROUND_PID_FILE).write_text(
        str(pid), encoding="utf-8"
    )


def feed_stdin(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> None:
    """Give payload as the standard input of the current process."""
    monkeypatch.setattr(
        sys, "stdin", io.TextIOWrapper(io.BytesIO(payload))
    )


def make_model_unavailable(
    monkeypatch: pytest.MonkeyPatch, cache: Path
) -> None:
    """No model in the cache and no connection, as before make install."""
    cache.mkdir()
    name: str
    for name in MODEL_ENV:
        monkeypatch.setenv(name, str(cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def dead_pid() -> int:
    """Return the pid of a process that already ended."""
    finished: "subprocess.Popen[bytes]" = subprocess.Popen(["true"])
    finished.wait()
    return finished.pid


# Launch and result of the background process (acceptance MUST 4).


def test_pid_file_names_background_module_process(
    workspace: Workspace,
) -> None:
    """outputs: EMBEDDING.pid names a process of the background module."""
    workspace.write_corpus()
    build(workspace)
    pid: Optional[int] = read_pid(workspace.processed)
    assert pid is not None and runs_background(pid)


def test_background_runs_in_its_own_session(workspace: Workspace) -> None:
    """outputs: the process is started in its own session."""
    workspace.write_corpus()
    build(workspace)
    pid: Optional[int] = read_pid(workspace.processed)
    assert pid is not None and os.getsid(pid) == pid


def test_background_adds_one_vector_entry_per_chunk(
    workspace: Workspace,
) -> None:
    """acceptance MUST 4: vectors.npy has one entry per chunk."""
    workspace.write_corpus()
    build(workspace)
    wait_for_background(workspace.processed)
    data: VersionData = loaded_data(workspace.processed)
    assert vector_ids(data) == chunk_ids(data)


def test_background_removes_pid_file_when_it_ends(
    workspace: Workspace,
) -> None:
    """outputs: EMBEDDING.pid is removed when the process ends."""
    workspace.write_corpus()
    build(workspace)
    wait_for_background(workspace.processed)
    assert not (workspace.processed / BACKGROUND_PID_FILE).exists()


def test_vectors_are_float32_rows_of_embedding_dimension(
    workspace: Workspace,
) -> None:
    """constraints 7: at least one 384 float32 vector per chunk."""
    workspace.write_corpus()
    build(workspace)
    wait_for_background(workspace.processed)
    data: VersionData = loaded_data(workspace.processed)
    assert data.vectors is not None
    shapes: Set[Tuple[str, int, bool]] = set()
    entry: Tuple[str, Dict[str, NDArray[np.float32]]]
    for entry in data.vectors.values():
        shapes.update(
            (str(matrix.dtype), matrix.shape[1], matrix.shape[0] >= 1)
            for matrix in entry[1].values()
        )
    assert shapes == {("float32", EMBEDDING_DIMENSION, True)}


def test_version_settings_name_embedding_model(workspace: Workspace) -> None:
    """constraints 7: every version stores all-MiniLM-L6-v2 as its model."""
    lexical_build(workspace)
    data: VersionData = loaded_data(workspace.processed)
    assert data.settings.embedding_model == EMBEDDING_MODEL


def test_background_adds_vectors_without_gpu(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """constraints 18: the embeddings are built with no CUDA device."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    workspace.write_corpus()
    build(workspace)
    wait_for_background(workspace.processed)
    assert loaded_data(workspace.processed).vectors is not None


def test_new_build_stops_running_background(workspace: Workspace) -> None:
    """acceptance MUST 4: a new build stops the running process."""
    workspace.write_corpus()
    build(workspace)
    old_pid: Optional[int] = read_pid(workspace.processed)
    assert old_pid is not None
    workspace.change_requirements()
    build(workspace)
    assert wait_until_stopped(old_pid, STOP_WAIT)


def test_new_build_starts_new_background(workspace: Workspace) -> None:
    """acceptance MUST 4: a new process starts for the new version."""
    workspace.write_corpus()
    build(workspace)
    old_pid: Optional[int] = read_pid(workspace.processed)
    workspace.change_requirements()
    build(workspace)
    new_pid: Optional[int] = read_pid(workspace.processed)
    assert new_pid is not None and new_pid != old_pid and (
        runs_background(new_pid)
    )


def test_new_build_vectors_go_to_new_active_version(
    workspace: Workspace,
) -> None:
    """acceptance MUST 4: vectors of the version activated last."""
    workspace.write_corpus()
    build(workspace)
    workspace.change_requirements()
    output: IndexOutput = build(workspace)
    wait_for_background(workspace.processed)
    data: VersionData = loaded_data(workspace.processed)
    assert (data.version, vector_ids(data)) == (
        output.version, chunk_ids(data)
    )


def test_up_to_date_build_launches_background(workspace: Workspace) -> None:
    """outputs: the process is launched also when up to date."""
    workspace.write_corpus()
    build(workspace)
    wait_for_background(workspace.processed)
    build(workspace)
    assert read_pid(workspace.processed) is not None


def test_up_to_date_build_keeps_existing_vectors(
    workspace: Workspace,
) -> None:
    """spec point 4.1 case 17: a version with vectors is left as it is."""
    workspace.write_corpus()
    output: IndexOutput = build(workspace)
    wait_for_background(workspace.processed)
    vectors: Path = workspace.processed / output.version / VECTORS_FILE
    before: bytes = vectors.read_bytes()
    build(workspace)
    wait_for_background(workspace.processed)
    assert vectors.read_bytes() == before


# Only the background process of the index is ever stopped (MUST NOT 4).


@pytest.mark.parametrize(
    "command",
    [
        ["sleep", "300"],
        [sys.executable, "-c", "import time; time.sleep(300)"],
    ],
)
def test_does_not_stop_unrelated_process_named_in_pid_file(
    workspace: Workspace, command: List[str]
) -> None:
    """acceptance MUST NOT 4: a reused pid of another program."""
    lexical_build(workspace)
    stranger: "subprocess.Popen[bytes]" = subprocess.Popen(command)
    try:
        write_pid(workspace, stranger.pid)
        workspace.change_requirements()
        build(workspace)
        with pytest.raises(subprocess.TimeoutExpired):
            stranger.wait(timeout=STRANGER_WAIT)
    finally:
        stranger.kill()
        stranger.wait()


@pytest.mark.parametrize("content", ["", "12ab", "dead"])
def test_unusable_pid_file_does_not_block_build(
    workspace: Workspace, content: str
) -> None:
    """constraints 11: a pid file left by a killed or dead process."""
    lexical_build(workspace)
    text: str = str(dead_pid()) if content == "dead" else content
    (workspace.processed / BACKGROUND_PID_FILE).write_text(
        text, encoding="utf-8"
    )
    workspace.change_requirements()
    build(workspace)
    pid: Optional[int] = read_pid(workspace.processed)
    assert pid is not None and runs_background(pid)


# Interruptions and failures of the background process.


def test_killed_background_leaves_version_lexical_only(
    workspace: Workspace,
) -> None:
    """constraints 11: kill -9 leaves no partial vectors in the version."""
    workspace.write_corpus()
    build(workspace)
    pid: Optional[int] = read_pid(workspace.processed)
    assert pid is not None
    os.kill(pid, signal.SIGKILL)
    wait_until_stopped(pid, STOP_WAIT)
    output: LoadVersionOutput = load_active(workspace.processed)
    assert output.failure is None and output.data is not None and (
        output.data.vectors is None
    )


def test_up_to_date_build_completes_vectors_after_killed_background(
    workspace: Workspace,
) -> None:
    """spec point 4.1 case 17: the next build adds the missing vectors."""
    lexical_build(workspace)
    output: IndexOutput = build(workspace)
    wait_for_background(workspace.processed)
    data: VersionData = loaded_data(workspace.processed)
    assert (output.up_to_date, vector_ids(data)) == (True, chunk_ids(data))


def test_unavailable_model_leaves_version_lexical_only(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """constraints 11: a failed background process adds no vectors."""
    make_model_unavailable(monkeypatch, tmp_path / "empty_cache")
    workspace.write_corpus()
    build(workspace)
    wait_for_background(workspace.processed)
    assert loaded_data(workspace.processed).vectors is None


def test_failing_background_prints_no_traceback(
    workspace: Workspace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capfd: "pytest.CaptureFixture[str]",
) -> None:
    """prohibitions 5: a background failure shows no traceback."""
    make_model_unavailable(monkeypatch, tmp_path / "empty_cache")
    workspace.write_corpus()
    build(workspace)
    wait_for_background(workspace.processed)
    out: str
    err: str
    out, err = capfd.readouterr()
    assert "Traceback" not in out + err


# IndexBuilder.embed_version (outputs).


def test_embed_version_adds_vectors_to_active_version(
    workspace: Workspace,
) -> None:
    """outputs: embed_version returns (version, True) on a lexical one."""
    output: IndexOutput = lexical_build(workspace)
    result: EmbedVersionOutput = IndexBuilder().embed_version(
        EmbedVersionInput(
            processed_dir=str(workspace.processed),
            version=output.version,
            old_vectors={},
        )
    )
    assert result == EmbedVersionOutput(version=output.version, embedded=True)


def test_embed_version_on_version_with_vectors_is_not_embedded(
    workspace: Workspace,
) -> None:
    """outputs: embedded is False when the version already had vectors."""
    workspace.write_corpus()
    output: IndexOutput = build(workspace)
    wait_for_background(workspace.processed)
    result: EmbedVersionOutput = IndexBuilder().embed_version(
        EmbedVersionInput(
            processed_dir=str(workspace.processed),
            version=output.version,
            old_vectors={},
        )
    )
    assert result.embedded is False


def test_embed_version_rejects_inactive_version(
    workspace: Workspace,
) -> None:
    """outputs: RuntimeError for a version that is no longer active."""
    first: IndexOutput = lexical_build(workspace)
    build(workspace, 1000)
    stop_background(workspace.processed)
    with pytest.raises(RuntimeError):
        IndexBuilder().embed_version(
            EmbedVersionInput(
                processed_dir=str(workspace.processed),
                version=first.version,
                old_vectors={},
            )
        )


def test_embed_version_rejects_folder_without_active(
    workspace: Workspace,
) -> None:
    """outputs: RuntimeError when no version can be loaded."""
    workspace.processed.mkdir(parents=True)
    with pytest.raises(RuntimeError):
        IndexBuilder().embed_version(
            EmbedVersionInput(
                processed_dir=str(workspace.processed),
                version="v1_2000",
                old_vectors={},
            )
        )


# IndexBuilder.run_background (outputs).


def test_run_background_empty_stdin_raises_eof(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: EOFError when the parent wrote nothing on stdin."""
    output: IndexOutput = lexical_build(workspace)
    write_pid(workspace, os.getpid())
    feed_stdin(monkeypatch, b"")
    with pytest.raises(EOFError):
        IndexBuilder().run_background(
            BackgroundInput(
                processed_dir=str(workspace.processed),
                version=output.version,
            )
        )


def test_run_background_truncated_stdin_raises(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: EOFError or UnpicklingError on cut old vectors."""
    output: IndexOutput = lexical_build(workspace)
    old_vectors: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]] = {
        "data/raw/vllm-0.10.1/requirements/common.txt": (
            "0" * 64,
            {
                "data/raw/vllm-0.10.1/requirements/common.txt:0-61": np.ones(
                    (1, EMBEDDING_DIMENSION), dtype=np.float32
                )
            },
        )
    }
    payload: bytes = pickle.dumps(old_vectors)
    feed_stdin(monkeypatch, payload[: len(payload) // 2])
    with pytest.raises((EOFError, pickle.UnpicklingError)):
        IndexBuilder().run_background(
            BackgroundInput(
                processed_dir=str(workspace.processed),
                version=output.version,
            )
        )


def test_run_background_removes_own_pid_file_on_failure(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: EMBEDDING.pid naming this process is removed on failure."""
    output: IndexOutput = lexical_build(workspace)
    write_pid(workspace, os.getpid())
    feed_stdin(monkeypatch, b"")
    with pytest.raises(EOFError):
        IndexBuilder().run_background(
            BackgroundInput(
                processed_dir=str(workspace.processed),
                version=output.version,
            )
        )
    assert not (workspace.processed / BACKGROUND_PID_FILE).exists()


def test_run_background_keeps_pid_file_of_newer_process(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: EMBEDDING.pid of another process is not removed."""
    output: IndexOutput = lexical_build(workspace)
    newer_pid: int = dead_pid()
    write_pid(workspace, newer_pid)
    feed_stdin(monkeypatch, b"")
    with pytest.raises(EOFError):
        IndexBuilder().run_background(
            BackgroundInput(
                processed_dir=str(workspace.processed),
                version=output.version,
            )
        )
    assert read_pid(workspace.processed) == newer_pid


def test_run_background_embeds_active_version(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: run_background returns (version, True) with no old vectors."""
    output: IndexOutput = lexical_build(workspace)
    write_pid(workspace, os.getpid())
    feed_stdin(monkeypatch, pickle.dumps({}))
    result: EmbedVersionOutput = IndexBuilder().run_background(
        BackgroundInput(
            processed_dir=str(workspace.processed), version=output.version
        )
    )
    assert result == EmbedVersionOutput(version=output.version, embedded=True)


def test_run_background_removes_own_pid_file_on_success(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: EMBEDDING.pid naming this process is removed at the end."""
    output: IndexOutput = lexical_build(workspace)
    write_pid(workspace, os.getpid())
    feed_stdin(monkeypatch, pickle.dumps({}))
    IndexBuilder().run_background(
        BackgroundInput(
            processed_dir=str(workspace.processed), version=output.version
        )
    )
    assert not (workspace.processed / BACKGROUND_PID_FILE).exists()
