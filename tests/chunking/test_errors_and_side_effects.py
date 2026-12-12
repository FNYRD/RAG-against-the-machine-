"""Tests of the errors and side effects of Chunking.chunking (block 4).

Project names used here (imported by the work agent): Chunk, ChunkingOutput.
"""

import errno
import gc
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import pytest
from src.shared.models import Chunk, ChunkingOutput

OldIndex = Dict[str, Tuple[str, List["Chunk"]]]
WriteFile = Callable[[str, bytes], str]
RunChunking = Callable[[List[str], OldIndex, int], "ChunkingOutput"]
FailingRead = Callable[[str, BaseException], None]
TreeState = Dict[str, Tuple[bool, int, int]]

PAGE: str = "docs/design/paged_attention.md"


def _tree_state(root: Path) -> TreeState:
    """Describe every entry under a folder without reading its content.

    Args:
        root: The folder to describe.

    Returns:
        For each relative path: is it a folder, its size, its mtime in ns.
    """
    state: TreeState = {}
    entry: Path
    for entry in root.rglob("*"):
        relative: str = str(entry.relative_to(root))
        state[relative] = (
            entry.is_dir(),
            entry.lstat().st_size,
            entry.lstat().st_mtime_ns,
        )
    return state


def _mixed_batch(
    corpus_dir: Path, write_file: WriteFile, vllm_samples: Dict[str, bytes]
) -> List[str]:
    """Write valid, empty, missing, folder and not UTF-8 corpus paths.

    Args:
        corpus_dir: The corpus folder.
        write_file: The corpus file writer.
        vllm_samples: The sample corpus files.

    Returns:
        The paths to index, valid and skipped mixed.
    """
    paths: List[str] = [
        write_file(relative_path, raw)
        for relative_path, raw in vllm_samples.items()
    ]
    paths.append(write_file("vllm/lora/__init__.py", b""))
    paths.append(write_file("docs/notes.txt", "año\n".encode("latin-1")))
    paths.append(str(corpus_dir / "docs" / "gone.md"))
    folder: Path = corpus_dir / "docs" / "api.md"
    folder.mkdir(parents=True)
    paths.append(str(folder))
    return paths


def test_writes_nothing_to_stdout_or_stderr(
    corpus_dir: Path,
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """acceptance MUST NOT 1: skipped and indexed files print nothing."""
    paths: List[str] = _mixed_batch(corpus_dir, write_file, vllm_samples)
    capfd.readouterr()
    run_chunking(paths, {}, 2000)
    out: str
    err: str
    out, err = capfd.readouterr()
    assert (out, err) == ("", "")


def test_writes_no_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corpus_dir: Path,
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
) -> None:
    """acceptance MUST NOT 1: no file is created or changed, logs included."""
    paths: List[str] = _mixed_batch(corpus_dir, write_file, vllm_samples)
    monkeypatch.chdir(tmp_path)
    before: TreeState = _tree_state(tmp_path)
    run_chunking(paths, {}, 2000)
    assert _tree_state(tmp_path) == before


def test_memory_error_while_reading_stops_the_call(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    failing_read: FailingRead,
) -> None:
    """acceptance MUST NOT 2: a MemoryError reaches the caller unchanged."""
    path: str = write_file(PAGE, vllm_samples[PAGE])
    error: MemoryError = MemoryError()
    failing_read(path, error)
    with pytest.raises(MemoryError) as caught:
        run_chunking([path], {}, 2000)
    assert caught.value is error


def test_other_os_error_while_reading_stops_the_call(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    failing_read: FailingRead,
) -> None:
    """acceptance MUST NOT 2: an OSError that is not EIO is not logged."""
    path: str = write_file(PAGE, vllm_samples[PAGE])
    error: OSError = OSError(errno.ESTALE, "Stale NFS file handle", path)
    failing_read(path, error)
    with pytest.raises(OSError) as caught:
        run_chunking([path], {}, 2000)
    assert caught.value is error


def test_error_on_a_later_file_stops_the_whole_call(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    failing_read: FailingRead,
) -> None:
    """acceptance MUST NOT 2: valid files before it do not hide the error."""
    valid: str = write_file(
        "requirements/cuda.txt", vllm_samples["requirements/cuda.txt"]
    )
    path: str = write_file(PAGE, vllm_samples[PAGE])
    error: MemoryError = MemoryError()
    failing_read(path, error)
    with pytest.raises(MemoryError):
        run_chunking([valid, path], {}, 2000)


def test_ctrl_c_while_reading_stops_the_call(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    failing_read: FailingRead,
) -> None:
    """acceptance MUST NOT 2: a KeyboardInterrupt is not caught."""
    path: str = write_file(PAGE, vllm_samples[PAGE])
    failing_read(path, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run_chunking([path], {}, 2000)


def test_leaves_no_file_open(
    corpus_dir: Path,
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
) -> None:
    """constraints 16: every file is closed, also the skipped ones."""
    paths: List[str] = _mixed_batch(corpus_dir, write_file, vllm_samples)
    leaks: List[warnings.WarningMessage]
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", ResourceWarning)
        run_chunking(paths, {}, 2000)
        gc.collect()
        leaks = [
            message
            for message in recorded
            if issubclass(message.category, ResourceWarning)
        ]
    assert leaks == []
