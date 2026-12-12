"""Tests of the files Chunking.chunking leaves out (block 4).

Project names used here (imported by the work agent): Chunk, ChunkingOutput.
"""

import errno
import os
import stat
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import pytest
from src.shared.models import Chunk, ChunkingOutput

OldIndex = Dict[str, Tuple[str, List["Chunk"]]]
WriteFile = Callable[[str, bytes], str]
RunChunking = Callable[[List[str], OldIndex, int], "ChunkingOutput"]
FailingRead = Callable[[str, BaseException], None]

IS_ROOT: bool = hasattr(os, "geteuid") and os.geteuid() == 0


def test_empty_file_is_in_no_output(
    write_file: WriteFile, run_chunking: RunChunking
) -> None:
    """acceptance MUST 3: a 0-byte __init__.py is in no field, not in logs."""
    path: str = write_file("vllm/lora/__init__.py", b"")
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    assert result == ({}, {}, {})


def test_missing_file_is_logged_as_not_found(
    corpus_dir: Path, run_chunking: RunChunking
) -> None:
    """acceptance MUST 4: a path removed after the walk gives "not found"."""
    path: str = str(corpus_dir / "docs" / "removed_page.md")
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    assert result.logs == {path: "not found"}


def test_folder_path_is_logged_as_not_found(
    corpus_dir: Path, run_chunking: RunChunking
) -> None:
    """acceptance MUST 4: a folder whose name ends in .md gives "not found"."""
    folder: Path = corpus_dir / "docs" / "getting_started.md"
    folder.mkdir(parents=True)
    result: ChunkingOutput = run_chunking([str(folder)], {}, 2000)
    assert result.logs == {str(folder): "not found"}


def test_broken_symlink_is_logged_as_not_found(
    corpus_dir: Path, run_chunking: RunChunking
) -> None:
    """acceptance MUST 4: a link to a deleted file gives "not found"."""
    link: Path = corpus_dir / "docs" / "README.md"
    link.parent.mkdir(parents=True)
    os.symlink(str(corpus_dir / "README.md"), str(link))
    result: ChunkingOutput = run_chunking([str(link)], {}, 2000)
    assert result.logs == {str(link): "not found"}


@pytest.mark.skipif(IS_ROOT, reason="root reads files without permission")
def test_unreadable_file_is_logged_as_no_permission(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
) -> None:
    """acceptance MUST 4: a file with write-only mode gives "no permission"."""
    raw: bytes = vllm_samples["vllm/sampling_params.py"]
    path: str = write_file("vllm/sampling_params.py", raw)
    os.chmod(path, stat.S_IWUSR)
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    assert result.logs == {path: "no permission"}


def test_disk_read_error_is_logged_as_damaged_file(
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    failing_read: FailingRead,
) -> None:
    """acceptance MUST 4: an OSError with errno EIO gives "damaged file"."""
    raw: bytes = vllm_samples["docs/design/paged_attention.md"]
    path: str = write_file("docs/design/paged_attention.md", raw)
    failing_read(path, OSError(errno.EIO, "Input/output error", path))
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    assert result.logs == {path: "damaged file"}


def test_latin1_file_is_logged_as_not_utf8(
    write_file: WriteFile, run_chunking: RunChunking
) -> None:
    """acceptance MUST 4: a Latin-1 text with an accent gives "not UTF-8"."""
    raw: bytes = "Caché de prefijos para vLLM.\n".encode("latin-1")
    path: str = write_file("docs/es/prefix_caching.txt", raw)
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    assert result.logs == {path: "not UTF-8"}


def test_truncated_multibyte_character_is_logged_as_not_utf8(
    write_file: WriteFile, run_chunking: RunChunking
) -> None:
    """acceptance MUST 4: a file cut inside a UTF-8 character is "not UTF-8"."""
    whole: bytes = "# Résumé of the API\n\nLatency —".encode("utf-8")
    raw: bytes = whole[:-1]
    path: str = write_file("docs/api/summary.md", raw)
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    assert result.logs == {path: "not UTF-8"}


def test_encoded_surrogate_is_logged_as_not_utf8(
    write_file: WriteFile, run_chunking: RunChunking
) -> None:
    """acceptance MUST 4: UTF-8 bytes of a lone surrogate give "not UTF-8"."""
    raw: bytes = b"def tokenize(text: str) -> str:\n    return '\xed\xa0\x80'\n"
    path: str = write_file("vllm/transformers_utils/tokenizer.py", raw)
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    assert result.logs == {path: "not UTF-8"}


def test_utf16_file_is_logged_as_not_utf8(
    write_file: WriteFile, run_chunking: RunChunking
) -> None:
    """acceptance MUST 4: a UTF-16 .txt with its BOM gives "not UTF-8"."""
    raw: bytes = "numpy<2.0\n".encode("utf-16")
    path: str = write_file("requirements/common.txt", raw)
    result: ChunkingOutput = run_chunking([path], {}, 2000)
    assert result.logs == {path: "not UTF-8"}


@pytest.mark.skipif(IS_ROOT, reason="root reads files without permission")
def test_skipped_files_are_not_in_new_index_or_new_added(
    corpus_dir: Path,
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    failing_read: FailingRead,
) -> None:
    """acceptance MUST 4: a logged path is only in logs."""
    raw: bytes = vllm_samples["vllm/sampling_params.py"]
    locked: str = write_file("vllm/sampling_params.py", raw)
    os.chmod(locked, stat.S_IWUSR)
    damaged: str = write_file("docs/design/paged_attention.md", raw)
    failing_read(damaged, OSError(errno.EIO, "Input/output error", damaged))
    latin: str = write_file("docs/notes.txt", "año\n".encode("latin-1"))
    missing: str = str(corpus_dir / "docs" / "gone.md")
    skipped: List[str] = [locked, damaged, latin, missing]
    result: ChunkingOutput = run_chunking(skipped, {}, 2000)
    assert result.new_index == {}
    assert result.new_added == {}


@pytest.mark.skipif(IS_ROOT, reason="root reads files without permission")
def test_valid_files_after_skipped_ones_are_still_processed(
    corpus_dir: Path,
    write_file: WriteFile,
    run_chunking: RunChunking,
    vllm_samples: Dict[str, bytes],
    failing_read: FailingRead,
) -> None:
    """acceptance MUST 4: each bad file is logged and the rest go on."""
    locked: str = write_file("vllm/locked.py", b"x: int = 1\n")
    os.chmod(locked, stat.S_IWUSR)
    damaged: str = write_file("docs/damaged.md", b"# Damaged\n\nText.\n")
    failing_read(damaged, OSError(errno.EIO, "Input/output error", damaged))
    latin: str = write_file("docs/notes.txt", "año\n".encode("latin-1"))
    missing: str = str(corpus_dir / "docs" / "gone.md")
    empty: str = write_file("vllm/lora/__init__.py", b"")
    valid: List[str] = [
        write_file(relative_path, raw)
        for relative_path, raw in vllm_samples.items()
    ]
    paths: List[str] = [
        locked, valid[0], damaged, valid[1], latin, empty, missing,
        valid[2], valid[3],
    ]
    result: ChunkingOutput = run_chunking(paths, {}, 2000)
    assert sorted(result.new_index) == sorted(valid)
    assert result.logs == {
        locked: "no permission",
        damaged: "damaged file",
        latin: "not UTF-8",
        missing: "not found",
    }
