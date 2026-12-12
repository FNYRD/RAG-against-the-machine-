"""Tests of IndexBuilder.build: outputs, failures and limits (block 8).

Project imports (IndexBuilder, IndexInput, IndexOutput, StoreKeeper,
ActiveVersionInput, Chunking, ChunkInput, ChunkingOutput, Bm25DataMiner,
Bm25DataMinerInput, Bm25DataMinerOutput, SaveVersionInput,
SaveVersionOutput, VersionData, Chunk, EMPTY_RAW_MESSAGE,
OUT_OF_MEMORY_MESSAGE, DEFAULT_PROCESSED_DIR, DEFAULT_LOG_DIR) are added by
the work agent.
"""
import gc
import os
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pytest

from src.indexing.bm25_data_miner import (
    Bm25DataMiner,
)
from src.indexing.chunking.chunking import (
    Chunking,
)
from src.indexing.index_builder import (
    IndexBuilder,
)
from src.shared.defaults import (
    DEFAULT_LOG_DIR,
    DEFAULT_PROCESSED_DIR,
    EMPTY_RAW_MESSAGE,
    OUT_OF_MEMORY_MESSAGE,
)
from src.shared.models import (
    ActiveVersionInput,
    Bm25DataMinerInput,
    Bm25DataMinerOutput,
    ChunkInput,
    ChunkingOutput,
    IndexInput,
    IndexOutput,
    SaveVersionInput,
    SaveVersionOutput,
    VersionData,
)
from src.store.storekeeper import (
    StoreKeeper,
)
from index_builder_support import (
    CORPUS_NAMES,
    FULL_SIZE,
    SPDX_HEADER,
    VERSION_PATTERN,
    Workspace,
    chunk_ids,
    chunks_of,
    listing,
    loaded_data,
    make_workspace,
    names_of,
    snapshot,
    stop_background,
    wait_for_background,
)

NOT_ROOT: pytest.MarkDecorator = pytest.mark.skipif(
    os.geteuid() == 0, reason="root ignores read permissions"
)
LATIN1_NOTES: bytes = "Café benchmark notes\n".encode("latin-1")
LONG_REQUIREMENT: str = (
    "torch==2.7.1 --hash=sha256:" + "0123456789abcdef" * 300 + "\n"
)


def chunking_out_of_memory(
    self: "Chunking", data: "ChunkInput"
) -> "ChunkingOutput":
    """Double of Chunking.chunking: the machine runs out of memory."""
    raise MemoryError()


def bm25_out_of_memory(
    self: "Bm25DataMiner", data: "Bm25DataMinerInput"
) -> "Bm25DataMinerOutput":
    """Double of Bm25DataMiner.get_stats: the machine runs out of memory."""
    raise MemoryError()


def bm25_interrupted(
    self: "Bm25DataMiner", data: "Bm25DataMinerInput"
) -> "Bm25DataMinerOutput":
    """Double of Bm25DataMiner.get_stats: the user presses Ctrl+C."""
    raise KeyboardInterrupt()


def save_fails_verification(
    self: "StoreKeeper", data: "SaveVersionInput"
) -> "SaveVersionOutput":
    """Double of StoreKeeper.save_version: the new version fails its check."""
    raise RuntimeError(
        "index verification failed: chunks of requirements/common.txt differ"
    )


def build(space: Workspace, max_chunk_size: int = FULL_SIZE) -> "IndexOutput":
    """Run one CLI-like build of the project with a new IndexBuilder."""
    return IndexBuilder().build(space.index_input(max_chunk_size))


def empty_raw_message(raw_dir: str) -> str:
    """Return the expected FileNotFoundError message."""
    return EMPTY_RAW_MESSAGE.format(raw_dir=raw_dir)


# Outputs of a successful build (acceptance MUST 2).


def test_returns_index_output_with_typed_fields(workspace: Workspace) -> None:
    """outputs: IndexBuilder.build returns an IndexOutput of these types."""
    workspace.write_corpus()
    output: IndexOutput = build(workspace)
    types: Tuple[type, ...] = tuple(type(value) for value in output)
    assert isinstance(output, IndexOutput) and types == (
        str, int, str, int, int, bool, list, dict, type(None)
    )


def test_version_is_the_one_named_by_active(workspace: Workspace) -> None:
    """acceptance MUST 2: version is the one ACTIVE names."""
    workspace.write_corpus()
    output: IndexOutput = build(workspace)
    active: Optional[str] = StoreKeeper().active_version(
        ActiveVersionInput(processed_dir=str(workspace.processed))
    ).version
    assert output.version == active


def test_version_name_carries_max_chunk_size(workspace: Workspace) -> None:
    """outputs: the version is v<generation>_<max_chunk_size>."""
    workspace.write_corpus()
    output: IndexOutput = build(workspace, 1500)
    match: Optional[re.Match[str]] = re.fullmatch(
        VERSION_PATTERN, output.version
    )
    assert match is not None and match.group(2) == "1500"


def test_chunks_counts_every_chunk_of_active_version(
    workspace: Workspace,
) -> None:
    """acceptance MUST 2: chunks equals the chunks of the version."""
    workspace.write_corpus()
    output: IndexOutput = build(workspace)
    assert output.chunks == len(chunks_of(loaded_data(workspace.processed)))


def test_reprocessed_plus_copied_counts_files_of_version(
    workspace: Workspace,
) -> None:
    """acceptance MUST 2: skipped and empty files are not counted."""
    workspace.write_corpus()
    workspace.write_bytes("docs/legacy_notes.txt", LATIN1_NOTES)
    workspace.write("vllm/engine/__init__.py", "")
    output: IndexOutput = build(workspace)
    data: VersionData = loaded_data(workspace.processed)
    assert output.reprocessed + output.copied == len(data.chunks)


def test_first_build_reprocesses_every_non_empty_file(
    workspace: Workspace,
) -> None:
    """acceptance MUST 2: a first build chunks every file, copies none."""
    workspace.write_corpus()
    workspace.write("vllm/engine/__init__.py", "")
    output: IndexOutput = build(workspace)
    assert (output.reprocessed, output.copied, output.up_to_date) == (
        4, 0, False
    )


def test_first_build_has_no_load_failure(workspace: Workspace) -> None:
    """outputs: load_failure is None when there was no previous version."""
    workspace.write_corpus()
    assert build(workspace).load_failure is None


def test_returns_processed_dir_as_given(workspace: Workspace) -> None:
    """outputs: processed_dir is the processed folder that was given."""
    workspace.write_corpus()
    assert build(workspace).processed_dir == str(workspace.processed)


def test_clean_corpus_reports_no_warning(workspace: Workspace) -> None:
    """outputs: non_permission_dir and skipped empty when nothing fails."""
    workspace.write_corpus()
    output: IndexOutput = build(workspace)
    assert (output.non_permission_dir, output.skipped) == ([], {})


@NOT_ROOT
def test_lists_folder_without_read_permission(workspace: Workspace) -> None:
    """acceptance MUST 2: folders without read permission are listed."""
    workspace.write_corpus()
    locked: Path = workspace.write(
        "benchmarks/benchmark_latency.py", SPDX_HEADER
    ).parent
    locked.chmod(0o000)
    output: IndexOutput = build(workspace)
    assert names_of(output.non_permission_dir) == {"benchmarks"}


def test_skips_non_utf8_file_with_reason(workspace: Workspace) -> None:
    """acceptance MUST 2: a non UTF-8 file is skipped as "not UTF-8"."""
    workspace.write_corpus()
    workspace.write_bytes("docs/legacy_notes.txt", LATIN1_NOTES)
    output: IndexOutput = build(workspace)
    reasons: Dict[str, str] = {
        os.path.basename(path): reason
        for path, reason in output.skipped.items()
    }
    assert reasons == {"legacy_notes.txt": "not UTF-8"}


@NOT_ROOT
def test_skips_unreadable_file_with_no_permission_reason(
    workspace: Workspace,
) -> None:
    """acceptance MUST 2: an unreadable file is skipped as no permission."""
    workspace.write_corpus()
    workspace.write("vllm/envs.py", SPDX_HEADER).chmod(0o000)
    output: IndexOutput = build(workspace)
    reasons: Dict[str, str] = {
        os.path.basename(path): reason
        for path, reason in output.skipped.items()
    }
    assert reasons == {"envs.py": "no permission"}


def test_empty_file_is_neither_indexed_nor_skipped(
    workspace: Workspace,
) -> None:
    """outputs of block 4: empty files are left out of the version."""
    workspace.write_corpus()
    workspace.write("vllm/engine/__init__.py", "")
    output: IndexOutput = build(workspace)
    data: VersionData = loaded_data(workspace.processed)
    found: Set[str] = names_of(list(data.chunks)) | names_of(
        list(output.skipped)
    )
    assert "__init__.py" not in found


def test_indexes_py_md_and_txt_and_nothing_else(
    workspace: Workspace,
) -> None:
    """constraints 10: one chunker per .py, .md and .txt; others ignored."""
    workspace.write_corpus()
    workspace.write(".github/workflows/pre-commit.yml", "name: pre-commit\n")
    workspace.write("docs/README.rst", "vLLM documentation\n")
    workspace.write("examples/template_chatml.jinja", "{{ messages }}\n")
    workspace.write_bytes("vllm/__pycache__/envs.cpython-312.pyc", b"\x00")
    (workspace.path("docs/api.md")).mkdir(parents=True)
    build(workspace)
    data: VersionData = loaded_data(workspace.processed)
    assert names_of(list(data.chunks)) == CORPUS_NAMES


def test_identical_files_in_two_packages_are_both_indexed(
    workspace: Workspace,
) -> None:
    """descriptions 1: two __init__.py with the same header both count."""
    workspace.write("vllm/engine/__init__.py", SPDX_HEADER)
    workspace.write("vllm/core/__init__.py", SPDX_HEADER)
    build(workspace)
    data: VersionData = loaded_data(workspace.processed)
    assert len(data.chunks) == 2


def test_minimum_max_chunk_size_gives_one_character_chunks(
    workspace: Workspace,
) -> None:
    """acceptance MUST 1: max_chunk_size 1 is valid and is respected."""
    workspace.write("requirements/build.txt", "ninja\ncmake\n")
    build(workspace, 1)
    data: VersionData = loaded_data(workspace.processed)
    assert max(len(chunk.text) for chunk in chunks_of(data)) == 1


def test_long_single_line_gives_chunks_within_max_size(
    workspace: Workspace,
) -> None:
    """prohibitions 2: no chunk wider than 2000 characters."""
    workspace.write("requirements/cuda.txt", LONG_REQUIREMENT)
    build(workspace)
    data: VersionData = loaded_data(workspace.processed)
    assert max(len(chunk.text) for chunk in chunks_of(data)) <= FULL_SIZE


def test_bm25_covers_every_chunk_of_version(workspace: Workspace) -> None:
    """descriptions 1: the version stores BM25 data of every chunk."""
    workspace.write_corpus()
    build(workspace)
    data: VersionData = loaded_data(workspace.processed)
    assert set(data.bm25.lengths) == chunk_ids(data)


def test_creates_missing_processed_dir_parents(
    workspace: Workspace,
) -> None:
    """outputs of block 7: a missing processed folder is created."""
    workspace.write_corpus()
    nested: Path = workspace.raw.parent.parent / "out" / "index" / "v"
    output: IndexOutput = IndexBuilder().build(
        IndexInput(
            raw_dir=str(workspace.raw),
            max_chunk_size=FULL_SIZE,
            processed_dir=str(nested),
            log_dir=str(workspace.log),
        )
    )
    try:
        assert loaded_data(nested).version == output.version
    finally:
        stop_background(nested)


def test_same_builder_keeps_processed_folders_apart(
    workspace: Workspace, tmp_path: Path
) -> None:
    """process: no state of one processed folder leaks into another."""
    other: Workspace = make_workspace(tmp_path / "other")
    workspace.write_corpus()
    other.write("docs/getting_started/quickstart.md", "# Quickstart\n")
    builder: IndexBuilder = IndexBuilder()
    builder.build(workspace.index_input())
    try:
        output: IndexOutput = builder.build(other.index_input())
        assert (output.up_to_date, output.copied, output.reprocessed) == (
            False, 0, 1
        )
    finally:
        stop_background(other.processed)


def test_writes_nothing_to_stdout_or_stderr(
    workspace: Workspace, capfd: "pytest.CaptureFixture[str]"
) -> None:
    """acceptance MUST NOT 1: build is silent."""
    workspace.write_corpus()
    workspace.write_bytes("docs/legacy_notes.txt", LATIN1_NOTES)
    build(workspace)
    out: str
    err: str
    out, err = capfd.readouterr()
    assert (out, err) == ("", "")


def test_leaks_no_resource(workspace: Workspace) -> None:
    """constraints 16: no file, pipe or process handle is leaked."""
    workspace.write_corpus()
    caught: List[warnings.WarningMessage]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        builder: IndexBuilder = IndexBuilder()
        builder.build(workspace.index_input())
        del builder
        gc.collect()
    leaks: List[str] = [
        str(warning.message)
        for warning in caught
        if issubclass(warning.category, ResourceWarning)
    ]
    assert leaks == []


def test_leaves_default_folders_untouched(workspace: Workspace) -> None:
    """prohibitions 3: only the given folders are written."""
    workspace.write_corpus()
    defaults: List[Path] = [Path(DEFAULT_PROCESSED_DIR), Path(DEFAULT_LOG_DIR)]
    before: List[Set[Tuple[str, int]]] = [listing(path) for path in defaults]
    build(workspace)
    wait_for_background(workspace.processed)
    assert [listing(path) for path in defaults] == before


# Failures (acceptance MUST 5 and outputs).


def test_missing_raw_dir_raises_not_found_message(
    workspace: Workspace,
) -> None:
    """acceptance MUST 5: a missing raw folder gives the exact message."""
    raw_dir: str = str(workspace.raw / "vllm-0.10.1")
    with pytest.raises(FileNotFoundError) as caught:
        IndexBuilder().build(workspace.index_input(raw_dir=raw_dir))
    assert str(caught.value) == empty_raw_message(raw_dir)


def test_missing_raw_dir_does_not_create_processed_dir(
    workspace: Workspace,
) -> None:
    """acceptance MUST 5: processed_dir is not created on failure."""
    raw_dir: str = str(workspace.raw / "vllm-0.10.1")
    with pytest.raises(FileNotFoundError):
        IndexBuilder().build(workspace.index_input(raw_dir=raw_dir))
    assert not workspace.processed.exists()


def test_raw_dir_that_is_a_file_raises_not_found_message(
    workspace: Workspace,
) -> None:
    """acceptance MUST 5, prohibitions 5: a file given as raw folder."""
    readme: Path = workspace.write("README.md", "# vLLM\n")
    with pytest.raises(FileNotFoundError) as caught:
        IndexBuilder().build(workspace.index_input(raw_dir=str(readme)))
    assert str(caught.value) == empty_raw_message(str(readme))


def test_only_empty_files_raises_not_found_message(
    workspace: Workspace,
) -> None:
    """acceptance MUST 5: every file empty gives no chunk."""
    workspace.write("vllm/__init__.py", "")
    workspace.write("docs/index.md", "")
    with pytest.raises(FileNotFoundError) as caught:
        build(workspace)
    assert str(caught.value) == empty_raw_message(str(workspace.raw))


def test_only_non_utf8_files_raises_not_found_message(
    workspace: Workspace,
) -> None:
    """acceptance MUST 5: every file skipped gives no chunk."""
    workspace.write_bytes("docs/legacy_notes.txt", LATIN1_NOTES)
    with pytest.raises(FileNotFoundError) as caught:
        build(workspace)
    assert str(caught.value) == empty_raw_message(str(workspace.raw))


@NOT_ROOT
def test_only_locked_folder_message_names_it(workspace: Workspace) -> None:
    """outputs: the path finder " (no permission: ...)" suffix is kept."""
    locked: Path = workspace.write(
        "benchmarks/benchmark_latency.py", SPDX_HEADER
    ).parent
    locked.chmod(0o000)
    with pytest.raises(FileNotFoundError) as caught:
        build(workspace)
    message: str = str(caught.value)
    assert message.startswith(
        empty_raw_message(str(workspace.raw)) + " (no permission: "
    ) and message.endswith("benchmarks)")


def test_emptied_raw_keeps_previous_version_unchanged(
    workspace: Workspace,
) -> None:
    """acceptance MUST 5: processed_dir unchanged when raw has no file."""
    corpus: List[Path] = workspace.write_corpus()
    build(workspace)
    stop_background(workspace.processed)
    before: Dict[str, bytes] = snapshot(workspace.processed)
    path: Path
    for path in corpus:
        path.unlink()
    with pytest.raises(FileNotFoundError):
        build(workspace)
    assert snapshot(workspace.processed) == before


def test_memory_error_in_chunking_raises_message(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """acceptance MUST 5: MemoryError carries the out of memory message."""
    workspace.write_corpus()
    monkeypatch.setattr(Chunking, "chunking", chunking_out_of_memory)
    with pytest.raises(MemoryError) as caught:
        build(workspace)
    assert str(caught.value) == OUT_OF_MEMORY_MESSAGE


def test_memory_error_in_chunking_does_not_create_processed_dir(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """acceptance MUST 5: processed_dir not created after MemoryError."""
    workspace.write_corpus()
    monkeypatch.setattr(Chunking, "chunking", chunking_out_of_memory)
    with pytest.raises(MemoryError):
        build(workspace)
    assert not workspace.processed.exists()


def test_memory_error_in_bm25_keeps_previous_version_unchanged(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """acceptance MUST 5: processed_dir unchanged after MemoryError."""
    workspace.write_corpus()
    build(workspace)
    stop_background(workspace.processed)
    before: Dict[str, bytes] = snapshot(workspace.processed)
    workspace.change_requirements()
    monkeypatch.setattr(Bm25DataMiner, "get_stats", bm25_out_of_memory)
    with pytest.raises(MemoryError):
        build(workspace)
    assert snapshot(workspace.processed) == before


def test_keyboard_interrupt_goes_up_unchanged(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: KeyboardInterrupt (Ctrl+C) goes up unchanged."""
    workspace.write_corpus()
    monkeypatch.setattr(Bm25DataMiner, "get_stats", bm25_interrupted)
    with pytest.raises(KeyboardInterrupt):
        build(workspace)


def test_verification_failure_goes_up_unchanged(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: RuntimeError "index verification failed: ..." goes up."""
    workspace.write_corpus()
    monkeypatch.setattr(StoreKeeper, "save_version", save_fails_verification)
    with pytest.raises(RuntimeError) as caught:
        build(workspace)
    assert str(caught.value).startswith("index verification failed: ")


@NOT_ROOT
def test_read_only_processed_dir_raises_os_error(
    workspace: Workspace,
) -> None:
    """outputs: OSError when the disk cannot be written."""
    workspace.write_corpus()
    build(workspace)
    stop_background(workspace.processed)
    workspace.change_requirements()
    workspace.processed.chmod(0o555)
    try:
        with pytest.raises(OSError):
            build(workspace)
    finally:
        workspace.processed.chmod(0o755)


def test_processed_dir_that_is_a_file_raises_os_error(
    workspace: Workspace,
) -> None:
    """outputs, prohibitions 5: a file given as processed folder."""
    workspace.write_corpus()
    workspace.processed.write_text("{}\n", encoding="utf-8")
    with pytest.raises(OSError):
        build(workspace)
