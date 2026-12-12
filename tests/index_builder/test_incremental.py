"""Tests of incremental indexing and reuse in IndexBuilder.build (block 8).

Project imports (IndexBuilder, IndexOutput, StoreKeeper, SaveVersionInput,
IndexSettings, Chunking, ChunkInput, Bm25DataMiner, Bm25DataMinerInput,
Bm25DataMinerOutput, find_paths, FindPathsInput, VersionData, Chunk,
CHUNKS_FILE, POINTER_FILE, POINTER_TEMP_FILE, WRITING_DIR) are added by the
work agent.
"""
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from src.indexing.bm25_data_miner import (
    Bm25DataMiner,
)
from src.indexing.chunking.chunking import (
    Chunking,
)
from src.indexing.index_builder import (
    IndexBuilder,
)
from src.indexing.path_finder import (
    find_paths,
)
from src.shared.defaults import (
    CHUNKS_FILE,
    POINTER_FILE,
    POINTER_TEMP_FILE,
    WRITING_DIR,
)
from src.shared.models import (
    Bm25DataMinerInput,
    Bm25DataMinerOutput,
    Chunk,
    ChunkInput,
    FindPathsInput,
    IndexOutput,
    IndexSettings,
    SaveVersionInput,
    VersionData,
)
from src.store.storekeeper import (
    StoreKeeper,
)
from index_builder_support import (
    CORPUS_NAMES,
    FULL_SIZE,
    Workspace,
    chunk_ids,
    chunks_of,
    key_named,
    loaded_data,
    names_of,
    snapshot,
    stop_background,
    vector_ids,
    wait_for_background,
)

OTHER_MODEL: str = "sentence-transformers/all-mpnet-base-v2"
SERVER_DOC: str = """# OpenAI-Compatible Server

vLLM provides an HTTP server that implements the Completions and Chat APIs.
"""
Matrices: TypeAlias = Dict[str, NDArray[np.float32]]


def bm25_interrupted(
    self: "Bm25DataMiner", data: "Bm25DataMinerInput"
) -> "Bm25DataMinerOutput":
    """Double of Bm25DataMiner.get_stats: the user presses Ctrl+C."""
    raise KeyboardInterrupt()


def build(space: Workspace, max_chunk_size: int = FULL_SIZE) -> "IndexOutput":
    """Run one CLI-like build of the project with a new IndexBuilder."""
    return IndexBuilder().build(space.index_input(max_chunk_size))


def first_build(space: Workspace) -> "IndexOutput":
    """Write the corpus, build it and stop its background process."""
    space.write_corpus()
    output: IndexOutput = build(space)
    stop_background(space.processed)
    return output


def save_with_other_model(space: Workspace) -> None:
    """Save a version of the corpus made with another embedding model."""
    paths: List[str] = find_paths(FindPathsInput(raw_dir=str(space.raw)))[0]
    index: Dict[str, Tuple[str, List[Chunk]]] = Chunking().chunking(
        ChunkInput(paths=paths, old_index={}, max_chunk_size=FULL_SIZE)
    ).new_index
    chunks: List[Chunk] = []
    entry: Tuple[str, List[Chunk]]
    for entry in index.values():
        chunks.extend(entry[1])
    StoreKeeper().save_version(
        SaveVersionInput(
            processed_dir=str(space.processed),
            chunks=index,
            bm25=Bm25DataMiner().get_stats(Bm25DataMinerInput(chunks=chunks)),
            settings=IndexSettings(
                max_chunk_size=FULL_SIZE, embedding_model=OTHER_MODEL
            ),
        )
    )


# Second run with the same files (acceptance MUST 3).


def test_second_run_returns_same_version_up_to_date(
    workspace: Workspace,
) -> None:
    """acceptance MUST 3: same version, up_to_date True, reprocessed 0."""
    first: IndexOutput = first_build(workspace)
    second: IndexOutput = build(workspace)
    assert (second.version, second.up_to_date, second.reprocessed) == (
        first.version, True, 0
    )


def test_second_run_copies_every_file(workspace: Workspace) -> None:
    """acceptance MUST 2 and 3: every unchanged file is copied."""
    first_build(workspace)
    assert build(workspace).copied == len(CORPUS_NAMES)


def test_second_run_on_same_builder_is_up_to_date(
    workspace: Workspace,
) -> None:
    """acceptance MUST 3: repeated calls on one IndexBuilder object."""
    workspace.write_corpus()
    builder: IndexBuilder = IndexBuilder()
    builder.build(workspace.index_input())
    assert builder.build(workspace.index_input()).up_to_date is True


def test_raw_dir_written_differently_is_up_to_date(
    workspace: Workspace,
) -> None:
    """acceptance MUST 3: relative raw path with a final slash."""
    first_build(workspace)
    relative: str = os.path.relpath(workspace.raw) + os.sep
    output: IndexOutput = IndexBuilder().build(
        workspace.index_input(raw_dir=relative)
    )
    assert output.up_to_date is True


def test_touched_file_without_change_is_up_to_date(
    workspace: Workspace,
) -> None:
    """descriptions 2: a new modification time alone changes nothing."""
    first_build(workspace)
    touched: Path = workspace.path("requirements/common.txt")
    os.utime(touched, (2_000_000_000, 2_000_000_000))
    assert build(workspace).up_to_date is True


# One file changed, added or removed (acceptance MUST 3).


def test_one_changed_file_is_the_only_reprocessed(
    workspace: Workspace,
) -> None:
    """acceptance MUST 3: after one file changes, reprocessed is 1."""
    first_build(workspace)
    workspace.change_requirements()
    output: IndexOutput = build(workspace)
    assert (output.reprocessed, output.copied) == (1, 3)


def test_one_changed_file_activates_new_version(
    workspace: Workspace,
) -> None:
    """acceptance MUST 2 and 3: a changed corpus is a new active version."""
    first: IndexOutput = first_build(workspace)
    workspace.change_requirements()
    output: IndexOutput = build(workspace)
    assert (output.version != first.version, output.up_to_date) == (
        True, False
    )


def test_added_file_is_the_only_reprocessed(workspace: Workspace) -> None:
    """descriptions 2: a new document is the only file chunked."""
    first_build(workspace)
    workspace.write("docs/serving/openai_compatible_server.md", SERVER_DOC)
    output: IndexOutput = build(workspace)
    assert (output.reprocessed, output.copied) == (1, 4)


def test_removed_file_leaves_the_version(workspace: Workspace) -> None:
    """descriptions 2: a deleted file is not kept in the new version."""
    first_build(workspace)
    workspace.path("requirements/common.txt").unlink()
    build(workspace)
    data: VersionData = loaded_data(workspace.processed)
    assert names_of(list(data.chunks)) == CORPUS_NAMES - {"common.txt"}


def test_bm25_covers_copied_and_reprocessed_chunks(
    workspace: Workspace,
) -> None:
    """descriptions 2: BM25 data of the new version covers every chunk."""
    first_build(workspace)
    workspace.change_requirements()
    build(workspace)
    data: VersionData = loaded_data(workspace.processed)
    assert set(data.bm25.lengths) == chunk_ids(data)


def test_unchanged_files_keep_their_vectors(workspace: Workspace) -> None:
    """acceptance MUST 3: unchanged files keep the previous vectors."""
    workspace.write_corpus()
    build(workspace)
    wait_for_background(workspace.processed)
    old: VersionData = loaded_data(workspace.processed)
    assert old.vectors is not None
    changed: Path = workspace.change_requirements()
    build(workspace)
    wait_for_background(workspace.processed)
    new: VersionData = loaded_data(workspace.processed)
    assert new.vectors is not None
    changed_key: str = key_named(list(new.vectors), changed.name)
    same: Dict[str, bool] = {}
    path: str
    for path in new.vectors:
        if path == changed_key:
            continue
        old_matrices: Matrices = old.vectors[path][1]
        new_matrices: Matrices = new.vectors[path][1]
        same[path] = old_matrices.keys() == new_matrices.keys() and all(
            np.array_equal(old_matrices[cid], new_matrices[cid])
            for cid in new_matrices
        )
    assert list(same.values()) == [True, True, True]


# No reuse across settings or after a load failure (MUST NOT 2).


def test_new_max_chunk_size_reprocesses_every_file(
    workspace: Workspace,
) -> None:
    """acceptance MUST NOT 2: no chunk reused from another size."""
    first_build(workspace)
    output: IndexOutput = build(workspace, 1000)
    assert (output.reprocessed, output.copied) == (4, 0)


def test_back_to_previous_max_chunk_size_reactivates_it(
    workspace: Workspace,
) -> None:
    """outputs of block 7: a kept version of the same corpus is reused."""
    first: IndexOutput = first_build(workspace)
    build(workspace, 1000)
    stop_background(workspace.processed)
    assert build(workspace).version == first.version


def test_vectors_after_new_max_chunk_size_match_new_chunks(
    workspace: Workspace,
) -> None:
    """acceptance MUST NOT 2: no vector reused from another size."""
    workspace.write_corpus()
    build(workspace)
    wait_for_background(workspace.processed)
    build(workspace, 1000)
    wait_for_background(workspace.processed)
    data: VersionData = loaded_data(workspace.processed)
    assert vector_ids(data) == chunk_ids(data)


def test_other_embedding_model_reprocesses_every_file(
    workspace: Workspace,
) -> None:
    """acceptance MUST NOT 2: no chunk reused from another model."""
    workspace.write_corpus()
    save_with_other_model(workspace)
    output: IndexOutput = build(workspace)
    assert (output.reprocessed, output.copied) == (4, 0)


def test_damaged_previous_version_reports_load_failure(
    workspace: Workspace,
) -> None:
    """outputs: load_failure says why the previous version was not read."""
    first: IndexOutput = first_build(workspace)
    damaged: Path = workspace.processed / first.version / CHUNKS_FILE
    damaged.write_text('{"data/raw/vllm-0.10.1', encoding="utf-8")
    load_failure: object = build(workspace).load_failure
    assert isinstance(load_failure, str) and load_failure != ""


def test_damaged_previous_version_reprocesses_every_file(
    workspace: Workspace,
) -> None:
    """acceptance MUST NOT 2, spec point 4.1 case 14: full rebuild."""
    first: IndexOutput = first_build(workspace)
    damaged: Path = workspace.processed / first.version / CHUNKS_FILE
    damaged.write_text('{"data/raw/vllm-0.10.1', encoding="utf-8")
    output: IndexOutput = build(workspace)
    assert (output.reprocessed, output.copied) == (4, 0)


def test_active_naming_deleted_version_rebuilds_loadable_version(
    workspace: Workspace,
) -> None:
    """spec point 4.1 case 14: the version folder was deleted by hand."""
    first: IndexOutput = first_build(workspace)
    shutil.rmtree(workspace.processed / first.version)
    output: IndexOutput = build(workspace)
    assert loaded_data(workspace.processed).version == output.version


# Interruptions (constraints 11).


def test_leftovers_of_killed_build_are_removed(workspace: Workspace) -> None:
    """constraints 11: kill -9 during a save leaves v_writing behind."""
    first_build(workspace)
    writing: Path = workspace.processed / WRITING_DIR
    writing.mkdir()
    (writing / CHUNKS_FILE).write_text('{"partial', encoding="utf-8")
    (workspace.processed / POINTER_TEMP_FILE).write_text(
        "v2_2000", encoding="utf-8"
    )
    workspace.change_requirements()
    build(workspace)
    assert (
        writing.exists(),
        (workspace.processed / POINTER_TEMP_FILE).exists(),
    ) == (False, False)


def test_interrupted_build_keeps_previous_active_version(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """constraints 11: Ctrl+C halfway leaves the previous version active."""
    first_build(workspace)
    before: Dict[str, bytes] = snapshot(workspace.processed)
    workspace.change_requirements()
    monkeypatch.setattr(Bm25DataMiner, "get_stats", bm25_interrupted)
    with pytest.raises(KeyboardInterrupt):
        build(workspace)
    assert snapshot(workspace.processed) == before


def test_previous_active_version_loads_after_interrupted_build(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """constraints 11: after Ctrl+C the pointer still names a good version."""
    first: IndexOutput = first_build(workspace)
    workspace.change_requirements()
    monkeypatch.setattr(Bm25DataMiner, "get_stats", bm25_interrupted)
    with pytest.raises(KeyboardInterrupt):
        build(workspace)
    assert (workspace.processed / POINTER_FILE).exists() and (
        loaded_data(workspace.processed).version == first.version
    )


def test_chunks_of_copied_files_keep_their_ids(workspace: Workspace) -> None:
    """outputs: copied files keep the chunks of the previous version."""
    first_build(workspace)
    old: VersionData = loaded_data(workspace.processed)
    workspace.change_requirements()
    build(workspace)
    new: VersionData = loaded_data(workspace.processed)
    changed_key: str = key_named(list(new.chunks), "common.txt")
    kept: Dict[str, List[str]] = {
        path: [chunk.id for chunk in entry[1]]
        for path, entry in new.chunks.items()
        if path != changed_key
    }
    assert kept == {
        path: [chunk.id for chunk in entry[1]]
        for path, entry in old.chunks.items()
        if path != changed_key
    }


def test_new_version_has_as_many_chunks_as_reported(
    workspace: Workspace,
) -> None:
    """acceptance MUST 2 and 3: chunks counts copied and new chunks."""
    first_build(workspace)
    workspace.change_requirements()
    output: IndexOutput = build(workspace)
    assert output.chunks == len(chunks_of(loaded_data(workspace.processed)))
