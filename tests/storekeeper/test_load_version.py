"""Tests of StoreKeeper.load_version: content, memory copy and failures."""
import os
import shutil
import threading
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

from storekeeper_kit import (
    ChunkIndex,
    DIMENSION,
    EMPTY_INIT_PATH,
    MODEL_NAME,
    RAW_ROOT,
    VectorIndex,
    add,
    base_corpus,
    build_bm25,
    build_chunks,
    build_vectors,
    file_hash,
    load,
    save,
    settings,
    vectors_equal,
)

# Project imports: added by the work agent.
from src.shared.models import (EmbedIndexInput, IndexSettings,
                               LoadVersionOutput, VersionData)
from src.store.storekeeper import StoreKeeper


def saved_store(processed_dir: Path, size: int = 120) -> ChunkIndex:
    """Save the base corpus with one StoreKeeper and return its chunks."""
    chunks: ChunkIndex = build_chunks(base_corpus(), size)
    save(StoreKeeper(), processed_dir, chunks, settings(size))
    return chunks


def test_store_keeper_is_created_without_arguments() -> None:
    """outputs: class StoreKeeper (creating it never fails)."""
    assert isinstance(StoreKeeper(), StoreKeeper)


def test_missing_processed_folder_gives_no_index(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 3: spec point 4.2 case 1, search without index."""
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert isinstance(output, LoadVersionOutput)
    assert (output.data, output.failure) == (None, None)


def test_folder_without_pointer_gives_no_index(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 3: data None when ACTIVE does not exist."""
    processed_dir.mkdir(parents=True)
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert (output.data, output.failure) == (None, None)


def test_returns_version_data_of_active_version(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.load_version returns a VersionData."""
    saved_store(processed_dir)
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert isinstance(output.data, VersionData)
    assert (output.data.version, output.failure) == ("v1_120", None)


def test_loaded_chunks_equal_saved_chunks(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 2: chunks equal (unicode, quotes, backslashes)."""
    chunks: ChunkIndex = saved_store(processed_dir)
    assert load(store, processed_dir).data.chunks == chunks


def test_loaded_chunks_keep_max_chunk_size_of_settings(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 2: each Chunk carries its settings max_chunk_size."""
    saved_store(processed_dir, 80)
    chunks: ChunkIndex = load(store, processed_dir).data.chunks
    sizes: set = {chunk.max_chunk_size for _sha, file_chunks
                  in chunks.values() for chunk in file_chunks}
    assert sizes == {80}


def test_empty_file_keeps_its_hash_with_no_chunks(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 2: an empty vllm/__init__.py stays as (hash, [])."""
    saved_store(processed_dir)
    chunks: ChunkIndex = load(store, processed_dir).data.chunks
    empty_sha: str = chunks[EMPTY_INIT_PATH][0]
    assert (empty_sha, list(chunks[EMPTY_INIT_PATH][1])) == (file_hash(""),
                                                              [])


def test_loaded_bm25_equals_saved_bm25(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 2: bm25 equal to the one given."""
    chunks: ChunkIndex = saved_store(processed_dir)
    assert load(store, processed_dir).data.bm25 == build_bm25(chunks)


def test_loaded_bm25_keywords_are_frozenset(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.load_version (keywords as frozenset)."""
    saved_store(processed_dir)
    keywords: object = load(store, processed_dir).data.bm25.keywords
    assert isinstance(keywords, frozenset)


def test_loaded_settings_equal_saved_settings(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """constraints 7: the version stores the embedding model name."""
    saved_store(processed_dir)
    loaded: "IndexSettings" = load(store, processed_dir).data.settings
    assert loaded == settings(120, MODEL_NAME)


def test_loaded_settings_keep_missing_model(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 2: spec point 4.1 case 15, embedding_model None."""
    chunks: ChunkIndex = build_chunks(base_corpus(), 120)
    save(store, processed_dir, chunks, settings(120, None))
    output: "LoadVersionOutput" = load(StoreKeeper(), processed_dir)
    assert output.data.settings == settings(120, None)


def test_vectors_none_before_add_vectors(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 2: vectors None until add_vectors runs."""
    saved_store(processed_dir)
    assert load(store, processed_dir).data.vectors is None


def test_second_load_returns_same_object(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 3: ACTIVE unchanged gives the same VersionData."""
    saved_store(processed_dir)
    first: "LoadVersionOutput" = load(store, processed_dir)
    assert load(store, processed_dir).data is first.data


def test_second_load_does_not_read_version_files(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 3: no version file is read while ACTIVE is the same."""
    saved_store(processed_dir)
    first: "LoadVersionOutput" = load(store, processed_dir)
    (processed_dir / "v1_120" / "chunks.json").write_text("{", "utf-8")
    second: "LoadVersionOutput" = load(store, processed_dir)
    assert (second.data, second.failure) == (first.data, None)
    assert second.data is first.data


def test_new_store_keeps_no_version_in_memory(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: class StoreKeeper (keeps no version on creation)."""
    saved_store(processed_dir)
    first: "LoadVersionOutput" = load(store, processed_dir)
    other: "LoadVersionOutput" = load(StoreKeeper(), processed_dir)
    assert other.data is not first.data
    assert other.data == first.data


def test_loads_new_version_after_another_process_activates_it(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """spec point 4.7: the API server sees a version activated by index."""
    saved_store(processed_dir, 120)
    load(store, processed_dir)
    chunks: ChunkIndex = saved_store(processed_dir, 80)
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert (output.data.version, output.failure) == ("v1_80", None)
    assert output.data.chunks == chunks


def test_damaged_chunks_file_gives_failure_without_raising(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 3: spec point 4.1 case 14, unreadable version."""
    saved_store(processed_dir)
    (processed_dir / "v1_120" / "chunks.json").write_text(
        '{"data/raw/vllm-0.10.1/README.md": ["', "utf-8")
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert output.data is None
    assert isinstance(output.failure, str) and output.failure


def test_missing_settings_file_gives_failure(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.load_version (missing file)."""
    saved_store(processed_dir)
    (processed_dir / "v1_120" / "settings.json").unlink()
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert output.data is None and output.failure


def test_bm25_file_of_wrong_shape_gives_failure(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.load_version (damaged file, valid JSON)."""
    saved_store(processed_dir)
    (processed_dir / "v1_120" / "bm25.json").write_text("[]", "utf-8")
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert output.data is None and output.failure


def test_settings_file_with_size_above_limit_gives_failure(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """prohibitions 2: a stored max_chunk_size 3000 is never loaded."""
    saved_store(processed_dir)
    (processed_dir / "v1_120" / "settings.json").write_text(
        '{"max_chunk_size": 3000, "embedding_model": "all-MiniLM-L6-v2"}',
        "utf-8")
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert output.data is None and output.failure


def test_damaged_vectors_file_gives_failure(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.load_version (damaged vectors.npy)."""
    chunks: ChunkIndex = saved_store(processed_dir)
    add(store, processed_dir, "v1_120", build_vectors(chunks))
    vectors_file: Path = processed_dir / "v1_120" / "vectors.npy"
    vectors_file.write_bytes(vectors_file.read_bytes()[:200])
    output: "LoadVersionOutput" = load(StoreKeeper(), processed_dir)
    assert output.data is None and output.failure


def test_pointer_to_deleted_version_gives_failure(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.load_version (missing version folder)."""
    saved_store(processed_dir)
    shutil.rmtree(processed_dir / "v1_120")
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert output.data is None and output.failure


def test_pointer_to_writing_folder_gives_failure(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.load_version (name that is not v<n>_<n>)."""
    saved_store(processed_dir)
    shutil.copytree(processed_dir / "v1_120", processed_dir / "v_writing")
    (processed_dir / "ACTIVE").write_text("v_writing", "utf-8")
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert output.data is None and output.failure


def test_pointer_outside_processed_folder_gives_failure(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """prohibitions 3 / MUST NOT 3: ACTIVE never leads out of the folder."""
    saved_store(processed_dir)
    shutil.copytree(processed_dir / "v1_120",
                    processed_dir.parent / "v1_120")
    shutil.rmtree(processed_dir / "v1_120")
    (processed_dir / "ACTIVE").write_text("../v1_120", "utf-8")
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert output.data is None and output.failure


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
def test_unreadable_pointer_gives_failure(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.load_version (unreadable ACTIVE)."""
    saved_store(processed_dir)
    (processed_dir / "ACTIVE").chmod(0o000)
    try:
        output: "LoadVersionOutput" = load(store, processed_dir)
    finally:
        (processed_dir / "ACTIVE").chmod(0o644)
    assert output.data is None and output.failure


def test_processed_dir_that_is_a_file_does_not_raise(
        store: "StoreKeeper", tmp_path: Path) -> None:
    """outputs: StoreKeeper.load_version never raises (a corpus file
    passed as the processed folder by mistake).
    """
    readme: Path = tmp_path / "README.md"
    readme.write_text("# vLLM\n", "utf-8")
    output: "LoadVersionOutput" = load(store, readme)
    assert output.data is None


def test_failure_returns_version_kept_in_memory(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 3: the old version in memory comes with the failure."""
    saved_store(processed_dir, 120)
    first: "LoadVersionOutput" = load(store, processed_dir)
    saved_store(processed_dir, 80)
    (processed_dir / "v1_80" / "chunks.json").write_text("{", "utf-8")
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert output.data is first.data
    assert isinstance(output.failure, str) and output.failure


def test_failed_version_not_read_again_while_pointer_names_it(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 3: a repaired file is not read until ACTIVE moves."""
    saved_store(processed_dir, 120)
    load(store, processed_dir)
    saved_store(processed_dir, 80)
    chunks_file: Path = processed_dir / "v1_80" / "chunks.json"
    good: bytes = chunks_file.read_bytes()
    chunks_file.write_text("{", "utf-8")
    load(store, processed_dir)
    chunks_file.write_bytes(good)
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert output.data.version == "v1_120"
    assert output.failure


def test_failed_version_read_again_after_pointer_names_another(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 3: after another activation it is tried again."""
    saved_store(processed_dir, 120)
    load(store, processed_dir)
    saved_store(processed_dir, 80)
    chunks_file: Path = processed_dir / "v1_80" / "chunks.json"
    good: bytes = chunks_file.read_bytes()
    chunks_file.write_text("{", "utf-8")
    load(store, processed_dir)
    chunks_file.write_bytes(good)
    saved_store(processed_dir, 120)
    load(store, processed_dir)
    saved_store(processed_dir, 80)
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert (output.data.version, output.failure) == ("v1_80", None)


def test_memory_is_kept_per_processed_folder(
        store: "StoreKeeper", tmp_path: Path) -> None:
    """outputs: class StoreKeeper (memory per processed folder)."""
    lexical_dir: Path = tmp_path / "processed_120"
    small_dir: Path = tmp_path / "processed_80"
    saved_store(lexical_dir, 120)
    saved_store(small_dir, 80)
    first: "LoadVersionOutput" = load(store, lexical_dir)
    second: "LoadVersionOutput" = load(store, small_dir)
    assert (first.data.version, second.data.version) == ("v1_120", "v1_80")
    assert load(store, lexical_dir).data is first.data
    assert load(store, small_dir).data is second.data


def test_failure_in_one_folder_does_not_touch_other_folder(
        store: "StoreKeeper", tmp_path: Path) -> None:
    """outputs: class StoreKeeper (failed version per processed folder)."""
    good_dir: Path = tmp_path / "processed_good"
    bad_dir: Path = tmp_path / "processed_bad"
    saved_store(good_dir, 120)
    saved_store(bad_dir, 120)
    good: "LoadVersionOutput" = load(store, good_dir)
    (bad_dir / "v1_120" / "chunks.json").write_text("{", "utf-8")
    bad: "LoadVersionOutput" = load(store, bad_dir)
    assert bad.data is None and bad.failure
    again: "LoadVersionOutput" = load(store, good_dir)
    assert (again.data, again.failure) == (good.data, None)


def test_vectors_added_later_reach_the_memory_copy(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 2: spec point 4.1 case 17, background embeddings."""
    chunks: ChunkIndex = saved_store(processed_dir)
    assert load(store, processed_dir).data.vectors is None
    vectors: VectorIndex = build_vectors(chunks)
    add(StoreKeeper(), processed_dir, "v1_120", vectors)
    output: "LoadVersionOutput" = load(store, processed_dir)
    assert output.failure is None
    assert vectors_equal(vectors, output.data.vectors)


def test_loaded_vectors_keep_float32_windows(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """constraints 7: a chunk cut into 3 windows keeps 3 rows of 384."""
    chunks: ChunkIndex = saved_store(processed_dir)
    vectors: VectorIndex = build_vectors(chunks, rows=3)
    add(store, processed_dir, "v1_120", vectors)
    loaded: VectorIndex = load(StoreKeeper(), processed_dir).data.vectors
    shapes: set = {(matrix.dtype, matrix.shape) for _sha, matrices
                   in loaded.values() for matrix in matrices.values()}
    assert shapes == {(np.dtype(np.float32), (3, DIMENSION))}
    assert vectors_equal(vectors, loaded)


def test_loaded_vectors_accepted_as_old_vectors_by_embed_index_input(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 2 / descriptions 2: old_vectors of EmbedIndexInput
    for incremental indexing, no conversion.
    """
    chunks: ChunkIndex = saved_store(processed_dir)
    add(store, processed_dir, "v1_120", build_vectors(chunks))
    data: "VersionData" = load(StoreKeeper(), processed_dir).data
    embed_input: "EmbedIndexInput" = EmbedIndexInput(
        new_index=data.chunks, new_added={}, old_vectors=data.vectors)
    assert vectors_equal(build_vectors(chunks), embed_input.old_vectors)


def test_round_trip_at_vllm_corpus_scale(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """descriptions 1: BM25 data plus embeddings of a vLLM-sized corpus.

    400 files of 2000 characters cut at 200 give 4000 chunks.
    """
    corpus: Dict[str, str] = {
        f"{RAW_ROOT}/vllm/model_executor/models/model_{number}.py": (
            f"# SPDX-License-Identifier: Apache-2.0\nclass Model{number}:\n"
            + "    hidden_size: int = 4096\n" * 80)[:2000]
        for number in range(400)
    }
    chunks: ChunkIndex = build_chunks(corpus, 200)
    save(store, processed_dir, chunks, settings(200))
    vectors: VectorIndex = build_vectors(chunks)
    add(store, processed_dir, "v1_200", vectors)
    data: "VersionData" = load(StoreKeeper(), processed_dir).data
    assert data.chunks == chunks
    assert data.bm25 == build_bm25(chunks)
    assert vectors_equal(vectors, data.vectors)


def test_simultaneous_loads_read_the_version_once(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """user decision, 2026-12-14: two threads load a new version once."""
    saved_store(processed_dir)
    real_reader: StoreKeeper = StoreKeeper()
    reads: List[str] = []
    outputs: List[LoadVersionOutput] = []
    second_read: threading.Event = threading.Event()

    def slow_read(version_dir: str, name: str) -> VersionData:
        reads.append(name)
        if len(reads) > 1:
            second_read.set()
        second_read.wait(timeout=0.5)
        return real_reader._read_version(version_dir, name)

    def load_once() -> None:
        outputs.append(load(store, processed_dir))

    monkeypatch.setattr(store, "_read_version", slow_read)
    threads: List[threading.Thread] = [
        threading.Thread(target=load_once) for _number in range(2)]
    thread: threading.Thread
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert reads == ["v1_120"]
    assert len(outputs) == 2
    assert outputs[0].data is outputs[1].data
