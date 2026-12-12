"""Tests of Embedder.embed_index (block 6).

The project imports (Embedder, EmbedIndexInput, EmbedIndexOutput and
Chunk) are added by the work agent.
"""

import copy
import math
from pathlib import Path
from typing import (Any, Callable, Dict, List, NamedTuple, Optional, Set,
                    Tuple)

import numpy as np
import pytest
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from src.indexing.embedder import Embedder
from src.shared.models import Chunk, EmbedIndexInput, EmbedIndexOutput

FilePieces = List[Tuple[Optional[str], str]]
FileEntry = Tuple[str, List[Chunk]]
VectorEntry = Tuple[str, Dict[str, NDArray[np.float32]]]
BuildFile = Callable[[str, FilePieces], FileEntry]
VectorsOf = Callable[[FileEntry], VectorEntry]
ChunkRows = Callable[[Chunk], NDArray[np.float32]]
EncodeCall = Tuple[List[str], str, Optional[str], Set[str]]
Action = Callable[[], object]

ROOT: str = "data/raw/vllm-0.10.1/"
LOADER_PATH: str = ROOT + "vllm/model_executor/model_loader/__init__.py"
TOKENIZER_PATH: str = ROOT + "vllm/transformers_utils/tokenizer.py"
SCHEDULER_PATH: str = ROOT + "vllm/core/scheduler.py"
WORKER_PATH: str = ROOT + "vllm/worker/worker_base.py"
ENGINE_INIT_PATH: str = ROOT + "vllm/engine/__init__.py"
CONFIG_PATH: str = ROOT + "vllm/config.py"
INSTALL_PATH: str = ROOT + "docs/getting_started/installation/README.md"
SPONSORS_PATH: str = ROOT + "docs/community/sponsors.md"
BENCHMARKS_PATH: str = ROOT + "benchmarks/README.md"
REQUIREMENTS_PATH: str = ROOT + "requirements/common.txt"

SPDX_HEADER: str = (
    "# SPDX-License-Identifier: Apache-2.0\n"
    "# SPDX-FileCopyrightText: Copyright contributors to the vLLM project\n"
)
LOADER_BODY: str = (
    "def get_model(*, vllm_config: VllmConfig) -> nn.Module:\n"
    "    loader = get_model_loader(vllm_config.load_config)\n"
    "    return loader.load_model(vllm_config=vllm_config)\n"
)
TOKENIZER_BODY: str = (
    "def get_tokenizer(tokenizer_name: str, *args, **kwargs):\n"
    "    return AutoTokenizer.from_pretrained(tokenizer_name, *args)\n"
)
SCHEDULER_OLD: str = (
    "class Scheduler:\n"
    "    def schedule(self) -> SchedulerOutputs:\n"
    "        return self._schedule_default()\n"
)
SCHEDULER_NEW: str = SCHEDULER_OLD.replace(
    "_schedule_default", "_schedule_running"
)
WORKER_TEXT: str = (
    "class WorkerBase:\n"
    "    def init_device(self) -> None:\n"
    "        raise NotImplementedError\n"
)
INSTALL_TEXT: str = (
    "vLLM supports the following hardware platforms: NVIDIA CUDA, "
    "AMD ROCm, Intel XPU and CPU.\n"
)
INSTALL_EDITED: str = (
    "vLLM supports the following hardware platforms: NVIDIA CUDA, "
    "AMD ROCm, Google TPU and CPU.\n"
)
REQUIREMENTS_TEXT: str = (
    "regex\ncachetools\npsutil\nsentencepiece\nnumpy\n"
    "requests >= 2.26.0\ntqdm\n"
)
SPONSORS_TEXT: str = (
    "Thanks to Zoë, José and 王小明 for the \U0001F680 release of vLLM "
    "in Zürich.\n"
)
BLANK_TEXT: str = "\n\n\n"
NUMBERS_SOURCE: str = (
    "cudagraph_capture_sizes = ["
    + ", ".join(str(size) for size in range(1, 1000))
    + "]"
)
DENSE_TEXT: str = NUMBERS_SOURCE[:2000]
TOLERANCE: float = 1e-5
CORPUS_CHUNKS: int = 65638
CHUNKS_PER_FILE: int = 26
CHANGED_FILE_POSITION: int = 1200


class IndexRun(NamedTuple):
    """Input, old vectors and output of one index run."""

    data: EmbedIndexInput
    old_vectors: Dict[str, VectorEntry]
    output: EmbedIndexOutput


class CorpusRun(NamedTuple):
    """Full-size index run with one changed file and the texts it sent."""

    data: EmbedIndexInput
    output: EmbedIndexOutput
    sent_texts: List[str]


def all_new(entries: Dict[str, FileEntry]) -> EmbedIndexInput:
    """Input of a first index run: every file is new."""
    return EmbedIndexInput(
        new_index=entries, new_added=dict(entries), old_vectors={}
    )


def same_vectors(
    left: Dict[str, VectorEntry], right: Dict[str, VectorEntry]
) -> bool:
    """True when both have the same paths, hashes, ids and equal arrays."""
    if list(left) != list(right):
        return False
    for path, (file_hash, matrices) in left.items():
        other_hash, other_matrices = right[path]
        if file_hash != other_hash or set(matrices) != set(other_matrices):
            return False
        for chunk_id, matrix in matrices.items():
            other: NDArray[np.float32] = other_matrices[chunk_id]
            if matrix.dtype != other.dtype or not np.array_equal(
                matrix, other
            ):
                return False
    return True


def assert_rows_match(
    output: EmbedIndexOutput, path: str, entry: FileEntry,
    chunk_rows: ChunkRows,
) -> None:
    """Every chunk matrix of the path equals the reference model rows."""
    for chunk in entry[1]:
        np.testing.assert_allclose(
            output.vectors[path][1][chunk.id], chunk_rows(chunk),
            atol=TOLERANCE,
        )


def unit_row(generator: np.random.Generator) -> NDArray[np.float32]:
    """A (1, 384) row of length 1 standing for a saved vector."""
    row: NDArray[np.float32] = generator.standard_normal(
        (1, 384), dtype=np.float32
    )
    row /= np.linalg.norm(row)
    return row


def run_recording_texts(
    embedder: Embedder, data: EmbedIndexInput
) -> Tuple[EmbedIndexOutput, List[str]]:
    """Run embed_index and keep every text it sends to the model."""
    sent: List[str] = []
    original: Callable[..., Any] = SentenceTransformer.encode

    def spy(model: SentenceTransformer, *args: Any, **kwargs: Any) -> Any:
        sentences: Any = args[0] if args else kwargs.get("sentences")
        if isinstance(sentences, str):
            sent.append(sentences)
        else:
            sent.extend(str(sentence) for sentence in sentences)
        return original(model, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(SentenceTransformer, "encode", spy)
        output: EmbedIndexOutput = embedder.embed_index(data)
    return output, sent


@pytest.fixture
def incremental_run(
    embedder: Embedder,
    build_file: BuildFile,
    file_vectors: VectorsOf,
    encode_calls: List[EncodeCall],
) -> IndexRun:
    """Index run of spec point 4.1: one edit, one deletion, one gap.

    The scheduler changed, the worker was deleted, the loader, the
    installation page and the empty engine __init__.py did not change, and
    the requirements file has no old vectors because the background process
    of the previous version died (spec point 4.1 case 17).
    """
    loader: FileEntry = build_file(
        LOADER_PATH, [(None, SPDX_HEADER), ("def get_model", LOADER_BODY)]
    )
    scheduler_old: FileEntry = build_file(
        SCHEDULER_PATH, [("class Scheduler", SCHEDULER_OLD)]
    )
    scheduler_new: FileEntry = build_file(
        SCHEDULER_PATH, [("class Scheduler", SCHEDULER_NEW)]
    )
    install: FileEntry = build_file(
        INSTALL_PATH, [("Installation", INSTALL_TEXT)]
    )
    requirements: FileEntry = build_file(
        REQUIREMENTS_PATH, [(None, REQUIREMENTS_TEXT)]
    )
    engine_init: FileEntry = build_file(ENGINE_INIT_PATH, [])
    worker: FileEntry = build_file(
        WORKER_PATH, [("class WorkerBase", WORKER_TEXT)]
    )
    old_vectors: Dict[str, VectorEntry] = {
        WORKER_PATH: file_vectors(worker),
        LOADER_PATH: file_vectors(loader),
        SCHEDULER_PATH: file_vectors(scheduler_old),
        ENGINE_INIT_PATH: (engine_init[0], {}),
        INSTALL_PATH: file_vectors(install),
    }
    data: EmbedIndexInput = EmbedIndexInput(
        new_index={
            SCHEDULER_PATH: scheduler_new,
            INSTALL_PATH: install,
            LOADER_PATH: loader,
            REQUIREMENTS_PATH: requirements,
            ENGINE_INIT_PATH: engine_init,
        },
        new_added={SCHEDULER_PATH: scheduler_new},
        old_vectors=old_vectors,
    )
    return IndexRun(data, old_vectors, embedder.embed_index(data))


@pytest.fixture
def varied_run(
    embedder: Embedder, build_file: BuildFile
) -> Tuple[Dict[str, FileEntry], EmbedIndexOutput]:
    """First index run over chunks of every kind the chunkers give.

    A 2000-character chunk of dense code with a header (several windows),
    a Markdown chunk with accents, CJK and an emoji, a chunk of only blank
    lines, a .py file of two chunks and a .txt file.
    """
    corpus: Dict[str, FileEntry] = {
        CONFIG_PATH: build_file(
            CONFIG_PATH, [("class CompilationConfig", DENSE_TEXT)]
        ),
        SPONSORS_PATH: build_file(
            SPONSORS_PATH, [("Sponsors", SPONSORS_TEXT)]
        ),
        BENCHMARKS_PATH: build_file(BENCHMARKS_PATH, [(None, BLANK_TEXT)]),
        LOADER_PATH: build_file(
            LOADER_PATH,
            [(None, SPDX_HEADER), ("def get_model", LOADER_BODY)],
        ),
        REQUIREMENTS_PATH: build_file(
            REQUIREMENTS_PATH, [(None, REQUIREMENTS_TEXT)]
        ),
    }
    return corpus, embedder.embed_index(all_new(corpus))


@pytest.fixture
def first_run(
    embedder: Embedder, build_file: BuildFile
) -> Tuple[Dict[str, FileEntry], EmbedIndexOutput]:
    """First index run of a small vLLM corpus, empty __init__.py included."""
    corpus: Dict[str, FileEntry] = {
        LOADER_PATH: build_file(
            LOADER_PATH,
            [(None, SPDX_HEADER), ("def get_model", LOADER_BODY)],
        ),
        INSTALL_PATH: build_file(
            INSTALL_PATH, [("Installation", INSTALL_TEXT)]
        ),
        ENGINE_INIT_PATH: build_file(ENGINE_INIT_PATH, []),
        REQUIREMENTS_PATH: build_file(
            REQUIREMENTS_PATH, [(None, REQUIREMENTS_TEXT)]
        ),
    }
    return corpus, embedder.embed_index(all_new(corpus))


@pytest.fixture(scope="module")
def full_corpus_run(embedder: Embedder, build_file: BuildFile) -> CorpusRun:
    """Index run at the size of the vLLM corpus: 65638 chunks.

    Every file keeps its old vectors (about 100 MB of float32 rows) except
    the scheduler, which changed and sits in the middle of new_index.
    """
    generator: np.random.Generator = np.random.default_rng(6)
    new_index: Dict[str, FileEntry] = {}
    old_vectors: Dict[str, VectorEntry] = {}
    scheduler_new: FileEntry = build_file(
        SCHEDULER_PATH, [("class Scheduler", SCHEDULER_NEW)]
    )
    remaining: int = CORPUS_CHUNKS - len(scheduler_new[1])
    file_number: int = 0
    while remaining > 0:
        if file_number == CHANGED_FILE_POSITION:
            new_index[SCHEDULER_PATH] = scheduler_new
            old_vectors[SCHEDULER_PATH] = (
                "0" * 64,
                {scheduler_new[1][0].id: unit_row(generator)},
            )
        count: int = min(CHUNKS_PER_FILE, remaining)
        path: str = (
            f"{ROOT}vllm/model_executor/models/model_{file_number:04d}.py"
        )
        pieces: FilePieces = [
            (
                f"class DecoderLayer{layer}",
                f"    hidden_states = self.layers[{layer}](hidden_states)\n",
            )
            for layer in range(count)
        ]
        entry: FileEntry = build_file(path, pieces)
        new_index[path] = entry
        old_vectors[path] = (
            entry[0],
            {chunk.id: unit_row(generator) for chunk in entry[1]},
        )
        remaining -= count
        file_number += 1
    data: EmbedIndexInput = EmbedIndexInput(
        new_index=new_index,
        new_added={SCHEDULER_PATH: scheduler_new},
        old_vectors=old_vectors,
    )
    output, sent = run_recording_texts(embedder, data)
    return CorpusRun(data, output, sent)


def test_returns_embed_index_output(incremental_run: IndexRun) -> None:
    """outputs: Embedder.embed_index returns an EmbedIndexOutput."""
    assert isinstance(incremental_run.output, EmbedIndexOutput)


def test_output_paths_are_the_new_index_paths_in_order(
    incremental_run: IndexRun,
) -> None:
    """acceptance MUST 2: same paths and order; the deleted one dropped."""
    assert list(incremental_run.output.vectors) == list(
        incremental_run.data.new_index
    )


def test_each_path_carries_its_new_index_hash(
    incremental_run: IndexRun,
) -> None:
    """acceptance MUST 2: the hash is the one of new_index, not the old."""
    hashes: Dict[str, str] = {
        path: entry[0]
        for path, entry in incremental_run.output.vectors.items()
    }
    assert hashes == {
        path: entry[0]
        for path, entry in incremental_run.data.new_index.items()
    }


def test_each_path_has_exactly_one_key_per_chunk_id(
    incremental_run: IndexRun,
) -> None:
    """acceptance MUST 2: keys are the chunk ids, also none for no chunk."""
    keys: Dict[str, Set[str]] = {
        path: set(entry[1])
        for path, entry in incremental_run.output.vectors.items()
    }
    assert keys == {
        path: {chunk.id for chunk in entry[1]}
        for path, entry in incremental_run.data.new_index.items()
    }


def test_changed_file_gets_the_vectors_of_its_new_text(
    incremental_run: IndexRun, chunk_rows: ChunkRows
) -> None:
    """acceptance MUST 2: a path of new_added is embedded again.

    The old and the new chunk have the same range, so the same id: only
    the values tell old vectors from new ones.
    """
    assert_rows_match(
        incremental_run.output,
        SCHEDULER_PATH,
        incremental_run.data.new_index[SCHEDULER_PATH],
        chunk_rows,
    )


def test_unchanged_files_keep_their_old_matrices(
    incremental_run: IndexRun,
) -> None:
    """acceptance MUST 2: same values (numpy array_equal) as old_vectors."""
    kept: Dict[str, VectorEntry] = {
        path: incremental_run.output.vectors[path]
        for path in (INSTALL_PATH, LOADER_PATH, ENGINE_INIT_PATH)
    }
    expected: Dict[str, VectorEntry] = {
        path: incremental_run.old_vectors[path]
        for path in (INSTALL_PATH, LOADER_PATH, ENGINE_INIT_PATH)
    }
    assert same_vectors(kept, expected)


def test_file_without_old_vectors_is_embedded(
    incremental_run: IndexRun, chunk_rows: ChunkRows
) -> None:
    """acceptance MUST 2, spec point 4.1 case 17, constraints 17.

    The background process of the previous version died: the unchanged
    requirements file has no old vectors and gets new ones.
    """
    assert_rows_match(
        incremental_run.output,
        REQUIREMENTS_PATH,
        incremental_run.data.new_index[REQUIREMENTS_PATH],
        chunk_rows,
    )


def test_unchanged_files_are_not_sent_to_the_model(
    incremental_run: IndexRun, encode_calls: List[EncodeCall]
) -> None:
    """acceptance MUST NOT 3: kept paths never go through the model."""
    sent: List[str] = [text for call in encode_calls for text in call[0]]
    assert any("_schedule_running" in text for text in sent), (
        "the changed file did not reach the model"
    )
    assert not any(
        "get_model_loader" in text or "hardware platforms" in text
        for text in sent
    )


def test_empty_new_index_drops_every_old_vector(
    embedder: Embedder, build_file: BuildFile, file_vectors: VectorsOf
) -> None:
    """outputs: Embedder.embed_index, empty new_index gives empty vectors."""
    loader: FileEntry = build_file(
        LOADER_PATH, [(None, SPDX_HEADER), ("def get_model", LOADER_BODY)]
    )
    output: EmbedIndexOutput = embedder.embed_index(
        EmbedIndexInput(
            new_index={},
            new_added={},
            old_vectors={LOADER_PATH: file_vectors(loader)},
        )
    )
    assert output.vectors == {}


def test_all_empty_input_gives_empty_vectors(embedder: Embedder) -> None:
    """outputs: Embedder.embed_index, every dict empty."""
    output: EmbedIndexOutput = embedder.embed_index(
        EmbedIndexInput(new_index={}, new_added={}, old_vectors={})
    )
    assert output.vectors == {}


def test_file_emptied_by_an_edit_keeps_no_chunk_vectors(
    embedder: Embedder, build_file: BuildFile, file_vectors: VectorsOf
) -> None:
    """acceptance MUST 2: a changed file with no chunks left gets none."""
    old: FileEntry = build_file(TOKENIZER_PATH, [(None, SPDX_HEADER)])
    emptied: FileEntry = build_file(TOKENIZER_PATH, [])
    output: EmbedIndexOutput = embedder.embed_index(
        EmbedIndexInput(
            new_index={TOKENIZER_PATH: emptied},
            new_added={TOKENIZER_PATH: emptied},
            old_vectors={TOKENIZER_PATH: file_vectors(old)},
        )
    )
    assert output.vectors == {TOKENIZER_PATH: (emptied[0], {})}


@pytest.mark.parametrize(
    ("tokens", "windows"),
    [(1, 1), (254, 1), (255, 2), (508, 2), (509, 3)],
    ids=["1_token", "254_tokens", "255_tokens", "508_tokens", "509_tokens"],
)
def test_chunk_window_count_at_token_limits(
    tokens: int,
    windows: int,
    embedder: Embedder,
    build_file: BuildFile,
    exact_tokens: Callable[[str, int], str],
) -> None:
    """acceptance MUST 3: windows = tokens / 254 rounded up, at least 1."""
    entry: FileEntry = build_file(
        CONFIG_PATH, [(None, exact_tokens(NUMBERS_SOURCE, tokens))]
    )
    output: EmbedIndexOutput = embedder.embed_index(
        all_new({CONFIG_PATH: entry})
    )
    assert output.vectors[CONFIG_PATH][1][entry[1][0].id].shape == (
        windows,
        384,
    )


def test_header_tokens_count_toward_the_windows(
    embedder: Embedder,
    build_file: BuildFile,
    exact_tokens: Callable[[str, int], str],
) -> None:
    """acceptance MUST 3: a 254-token text with a header needs 2 windows."""
    entry: FileEntry = build_file(
        CONFIG_PATH,
        [("class CompilationConfig", exact_tokens(NUMBERS_SOURCE, 254))],
    )
    output: EmbedIndexOutput = embedder.embed_index(
        all_new({CONFIG_PATH: entry})
    )
    assert output.vectors[CONFIG_PATH][1][entry[1][0].id].shape == (2, 384)


def test_chunk_of_blank_lines_gives_one_window(
    embedder: Embedder, build_file: BuildFile
) -> None:
    """outputs: Embedder.embed_index, one window for a text with no token."""
    entry: FileEntry = build_file(BENCHMARKS_PATH, [(None, BLANK_TEXT)])
    output: EmbedIndexOutput = embedder.embed_index(
        all_new({BENCHMARKS_PATH: entry})
    )
    assert output.vectors[BENCHMARKS_PATH][1][entry[1][0].id].shape == (
        1,
        384,
    )


def test_every_matrix_is_float32_ndarray_with_384_columns(
    varied_run: Tuple[Dict[str, FileEntry], EmbedIndexOutput],
) -> None:
    """acceptance MUST 3: every chunk matrix is float32 (w, 384)."""
    corpus, output = varied_run
    for path, entry in corpus.items():
        for chunk in entry[1]:
            matrix: Any = output.vectors[path][1][chunk.id]
            assert isinstance(matrix, np.ndarray), chunk.id
            assert matrix.dtype == np.float32, chunk.id
            assert matrix.ndim == 2 and matrix.shape[1] == 384, chunk.id


def test_every_matrix_has_one_row_per_254_token_window(
    varied_run: Tuple[Dict[str, FileEntry], EmbedIndexOutput],
    token_count: Callable[[str], int],
    chunk_text: Callable[[Chunk], str],
) -> None:
    """acceptance MUST 3: w = tokens of header + line break + text / 254."""
    corpus, output = varied_run
    for path, entry in corpus.items():
        for chunk in entry[1]:
            tokens: int = token_count(chunk_text(chunk))
            expected: int = max(1, math.ceil(tokens / 254))
            assert output.vectors[path][1][chunk.id].shape[0] == expected, (
                chunk.id
            )


def test_every_row_has_unit_length(
    varied_run: Tuple[Dict[str, FileEntry], EmbedIndexOutput],
) -> None:
    """acceptance MUST 3: every row has length 1 within 1e-5."""
    corpus, output = varied_run
    for path, entry in corpus.items():
        for chunk in entry[1]:
            norms: NDArray[Any] = np.linalg.norm(
                output.vectors[path][1][chunk.id], axis=1
            )
            np.testing.assert_allclose(norms, 1.0, atol=TOLERANCE)


def test_every_row_matches_the_reference_model(
    varied_run: Tuple[Dict[str, FileEntry], EmbedIndexOutput],
    chunk_rows: ChunkRows,
) -> None:
    """acceptance MUST 4: each row is the model vector of its window."""
    corpus, output = varied_run
    for path, entry in corpus.items():
        assert_rows_match(output, path, entry, chunk_rows)


def test_every_indexed_file_type_gets_vectors(
    varied_run: Tuple[Dict[str, FileEntry], EmbedIndexOutput],
) -> None:
    """descriptions 1: embeddings of the .py, .md and .txt chunks."""
    _, output = varied_run
    suffixes: Set[str] = {
        Path(path).suffix
        for path, entry in output.vectors.items()
        if entry[1]
    }
    assert suffixes == {".py", ".md", ".txt"}


def test_license_header_shared_by_two_files_is_embedded_in_both(
    embedder: Embedder, build_file: BuildFile, chunk_rows: ChunkRows
) -> None:
    """acceptance MUST 2: one key per chunk id in each path.

    Every .py file of vLLM starts with the same SPDX lines, so two paths
    hold chunks of identical text.
    """
    corpus: Dict[str, FileEntry] = {
        LOADER_PATH: build_file(
            LOADER_PATH,
            [(None, SPDX_HEADER), ("def get_model", LOADER_BODY)],
        ),
        TOKENIZER_PATH: build_file(
            TOKENIZER_PATH,
            [(None, SPDX_HEADER), ("def get_tokenizer", TOKENIZER_BODY)],
        ),
    }
    output: EmbedIndexOutput = embedder.embed_index(all_new(corpus))
    for path, entry in corpus.items():
        assert_rows_match(output, path, entry, chunk_rows)


def test_input_is_not_changed_by_the_call(
    embedder: Embedder, build_file: BuildFile, file_vectors: VectorsOf
) -> None:
    """acceptance MUST NOT 2: inputs equal their copies after the call."""
    loader: FileEntry = build_file(
        LOADER_PATH, [(None, SPDX_HEADER), ("def get_model", LOADER_BODY)]
    )
    scheduler_new: FileEntry = build_file(
        SCHEDULER_PATH, [("class Scheduler", SCHEDULER_NEW)]
    )
    scheduler_old: FileEntry = build_file(
        SCHEDULER_PATH, [("class Scheduler", SCHEDULER_OLD)]
    )
    worker: FileEntry = build_file(
        WORKER_PATH, [("class WorkerBase", WORKER_TEXT)]
    )
    data: EmbedIndexInput = EmbedIndexInput(
        new_index={LOADER_PATH: loader, SCHEDULER_PATH: scheduler_new},
        new_added={SCHEDULER_PATH: scheduler_new},
        old_vectors={
            LOADER_PATH: file_vectors(loader),
            SCHEDULER_PATH: file_vectors(scheduler_old),
            WORKER_PATH: file_vectors(worker),
        },
    )
    new_index_copy: Dict[str, FileEntry] = copy.deepcopy(data.new_index)
    new_added_copy: Dict[str, FileEntry] = copy.deepcopy(data.new_added)
    old_copy: Dict[str, VectorEntry] = copy.deepcopy(data.old_vectors)
    embedder.embed_index(data)
    assert (
        data.new_index == new_index_copy
        and data.new_added == new_added_copy
        and same_vectors(data.old_vectors, old_copy)
    )


def test_same_input_twice_gives_equal_vectors(
    embedder: Embedder,
    first_run: Tuple[Dict[str, FileEntry], EmbedIndexOutput],
) -> None:
    """outputs: Embedder.embed_index, no state kept between calls."""
    corpus, output = first_run
    again: EmbedIndexOutput = embedder.embed_index(all_new(corpus))
    assert same_vectors(again.vectors, output.vectors)


def test_output_is_accepted_as_old_vectors_of_the_next_run(
    first_run: Tuple[Dict[str, FileEntry], EmbedIndexOutput],
) -> None:
    """outputs: delivers, the next index run passes them back as old."""
    corpus, output = first_run
    data: EmbedIndexInput = EmbedIndexInput(
        new_index=corpus, new_added={}, old_vectors=output.vectors
    )
    assert list(data.old_vectors) == list(corpus)


def test_next_run_without_changes_returns_the_same_vectors(
    embedder: Embedder,
    first_run: Tuple[Dict[str, FileEntry], EmbedIndexOutput],
) -> None:
    """descriptions 2: incremental indexing reuses every saved vector."""
    corpus, output = first_run
    again: EmbedIndexOutput = embedder.embed_index(
        EmbedIndexInput(
            new_index=corpus, new_added={}, old_vectors=output.vectors
        )
    )
    assert same_vectors(again.vectors, output.vectors)


def test_next_run_with_one_edited_file_embeds_only_that_file(
    embedder: Embedder,
    build_file: BuildFile,
    chunk_rows: ChunkRows,
    first_run: Tuple[Dict[str, FileEntry], EmbedIndexOutput],
) -> None:
    """descriptions 2: incremental indexing after one edited page."""
    corpus, output = first_run
    edited: FileEntry = build_file(
        INSTALL_PATH, [("Installation", INSTALL_EDITED)]
    )
    new_index: Dict[str, FileEntry] = dict(corpus)
    new_index[INSTALL_PATH] = edited
    again: EmbedIndexOutput = embedder.embed_index(
        EmbedIndexInput(
            new_index=new_index,
            new_added={INSTALL_PATH: edited},
            old_vectors=output.vectors,
        )
    )
    kept: Dict[str, VectorEntry] = {
        path: entry
        for path, entry in again.vectors.items()
        if path != INSTALL_PATH
    }
    expected: Dict[str, VectorEntry] = {
        path: entry
        for path, entry in output.vectors.items()
        if path != INSTALL_PATH
    }
    assert same_vectors(kept, expected)
    assert_rows_match(again, INSTALL_PATH, edited, chunk_rows)


def test_full_corpus_keeps_every_unchanged_matrix(
    full_corpus_run: CorpusRun,
) -> None:
    """acceptance MUST 2 at the size of the corpus (65638 chunks)."""
    kept: Dict[str, VectorEntry] = {
        path: entry
        for path, entry in full_corpus_run.output.vectors.items()
        if path != SCHEDULER_PATH
    }
    expected: Dict[str, VectorEntry] = {
        path: full_corpus_run.data.old_vectors[path]
        for path in full_corpus_run.data.new_index
        if path != SCHEDULER_PATH
    }
    assert same_vectors(kept, expected)


def test_full_corpus_sends_only_the_changed_file_to_the_model(
    full_corpus_run: CorpusRun, chunk_text: Callable[[Chunk], str]
) -> None:
    """acceptance MUST NOT 3 at the size of the corpus (65638 chunks)."""
    changed: str = chunk_text(
        full_corpus_run.data.new_index[SCHEDULER_PATH][1][0]
    )
    assert full_corpus_run.sent_texts, "the changed file was not embedded"
    assert all(text in changed for text in full_corpus_run.sent_texts)


def test_full_corpus_gives_at_least_one_row_per_chunk(
    full_corpus_run: CorpusRun,
) -> None:
    """constraints 7: at least one vector per chunk of every file."""
    rows: List[int] = [
        matrix.shape[0]
        for _, matrices in full_corpus_run.output.vectors.values()
        for matrix in matrices.values()
    ]
    assert len(rows) == CORPUS_CHUNKS and min(rows) >= 1


def test_embed_index_writes_nothing_to_stdout_or_stderr(
    capfd: pytest.CaptureFixture[str],
    build_file: BuildFile,
    token_count: Callable[[str], int],
    chunk_text: Callable[[Chunk], str],
) -> None:
    """acceptance MUST NOT 1: a chunk above 512 tokens prints nothing.

    A fresh Embedder is used because the tokenizer warns about long texts
    only once per object.
    """
    entry: FileEntry = build_file(
        CONFIG_PATH, [("class CompilationConfig", DENSE_TEXT)]
    )
    assert token_count(chunk_text(entry[1][0])) > 512, "needs > 512 tokens"
    fresh: Embedder = Embedder()
    capfd.readouterr()
    fresh.embed_index(all_new({CONFIG_PATH: entry}))
    captured: Any = capfd.readouterr()
    assert (captured.out, captured.err) == ("", "")


def test_embed_index_opens_no_file_outside_library(
    embedder: Embedder,
    build_file: BuildFile,
    file_vectors: VectorsOf,
    opened_outside_library: Callable[[Action], List[str]],
) -> None:
    """acceptance MUST NOT 1, prohibitions 3: no file, no log written."""
    loader: FileEntry = build_file(
        LOADER_PATH, [(None, SPDX_HEADER), ("def get_model", LOADER_BODY)]
    )
    config: FileEntry = build_file(
        CONFIG_PATH, [("class CompilationConfig", DENSE_TEXT)]
    )
    data: EmbedIndexInput = EmbedIndexInput(
        new_index={LOADER_PATH: loader, CONFIG_PATH: config},
        new_added={CONFIG_PATH: config},
        old_vectors={LOADER_PATH: file_vectors(loader)},
    )

    def index() -> None:
        embedder.embed_index(data)

    assert opened_outside_library(index) == []


def test_plain_dict_raises_attribute_error(embedder: Embedder) -> None:
    """outputs: Embedder.embed_index, a dict without the model fails."""
    raw: Any = {"new_index": {}, "new_added": {}, "old_vectors": {}}
    with pytest.raises(AttributeError):
        embedder.embed_index(raw)
