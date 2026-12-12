"""Tests of block 12: semantic ranking of chunks by brute-force cosine.

The project imports (SemanticRankingInput, SemanticRankingOutput from
src.shared.models and SemanticRanking from src.retrieval.semantic_ranking)
are added by the work agent.
"""

import builtins
import hashlib
import io
import os
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Set, Tuple

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from src.retrieval.semantic_ranking import SemanticRanking
from src.shared.models import SemanticRankingInput, SemanticRankingOutput

Matrix = NDArray[np.float32]
Vectors = Dict[str, Tuple[str, Dict[str, Matrix]]]
Ranking = List[Tuple[str, float]]

DIMENSION: int = 384
TOLERANCE: float = 1e-6
RAW: str = "data/raw/vllm-0.10.1"
README_INTRO: str = f"{RAW}/README.md:0-450"
README_INSTALL: str = f"{RAW}/README.md:450-900"
README_CITATION: str = f"{RAW}/README.md:1000-1450"
CONDUCT: str = f"{RAW}/CODE_OF_CONDUCT.md:1-450"
ENGINE: str = f"{RAW}/vllm/engine/llm_engine.py:0-1980"
SAMPLING: str = f"{RAW}/vllm/sampling_params.py:120-1500"
CUDA_REQUIREMENTS: str = f"{RAW}/requirements/cuda.txt:0-300"
ROCM_REQUIREMENTS: str = f"{RAW}/requirements/rocm.txt:0-300"


def file_hash(path: str) -> str:
    """Return a SHA-256 content hash like the one stored per file.

    Args:
        path: File path used as stand-in content.

    Returns:
        64 lowercase hexadecimal characters.
    """
    return hashlib.sha256(path.encode("utf-8")).hexdigest()


def axis(index: int, scale: float = 1.0) -> Matrix:
    """Return a 384-dimensional float32 vector along one axis.

    Args:
        index: Axis that holds the value.
        scale: Value placed on that axis.

    Returns:
        A 1-D float32 vector of length 384.
    """
    row: Matrix = np.zeros(DIMENSION, dtype=np.float32)
    row[index] = scale
    return row


def windows(*rows: Matrix) -> Matrix:
    """Stack window vectors into a float32 (windows, 384) matrix.

    Args:
        rows: One 1-D vector per window.

    Returns:
        The float32 matrix of the windows.
    """
    return np.stack(rows).astype(np.float32)


def unit_rows(generator: np.random.Generator, count: int) -> Matrix:
    """Return float32 rows of length 1, as MiniLM embeddings come.

    Args:
        generator: Seeded random generator.
        count: Number of rows.

    Returns:
        A float32 (count, 384) matrix of unit rows.
    """
    raw: NDArray[np.float64] = generator.standard_normal((count, DIMENSION))
    norms: NDArray[np.float64] = np.linalg.norm(raw, axis=1, keepdims=True)
    return (raw / norms).astype(np.float32)


def index_of(chunks: Dict[str, Matrix]) -> Vectors:
    """Group chunk matrices by file path with the file hash.

    Args:
        chunks: Chunk id ("path:first-last") to its window matrix.

    Returns:
        The vectors mapping in the storekeeper format.
    """
    vectors: Vectors = {}
    chunk_id: str
    matrix: Matrix
    for chunk_id, matrix in chunks.items():
        path: str = chunk_id.rsplit(":", 1)[0]
        if path not in vectors:
            vectors[path] = (file_hash(path), {})
        vectors[path][1][chunk_id] = matrix
    return vectors


def build(query: Any, vectors: Any, k: Any) -> Any:
    """Create the input model.

    Args:
        query: Query matrix.
        vectors: Vectors mapping.
        k: Number of chunks to deliver.

    Returns:
        The SemanticRankingInput instance.
    """
    return SemanticRankingInput(query=query, vectors=vectors, k=k)


def rank(query: Matrix, chunks: Dict[str, Matrix], k: int) -> Ranking:
    """Rank chunks grouped by file for a query.

    Args:
        query: Query matrix.
        chunks: Chunk id to its window matrix.
        k: Number of chunks to deliver.

    Returns:
        The delivered (chunk id, score) pairs.
    """
    ranking: Ranking = SemanticRanking().rank(
        build(query, index_of(chunks), k)
    ).ranking
    return ranking


def reference_scores(query: Matrix, vectors: Vectors) -> Dict[str, float]:
    """Compute the best dot product of every chunk in float64.

    Args:
        query: Query matrix.
        vectors: Vectors mapping.

    Returns:
        Chunk id to its expected score.
    """
    scores: Dict[str, float] = {}
    entry: Tuple[str, Dict[str, Matrix]]
    for entry in vectors.values():
        chunk_id: str
        matrix: Matrix
        for chunk_id, matrix in entry[1].items():
            products: NDArray[np.float64] = (
                query.astype(np.float64) @ matrix.astype(np.float64).T
            )
            scores[chunk_id] = float(products.max())
    return scores


def standard_chunks() -> Dict[str, Matrix]:
    """Return five chunks with distinct exact scores for query axis 0.

    Returns:
        Chunk id to window matrix; scores 0.75, 0.5, 0.25, 0.0, -0.5.
    """
    return {
        SAMPLING: windows(axis(0, 0.25)),
        README_INTRO: windows(axis(0, 0.75)),
        CONDUCT: windows(axis(0, -0.5)),
        ENGINE: windows(axis(0, 0.5), axis(3, 1.0)),
        CUDA_REQUIREMENTS: windows(axis(5, 1.0)),
    }


# acceptance MUST 1 and outputs: SemanticRankingInput


def test_accepts_single_window_query_and_single_window_chunk() -> None:
    """Acceptance MUST 1: the minimum shape (1, 384) is accepted."""
    data: Any = build(
        windows(axis(0)), index_of({README_INTRO: windows(axis(0))}), 5
    )
    assert data.k == 5


def test_rejects_float64_query() -> None:
    """Acceptance MUST 1: a float64 query is not converted to float32."""
    query: NDArray[np.float64] = np.zeros((1, DIMENSION), dtype=np.float64)
    with pytest.raises(ValidationError):
        build(query, index_of({README_INTRO: windows(axis(0))}), 5)


def test_rejects_query_with_zero_rows() -> None:
    """Acceptance MUST 1: a query needs at least one window."""
    query: Matrix = np.zeros((0, DIMENSION), dtype=np.float32)
    with pytest.raises(ValidationError):
        build(query, index_of({README_INTRO: windows(axis(0))}), 5)


def test_rejects_query_with_383_columns() -> None:
    """Acceptance MUST 1: one column below the 384 embedding dimension."""
    query: Matrix = np.zeros((1, DIMENSION - 1), dtype=np.float32)
    with pytest.raises(ValidationError):
        build(query, index_of({README_INTRO: windows(axis(0))}), 5)


def test_rejects_query_with_385_columns() -> None:
    """Acceptance MUST 1: one column above the 384 embedding dimension."""
    query: Matrix = np.zeros((1, DIMENSION + 1), dtype=np.float32)
    with pytest.raises(ValidationError):
        build(query, index_of({README_INTRO: windows(axis(0))}), 5)


def test_rejects_one_dimensional_query_vector() -> None:
    """Acceptance MUST 1: a bare (384,) embedding is not a matrix."""
    with pytest.raises(ValidationError):
        build(axis(0), index_of({README_INTRO: windows(axis(0))}), 5)


def test_rejects_three_dimensional_query() -> None:
    """Acceptance MUST 1: a (1, 1, 384) batch is not a (rows, 384) matrix."""
    query: Matrix = np.zeros((1, 1, DIMENSION), dtype=np.float32)
    with pytest.raises(ValidationError):
        build(query, index_of({README_INTRO: windows(axis(0))}), 5)


def test_rejects_query_as_python_list() -> None:
    """Outputs: SemanticRankingInput raises without converting a list."""
    query: List[List[float]] = [[0.0] * DIMENSION]
    with pytest.raises(ValidationError):
        build(query, index_of({README_INTRO: windows(axis(0))}), 5)


def test_rejects_float64_chunk_matrix() -> None:
    """Acceptance MUST 1: a chunk matrix must be float32 too."""
    chunk: NDArray[np.float64] = np.zeros((1, DIMENSION), dtype=np.float64)
    with pytest.raises(ValidationError):
        build(windows(axis(0)), index_of({README_INTRO: chunk}), 5)


def test_rejects_chunk_matrix_with_zero_rows() -> None:
    """Acceptance MUST 1: a chunk matrix needs at least one window."""
    chunk: Matrix = np.zeros((0, DIMENSION), dtype=np.float32)
    with pytest.raises(ValidationError):
        build(windows(axis(0)), index_of({README_INTRO: chunk}), 5)


def test_rejects_chunk_matrix_with_383_columns() -> None:
    """Acceptance MUST 1: a chunk matrix of width 383 is rejected."""
    chunk: Matrix = np.zeros((2, DIMENSION - 1), dtype=np.float32)
    with pytest.raises(ValidationError):
        build(windows(axis(0)), index_of({README_INTRO: chunk}), 5)


def test_rejects_one_dimensional_chunk_vector() -> None:
    """Acceptance MUST 1: a chunk stored as a bare (384,) vector."""
    with pytest.raises(ValidationError):
        build(windows(axis(0)), index_of({README_INTRO: axis(0)}), 5)


def test_rejects_one_bad_chunk_among_valid_ones() -> None:
    """Acceptance MUST 1: one float64 chunk in another file is caught."""
    chunks: Dict[str, Matrix] = standard_chunks()
    vectors: Vectors = index_of(chunks)
    vectors[f"{RAW}/requirements/rocm.txt"] = (
        file_hash(f"{RAW}/requirements/rocm.txt"),
        {ROCM_REQUIREMENTS: np.zeros((1, DIMENSION), dtype=np.float64)},
    )
    with pytest.raises(ValidationError):
        build(windows(axis(0)), vectors, 5)


def test_rejects_file_entry_as_list_instead_of_tuple() -> None:
    """Outputs: the (hash, chunks) entry must be a tuple, not a list."""
    vectors: Dict[str, Any] = {
        f"{RAW}/README.md": [
            file_hash(f"{RAW}/README.md"),
            {README_INTRO: windows(axis(0))},
        ]
    }
    with pytest.raises(ValidationError):
        build(windows(axis(0)), vectors, 5)


def test_rejects_k_as_float() -> None:
    """Acceptance MUST 1: k 5.0 is not an int."""
    with pytest.raises(ValidationError):
        build(windows(axis(0)), index_of(standard_chunks()), 5.0)


def test_rejects_k_as_str() -> None:
    """Acceptance MUST 1: k "5" from a CLI string is not converted."""
    with pytest.raises(ValidationError):
        build(windows(axis(0)), index_of(standard_chunks()), "5")


def test_rejects_k_as_bool() -> None:
    """Acceptance MUST 1: True is not accepted as an int k."""
    with pytest.raises(ValidationError):
        build(windows(axis(0)), index_of(standard_chunks()), True)


def test_rejects_missing_k() -> None:
    """Acceptance MUST 1: k is required, there is no default k."""
    with pytest.raises(ValidationError):
        SemanticRankingInput(
            query=windows(axis(0)), vectors=index_of(standard_chunks())
        )


def test_ignores_unknown_fields() -> None:
    """Outputs: SemanticRankingInput ignores unknown fields."""
    data: Any = SemanticRankingInput(
        query=windows(axis(0)),
        vectors=index_of(standard_chunks()),
        k=2,
        method="semantic",
    )
    assert not hasattr(data, "method")


def test_rank_rejects_plain_dict_without_model() -> None:
    """Acceptance MUST 1: a plain dict without the model: AttributeError."""
    plain: Dict[str, Any] = {
        "query": windows(axis(0)),
        "vectors": index_of(standard_chunks()),
        "k": 2,
    }
    with pytest.raises(AttributeError):
        SemanticRanking().rank(plain)


def test_rank_rejects_bare_query_matrix() -> None:
    """Outputs: rank: a plain value without the model raises AttributeError."""
    with pytest.raises(AttributeError):
        SemanticRanking().rank(windows(axis(0)))


# outputs: SemanticRankingOutput


def test_returns_output_with_list_of_str_float_tuples() -> None:
    """Outputs: rank returns SemanticRankingOutput, ranking of pairs."""
    result: Any = SemanticRanking().rank(
        build(windows(axis(0)), index_of(standard_chunks()), 3)
    )
    assert isinstance(result, SemanticRankingOutput)
    assert isinstance(result.ranking, list)
    pair: Any
    for pair in result.ranking:
        assert isinstance(pair, tuple) and len(pair) == 2
        assert type(pair[0]) is str
        assert type(pair[1]) is float


# acceptance MUST 2: score


def test_score_equals_dot_product_of_unit_embeddings() -> None:
    """Acceptance MUST 2: one window each, score is their dot product."""
    generator: np.random.Generator = np.random.default_rng(1201)
    query: Matrix = unit_rows(generator, 1)
    chunk: Matrix = unit_rows(generator, 1)
    ranking: Ranking = rank(query, {README_INTRO: chunk}, 1)
    expected: float = float(query.astype(np.float64)[0] @ chunk[0])
    assert ranking[0][1] == pytest.approx(expected, abs=TOLERANCE)


def test_score_is_max_over_all_window_pairs() -> None:
    """Acceptance MUST 2: highest dot product over every window pair."""
    generator: np.random.Generator = np.random.default_rng(1202)
    query: Matrix = unit_rows(generator, 3)
    chunks: Dict[str, Matrix] = {
        ENGINE: unit_rows(generator, 8),
        SAMPLING: unit_rows(generator, 4),
        README_INTRO: unit_rows(generator, 1),
    }
    expected: Dict[str, float] = reference_scores(query, index_of(chunks))
    ranking: Ranking = rank(query, chunks, 3)
    chunk_id: str
    score: float
    for chunk_id, score in ranking:
        assert score == pytest.approx(expected[chunk_id], abs=TOLERANCE)


def test_long_chunk_scored_by_its_last_window() -> None:
    """Constraints 7: a 2000-char chunk in 8 windows keeps its end."""
    rows: List[Matrix] = [axis(index + 1, 1.0) for index in range(7)]
    rows.append(axis(0, 0.875))
    chunks: Dict[str, Matrix] = {
        ENGINE: windows(*rows),
        README_INTRO: windows(axis(0, 0.5)),
    }
    ranking: Ranking = rank(windows(axis(0)), chunks, 2)
    assert ranking[0][0] == ENGINE
    assert ranking[0][1] == pytest.approx(0.875, abs=TOLERANCE)


def test_best_window_beats_window_average() -> None:
    """Constraints 7: the chunk counts by its best window, not its mean."""
    chunks: Dict[str, Matrix] = {
        ENGINE: windows(axis(0, 1.0), axis(0, -1.0)),
        README_INTRO: windows(axis(0, 0.5)),
    }
    ranking: Ranking = rank(windows(axis(0)), chunks, 2)
    assert ranking[0] == (ENGINE, pytest.approx(1.0, abs=TOLERANCE))


def test_score_uses_best_query_window() -> None:
    """Acceptance MUST 2: the second query window gives the score."""
    query: Matrix = windows(axis(0), axis(1))
    ranking: Ranking = rank(query, {SAMPLING: windows(axis(1, 0.625))}, 1)
    assert ranking[0][1] == pytest.approx(0.625, abs=TOLERANCE)


def test_query_window_with_best_chunk_decides_first_place() -> None:
    """Definition (user rule 2026-12-08): no sum or mean over windows."""
    query: Matrix = windows(axis(0), axis(1))
    chunks: Dict[str, Matrix] = {
        README_INTRO: windows(axis(0, 0.5)),
        SAMPLING: windows(axis(1, 0.75)),
        CONDUCT: windows(axis(0, 0.5) + axis(1, 0.5)),
    }
    ranking: Ranking = rank(query, chunks, 3)
    assert ranking[0][0] == SAMPLING
    assert ranking[0][1] == pytest.approx(0.75, abs=TOLERANCE)
    assert ranking[1][1] == pytest.approx(0.5, abs=TOLERANCE)


def test_negative_score_is_the_raw_dot_product() -> None:
    """Acceptance MUST 2: a chunk opposite to the query keeps -1."""
    ranking: Ranking = rank(
        windows(axis(0)), {CONDUCT: windows(axis(0, -1.0))}, 1
    )
    assert ranking[0][1] == pytest.approx(-1.0, abs=TOLERANCE)


# acceptance MUST 3: order


def test_orders_from_highest_to_lowest_score() -> None:
    """Acceptance MUST 3: delivered from the highest score to the lowest."""
    ranking: Ranking = rank(windows(axis(0)), standard_chunks(), 5)
    assert [chunk_id for chunk_id, _ in ranking] == [
        README_INTRO, ENGINE, SAMPLING, CUDA_REQUIREMENTS, CONDUCT
    ]


def test_equal_scores_ordered_by_chunk_id_ascending() -> None:
    """Acceptance MUST 3: same content in two files, tie by id ascending."""
    chunks: Dict[str, Matrix] = {
        ROCM_REQUIREMENTS: windows(axis(2, 0.5)),
        README_INSTALL: windows(axis(2, 0.5)),
        CUDA_REQUIREMENTS: windows(axis(2, 0.5)),
    }
    ranking: Ranking = rank(windows(axis(2)), chunks, 3)
    assert [chunk_id for chunk_id, _ in ranking] == sorted(chunks)


def test_tie_order_compares_chunk_ids_as_strings() -> None:
    """Acceptance MUST 3: ":1000-1450" sorts before ":450-900" as text."""
    chunks: Dict[str, Matrix] = {
        README_INSTALL: windows(axis(4, 0.5)),
        README_CITATION: windows(axis(4, 0.5)),
    }
    ranking: Ranking = rank(windows(axis(4)), chunks, 2)
    assert [chunk_id for chunk_id, _ in ranking] == [
        README_CITATION, README_INSTALL
    ]


def test_tie_at_the_k_cut_keeps_smallest_chunk_id() -> None:
    """Acceptance MUST 3 and 4: a tie at the last place keeps the lower id."""
    chunks: Dict[str, Matrix] = {
        ROCM_REQUIREMENTS: windows(axis(2, 0.5)),
        CUDA_REQUIREMENTS: windows(axis(2, 0.5)),
        README_INTRO: windows(axis(2, 0.75)),
    }
    ranking: Ranking = rank(windows(axis(2)), chunks, 2)
    assert [chunk_id for chunk_id, _ in ranking] == [
        README_INTRO, CUDA_REQUIREMENTS
    ]


def test_ranking_does_not_depend_on_file_order() -> None:
    """Acceptance MUST 3: reversed insertion order gives the same ranking."""
    chunks: Dict[str, Matrix] = standard_chunks()
    chunks[ROCM_REQUIREMENTS] = windows(axis(0, 0.25))
    reversed_chunks: Dict[str, Matrix] = dict(reversed(list(chunks.items())))
    query: Matrix = windows(axis(0))
    assert rank(query, chunks, 6) == rank(query, reversed_chunks, 6)


# acceptance MUST 4: count


def test_delivers_exactly_k_when_more_chunks() -> None:
    """Acceptance MUST 4: k 2 of 5 chunks delivers 2 pairs."""
    assert len(rank(windows(axis(0)), standard_chunks(), 2)) == 2


def test_k_one_delivers_only_the_best_chunk() -> None:
    """Acceptance MUST 4: k 1 is the minimum positive k."""
    ranking: Ranking = rank(windows(axis(0)), standard_chunks(), 1)
    assert [chunk_id for chunk_id, _ in ranking] == [README_INTRO]


def test_k_equal_to_chunk_count_delivers_all() -> None:
    """Acceptance MUST 4: k exactly the number of chunks."""
    assert len(rank(windows(axis(0)), standard_chunks(), 5)) == 5


def test_k_above_chunk_count_delivers_all() -> None:
    """Acceptance MUST 4: k one above the number of chunks returns all."""
    assert len(rank(windows(axis(0)), standard_chunks(), 6)) == 5


def test_keeps_zero_and_negative_score_chunks() -> None:
    """Acceptance MUST 4: no cut by score, zero and negative delivered."""
    chunks: Dict[str, Matrix] = {
        CUDA_REQUIREMENTS: windows(axis(5, 1.0)),
        CONDUCT: windows(axis(0, -0.5)),
    }
    ranking: Ranking = rank(windows(axis(0)), chunks, 10)
    assert ranking == [
        (CUDA_REQUIREMENTS, pytest.approx(0.0, abs=TOLERANCE)),
        (CONDUCT, pytest.approx(-0.5, abs=TOLERANCE)),
    ]


def test_counts_chunks_across_files_with_empty_entries() -> None:
    """Acceptance MUST 4: files without chunks add nothing to the count."""
    vectors: Vectors = index_of(standard_chunks())
    vectors[f"{RAW}/docs/empty.md"] = (file_hash(f"{RAW}/docs/empty.md"), {})
    ranking: Ranking = SemanticRanking().rank(
        build(windows(axis(0)), vectors, 10)
    ).ranking
    assert len(ranking) == 5


# acceptance MUST 5: empty


def test_k_zero_delivers_empty_list() -> None:
    """Acceptance MUST 5: k 0 delivers an empty list."""
    assert rank(windows(axis(0)), standard_chunks(), 0) == []


def test_no_files_delivers_empty_list() -> None:
    """Acceptance MUST 5: an empty vectors mapping delivers an empty list."""
    ranking: Ranking = SemanticRanking().rank(
        build(windows(axis(0)), {}, 5)
    ).ranking
    assert ranking == []


def test_files_without_chunks_deliver_empty_list() -> None:
    """Acceptance MUST 5: every file entry with an empty chunk dict."""
    vectors: Vectors = {
        f"{RAW}/docs/empty.md": (file_hash(f"{RAW}/docs/empty.md"), {}),
        f"{RAW}/vllm/__init__.py": (file_hash(f"{RAW}/vllm/__init__.py"), {}),
    }
    ranking: Ranking = SemanticRanking().rank(
        build(windows(axis(0)), vectors, 5)
    ).ranking
    assert ranking == []


def test_k_zero_and_no_chunks_deliver_empty_list() -> None:
    """Acceptance MUST 5: both empty conditions at once."""
    ranking: Ranking = SemanticRanking().rank(
        build(windows(axis(0)), {}, 0)
    ).ranking
    assert ranking == []


# acceptance MUST NOT 1: no files, no logs, no output


def test_writes_nothing_to_stdout_or_stderr(
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Acceptance MUST NOT 1: rank prints nothing on either stream."""
    data: Any = build(windows(axis(0)), index_of(standard_chunks()), 3)
    capfd.readouterr()
    SemanticRanking().rank(data)
    captured: Any = capfd.readouterr()
    assert captured.out == "" and captured.err == ""


def test_opens_no_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Acceptance MUST NOT 1: no file read or written, block 9 logs neither."""
    data: Any = build(windows(axis(0)), index_of(standard_chunks()), 3)
    opened: List[Any] = []

    def refuse(*arguments: Any, **options: Any) -> NoReturn:
        """Record the attempt and refuse to open the file."""
        opened.append(arguments)
        raise AssertionError(f"file opened: {arguments}")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(io, "open", refuse)
    monkeypatch.setattr(os, "open", refuse)
    SemanticRanking().rank(data)
    assert opened == []
    assert list(tmp_path.iterdir()) == []


# acceptance MUST NOT 2: inputs unchanged


def test_does_not_modify_query_matrix() -> None:
    """Acceptance MUST NOT 2: a query of norm 2 is equal after the call."""
    query: Matrix = windows(axis(0, 2.0), axis(1, 0.5))
    before: Matrix = query.copy()
    rank(query, standard_chunks(), 5)
    assert query.dtype == np.float32
    assert np.array_equal(query, before)


def test_does_not_modify_chunk_matrices() -> None:
    """Acceptance MUST NOT 2: every chunk matrix is equal after the call."""
    chunks: Dict[str, Matrix] = standard_chunks()
    chunks[ENGINE] = windows(axis(0, 3.0), axis(3, -2.0))
    before: Dict[str, Matrix] = {
        chunk_id: matrix.copy() for chunk_id, matrix in chunks.items()
    }
    rank(windows(axis(0)), chunks, 5)
    chunk_id: str
    for chunk_id in chunks:
        assert chunks[chunk_id].dtype == np.float32
        assert np.array_equal(chunks[chunk_id], before[chunk_id])


def test_ranks_read_only_matrices() -> None:
    """Acceptance MUST NOT 2: read-only arrays (loaded vectors) are ranked."""
    query: Matrix = windows(axis(0))
    query.flags.writeable = False
    chunks: Dict[str, Matrix] = standard_chunks()
    matrix: Matrix
    for matrix in chunks.values():
        matrix.flags.writeable = False
    ranking: Ranking = rank(query, chunks, 5)
    assert ranking[0][0] == README_INTRO


# acceptance MUST NOT 3: no normalizing, no k check


def test_does_not_normalize_query() -> None:
    """Acceptance MUST NOT 3: a query of norm 2 doubles the score."""
    ranking: Ranking = rank(
        windows(axis(0, 2.0)), {README_INTRO: windows(axis(0, 0.75))}, 1
    )
    assert ranking[0][1] == pytest.approx(1.5, abs=TOLERANCE)


def test_does_not_normalize_chunk_vectors() -> None:
    """Acceptance MUST NOT 3: the longer chunk vector wins, not the cosine."""
    chunks: Dict[str, Matrix] = {
        README_INTRO: windows(axis(0, 1.0)),
        ENGINE: windows(axis(0, 3.0) + axis(1, 3.0)),
    }
    ranking: Ranking = rank(windows(axis(0)), chunks, 2)
    assert ranking[0] == (ENGINE, pytest.approx(3.0, abs=TOLERANCE))


def test_negative_k_is_not_rejected() -> None:
    """Acceptance MUST NOT 3: a negative k is not validated here."""
    data: Any = build(windows(axis(0)), index_of(standard_chunks()), -1)
    result: Any = SemanticRanking().rank(data)
    assert isinstance(result, SemanticRankingOutput)


# sequences


def test_repeated_calls_give_the_same_ranking() -> None:
    """Outputs: rank: the same instance and input give the same ranking."""
    ranker: Any = SemanticRanking()
    data: Any = build(windows(axis(0)), index_of(standard_chunks()), 5)
    assert ranker.rank(data).ranking == ranker.rank(data).ranking


def test_no_state_kept_between_calls() -> None:
    """Outputs: rank: a second index version shows none of the first."""
    ranker: Any = SemanticRanking()
    ranker.rank(build(windows(axis(0)), index_of(standard_chunks()), 5))
    second: Vectors = index_of({ROCM_REQUIREMENTS: windows(axis(0, 0.25))})
    ranking: Ranking = ranker.rank(build(windows(axis(1)), second, 5)).ranking
    assert ranking == [
        (ROCM_REQUIREMENTS, pytest.approx(0.0, abs=TOLERANCE))
    ]


# volume


def test_corpus_sized_index_matches_brute_force_top_k() -> None:
    """Descriptions 1 and constraints 7: exact top-k over 3000 chunks."""
    generator: np.random.Generator = np.random.default_rng(1212)
    query: Matrix = unit_rows(generator, 2)
    vectors: Vectors = {}
    number: int
    for number in range(300):
        path: str = f"{RAW}/vllm/module_{number:03d}.py"
        chunks: Dict[str, Matrix] = {}
        part: int
        for part in range(10):
            first: int = part * 2000
            count: int = int(generator.integers(1, 9))
            chunks[f"{path}:{first}-{first + 2000}"] = unit_rows(
                generator, count
            )
        vectors[path] = (file_hash(path), chunks)
    expected: Dict[str, float] = reference_scores(query, vectors)
    ranking: Ranking = SemanticRanking().rank(
        build(query, vectors, 10)
    ).ranking
    assert len(ranking) == 10
    scores: List[float] = [score for _, score in ranking]
    assert scores == sorted(scores, reverse=True)
    chunk_id: str
    score: float
    for chunk_id, score in ranking:
        assert score == pytest.approx(expected[chunk_id], abs=TOLERANCE)
    delivered: Set[str] = {chunk_id for chunk_id, _ in ranking}
    left_out: List[float] = [
        value for key, value in expected.items() if key not in delivered
    ]
    assert max(left_out) <= scores[-1] + TOLERANCE
