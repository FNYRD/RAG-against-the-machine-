"""Tests of block 13: hybrid k ranking (Reciprocal Rank Fusion).

Project imports are added by the work agent. Names used here:
HybridRanking, HybridRankingInput, HybridRankingOutput, Bm25Ranking,
Bm25RankingInput, SemanticRanking, SemanticRankingInput, RRF_C.
"""
import builtins
import copy
import hashlib
import inspect
import logging
import math
import os
import typing
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from src.retrieval.bm25_ranking import Bm25Ranking
from src.retrieval.hybrid_ranking import HybridRanking
from src.retrieval.semantic_ranking import SemanticRanking
from src.shared.defaults import RRF_C
from src.shared.models import (Bm25RankingInput, HybridRankingInput,
                               HybridRankingOutput, SemanticRankingInput)

DIMENSION: int = 384
RAW: str = "data/raw/vllm-0.10.1/"
VectorEntry = Tuple[str, Dict[str, NDArray[np.float32]]]

# Hand-built chunks. Lexicographic order of the ids: D < C < A < X < B.
CHUNK_A: str = RAW + "docs/serving/distributed_serving.md:0-1480"
CHUNK_B: str = RAW + "vllm/distributed/parallel_state.py:2000-3900"
CHUNK_C: str = RAW + "docs/getting_started/quickstart.md:0-1200"
CHUNK_D: str = RAW + "README.md:0-1900"
CHUNK_X: str = RAW + "vllm/config.py:0-1990"

# Tie chunks. CHUNK_Q < CHUNK_P.
CHUNK_P: str = RAW + "vllm/engine/llm_engine.py:0-1800"
CHUNK_Q: str = RAW + "docs/design/arch_overview.md:0-1700"


def rrf(place: int) -> float:
    """Return the contribution of one list for a 1-based place."""
    return 1.0 / (100 + place)


def file_of(chunk_id: str) -> str:
    """Return the file path part of a chunk id."""
    return chunk_id.rsplit(":", 1)[0]


def fake_content_hash(path: str) -> str:
    """Return a deterministic 64-character hexadecimal content hash."""
    return hashlib.sha256(path.encode("utf-8")).hexdigest()


def window(score: float) -> NDArray[np.float32]:
    """Return one 384-wide window whose dot product with the query is score."""
    row: NDArray[np.float32] = np.zeros(DIMENSION, dtype=np.float32)
    row[0] = score
    return row


def matrix(*scores: float) -> NDArray[np.float32]:
    """Return a float32 (windows, 384) matrix, one window per score."""
    rows: List[NDArray[np.float32]] = [window(score) for score in scores]
    return np.stack(rows).astype(np.float32)


def query_matrix() -> NDArray[np.float32]:
    """Return the single-window query matrix pointing at dimension 0."""
    return matrix(1.0)


def group_vectors(
    chunk_matrices: Dict[str, NDArray[np.float32]],
) -> Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]:
    """Group chunk matrices by file, in the storekeeper format."""
    grouped: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]] = {}
    chunk_id: str
    chunk_matrix: NDArray[np.float32]
    for chunk_id, chunk_matrix in chunk_matrices.items():
        path: str = file_of(chunk_id)
        if path not in grouped:
            grouped[path] = (fake_content_hash(path), {})
        grouped[path][1][chunk_id] = chunk_matrix
    return grouped


def tensor_fields(k: int) -> Dict[str, Any]:
    """Return the fields of a "tensor" query over five vLLM chunks.

    BM25 order (only chunks holding "tensor"): A, B, X.
    Semantic order: C (0.9), D (0.8), X (0.7), A (0.2), B (0.1).
    """
    lengths: Dict[str, int] = {
        CHUNK_A: 120, CHUNK_B: 120, CHUNK_C: 120, CHUNK_D: 120, CHUNK_X: 120,
    }
    tf: Dict[str, Dict[str, int]] = {
        "tensor": {CHUNK_A: 5, CHUNK_B: 3, CHUNK_X: 1},
        "quickstart": {CHUNK_C: 2, CHUNK_D: 1},
    }
    idf: Dict[str, float] = {"tensor": 1.6, "quickstart": 2.1}
    chunk_matrices: Dict[str, NDArray[np.float32]] = {
        CHUNK_A: matrix(0.2),
        CHUNK_B: matrix(0.1),
        CHUNK_C: matrix(0.9),
        CHUNK_D: matrix(0.8),
        CHUNK_X: matrix(0.7),
    }
    return {
        "query": ["tensor"],
        "query_vectors": query_matrix(),
        "tf": tf,
        "idf": idf,
        "lengths": lengths,
        "avgdl": 120.0,
        "vectors": group_vectors(chunk_matrices),
        "k": k,
    }


def tie_fields() -> Dict[str, Any]:
    """Return fields where P is BM25 first and Q is semantic first, k = 2."""
    tf: Dict[str, Dict[str, int]] = {"engine": {CHUNK_P: 4, CHUNK_Q: 2}}
    chunk_matrices: Dict[str, NDArray[np.float32]] = {
        CHUNK_P: matrix(0.5),
        CHUNK_Q: matrix(0.95),
    }
    return {
        "query": ["engine"],
        "query_vectors": query_matrix(),
        "tf": tf,
        "idf": {"engine": 1.2},
        "lengths": {CHUNK_P: 200, CHUNK_Q: 200},
        "avgdl": 200.0,
        "vectors": group_vectors(chunk_matrices),
        "k": 2,
    }


def corpus_fields(chunk_count: int, seed: int, k: int) -> Dict[str, Any]:
    """Return a deterministic vLLM-like corpus with multi-window chunks."""
    rng: np.random.Generator = np.random.default_rng(seed)
    query: List[str] = ["tensor", "parallel", "gpu", "worker"]
    vocabulary: List[str] = query + ["scheduler", "cache", "token", "lora"]
    chunk_ids: List[str] = []
    index: int
    for index in range(chunk_count):
        path: str = RAW + "vllm/worker/module_{:04d}.py".format(index // 4)
        start: int = (index % 4) * 1500
        chunk_ids.append("{}:{}-{}".format(path, start, start + 1500))
    lengths: Dict[str, int] = {
        chunk_id: int(rng.integers(40, 400)) for chunk_id in chunk_ids
    }
    tf: Dict[str, Dict[str, int]] = {}
    idf: Dict[str, float] = {}
    word: str
    for word in vocabulary:
        postings: Dict[str, int] = {}
        chunk_id: str
        for chunk_id in chunk_ids:
            if rng.random() < 0.3:
                postings[chunk_id] = int(rng.integers(1, 8))
        if postings:
            tf[word] = postings
            frequency: int = len(postings)
            idf[word] = math.log(
                (chunk_count - frequency + 0.5) / (frequency + 0.5) + 1.0
            )
    chunk_matrices: Dict[str, NDArray[np.float32]] = {}
    for chunk_id in chunk_ids:
        windows: int = int(rng.integers(1, 4))
        raw: NDArray[np.float32] = rng.standard_normal(
            (windows, DIMENSION)
        ).astype(np.float32)
        norms: NDArray[np.float32] = np.linalg.norm(
            raw, axis=1, keepdims=True
        ).astype(np.float32)
        chunk_matrices[chunk_id] = (raw / norms).astype(np.float32)
    query_raw: NDArray[np.float32] = rng.standard_normal(
        (2, DIMENSION)
    ).astype(np.float32)
    query_norms: NDArray[np.float32] = np.linalg.norm(
        query_raw, axis=1, keepdims=True
    ).astype(np.float32)
    total_length: int = sum(lengths.values())
    return {
        "query": query,
        "query_vectors": (query_raw / query_norms).astype(np.float32),
        "tf": tf,
        "idf": idf,
        "lengths": lengths,
        "avgdl": total_length / chunk_count,
        "vectors": group_vectors(chunk_matrices),
        "k": k,
    }


def fused_sort_key(pair: Tuple[str, float]) -> Tuple[float, str]:
    """Order pairs by fused score descending, then chunk id ascending."""
    return (-pair[1], pair[0])


def expected_fusion(fields: Dict[str, Any]) -> List[Tuple[str, float]]:
    """Fuse the real outputs of blocks 11 and 12 with RRF (c = 100)."""
    k: int = fields["k"]
    bm25_input: Any = Bm25RankingInput.model_validate({
        "query": fields["query"],
        "tf": fields["tf"],
        "idf": fields["idf"],
        "lengths": fields["lengths"],
        "avgdl": fields["avgdl"],
        "k": k,
    })
    semantic_input: Any = SemanticRankingInput.model_validate({
        "query": fields["query_vectors"],
        "vectors": fields["vectors"],
        "k": k,
    })
    bm25: List[Tuple[str, float]] = Bm25Ranking().rank(bm25_input).ranking
    semantic: List[Tuple[str, float]] = (
        SemanticRanking().rank(semantic_input).ranking
    )
    scores: Dict[str, float] = {}
    place: int
    chunk_id: str
    for place, (chunk_id, _) in enumerate(bm25[:k], start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + rrf(place)
    for place, (chunk_id, _) in enumerate(semantic[:k], start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + rrf(place)
    ordered: List[Tuple[str, float]] = sorted(
        scores.items(), key=fused_sort_key
    )
    return ordered[:k]


def run(fields: Dict[str, Any]) -> List[Tuple[str, float]]:
    """Validate the fields and return the hybrid ranking."""
    data: Any = HybridRankingInput.model_validate(fields)
    output: Any = HybridRanking().rank(data)
    return list(output.ranking)


def ids_of(ranking: List[Tuple[str, float]]) -> List[str]:
    """Return the chunk ids of a ranking, in order."""
    return [chunk_id for chunk_id, _ in ranking]


def assert_same_ranking(
    actual: List[Tuple[str, float]], expected: List[Tuple[str, float]]
) -> None:
    """Check same ids in the same order and the same fused scores."""
    assert ids_of(actual) == ids_of(expected)
    actual_scores: List[float] = [score for _, score in actual]
    expected_scores: List[float] = [score for _, score in expected]
    assert actual_scores == pytest.approx(expected_scores, rel=1e-12)


@pytest.fixture
def bm25_calls(monkeypatch: pytest.MonkeyPatch) -> List[Any]:
    """Record every input given to Bm25Ranking.rank, still calling it."""
    calls: List[Any] = []
    original: Callable[..., Any] = Bm25Ranking.rank

    def spy(self: Any, data: Any) -> Any:
        calls.append(data)
        return original(self, data)

    monkeypatch.setattr(Bm25Ranking, "rank", spy)
    return calls


@pytest.fixture
def semantic_calls(monkeypatch: pytest.MonkeyPatch) -> List[Any]:
    """Record every input given to SemanticRanking.rank, still calling it."""
    calls: List[Any] = []
    original: Callable[..., Any] = SemanticRanking.rank

    def spy(self: Any, data: Any) -> Any:
        calls.append(data)
        return original(self, data)

    monkeypatch.setattr(SemanticRanking, "rank", spy)
    return calls


# ---------------------------------------------------------------- MUST 1


def test_tensor_query_fused_scores_by_hand() -> None:
    """acceptance MUST 1: each score is the sum of 1 / (100 + place)."""
    expected: List[Tuple[str, float]] = [
        (CHUNK_A, rrf(1) + rrf(4)),
        (CHUNK_X, rrf(3) + rrf(3)),
        (CHUNK_B, rrf(2) + rrf(5)),
        (CHUNK_C, rrf(1)),
        (CHUNK_D, rrf(2)),
    ]
    assert_same_ranking(run(tensor_fields(5)), expected)


def test_first_place_counts_as_one() -> None:
    """acceptance MUST 1: first place gives exactly 1 / 101."""
    fields: Dict[str, Any] = tensor_fields(5)
    fields["vectors"] = {}
    ranking: List[Tuple[str, float]] = run(fields)
    assert ranking[0] == (CHUNK_A, 1.0 / 101)


@pytest.mark.parametrize("k", [1, 2, 3, 5, 12, 40])
def test_matches_rrf_of_blocks_11_and_12(k: int) -> None:
    """acceptance MUST 1; constraints 9; descriptions 2: RRF of both lists."""
    fields: Dict[str, Any] = corpus_fields(40, 7, k)
    assert_same_ranking(run(fields), expected_fusion(fields))


def test_candidates_are_only_first_k_of_each_list() -> None:
    """acceptance MUST 1: a chunk at place k + 1 in both lists never enters.

    With k = 2, X is third in both lists: 2 / 103 would beat 1 / 101.
    """
    ranking: List[Tuple[str, float]] = run(tensor_fields(2))
    assert CHUNK_X not in ids_of(ranking)


def test_returns_at_most_k_pairs() -> None:
    """acceptance MUST 1: the union of both lists is cut to k."""
    fields: Dict[str, Any] = corpus_fields(40, 11, 6)
    assert len(run(fields)) == 6


def test_k_one_returns_single_pair() -> None:
    """acceptance MUST 1: minimum k keeps one chunk of the two first places."""
    assert run(tensor_fields(1)) == [(CHUNK_C, 1.0 / 101)]


def test_k_above_chunk_count_returns_every_candidate() -> None:
    """acceptance MUST 1; outputs: SemanticRanking k above chunks gives all."""
    assert ids_of(run(tensor_fields(50))) == [
        CHUNK_A, CHUNK_X, CHUNK_B, CHUNK_C, CHUNK_D,
    ]


def test_ignores_bm25_score_scale() -> None:
    """acceptance MUST 1: BM25 scores are not used, only places."""
    fields: Dict[str, Any] = corpus_fields(40, 13, 8)
    baseline: List[Tuple[str, float]] = run(fields)
    scaled: Dict[str, Any] = dict(fields)
    scaled["idf"] = {
        word: value * 4.0 for word, value in fields["idf"].items()
    }
    assert run(scaled) == baseline


def test_ignores_cosine_score_scale() -> None:
    """acceptance MUST 1: cosine scores are not used, only places."""
    fields: Dict[str, Any] = corpus_fields(40, 17, 8)
    baseline: List[Tuple[str, float]] = run(fields)
    scaled_vectors: Dict[str, VectorEntry] = {}
    path: str
    entry: VectorEntry
    for path, entry in fields["vectors"].items():
        scaled_vectors[path] = (
            entry[0],
            {
                chunk_id: (chunk_matrix * np.float32(4.0)).astype(np.float32)
                for chunk_id, chunk_matrix in entry[1].items()
            },
        )
    scaled: Dict[str, Any] = dict(fields)
    scaled["vectors"] = scaled_vectors
    assert run(scaled) == baseline


def test_no_duplicate_chunk_ids() -> None:
    """acceptance MUST 1: a chunk in both lists appears once, summed."""
    fields: Dict[str, Any] = corpus_fields(40, 19, 20)
    chunk_ids: List[str] = ids_of(run(fields))
    assert len(chunk_ids) == len(set(chunk_ids))


def test_bm25_ranking_receives_input_k(bm25_calls: List[Any]) -> None:
    """acceptance MUST 1: each list is asked for k chunks, at most k enter."""
    run(tensor_fields(3))
    assert [call.k for call in bm25_calls] == [3]


def test_semantic_ranking_receives_input_k(semantic_calls: List[Any]) -> None:
    """acceptance MUST 1: each list is asked for k chunks, at most k enter."""
    run(tensor_fields(3))
    assert [call.k for call in semantic_calls] == [3]


def test_bm25_ranking_receives_query_data(bm25_calls: List[Any]) -> None:
    """outputs: HybridRanking.rank calls block 11 with the BM25 data as is."""
    fields: Dict[str, Any] = tensor_fields(3)
    run(fields)
    call: Any = bm25_calls[0]
    assert (call.query, call.tf, call.idf, call.lengths, call.avgdl) == (
        fields["query"], fields["tf"], fields["idf"], fields["lengths"],
        fields["avgdl"],
    )


def test_query_vectors_passed_as_is_to_semantic_ranking(
    semantic_calls: List[Any],
) -> None:
    """definition: query vectors (windows, 384) go as is to block 12."""
    fields: Dict[str, Any] = corpus_fields(12, 23, 4)
    run(fields)
    given: NDArray[np.float32] = semantic_calls[0].query
    assert given.dtype == np.float32 and given.shape == (2, DIMENSION)
    assert np.array_equal(given, fields["query_vectors"])


def test_long_chunk_ranked_by_best_window() -> None:
    """constraints 7: a long chunk scores by its best window, the last one."""
    long_chunk: str = RAW + "docs/models/supported_models.md:0-1990"
    short_chunk: str = RAW + "docs/models/generative_models.md:0-900"
    chunk_matrices: Dict[str, NDArray[np.float32]] = {
        long_chunk: matrix(0.1, 0.2, 0.95),
        short_chunk: matrix(0.9),
    }
    fields: Dict[str, Any] = {
        "query": ["supported"],
        "query_vectors": query_matrix(),
        "tf": {},
        "idf": {},
        "lengths": {long_chunk: 300, short_chunk: 150},
        "avgdl": 225.0,
        "vectors": group_vectors(chunk_matrices),
        "k": 2,
    }
    assert run(fields) == [(long_chunk, rrf(1)), (short_chunk, rrf(2))]


# ---------------------------------------------------------------- MUST 2


def test_ranking_sorted_by_score_descending() -> None:
    """acceptance MUST 2: scores go from highest to lowest."""
    ranking: List[Tuple[str, float]] = run(corpus_fields(40, 29, 25))
    scores: List[float] = [score for _, score in ranking]
    assert scores == sorted(scores, reverse=True)


def test_equal_scores_by_chunk_id_ascending() -> None:
    """acceptance MUST 2: BM25 first and semantic first tie, id decides.

    C (semantic first) has the smaller id than A (BM25 first).
    """
    ranking: List[Tuple[str, float]] = run(tensor_fields(2))
    assert ranking[0][1] == ranking[1][1]
    assert ids_of(ranking) == [CHUNK_C, CHUNK_A]


def test_swapped_places_tie_by_chunk_id() -> None:
    """acceptance MUST 2: P (1, 2) and Q (2, 1) tie; smaller id Q first."""
    ranking: List[Tuple[str, float]] = run(tie_fields())
    assert ranking[0][1] == ranking[1][1]
    assert ids_of(ranking) == [CHUNK_Q, CHUNK_P]


def test_semantic_only_tail_ordered_by_place() -> None:
    """acceptance MUST 2: with no BM25 match, semantic places keep order."""
    fields: Dict[str, Any] = tensor_fields(5)
    fields["query"] = ["pipeline"]
    assert ids_of(run(fields)) == [
        CHUNK_C, CHUNK_D, CHUNK_X, CHUNK_A, CHUNK_B,
    ]


# ---------------------------------------------------------------- MUST 3


def test_k_zero_returns_empty_list() -> None:
    """acceptance MUST 3: k = 0 gives an empty list."""
    assert run(tensor_fields(0)) == []


def test_k_zero_does_not_call_bm25_ranking(bm25_calls: List[Any]) -> None:
    """acceptance MUST 3: k = 0 never calls Bm25Ranking.rank."""
    run(tensor_fields(0))
    assert bm25_calls == []


def test_k_zero_does_not_call_semantic_ranking(
    semantic_calls: List[Any],
) -> None:
    """acceptance MUST 3: k = 0 never calls SemanticRanking.rank."""
    run(tensor_fields(0))
    assert semantic_calls == []


# ---------------------------------------------------------------- MUST 4


def test_input_accepts_single_window_matrices() -> None:
    """acceptance MUST 4: one row (the minimum) of float32 x 384 is valid."""
    data: Any = HybridRankingInput.model_validate(tensor_fields(3))
    assert data.query_vectors.shape == (1, DIMENSION)
    assert data.query_vectors.dtype == np.float32


def test_input_ignores_unknown_field() -> None:
    """outputs: HybridRankingInput ignores unknown fields."""
    fields: Dict[str, Any] = tensor_fields(3)
    fields["method"] = "hybrid"
    data: Any = HybridRankingInput.model_validate(fields)
    assert not hasattr(data, "method")


@pytest.mark.parametrize(
    "query_vectors",
    [
        np.zeros((1, DIMENSION), dtype=np.float64),
        np.zeros((1, DIMENSION), dtype=np.float16),
        np.zeros((0, DIMENSION), dtype=np.float32),
        np.zeros((1, DIMENSION - 1), dtype=np.float32),
        np.zeros((1, DIMENSION + 1), dtype=np.float32),
        np.zeros(DIMENSION, dtype=np.float32),
        np.zeros((1, 1, DIMENSION), dtype=np.float32),
        [[0.0] * DIMENSION],
    ],
    ids=[
        "float64", "float16", "zero_rows", "383_columns", "385_columns",
        "one_dimensional", "three_dimensional", "nested_list",
    ],
)
def test_input_rejects_bad_query_vectors(query_vectors: Any) -> None:
    """acceptance MUST 4: query_vectors not float32 (rows >= 1, 384)."""
    fields: Dict[str, Any] = tensor_fields(3)
    fields["query_vectors"] = query_vectors
    with pytest.raises(ValidationError):
        HybridRankingInput.model_validate(fields)


@pytest.mark.parametrize(
    "chunk_matrix",
    [
        np.zeros((2, DIMENSION), dtype=np.float64),
        np.zeros((0, DIMENSION), dtype=np.float32),
        np.zeros((2, DIMENSION - 1), dtype=np.float32),
        np.zeros(DIMENSION, dtype=np.float32),
        [[0.0] * DIMENSION],
    ],
    ids=[
        "float64", "zero_rows", "383_columns", "one_dimensional",
        "nested_list",
    ],
)
def test_input_rejects_bad_chunk_matrix(chunk_matrix: Any) -> None:
    """acceptance MUST 4: a chunk matrix not float32 (rows >= 1, 384)."""
    fields: Dict[str, Any] = tensor_fields(3)
    path: str = file_of(CHUNK_C)
    fields["vectors"][path][1][CHUNK_C] = chunk_matrix
    with pytest.raises(ValidationError):
        HybridRankingInput.model_validate(fields)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("query", "tensor parallel"),
        ("query", ("tensor",)),
        ("query", [b"tensor"]),
        ("k", "5"),
        ("k", 5.0),
        ("k", True),
        ("k", None),
        ("avgdl", "120.0"),
        ("tf", {"tensor": {CHUNK_A: 5.0}}),
        ("tf", {"tensor": {CHUNK_A: "5"}}),
        ("idf", {"tensor": "1.6"}),
        ("lengths", {CHUNK_A: 120.0}),
        ("lengths", {CHUNK_A: "120"}),
        ("vectors", {file_of(CHUNK_A): [
            fake_content_hash(file_of(CHUNK_A)), {CHUNK_A: matrix(0.2)},
        ]}),
        ("vectors", {file_of(CHUNK_A): (
            fake_content_hash(file_of(CHUNK_A)).encode("utf-8"),
            {CHUNK_A: matrix(0.2)},
        )}),
    ],
    ids=[
        "query_str", "query_tuple", "query_bytes_word", "k_str", "k_float",
        "k_bool", "k_none", "avgdl_str", "tf_float_count", "tf_str_count",
        "idf_str", "lengths_float", "lengths_str", "vectors_entry_list",
        "vectors_hash_bytes",
    ],
)
def test_input_rejects_wrong_type(field: str, value: Any) -> None:
    """acceptance MUST 4; constraints 5: a wrong type is never converted."""
    fields: Dict[str, Any] = tensor_fields(3)
    fields[field] = value
    with pytest.raises(ValidationError):
        HybridRankingInput.model_validate(fields)


@pytest.mark.parametrize(
    "missing",
    [
        "query", "query_vectors", "tf", "idf", "lengths", "avgdl", "vectors",
        "k",
    ],
)
def test_input_rejects_missing_field(missing: str) -> None:
    """acceptance MUST 4: every declared field is required."""
    fields: Dict[str, Any] = tensor_fields(3)
    del fields[missing]
    with pytest.raises(ValidationError):
        HybridRankingInput.model_validate(fields)


# ---------------------------------------------------------------- outputs


def test_rank_returns_hybrid_ranking_output() -> None:
    """outputs: HybridRanking.rank returns a HybridRankingOutput."""
    data: Any = HybridRankingInput.model_validate(tensor_fields(3))
    assert isinstance(HybridRanking().rank(data), HybridRankingOutput)


def test_ranking_is_list_of_id_score_pairs() -> None:
    """outputs: HybridRankingOutput.ranking is List[Tuple[str, float]]."""
    ranking: Any = HybridRanking().rank(
        HybridRankingInput.model_validate(corpus_fields(12, 31, 6))
    ).ranking
    assert isinstance(ranking, list)
    pair: Any
    for pair in ranking:
        assert isinstance(pair, tuple) and len(pair) == 2
        assert isinstance(pair[0], str) and isinstance(pair[1], float)


def test_rank_rejects_plain_dict_with_attribute_error() -> None:
    """outputs: a plain value without the model raises AttributeError."""
    plain: Any = tensor_fields(3)
    with pytest.raises(AttributeError):
        HybridRanking().rank(plain)


def test_rrf_c_is_100() -> None:
    """outputs: RRF_C: int = 100 in src/shared/defaults.py."""
    assert RRF_C == 100 and type(RRF_C) is int


def test_no_query_word_in_idf_ranks_semantic_only() -> None:
    """outputs: BM25 list empty (no query word in idf), semantic ranks."""
    fields: Dict[str, Any] = tensor_fields(3)
    fields["query"] = ["pipeline", "speculative"]
    assert run(fields) == [
        (CHUNK_C, rrf(1)), (CHUNK_D, rrf(2)), (CHUNK_X, rrf(3)),
    ]


def test_empty_query_ranks_semantic_only() -> None:
    """outputs: empty tokenized query (every word a stop word)."""
    fields: Dict[str, Any] = tensor_fields(2)
    fields["query"] = []
    assert run(fields) == [(CHUNK_C, rrf(1)), (CHUNK_D, rrf(2))]


def test_no_chunk_vectors_ranks_bm25_only() -> None:
    """outputs; constraints 11: lexical-only version, no embeddings yet."""
    fields: Dict[str, Any] = tensor_fields(5)
    fields["vectors"] = {}
    assert run(fields) == [
        (CHUNK_A, rrf(1)), (CHUNK_B, rrf(2)), (CHUNK_X, rrf(3)),
    ]


def test_file_without_chunks_ranks_bm25_only() -> None:
    """outputs: vectors holding a file with no chunk matrices."""
    fields: Dict[str, Any] = tensor_fields(3)
    empty_file: str = RAW + "docs/contributing/empty.md"
    fields["vectors"] = {empty_file: (fake_content_hash(empty_file), {})}
    assert ids_of(run(fields)) == [CHUNK_A, CHUNK_B, CHUNK_X]


def test_both_lists_empty_returns_empty_list() -> None:
    """outputs: no query word in idf and no chunk vectors."""
    fields: Dict[str, Any] = tensor_fields(5)
    fields["query"] = ["pipeline"]
    fields["vectors"] = {}
    assert run(fields) == []


def test_calls_each_ranking_once(
    bm25_calls: List[Any], semantic_calls: List[Any]
) -> None:
    """outputs: one rank call calls blocks 11 and 12 once each."""
    run(tensor_fields(4))
    assert (len(bm25_calls), len(semantic_calls)) == (1, 1)


# ---------------------------------------------------------------- MUST NOT 1


def test_rank_opens_no_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST NOT 1; prohibitions 3: no file read or written."""
    data: Any = HybridRankingInput.model_validate(corpus_fields(12, 37, 5))
    opened: List[Any] = []
    original_open: Callable[..., Any] = builtins.open
    original_os_open: Callable[..., Any] = os.open

    def recording_open(*args: Any, **kwargs: Any) -> Any:
        opened.append(args)
        return original_open(*args, **kwargs)

    def recording_os_open(*args: Any, **kwargs: Any) -> Any:
        opened.append(args)
        return original_os_open(*args, **kwargs)

    monkeypatch.setattr(builtins, "open", recording_open)
    monkeypatch.setattr(os, "open", recording_os_open)
    HybridRanking().rank(data)
    assert opened == []


def test_rank_emits_no_log_record(monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST NOT 1: the logs are never called."""
    data: Any = HybridRankingInput.model_validate(corpus_fields(12, 41, 5))
    records: List[logging.LogRecord] = []

    def recording_handle(
        self: logging.Logger, record: logging.LogRecord
    ) -> None:
        records.append(record)

    monkeypatch.setattr(logging.Logger, "handle", recording_handle)
    HybridRanking().rank(data)
    assert records == []


# ---------------------------------------------------------------- sequences


def test_repeated_calls_give_same_ranking() -> None:
    """outputs: the same input ranked twice gives the same result."""
    data: Any = HybridRankingInput.model_validate(corpus_fields(40, 43, 10))
    ranker: Any = HybridRanking()
    assert ranker.rank(data).ranking == ranker.rank(data).ranking


def test_instance_keeps_no_state_between_queries() -> None:
    """outputs: a reused instance ranks a second query like a new one."""
    first: Any = HybridRankingInput.model_validate(corpus_fields(40, 47, 10))
    second: Any = HybridRankingInput.model_validate(tensor_fields(5))
    reused: Any = HybridRanking()
    reused.rank(first)
    assert reused.rank(second).ranking == HybridRanking().rank(second).ranking


def test_rank_does_not_mutate_input() -> None:
    """outputs: the BM25 data and the vectors of the version stay intact."""
    fields: Dict[str, Any] = corpus_fields(20, 53, 6)
    data: Any = HybridRankingInput.model_validate(fields)
    before: Dict[str, Any] = copy.deepcopy(fields)
    HybridRanking().rank(data)
    assert (
        data.query, data.tf, data.idf, data.lengths, data.avgdl, data.k
    ) == (
        before["query"], before["tf"], before["idf"], before["lengths"],
        before["avgdl"], before["k"],
    )
    assert np.array_equal(data.query_vectors, before["query_vectors"])
    path: str
    entry: VectorEntry
    chunk_id: str
    chunk_matrix: NDArray[np.float32]
    for path, entry in before["vectors"].items():
        assert data.vectors[path][0] == entry[0]
        for chunk_id, chunk_matrix in entry[1].items():
            stored: NDArray[np.float32] = data.vectors[path][1][chunk_id]
            assert np.array_equal(stored, chunk_matrix)


# ---------------------------------------------------------------- volume


def test_large_version_matches_rrf_of_blocks_11_and_12() -> None:
    """acceptance MUST 1: thousands of vLLM chunks, k = 1000."""
    fields: Dict[str, Any] = corpus_fields(3000, 59, 1000)
    ranking: List[Tuple[str, float]] = run(fields)
    assert len(ranking) == 1000
    assert_same_ranking(ranking, expected_fusion(fields))


# ---------------------------------------------------------------- constraints


def test_rank_is_typed_and_documented() -> None:
    """constraints 2: type hints on rank and PEP 257 docstrings."""
    hints: Dict[str, Any] = typing.get_type_hints(HybridRanking.rank)
    assert hints == {
        "data": HybridRankingInput, "return": HybridRankingOutput,
    }
    assert inspect.getdoc(HybridRanking)
    assert inspect.getdoc(HybridRanking.rank)
