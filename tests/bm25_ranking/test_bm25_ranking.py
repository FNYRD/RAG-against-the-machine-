"""Tests of block 11 bm25 ranking: Bm25Ranking.rank over Bm25RankingInput."""

import ast
import builtins
import copy
import inspect
import io
import logging
import math
import os
import random
import sys
import typing
from types import ModuleType
from typing import Any, Dict, List, NoReturn, Set, Tuple, TypeAlias

import pytest
from pydantic import BaseModel, ValidationError

from src.retrieval.bm25_ranking import Bm25Ranking
from src.shared.defaults import BM25_B, BM25_K1
from src.shared.models import Bm25RankingInput, Bm25RankingOutput

TfData: TypeAlias = Dict[str, Dict[str, int]]
IdfData: TypeAlias = Dict[str, float]
LengthData: TypeAlias = Dict[str, int]
Pair: TypeAlias = Tuple[str, float]

HAND_K1: float = 1.2
HAND_B: float = 0.75
TOLERANCE: float = 1e-9

FAQ_ID: str = "data/raw/vllm-0.10.1/docs/usage/faq.md:0-450"
PAGED_ID: str = "data/raw/vllm-0.10.1/docs/design/paged_attention.md:0-1200"
QUANT_ID: str = (
    "data/raw/vllm-0.10.1/docs/features/quantization/fp8.md:0-900"
)
ENGINE_ID: str = "data/raw/vllm-0.10.1/vllm/engine/llm_engine.py:0-1800"
README_ID: str = "data/raw/vllm-0.10.1/README.md:0-600"

DOMAIN_WORDS: List[str] = [
    "vllm", "paged", "attention", "kv", "cache", "scheduler", "sampler",
    "tensor", "parallel", "pipeline", "quantization", "fp8", "awq", "gptq",
    "lora", "qwen", "tokenizer", "engine", "worker", "executor", "cuda",
    "kernel", "block", "prefill", "decode", "speculative", "prefix",
    "openai", "server", "batch",
]


def term_score(idf: float, tf: int, length: int, avgdl: float) -> float:
    """Score of one word in one chunk, written by hand from acceptance MUST 2.

    Args:
        idf: Idf of the word.
        tf: Times the word appears in the chunk.
        length: Length of the chunk.
        avgdl: Average chunk length.

    Returns:
        The BM25 term with k1 = 1.2 and b = 0.75.
    """
    numerator: float = idf * tf * (HAND_K1 + 1.0)
    denominator: float = tf + HAND_K1 * (
        1.0 - HAND_B + HAND_B * length / avgdl
    )
    return numerator / denominator


def build_idf(tf: TfData, chunk_count: int) -> IdfData:
    """Idf of every word as an index would store it (always above 0).

    Args:
        tf: Word to (chunk id to count).
        chunk_count: Number of chunks of the index.

    Returns:
        Word to idf.
    """
    idf: IdfData = {}
    word: str
    for word in tf:
        frequency: int = len(tf[word])
        idf[word] = math.log(
            (chunk_count - frequency + 0.5) / (frequency + 0.5) + 1.0
        )
    return idf


def vllm_index() -> Tuple[TfData, IdfData, LengthData, float]:
    """Fresh BM25 data of five chunks of the vLLM corpus.

    Returns:
        tf, idf, lengths and avgdl.
    """
    tf: TfData = {
        "paged": {PAGED_ID: 4, FAQ_ID: 1},
        "attention": {PAGED_ID: 6, ENGINE_ID: 2, README_ID: 1},
        "kv": {PAGED_ID: 3, ENGINE_ID: 1},
        "cache": {PAGED_ID: 5, ENGINE_ID: 2, FAQ_ID: 1},
        "quantization": {QUANT_ID: 7, README_ID: 1},
        "fp8": {QUANT_ID: 5},
        "scheduler": {ENGINE_ID: 4},
        "vllm": {
            FAQ_ID: 3, README_ID: 4, ENGINE_ID: 1, QUANT_ID: 1, PAGED_ID: 1,
        },
    }
    lengths: LengthData = {
        FAQ_ID: 70, PAGED_ID: 190, QUANT_ID: 140, ENGINE_ID: 300,
        README_ID: 95,
    }
    avgdl: float = 795.0 / 5.0
    return tf, build_idf(tf, 5), lengths, avgdl


def make_input(
    query: List[str],
    tf: TfData,
    idf: IdfData,
    lengths: LengthData,
    avgdl: float,
    k: int,
) -> "Bm25RankingInput":
    """Build the input model of the block.

    Args:
        query: Tokenized query.
        tf: Word to (chunk id to count).
        idf: Word to idf.
        lengths: Chunk id to length.
        avgdl: Average chunk length.
        k: Maximum number of chunks.

    Returns:
        The Bm25RankingInput.
    """
    return Bm25RankingInput(
        query=query, tf=tf, idf=idf, lengths=lengths, avgdl=avgdl, k=k
    )


def vllm_input(query: List[str], k: int) -> "Bm25RankingInput":
    """Input over the five vLLM chunks.

    Args:
        query: Tokenized query.
        k: Maximum number of chunks.

    Returns:
        The Bm25RankingInput.
    """
    tf: TfData
    idf: IdfData
    lengths: LengthData
    avgdl: float
    tf, idf, lengths, avgdl = vllm_index()
    return make_input(query, tf, idf, lengths, avgdl, k)


def valid_fields() -> Dict[str, Any]:
    """Fields of a valid input over the vLLM chunks, to break one at a time.

    Returns:
        Field name to value.
    """
    tf: TfData
    idf: IdfData
    lengths: LengthData
    avgdl: float
    tf, idf, lengths, avgdl = vllm_index()
    return {
        "query": ["paged", "attention"], "tf": tf, "idf": idf,
        "lengths": lengths, "avgdl": avgdl, "k": 5,
    }


def ranked_ids(result: "Bm25RankingOutput") -> List[str]:
    """Chunk ids of a ranking, in its order.

    Args:
        result: Output of the block.

    Returns:
        The chunk ids.
    """
    ids: List[str] = []
    pair: Pair
    for pair in result.ranking:
        ids.append(pair[0])
    return ids


def reference_scores(
    query: List[str],
    tf: TfData,
    idf: IdfData,
    lengths: LengthData,
    avgdl: float,
) -> Dict[str, float]:
    """Score of every chunk holding a query word, from acceptance MUST 2.

    Args:
        query: Tokenized query.
        tf: Word to (chunk id to count).
        idf: Word to idf.
        lengths: Chunk id to length.
        avgdl: Average chunk length.

    Returns:
        Chunk id to score.
    """
    scores: Dict[str, float] = {}
    seen: Set[str] = set()
    word: str
    chunk_id: str
    for word in query:
        if word in seen or word not in idf:
            continue
        seen.add(word)
        for chunk_id in tf.get(word, {}):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + term_score(
                idf[word], tf[word][chunk_id], lengths[chunk_id], avgdl
            )
    return scores


def ranking_key(pair: Pair) -> Tuple[float, str]:
    """Order of acceptance MUST 3: score descending, chunk id ascending.

    Args:
        pair: (chunk id, score).

    Returns:
        The sort key.
    """
    return (-pair[1], pair[0])


def reference_ranking(scores: Dict[str, float], k: int) -> List[Pair]:
    """Top k of the reference scores in the order of acceptance MUST 3.

    Args:
        scores: Chunk id to score.
        k: Maximum number of chunks.

    Returns:
        The expected ranking.
    """
    pairs: List[Pair] = sorted(scores.items(), key=ranking_key)
    return pairs[:k]


def assert_same_ranking(actual: List[Pair], expected: List[Pair]) -> None:
    """Same ids in the same order and scores within the tolerance.

    Args:
        actual: Ranking of the block.
        expected: Reference ranking.
    """
    assert len(actual) == len(expected)
    index: int
    for index in range(len(expected)):
        assert actual[index][0] == expected[index][0]
        assert abs(actual[index][1] - expected[index][1]) < TOLERANCE


def assert_valid_top_k(
    actual: List[Pair], scores: Dict[str, float], k: int
) -> None:
    """Check a ranking against reference scores, robust to float near-ties.

    Args:
        actual: Ranking of the block.
        scores: Reference chunk id to score.
        k: Maximum number of chunks.
    """
    assert len(actual) == min(k, len(scores))
    returned: Set[str] = set()
    pair: Pair
    for pair in actual:
        assert pair[0] in scores
        assert pair[0] not in returned
        returned.add(pair[0])
        assert pair[1] > 0.0
        assert abs(pair[1] - scores[pair[0]]) < TOLERANCE
    index: int
    previous: Pair
    current: Pair
    for index in range(1, len(actual)):
        previous = actual[index - 1]
        current = actual[index]
        assert previous[1] > current[1] or (
            previous[1] == current[1] and previous[0] < current[0]
        )
    lowest: float
    chunk_id: str
    if actual and len(actual) < len(scores):
        lowest = actual[-1][1]
        for chunk_id in scores:
            if chunk_id not in returned:
                assert scores[chunk_id] <= lowest + TOLERANCE


def large_index(
    chunk_count: int,
) -> Tuple[TfData, IdfData, LengthData, float]:
    """Deterministic BM25 data of a corpus the size of a full vLLM index.

    Args:
        chunk_count: Number of chunks.

    Returns:
        tf, idf, lengths and avgdl.
    """
    generator: random.Random = random.Random(11)
    vocabulary: List[str] = []
    base: str
    suffix: int
    for base in DOMAIN_WORDS:
        for suffix in range(10):
            vocabulary.append(f"{base}{suffix}")
    tf: TfData = {}
    lengths: LengthData = {}
    number: int
    first: int
    chunk_id: str
    words: List[str]
    word: str
    for number in range(chunk_count):
        first = (number % 4) * 1500
        chunk_id = (
            "data/raw/vllm-0.10.1/vllm/model_executor/layers/"
            f"module_{number // 4:04d}.py:{first}-{first + 1500}"
        )
        lengths[chunk_id] = generator.randint(20, 400)
        words = generator.sample(vocabulary, generator.randint(3, 12))
        for word in words:
            tf.setdefault(word, {})[chunk_id] = generator.randint(1, 5)
    total: int = 0
    length: int
    for length in lengths.values():
        total += length
    return tf, build_idf(tf, chunk_count), lengths, total / chunk_count


def large_query() -> List[str]:
    """Tokenized query over the large corpus.

    It holds a repeated word and a word missing from the index.

    Returns:
        The query words.
    """
    return [
        "paged3", "attention7", "kv1", "cache5", "scheduler2", "kv1",
        "fp84", "eagle", "lora9",
    ]


# acceptance MUST 1 and outputs: Bm25Ranking.rank only takes the model


def test_rejects_plain_dict_instead_of_model() -> None:
    """acceptance MUST 1: a dict with the fields raises an error."""
    data: Any = valid_fields()
    with pytest.raises((AttributeError, TypeError)):
        Bm25Ranking().rank(data)


def test_rejects_tuple_instead_of_model() -> None:
    """acceptance MUST 1: a tuple with the fields raises an error."""
    data: Any = tuple(valid_fields().values())
    with pytest.raises((AttributeError, TypeError)):
        Bm25Ranking().rank(data)


def test_rejects_list_without_model_with_attribute_error() -> None:
    """outputs: Bm25Ranking.rank, a list passed without the model."""
    data: Any = ["paged", "attention", "kv", "cache"]
    with pytest.raises(AttributeError):
        Bm25Ranking().rank(data)


def test_rejects_query_given_as_single_string() -> None:
    """acceptance MUST 1: query not a list of str is not split."""
    fields: Dict[str, Any] = valid_fields()
    fields["query"] = "paged attention"
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_rejects_query_given_as_tuple() -> None:
    """acceptance MUST 1: a tuple of words is not converted to a list."""
    fields: Dict[str, Any] = valid_fields()
    fields["query"] = ("paged", "attention")
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_rejects_query_holding_bytes_word() -> None:
    """acceptance MUST 1: a bytes word in the query is not decoded."""
    fields: Dict[str, Any] = valid_fields()
    fields["query"] = ["paged", b"attention"]
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_rejects_query_holding_int() -> None:
    """acceptance MUST 1: a number in the query is not turned into str."""
    fields: Dict[str, Any] = valid_fields()
    fields["query"] = ["fp8", 8]
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_rejects_k_given_as_string() -> None:
    """acceptance MUST 1: k "5" (as a CLI would give it) is not converted."""
    fields: Dict[str, Any] = valid_fields()
    fields["k"] = "5"
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_rejects_k_given_as_float() -> None:
    """acceptance MUST 1: k 5.0 is not converted to an int."""
    fields: Dict[str, Any] = valid_fields()
    fields["k"] = 5.0
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_rejects_k_given_as_bool() -> None:
    """acceptance MUST 1: k True is not accepted as the int 1."""
    fields: Dict[str, Any] = valid_fields()
    fields["k"] = True
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_rejects_tf_count_given_as_string() -> None:
    """outputs: Bm25RankingInput, a tf count "4" is not converted."""
    fields: Dict[str, Any] = valid_fields()
    fields["tf"]["paged"][PAGED_ID] = "4"
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_rejects_tf_count_given_as_float() -> None:
    """outputs: Bm25RankingInput, a tf count 4.0 is not converted."""
    fields: Dict[str, Any] = valid_fields()
    fields["tf"]["paged"][PAGED_ID] = 4.0
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_rejects_chunk_length_given_as_float() -> None:
    """outputs: Bm25RankingInput, a chunk length 190.0 is not converted."""
    fields: Dict[str, Any] = valid_fields()
    fields["lengths"][PAGED_ID] = 190.0
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_rejects_avgdl_given_as_string() -> None:
    """outputs: Bm25RankingInput, avgdl "159.0" is not converted."""
    fields: Dict[str, Any] = valid_fields()
    fields["avgdl"] = "159.0"
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_rejects_idf_given_as_string() -> None:
    """outputs: Bm25RankingInput, an idf "0.69" is not converted."""
    fields: Dict[str, Any] = valid_fields()
    fields["idf"]["paged"] = "0.69"
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_rejects_missing_avgdl() -> None:
    """outputs: Bm25RankingInput, an incomplete input is rejected."""
    fields: Dict[str, Any] = valid_fields()
    del fields["avgdl"]
    with pytest.raises(ValidationError):
        Bm25RankingInput(**fields)


def test_ignores_unknown_field() -> None:
    """outputs: Bm25RankingInput, unknown fields are ignored."""
    fields: Dict[str, Any] = valid_fields()
    fields["query"] = ["fp8"]
    fields["method"] = "lexical"
    data: Bm25RankingInput = Bm25RankingInput(**fields)
    result: Bm25RankingOutput = Bm25Ranking().rank(data)
    assert ranked_ids(result) == [QUANT_ID]


# outputs: shape of what rank returns


def test_returns_output_model_with_list_of_id_score_pairs() -> None:
    """outputs: Bm25Ranking.rank returns Bm25RankingOutput of (str, float)."""
    result: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["paged", "attention", "kv", "cache"], 5)
    )
    assert isinstance(result, Bm25RankingOutput)
    assert isinstance(result.ranking, list)
    assert len(result.ranking) > 0
    pair: Pair
    for pair in result.ranking:
        assert isinstance(pair, tuple)
        assert len(pair) == 2
        assert isinstance(pair[0], str)
        assert isinstance(pair[1], float)


def test_output_is_named_tuple_with_only_ranking_field() -> None:
    """outputs: Bm25RankingOutput is a NamedTuple holding ranking."""
    assert issubclass(Bm25RankingOutput, tuple)
    assert Bm25RankingOutput._fields == ("ranking",)


def test_empty_result_is_still_output_model() -> None:
    """outputs: Bm25Ranking.rank, the empty list comes inside the output."""
    result: Bm25RankingOutput = Bm25Ranking().rank(vllm_input([], 5))
    assert isinstance(result, Bm25RankingOutput)
    assert result.ranking == []


def test_constants_are_bm25_defaults() -> None:
    """outputs: BM25_K1 = 1.2 and BM25_B = 0.75 in src/shared/defaults.py."""
    assert BM25_K1 == 1.2
    assert BM25_B == 0.75


# acceptance MUST 2: the score


def test_single_word_score_matches_hand_value() -> None:
    """acceptance MUST 2: chunk at avgdl, 2*3*2.2 / (3 + 1.2) = 22/7."""
    data: Bm25RankingInput = make_input(
        ["scheduler"], {"scheduler": {ENGINE_ID: 3}}, {"scheduler": 2.0},
        {ENGINE_ID: 100}, 100.0, 5,
    )
    result: Bm25RankingOutput = Bm25Ranking().rank(data)
    assert ranked_ids(result) == [ENGINE_ID]
    assert abs(result.ranking[0][1] - 22.0 / 7.0) < TOLERANCE


def test_short_chunk_score_matches_hand_value() -> None:
    """acceptance MUST 2: 1.5*2*2.2 / (2 + 1.2*(0.25 + 0.75*50/200))."""
    data: Bm25RankingInput = make_input(
        ["fp8"], {"fp8": {QUANT_ID: 2}}, {"fp8": 1.5},
        {QUANT_ID: 50}, 200.0, 5,
    )
    result: Bm25RankingOutput = Bm25Ranking().rank(data)
    assert abs(result.ranking[0][1] - 264.0 / 101.0) < TOLERANCE


def test_one_token_chunk_matches_hand_value() -> None:
    """acceptance MUST 2, edge minimum length 1: 6.6*159 / 207.6."""
    data: Bm25RankingInput = make_input(
        ["qwen"], {"qwen": {FAQ_ID: 1}}, {"qwen": 3.0},
        {FAQ_ID: 1}, 159.0, 5,
    )
    result: Bm25RankingOutput = Bm25Ranking().rank(data)
    assert abs(result.ranking[0][1] - 6.6 * 159.0 / 207.6) < TOLERANCE


def test_longest_chunk_matches_hand_value() -> None:
    """acceptance MUST 2, edge length 2000 vs avgdl 50: 23.76/48.3."""
    data: Bm25RankingInput = make_input(
        ["vllm"], {"vllm": {README_ID: 12}}, {"vllm": 0.9},
        {README_ID: 2000}, 50.0, 5,
    )
    result: Bm25RankingOutput = Bm25Ranking().rank(data)
    assert abs(result.ranking[0][1] - 396.0 / 805.0) < TOLERANCE


def test_two_words_score_is_sum_of_their_terms() -> None:
    """acceptance MUST 2: the score sums the terms of the query words."""
    tf: TfData
    idf: IdfData
    lengths: LengthData
    avgdl: float
    tf, idf, lengths, avgdl = vllm_index()
    expected: float = term_score(
        idf["kv"], 3, lengths[PAGED_ID], avgdl
    ) + term_score(idf["cache"], 5, lengths[PAGED_ID], avgdl)
    result: Bm25RankingOutput = Bm25Ranking().rank(
        make_input(["kv", "cache"], tf, idf, lengths, avgdl, 1)
    )
    assert ranked_ids(result) == [PAGED_ID]
    assert abs(result.ranking[0][1] - expected) < TOLERANCE


def test_repeated_query_word_counts_once() -> None:
    """acceptance MUST 2: "cache cache cache" scores as "cache"."""
    once: Bm25RankingOutput = Bm25Ranking().rank(vllm_input(["cache"], 5))
    thrice: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["cache", "cache", "cache"], 5)
    )
    assert_same_ranking(thrice.ranking, once.ranking)


def test_word_missing_from_idf_adds_zero() -> None:
    """acceptance MUST 2: an unindexed word changes no score."""
    known: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["kv", "cache"], 5)
    )
    with_unknown: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["kv", "speculative", "cache", "eagle"], 5)
    )
    assert_same_ranking(with_unknown.ranking, known.ranking)


def test_query_word_absent_from_chunk_adds_zero() -> None:
    """definition: a query word missing from the chunk adds 0."""
    tf: TfData
    idf: IdfData
    lengths: LengthData
    avgdl: float
    tf, idf, lengths, avgdl = vllm_index()
    result: Bm25RankingOutput = Bm25Ranking().rank(
        make_input(["fp8", "scheduler"], tf, idf, lengths, avgdl, 5)
    )
    scores: Dict[str, float] = dict(result.ranking)
    expected: float = term_score(idf["fp8"], 5, lengths[QUANT_ID], avgdl)
    assert abs(scores[QUANT_ID] - expected) < TOLERANCE


def test_longer_chunk_scores_lower_with_same_count() -> None:
    """acceptance MUST 2: the tf part is normalized by the chunk length."""
    data: Bm25RankingInput = make_input(
        ["prefill"], {"prefill": {FAQ_ID: 2, ENGINE_ID: 2}},
        {"prefill": 1.2}, {FAQ_ID: 60, ENGINE_ID: 600}, 150.0, 5,
    )
    result: Bm25RankingOutput = Bm25Ranking().rank(data)
    assert ranked_ids(result) == [FAQ_ID, ENGINE_ID]
    assert result.ranking[0][1] > result.ranking[1][1]


def test_rarer_word_weighs_more() -> None:
    """definition: idf makes rare words weigh more on equal chunks."""
    data: Bm25RankingInput = make_input(
        ["awq", "vllm"], {"awq": {QUANT_ID: 2}, "vllm": {README_ID: 2}},
        {"awq": 2.5, "vllm": 0.2}, {QUANT_ID: 100, README_ID: 100}, 100.0, 5,
    )
    result: Bm25RankingOutput = Bm25Ranking().rank(data)
    assert ranked_ids(result) == [QUANT_ID, README_ID]


def test_count_saturates_below_idf_times_k1_plus_one() -> None:
    """acceptance MUST 2: tf saturated with k1, a huge count stays bounded."""
    data: Bm25RankingInput = make_input(
        ["kernel"], {"kernel": {ENGINE_ID: 1000}}, {"kernel": 2.0},
        {ENGINE_ID: 1200}, 159.0, 5,
    )
    result: Bm25RankingOutput = Bm25Ranking().rank(data)
    assert result.ranking[0][1] < 2.0 * (HAND_K1 + 1.0)
    assert abs(
        result.ranking[0][1] - term_score(2.0, 1000, 1200, 159.0)
    ) < TOLERANCE


def test_full_corpus_scores_match_reference() -> None:
    """acceptance MUST 2 and 3: every chunk of the vLLM corpus scored right."""
    tf: TfData
    idf: IdfData
    lengths: LengthData
    avgdl: float
    tf, idf, lengths, avgdl = vllm_index()
    query: List[str] = [
        "vllm", "paged", "attention", "kv", "cache", "quantization", "fp8",
        "scheduler",
    ]
    result: Bm25RankingOutput = Bm25Ranking().rank(
        make_input(query, tf, idf, lengths, avgdl, 5)
    )
    expected: List[Pair] = reference_ranking(
        reference_scores(query, tf, idf, lengths, avgdl), 5
    )
    assert_same_ranking(result.ranking, expected)


def test_query_word_order_does_not_change_ranking() -> None:
    """acceptance MUST 2: the score is a sum over the distinct words."""
    forward: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["paged", "attention", "kv", "cache"], 5)
    )
    backward: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["cache", "kv", "attention", "paged"], 5)
    )
    assert_same_ranking(backward.ranking, forward.ranking)


def test_does_not_tokenize_query_words() -> None:
    """definition: it does not tokenize, "PagedAttention" is not lowercased."""
    data: Bm25RankingInput = make_input(
        ["PagedAttention"], {"pagedattention": {PAGED_ID: 2}},
        {"pagedattention": 1.8}, {PAGED_ID: 190}, 159.0, 5,
    )
    result: Bm25RankingOutput = Bm25Ranking().rank(data)
    assert result.ranking == []


# acceptance MUST 3: which chunks, how many and in which order


def test_excludes_chunks_without_query_word() -> None:
    """acceptance MUST 3: only chunks holding a query word, even with k 5."""
    result: Bm25RankingOutput = Bm25Ranking().rank(vllm_input(["fp8"], 5))
    assert ranked_ids(result) == [QUANT_ID]


def test_returns_at_most_k_best_chunks() -> None:
    """acceptance MUST 3: "vllm" is in the 5 chunks, k 2 keeps the best 2."""
    tf: TfData
    idf: IdfData
    lengths: LengthData
    avgdl: float
    tf, idf, lengths, avgdl = vllm_index()
    result: Bm25RankingOutput = Bm25Ranking().rank(
        make_input(["vllm"], tf, idf, lengths, avgdl, 2)
    )
    expected: List[Pair] = reference_ranking(
        reference_scores(["vllm"], tf, idf, lengths, avgdl), 2
    )
    assert_same_ranking(result.ranking, expected)


def test_returns_fewer_than_k_when_few_chunks_match() -> None:
    """definition: fewer than k when few chunks hold a query word."""
    result: Bm25RankingOutput = Bm25Ranking().rank(vllm_input(["kv"], 10))
    assert len(result.ranking) == 2


def test_returns_all_matching_when_k_equals_match_count() -> None:
    """acceptance MUST 3, edge k equal to the matching chunks."""
    result: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["attention"], 3)
    )
    assert len(result.ranking) == 3


def test_returns_single_best_chunk_when_k_is_one() -> None:
    """acceptance MUST 3, edge k 1: only the highest score."""
    result: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["paged", "attention", "kv", "cache"], 1)
    )
    assert ranked_ids(result) == [PAGED_ID]


def test_sorts_by_score_from_highest_to_lowest() -> None:
    """acceptance MUST 3: each score is not above the previous one."""
    result: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["vllm", "cache", "attention"], 5)
    )
    assert len(result.ranking) == 5
    index: int
    for index in range(1, len(result.ranking)):
        assert result.ranking[index - 1][1] >= result.ranking[index][1]


def test_breaks_ties_by_chunk_id_ascending() -> None:
    """acceptance MUST 3: equal scores by chunk id, not by tf order."""
    tf: TfData = {"lora": {README_ID: 2, ENGINE_ID: 2, FAQ_ID: 2}}
    lengths: LengthData = {README_ID: 120, ENGINE_ID: 120, FAQ_ID: 120}
    result: Bm25RankingOutput = Bm25Ranking().rank(
        make_input(["lora"], tf, {"lora": 1.1}, lengths, 120.0, 5)
    )
    assert ranked_ids(result) == sorted([README_ID, ENGINE_ID, FAQ_ID])


def test_tie_order_is_text_order_of_ids() -> None:
    """acceptance MUST 3: id ascending, "md:1000-1450" before "md:450-900"."""
    late_id: str = "data/raw/vllm-0.10.1/docs/usage/faq.md:450-900"
    early_id: str = "data/raw/vllm-0.10.1/docs/usage/faq.md:1000-1450"
    tf: TfData = {"openai": {late_id: 1, early_id: 1}}
    lengths: LengthData = {late_id: 80, early_id: 80}
    result: Bm25RankingOutput = Bm25Ranking().rank(
        make_input(["openai"], tf, {"openai": 1.4}, lengths, 80.0, 5)
    )
    assert ranked_ids(result) == [early_id, late_id]


def test_tie_cut_at_k_keeps_smallest_ids() -> None:
    """acceptance MUST 3: three tied chunks and k 2 keep the two first ids."""
    tf: TfData = {"lora": {README_ID: 2, ENGINE_ID: 2, FAQ_ID: 2}}
    lengths: LengthData = {README_ID: 120, ENGINE_ID: 120, FAQ_ID: 120}
    result: Bm25RankingOutput = Bm25Ranking().rank(
        make_input(["lora"], tf, {"lora": 1.1}, lengths, 120.0, 2)
    )
    expected: List[str] = sorted([README_ID, ENGINE_ID, FAQ_ID])[:2]
    assert ranked_ids(result) == expected


def test_higher_score_beats_smaller_id() -> None:
    """acceptance MUST 3: the score orders before the chunk id."""
    tf: TfData = {"gptq": {README_ID: 1, ENGINE_ID: 6}}
    lengths: LengthData = {README_ID: 100, ENGINE_ID: 100}
    result: Bm25RankingOutput = Bm25Ranking().rank(
        make_input(["gptq"], tf, {"gptq": 1.0}, lengths, 100.0, 5)
    )
    assert ranked_ids(result) == [ENGINE_ID, README_ID]


def test_same_input_twice_gives_same_list() -> None:
    """acceptance MUST 3: two calls with the same input, same list."""
    data: Bm25RankingInput = vllm_input(["vllm", "attention", "cache"], 4)
    first: Bm25RankingOutput = Bm25Ranking().rank(data)
    second: Bm25RankingOutput = Bm25Ranking().rank(data)
    assert first == second


def test_reused_instance_keeps_no_state_between_calls() -> None:
    """acceptance MUST 3, sequence: a previous query leaks into no score."""
    ranker: Bm25Ranking = Bm25Ranking()
    ranker.rank(vllm_input(["paged", "attention", "kv", "cache"], 5))
    reused: Bm25RankingOutput = ranker.rank(
        vllm_input(["quantization", "fp8"], 5)
    )
    fresh: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["quantization", "fp8"], 5)
    )
    assert reused == fresh


# acceptance MUST 4: empty list cases


def test_k_zero_returns_empty_list() -> None:
    """acceptance MUST 4: k 0 with matching chunks gives an empty list."""
    result: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["paged", "attention"], 0)
    )
    assert result.ranking == []


def test_empty_query_returns_empty_list() -> None:
    """acceptance MUST 4: a query left empty by the tokenizer."""
    result: Bm25RankingOutput = Bm25Ranking().rank(vllm_input([], 5))
    assert result.ranking == []


def test_query_without_indexed_words_returns_empty_list() -> None:
    """acceptance MUST 4: no query word is in idf."""
    result: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["eagle", "medusa", "eagle"], 5)
    )
    assert result.ranking == []


def test_k_zero_and_empty_query_return_empty_list() -> None:
    """acceptance MUST 4, combination of both limits at once."""
    result: Bm25RankingOutput = Bm25Ranking().rank(vllm_input([], 0))
    assert result.ranking == []


def test_empty_index_returns_empty_list() -> None:
    """acceptance MUST 4: index with no chunk (avgdl 0.0), nothing in idf."""
    result: Bm25RankingOutput = Bm25Ranking().rank(
        make_input(["vllm", "cache"], {}, {}, {}, 0.0, 5)
    )
    assert result.ranking == []


# acceptance MUST NOT 1 and 2


def test_never_returns_zero_score() -> None:
    """acceptance MUST NOT 1: no pair with score 0.

    Chunks without any query word stay out of the list.
    """
    result: Bm25RankingOutput = Bm25Ranking().rank(
        vllm_input(["scheduler", "fp8", "eagle"], 5)
    )
    assert len(result.ranking) == 2
    pair: Pair
    for pair in result.ranking:
        assert pair[1] > 0.0


def test_does_not_change_received_data() -> None:
    """acceptance MUST NOT 2: tf, idf, lengths and query stay equal."""
    data: Bm25RankingInput = vllm_input(
        ["cache", "kv", "cache", "eagle", "paged"], 3
    )
    query_before: List[str] = copy.deepcopy(data.query)
    tf_before: TfData = copy.deepcopy(data.tf)
    idf_before: IdfData = copy.deepcopy(data.idf)
    lengths_before: LengthData = copy.deepcopy(data.lengths)
    Bm25Ranking().rank(data)
    assert data.query == query_before
    assert data.tf == tf_before
    assert data.idf == idf_before
    assert data.lengths == lengths_before
    assert data.k == 3


# acceptance MUST NOT 3: no file, log or output, no other block


def test_writes_nothing_to_stdout_or_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """acceptance MUST NOT 3: nothing printed on stdout or stderr."""
    Bm25Ranking().rank(vllm_input(["paged", "attention"], 5))
    Bm25Ranking().rank(vllm_input(["eagle"], 5))
    out: str
    err: str
    out, err = capsys.readouterr()
    assert out == ""
    assert err == ""


def test_emits_no_log_record(caplog: pytest.LogCaptureFixture) -> None:
    """acceptance MUST NOT 3: no log, also when nothing matches."""
    caplog.set_level(logging.DEBUG)
    Bm25Ranking().rank(vllm_input(["paged", "attention"], 5))
    Bm25Ranking().rank(vllm_input(["eagle"], 5))
    assert caplog.records == []


def forbidden_open(*args: Any, **kwargs: Any) -> NoReturn:
    """Double of open that fails if the block touches a file.

    Args:
        *args: Ignored.
        **kwargs: Ignored.

    Raises:
        AssertionError: Always.
    """
    raise AssertionError("bm25 ranking opened a file")


def test_opens_no_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST NOT 3 and prohibitions 3: reads or writes no file."""
    data: Bm25RankingInput = vllm_input(["paged", "attention", "kv"], 5)
    result: Bm25RankingOutput
    patch: pytest.MonkeyPatch
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", forbidden_open)
        patch.setattr(io, "open", forbidden_open)
        patch.setattr(os, "open", forbidden_open)
        result = Bm25Ranking().rank(data)
    assert len(result.ranking) == 4


def imported_project_names(module: ModuleType) -> List[str]:
    """Full src.* names imported by a module, relative imports resolved.

    Args:
        module: The module to inspect.

    Returns:
        Every imported module and imported name under src.
    """
    tree: ast.Module = ast.parse(inspect.getsource(module))
    package: str = module.__package__ or ""
    names: List[str] = []
    node: ast.AST
    alias: ast.alias
    base: str
    parts: List[str]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level > 0:
                parts = package.split(".")[: len(package.split("."))
                                           - (node.level - 1)]
                if base:
                    parts.append(base)
                base = ".".join(parts)
            names.append(base)
            for alias in node.names:
                names.append(f"{base}.{alias.name}")
    project: List[str] = []
    name: str
    for name in names:
        if name == "src" or name.startswith("src."):
            project.append(name)
    return project


def test_imports_only_shared_block_without_tokenizer() -> None:
    """acceptance MUST NOT 3: only block 1 shared is imported.

    No tokenizer, storekeeper, logs or any other block.
    """
    module: ModuleType = sys.modules[Bm25Ranking.__module__]
    name: str
    parts: List[str]
    for name in imported_project_names(module):
        parts = name.split(".")
        if len(parts) == 1:
            continue
        assert parts[1] == "shared", name
        assert "tokenizer" not in parts, name


# constraints 2 and 5


def test_rank_signature_is_typed_with_the_models() -> None:
    """constraints 2: rank and the output carry the type hints of outputs."""
    hints: Dict[str, Any] = typing.get_type_hints(Bm25Ranking.rank)
    assert hints["data"] is Bm25RankingInput
    assert hints["return"] is Bm25RankingOutput
    ranking_hint: Any = typing.get_type_hints(Bm25RankingOutput)["ranking"]
    assert typing.get_origin(ranking_hint) is list
    pair_hint: Any = typing.get_args(ranking_hint)[0]
    assert typing.get_origin(pair_hint) is tuple
    assert typing.get_args(pair_hint) == (str, float)


def test_input_is_pydantic_model() -> None:
    """constraints 5: the data exchanged between stages is a pydantic model."""
    assert issubclass(Bm25RankingInput, BaseModel)


# descriptions 1 and volume


def test_paged_attention_question_ranks_design_doc_first() -> None:
    """descriptions 1: a tokenized vLLM question retrieves its chunk first."""
    query: List[str] = [
        "how", "does", "vllm", "manage", "kv", "cache", "paged", "attention",
    ]
    result: Bm25RankingOutput = Bm25Ranking().rank(vllm_input(query, 5))
    assert ranked_ids(result)[0] == PAGED_ID


def test_large_corpus_top_k_matches_reference() -> None:
    """acceptance MUST 2 and 3, volume: 5000 chunks, k 10."""
    tf: TfData
    idf: IdfData
    lengths: LengthData
    avgdl: float
    tf, idf, lengths, avgdl = large_index(5000)
    query: List[str] = large_query()
    result: Bm25RankingOutput = Bm25Ranking().rank(
        make_input(query, tf, idf, lengths, avgdl, 10)
    )
    assert_valid_top_k(
        result.ranking, reference_scores(query, tf, idf, lengths, avgdl), 10
    )


def test_large_corpus_with_k_above_matches_returns_every_match() -> None:
    """acceptance MUST 3 and MUST NOT 1, volume: k 5000 over 5000 chunks."""
    tf: TfData
    idf: IdfData
    lengths: LengthData
    avgdl: float
    tf, idf, lengths, avgdl = large_index(5000)
    query: List[str] = large_query()
    result: Bm25RankingOutput = Bm25Ranking().rank(
        make_input(query, tf, idf, lengths, avgdl, 5000)
    )
    assert_valid_top_k(
        result.ranking, reference_scores(query, tf, idf, lengths, avgdl), 5000
    )
