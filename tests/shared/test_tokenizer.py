"""Tests of src.shared.tokenizer (block 1, acceptance MUST 4)."""
from typing import FrozenSet, List

import pytest

from src.shared.defaults import MAX_CHUNK_SIZE
from src.shared.hashing import keywords_hash
from src.shared.models import (
    FindKeywordsInput,
    KeywordsHashInput,
    TokenizeInput,
)
from src.shared.tokenizer import find_keywords, tokenize

BASE_KEYWORDS = frozenset({"qwen", "minilm", "loras"})
STOPWORDS = (
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with"
).split()
NO_KEYWORDS: FrozenSet[str] = frozenset()


def words(text: str, keywords: FrozenSet[str] = NO_KEYWORDS) -> List[str]:
    """Return tokenize of the text with the given keyword list."""
    return tokenize(TokenizeInput(text=text, keywords=keywords))


def keywords_of(texts: List[str]) -> FrozenSet[str]:
    """Return find_keywords of the given knowledge base texts."""
    return find_keywords(FindKeywordsInput(texts=texts))


# --- tokenize: output, order and separators (MUST 4.1, 4.2) ---


def test_tokenize_returns_a_list_of_str() -> None:
    """outputs: tokenize returns List[str]."""
    result = words("Load the model weights")
    assert type(result) is list
    assert all(type(word) is str for word in result)
    assert result == ["load", "model", "weights"]


def test_tokenize_keeps_order_and_repetitions() -> None:
    """acceptance MUST 4.1: words in order, repetitions included."""
    assert words("cache block cache block cache") == [
        "cache", "block", "cache", "block", "cache"]


def test_query_tokens_match_the_same_words_inside_a_chunk() -> None:
    """acceptance MUST 4.1: the same tokenizer for chunks and queries."""
    chunk = ("## Prefix caching\n\nAutomatic prefix caching reuses the KV "
             "cache of shared prompts.")
    query = "AUTOMATIC prefix caching reuses the KV cache"
    chunk_words = words(chunk)
    query_words = words(query)
    assert query_words == ["automatic", "prefix", "caching", "reuses", "kv",
                           "cache"]
    starts = range(len(chunk_words) - len(query_words) + 1)
    assert any(chunk_words[i:i + len(query_words)] == query_words
               for i in starts)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("max_num_batched_tokens", ["max", "num", "batched", "tokens"]),
        ("__init__", ["init"]),
        ("gpu-memory-utilization=0.9", ["gpu", "memory", "utilization", "0",
                                        "9"]),
        ("vllm.engine.arg_utils", ["vllm", "engine", "arg", "utils"]),
        ("block_size:\t16\n\nswap_space: 4", ["block", "size", "16", "swap",
                                              "space", "4"]),
        ("fp8 int4 w8a8", ["fp8", "int4", "w8a8"]),
        ("--tensor-parallel-size 2", ["tensor", "parallel", "size", "2"]),
        ("https://docs.vllm.ai/en/latest", ["https", "docs", "vllm", "ai",
                                            "en", "latest"]),
        ("naïve café", ["naïve", "café"]),
    ],
)
def test_tokenize_words_are_runs_of_letters_and_digits(
    text: str, expected: List[str]
) -> None:
    """acceptance MUST 4.2: any other character separates, _ included."""
    assert words(text) == expected


# --- tokenize: capitals (MUST 4.3, 4.4) ---


@pytest.mark.parametrize(
    "text, expected",
    [
        ("getModelConfig", ["get", "model", "config"]),
        ("EngineArgs", ["engine", "args"]),
        ("Phi3Small", ["phi3", "small"]),
        ("HTTPServer", ["http", "server"]),
        ("CUDAGraphRunner", ["cuda", "graph", "runner"]),
        ("HTTPSConnection", ["https", "connection"]),
        ("parseJSON", ["parse", "json"]),
        ("GPUs", ["gpus"]),
        ("num_GPUs", ["num", "gpus"]),
        ("GPUsPerNode", ["gpus", "per", "node"]),
        ("URLs", ["urls"]),
        ("VLLM_USE_V1", ["vllm", "use", "v1"]),
        ("vLLM", ["v", "llm"]),
        ("PagedAttention", ["paged", "attention"]),
    ],
)
def test_tokenize_capital_rules(text: str, expected: List[str]) -> None:
    """acceptance MUST 4.3 and 4.4: capital cuts, acronyms, lowercase."""
    assert words(text) == expected


def test_tokenize_lowercases_everything() -> None:
    """acceptance MUST 4.4: everything is lowercased."""
    result = words("VLLM Scheduler KV CACHE")
    assert result == ["vllm", "scheduler", "kv", "cache"]


# --- tokenize: stopwords (MUST 4.5) ---


@pytest.mark.parametrize("stopword", STOPWORDS)
def test_tokenize_removes_each_lucene_stopword(stopword: str) -> None:
    """acceptance MUST 4.5: each of the 33 words is removed."""
    assert words("scheduler %s cache" % stopword) == ["scheduler", "cache"]


def test_tokenize_removes_stopwords_written_with_capitals() -> None:
    """acceptance MUST 4.4 and 4.5: removal after lowercasing."""
    assert words("The THE Is IS Of OF scheduler") == ["scheduler"]


def test_tokenize_text_of_only_stopwords_gives_an_empty_list() -> None:
    """acceptance MUST 4.5: a text with no other word gives []."""
    assert words(" ".join(STOPWORDS)) == []


def test_tokenize_keeps_common_words_outside_the_lucene_list() -> None:
    """acceptance MUST 4.5: only the 33 Lucene words are removed."""
    question = "What does the scheduler do when the KV cache is full"
    assert words(question) == ["what", "does", "scheduler", "do", "when",
                               "kv", "cache", "full"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("isinstance", ["isinstance"]),
        ("into_tensor", ["tensor"]),
        ("android notify theory", ["android", "notify", "theory"]),
        ("format_thenable", ["format", "thenable"]),
        ("isEnabled", ["enabled"]),
    ],
)
def test_tokenize_keeps_words_that_only_contain_a_stopword(
    text: str, expected: List[str]
) -> None:
    """acceptance MUST 4.5: only whole stopwords are removed."""
    assert words(text) == expected


@pytest.mark.parametrize(
    "text",
    ["", "   \n\t  ", "--- ### ``` ***", "_" * 2000, " " * 2000],
    ids=["empty", "whitespace", "markdown_marks", "underscores_2000",
         "spaces_2000"],
)
def test_tokenize_text_without_words_gives_an_empty_list(text: str) -> None:
    """outputs: empty list if no word is left."""
    assert words(text) == []


# --- tokenize: keywords (MUST 4.6) ---


def test_tokenize_keeps_a_keyword_whole() -> None:
    """acceptance MUST 4.6: a word of the keyword list stays whole."""
    keywords = frozenset({"pagedattention"})
    assert words("PagedAttention", keywords) == ["pagedattention"]


def test_tokenize_keyword_with_capitals_never_matches() -> None:
    """outputs: keywords must be lowercase, capitals never match."""
    keywords = frozenset({"PagedAttention"})
    assert words("PagedAttention", keywords) == ["paged", "attention"]


@pytest.mark.parametrize(
    "text, expected",
    [("MiniLM", ["minilm"]), ("LoRAs", ["loras"]), ("Qwen", ["qwen"])],
)
def test_tokenize_base_keywords_stay_whole_without_being_given(
    text: str, expected: List[str]
) -> None:
    """acceptance MUST 4.6; outputs: qwen, minilm, loras always whole."""
    assert words(text, NO_KEYWORDS) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Qwen3", ["qwen3"]),
        ("Qwen3ForCausalLM", ["qwen3", "causal", "lm"]),
        ("all-MiniLM-L6-v2", ["all", "minilm", "l6", "v2"]),
        ("MiniLMModel", ["minilm", "model"]),
        ("MiniLM2", ["minilm2"]),
        ("MiniLM2Model", ["minilm2", "model"]),
        ("LoRAs3", ["loras3"]),
        ("LoRA", ["lo", "ra"]),
    ],
)
def test_tokenize_base_keywords_inside_names_and_before_numbers(
    text: str, expected: List[str]
) -> None:
    """acceptance MUST 4.6: qwen, minilm, loras also followed by a number."""
    assert words(text, NO_KEYWORDS) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("PagedAttentionBackend", ["pagedattention", "backend"]),
        ("PagedAttention2", ["paged", "attention2"]),
    ],
)
def test_tokenize_given_keyword_inside_a_longer_name(
    text: str, expected: List[str]
) -> None:
    """acceptance MUST 4.6: whole inside a longer name, not before a digit."""
    assert words(text, frozenset({"pagedattention"})) == expected


def test_tokenize_keywords_do_not_leak_between_calls() -> None:
    """acceptance MUST 4.6: sequence, the keyword list is per call."""
    keywords = frozenset({"pagedattention"})
    assert words("PagedAttention", keywords) == ["pagedattention"]
    assert words("PagedAttention", NO_KEYWORDS) == ["paged", "attention"]
    assert words("PagedAttention", keywords) == ["pagedattention"]


# --- tokenize: real chunks, load and failures ---


def test_tokenize_python_chunk_of_the_vllm_corpus() -> None:
    """descriptions 1: BM25 tokens of a .py chunk."""
    chunk = (
        "class LLMEngine:\n"
        '    """An LLM engine that receives requests and generates '
        'texts."""\n\n'
        "    def __init__(self, vllm_config: VllmConfig) -> None:\n"
        "        self.model_config = vllm_config.model_config\n"
    )
    assert words(chunk) == [
        "class", "llm", "engine", "llm", "engine", "receives", "requests",
        "generates", "texts", "def", "init", "self", "vllm", "config",
        "vllm", "config", "none", "self", "model", "config", "vllm",
        "config", "model", "config",
    ]


def test_tokenize_markdown_chunk_of_the_vllm_corpus() -> None:
    """descriptions 1: BM25 tokens of a .md chunk."""
    chunk = ("## Installation\n\nRun `pip install vllm` to install the "
             "latest release.")
    assert words(chunk) == ["installation", "run", "pip", "install", "vllm",
                            "install", "latest", "release"]


def test_tokenize_a_chunk_of_the_maximum_size() -> None:
    """constraints: MAX_CHUNK_SIZE 2000, the longest chunk text."""
    unit = "def get_model_config(self) -> ModelConfig:\n"
    unit_words = ["def", "get", "model", "config", "self", "model", "config"]
    repeats = MAX_CHUNK_SIZE // len(unit)
    assert words(unit * repeats) == unit_words * repeats


def test_tokenize_the_worst_capital_word_of_a_chunk() -> None:
    """outputs: known limit, "aB" repeated up to 2000 characters."""
    assert words("aB" * 1000) == ["ba"] * 999 + ["b"]


def test_tokenize_repeated_calls_give_the_same_result() -> None:
    """acceptance MUST 4.1: deterministic for the same input."""
    text = "HTTPServer serves GPUs with PagedAttention"
    first = words(text)
    assert all(words(text) == first for _ in range(20))


@pytest.mark.parametrize(
    "text",
    ["\x00", "🚀 vLLM ⚡ fast", "多模态模型 Qwen2-VL", "​​",
     "x" * 2000, "A" * 2000, "ǅungla Ⅻ", "école"],
    ids=["nul", "emoji", "cjk", "zero_width", "long_word", "long_acronym",
         "titlecase", "combining_mark"],
)
def test_tokenize_does_not_fail_with_odd_valid_text(text: str) -> None:
    """outputs: does not fail with a valid input; prohibitions 5."""
    result = words(text, BASE_KEYWORDS)
    assert all(type(word) is str and word == word.lower()
               for word in result)


def test_tokenize_without_the_model_raises_attribute_error() -> None:
    """outputs: passing a text without its model raises AttributeError."""
    with pytest.raises(AttributeError):
        tokenize("PagedAttention")  # type: ignore[arg-type]


def test_tokenize_with_two_arguments_raises_type_error() -> None:
    """outputs: passing two arguments to tokenize raises TypeError."""
    with pytest.raises(TypeError):
        tokenize(  # type: ignore[call-arg]
            TokenizeInput(text="PagedAttention", keywords=NO_KEYWORDS),
            NO_KEYWORDS,
        )


# --- find_keywords (MUST 4.7) ---


def test_find_keywords_of_no_text_is_the_base_list() -> None:
    """acceptance MUST 4.7; outputs: find_keywords returns FrozenSet[str]."""
    result = keywords_of([])
    assert type(result) is frozenset
    assert result == BASE_KEYWORDS


def test_find_keywords_always_holds_the_base_keywords() -> None:
    """acceptance MUST 4.7: qwen, minilm and loras are always there."""
    result = keywords_of(["The scheduler frees blocks.", "import torch"])
    assert result == BASE_KEYWORDS


@pytest.mark.parametrize("splits, included", [(99, False), (100, True),
                                              (101, True)])
def test_find_keywords_threshold_of_100_splits(
    splits: int, included: bool
) -> None:
    """acceptance MUST 4.7: split 100 times or more, edge 99 and 100."""
    texts = ["vLLM is fast."] * splits + ["pip install vllm"]
    assert ("vllm" in keywords_of(texts)) is included


@pytest.mark.parametrize("first, second, included",
                         [(60, 40, True), (59, 40, False)])
def test_find_keywords_adds_all_spellings_of_a_word(
    first: int, second: int, included: bool
) -> None:
    """acceptance MUST 4.7: the splits of every spelling are added."""
    texts = (["PagedAttention kernel"] * first
             + ["pagedAttention kernel"] * second
             + ["see pagedattention docs"])
    assert ("pagedattention" in keywords_of(texts)) is included


def test_find_keywords_counts_occurrences_over_all_texts() -> None:
    """acceptance MUST 4.7: 100 splits inside a single text count."""
    texts = ["PagedAttention " * 100, "pagedattention"]
    assert "pagedattention" in keywords_of(texts)


def test_find_keywords_adds_splits_spread_over_several_texts() -> None:
    """acceptance MUST 4.7: 50 + 50 splits in different texts."""
    texts = ["PagedAttention " * 50, "PagedAttention " * 50,
             "pagedattention"]
    assert "pagedattention" in keywords_of(texts)


def test_find_keywords_needs_the_word_written_whole_in_lowercase() -> None:
    """acceptance MUST 4.7: frequent splits alone are not enough."""
    texts = ["PagedAttention backend"] * 150
    assert "pagedattention" not in keywords_of(texts)


def test_find_keywords_does_not_join_words_split_by_an_underscore() -> None:
    """acceptance MUST 4.2 and 4.7: paged_attention is not written whole."""
    texts = ["PagedAttention backend"] * 150 + ["paged_attention"]
    assert "pagedattention" not in keywords_of(texts)


def test_find_keywords_accepts_the_whole_word_before_an_underscore() -> None:
    """acceptance MUST 4.2 and 4.7: pagedattention_v2 is written whole."""
    texts = ["PagedAttention backend"] * 100 + ["pagedattention_v2"]
    assert "pagedattention" in keywords_of(texts)


def test_find_keywords_does_not_count_whole_lowercase_occurrences() -> None:
    """acceptance MUST 4.7: only occurrences that would be split count."""
    texts = ["PagedAttention backend"] * 99 + ["pagedattention"] * 5
    assert "pagedattention" not in keywords_of(texts)


def test_find_keywords_ignores_frequent_words_that_are_never_split() -> None:
    """acceptance MUST 4.7: only words that would be split are added."""
    texts = ["scheduler scheduler scheduler"] * 200
    assert keywords_of(texts) == BASE_KEYWORDS


def test_find_keywords_returns_lowercase_words() -> None:
    """outputs: find_keywords returns lowercase words."""
    texts = ["HTTPServer"] * 100 + ["httpserver"] + ["vLLM"] * 100 + ["vllm"]
    result = keywords_of(texts)
    assert {"httpserver", "vllm"} <= result
    assert all(word == word.lower() for word in result)


def test_find_keywords_calls_do_not_share_state() -> None:
    """acceptance MUST 4.7: sequence, a second call starts from zero."""
    assert "vllm" in keywords_of(["vLLM"] * 100 + ["vllm"])
    assert keywords_of(["vLLM"] * 50 + ["vllm"]) == BASE_KEYWORDS


def test_find_keywords_on_a_corpus_of_maximum_size_chunks() -> None:
    """constraints: MAX_CHUNK_SIZE 2000, a knowledge base of full chunks."""
    unit = ("vLLM uses PagedAttention; pip install vllm; "
            "see pagedattention docs.\n")
    chunk = unit * (MAX_CHUNK_SIZE // len(unit))
    result = keywords_of([chunk] * 300)
    assert result == BASE_KEYWORDS | {"vllm", "pagedattention"}


def test_find_keywords_output_keeps_words_whole_in_tokenize() -> None:
    """acceptance MUST 4.6 and 4.7: the flow of block 4 bm25 data miner."""
    texts = (["vLLM serves PagedAttention"] * 100
             + ["pip install vllm pagedattention"])
    keywords = keywords_of(texts)
    assert words("vLLM uses PagedAttention", keywords) == [
        "vllm", "uses", "pagedattention"]


def test_find_keywords_output_is_a_valid_keywords_hash_input() -> None:
    """acceptance MUST 4.7 and 5.2: the list feeds keywords_hash."""
    texts = ["vLLM"] * 100 + ["vllm"]
    first = keywords_hash(KeywordsHashInput(keywords=keywords_of(texts)))
    second = keywords_hash(KeywordsHashInput(keywords=keywords_of(texts)))
    assert first == second


@pytest.mark.parametrize(
    "texts",
    [[""], ["\x00"], ["🚀" * 500], ["多模态模型 Qwen2-VL"], ["aB" * 1000]],
    ids=["empty_text", "nul", "emoji", "cjk", "worst_word"],
)
def test_find_keywords_does_not_fail_with_odd_valid_texts(
    texts: List[str],
) -> None:
    """outputs: does not fail with a valid input; prohibitions 5."""
    assert BASE_KEYWORDS <= keywords_of(texts)


def test_find_keywords_without_the_model_raises_attribute_error() -> None:
    """outputs: passing a list without its model raises AttributeError."""
    with pytest.raises(AttributeError):
        find_keywords(["vLLM"])  # type: ignore[arg-type]
