"""Tests of block 5: Bm25DataMiner.get_stats, its input and output models.

Every expected value is computed apart from the block: headers are cleaned
by hand in each case (labels and CMake operators written out), tokens come
from tokenize of block 1, counts from collections.Counter and idf from
math.log with the formula of acceptance MUST 4.
"""

import builtins
import copy
import io
import logging
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import (
    Any, Callable, Dict, FrozenSet, List, NamedTuple, Optional,
)

import pytest
from pydantic import ValidationError

from src.indexing.bm25_data_miner import (CMAKE_OPERATORS, HEADER_LABELS,
                                          Bm25DataMiner)
from src.shared.models import (Bm25DataMinerInput, Bm25DataMinerOutput,
                               Chunk, FindKeywordsInput, MinimalSource,
                               TokenizeInput)
from src.shared.tokenizer import find_keywords, tokenize


RAW: str = "data/raw/vllm-0.10.1"
TOLERANCE: float = 1e-9


class ChunkCase(NamedTuple):
    """A chunk and its header cleaned by hand (None when it has none)."""

    chunk: "Chunk"
    cleaned_header: Optional[str]


class ExpectedStats(NamedTuple):
    """Statistics computed by the tests, apart from the block."""

    tf: Dict[str, Dict[str, int]]
    idf: Dict[str, float]
    lengths: Dict[str, int]
    avgdl: float
    keywords: FrozenSet[str]


def make_chunk(
    path: str,
    first: int,
    text: str,
    header: Optional[str],
    max_chunk_size: int = 2000,
) -> "Chunk":
    """Build a valid Chunk whose id is "path:first-last"."""
    last: int = first + len(text)
    source: MinimalSource = MinimalSource(
        file_path=path,
        first_character_index=first,
        last_character_index=last,
    )
    return Chunk(
        id=f"{path}:{first}-{last}",
        text=text,
        source=source,
        max_chunk_size=max_chunk_size,
        header=header,
    )


def plain_case(path: str, first: int, text: str) -> ChunkCase:
    """A chunk without header (header None)."""
    return ChunkCase(make_chunk(path, first, text, None), None)


def keyword_text(chunk: "Chunk") -> str:
    """Text given to find_keywords for one chunk (acceptance MUST 2)."""
    if chunk.header is None:
        return chunk.text
    return chunk.header + "\n" + chunk.text


def expected_keywords(cases: List[ChunkCase]) -> FrozenSet[str]:
    """find_keywords over one text per chunk."""
    texts: List[str] = [keyword_text(case.chunk) for case in cases]
    return find_keywords(FindKeywordsInput(texts=texts))


def expected_tokens(
    case: ChunkCase, keywords: FrozenSet[str]
) -> List[str]:
    """Tokens of the cleaned header, then tokens of the unchanged text."""
    tokens: List[str] = []
    if case.cleaned_header is not None:
        tokens.extend(tokenize(
            TokenizeInput(text=case.cleaned_header, keywords=keywords)
        ))
    tokens.extend(tokenize(
        TokenizeInput(text=case.chunk.text, keywords=keywords)
    ))
    return tokens


def expected_stats(cases: List[ChunkCase]) -> ExpectedStats:
    """Compute tf, idf, lengths, avgdl and keywords for the given cases."""
    keywords: FrozenSet[str] = expected_keywords(cases)
    tf: Dict[str, Dict[str, int]] = {}
    lengths: Dict[str, int] = {}
    for case in cases:
        tokens: List[str] = expected_tokens(case, keywords)
        lengths[case.chunk.id] = len(tokens)
        counts: Counter[str] = Counter(tokens)
        for word, count in counts.items():
            tf.setdefault(word, {})[case.chunk.id] = count
    n: int = len(cases)
    idf: Dict[str, float] = {}
    for word, postings in tf.items():
        df: int = len(postings)
        idf[word] = math.log(1 + (n - df + 0.5) / (df + 0.5))
    avgdl: float = sum(lengths.values()) / n
    return ExpectedStats(tf, idf, lengths, avgdl, keywords)


def run_miner(cases: List[ChunkCase]) -> "Bm25DataMinerOutput":
    """Call get_stats on the chunks of the cases, in their order."""
    chunks: List[Chunk] = [case.chunk for case in cases]
    return Bm25DataMiner().get_stats(Bm25DataMinerInput(chunks=chunks))


def close(actual: float, expected: float) -> bool:
    """True when both values differ by at most TOLERANCE."""
    return math.isclose(actual, expected, rel_tol=0.0, abs_tol=TOLERANCE)


def assert_idf_close(
    actual: Dict[str, float], expected: Dict[str, float]
) -> None:
    """Same keys and every value within TOLERANCE."""
    assert set(actual) == set(expected)
    for word, value in expected.items():
        assert close(actual[word], value), word


# ---------------------------------------------------------------- corpus data

PY_SAMPLE_TEXT: str = (
    "    def sample(self, tokenizer, num_requests: int,\n"
    "               prefix_len: int = 0) -> list[SampleRequest]:\n"
    "        vocab_size = tokenizer.vocab_size\n"
    "        requests = []\n"
    "        for i in range(num_requests):\n"
    "            requests.append(SampleRequest(prompt=prompt,\n"
    "                                          prompt_len=total_input_len))\n"
    "        return requests\n"
)

PY_GUIDED_TEXT: str = (
    '    """One of these fields will be used to build a logit processor."""\n'
    "    json: Optional[Union[str, dict]] = None\n"
    "    regex: Optional[str] = None\n"
    "    choice: Optional[list[str]] = None\n"
)

PY_PARSE_TEXT: str = (
    "def parse_client_command(cmd: str) -> dict[str, Any]:\n"
    '    """Parse the client command line into a dict of arguments."""\n'
    "    parts = shlex.split(cmd)\n"
    "    return parse_args(parts)\n"
)

MD_BENCH_TEXT: str = (
    "See [descriptions.md](tests/descriptions.md) for detailed descriptions "
    "of the benchmark tests.\n"
    "- Latency tests measure end-to-end latency with batch size 1.\n"
)

CMAKE_MACHETE_TEXT: str = (
    "    set(MACHETE_GEN_SCRIPT\n"
    "      ${CMAKE_CURRENT_SOURCE_DIR}/csrc/quantization/machete/generate.py)\n"
    '    message(STATUS "Building Machete kernels for archs: '
    '${MACHETE_ARCHS}")\n'
)

CMAKE_MARLIN_TEXT: str = (
    '    message(STATUS "Not building Marlin kernels as no compatible archs '
    'found in CUDA target architectures")\n'
)

TXT_REQUIREMENTS_TEXT: str = (
    "regex # Replace re for higher-performance regex matching\n"
    "cachetools\n"
    "psutil\n"
    "sentencepiece  # Required for LLaMA tokenizer.\n"
)

MD_RULE_TEXT: str = "---\n"

PY_HEADER: str = "belongs to: class RandomDataset, function sample"
MD_HEADER: str = (
    "belongs to: # vLLM benchmark suite\n"
    "belongs to: ## Performance benchmark details"
)
CMAKE_MACHETE_HEADER: str = (
    'belongs to: if(VLLM_GPU_LANG STREQUAL "CUDA"), '
    "if(${CMAKE_CUDA_COMPILER_VERSION} VERSION_GREATER_EQUAL 12.0 "
    "AND MACHETE_ARCHS)"
)
CMAKE_MACHETE_CLEANED: str = (
    'if(VLLM_GPU_LANG  "CUDA"), '
    "if(${CMAKE_CUDA_COMPILER_VERSION}  12.0  MACHETE_ARCHS)"
)

RUN_LINE: str = "Run vLLM.\n"
BASIC_PY: str = f"{RAW}/examples/offline_inference/basic.py"
BENCH_README: str = f"{RAW}/.buildkite/nightly-benchmarks/README.md"

VOLUME_PARAGRAPH: str = (
    "The engine schedules requests in batches and keeps the KV cache in "
    "blocks of the paged attention memory. Each worker runs the model "
    "executor on its own device, and the scheduler preempts sequences when "
    "free blocks run out. Prefix caching reuses blocks of shared prompts, "
    "and chunked prefill splits long prompts across several steps. "
)


def build_corpus() -> List[ChunkCase]:
    """Realistic chunks of the vLLM corpus, one of each chunker kind."""
    return [
        ChunkCase(
            make_chunk(f"{RAW}/benchmarks/benchmark_dataset.py", 12840,
                       PY_SAMPLE_TEXT, PY_HEADER),
            "RandomDataset, sample",
        ),
        ChunkCase(
            make_chunk(f"{RAW}/vllm/sampling_params.py", 1032,
                       PY_GUIDED_TEXT,
                       "belongs to: class GuidedDecodingParams"),
            "GuidedDecodingParams",
        ),
        ChunkCase(
            make_chunk(f"{RAW}/benchmarks/auto_tune/utils.py", 0,
                       PY_PARSE_TEXT,
                       "belongs to: function parse_client_command"),
            "parse_client_command",
        ),
        ChunkCase(
            make_chunk(BENCH_README, 310, MD_BENCH_TEXT, MD_HEADER),
            "# vLLM benchmark suite\n## Performance benchmark details",
        ),
        ChunkCase(
            make_chunk(f"{RAW}/CMakeLists.txt", 20481, CMAKE_MACHETE_TEXT,
                       CMAKE_MACHETE_HEADER),
            CMAKE_MACHETE_CLEANED,
        ),
        ChunkCase(
            make_chunk(f"{RAW}/CMakeLists.txt", 15022, CMAKE_MARLIN_TEXT,
                       'belongs to: if(VLLM_GPU_LANG STREQUAL "CUDA"), '
                       "not if (MARLIN_ARCHS)"),
            'if(VLLM_GPU_LANG  "CUDA"), not if (MARLIN_ARCHS)',
        ),
        plain_case(f"{RAW}/requirements/common.txt", 0,
                   TXT_REQUIREMENTS_TEXT),
        plain_case(f"{RAW}/docs/index.md", 0, MD_RULE_TEXT),
    ]


@pytest.fixture
def corpus() -> List[ChunkCase]:
    """Fresh realistic corpus for each test."""
    return build_corpus()


# ------------------------------------------------- input model (MUST 1)


def test_input_rejects_empty_chunk_list() -> None:
    """acceptance MUST 1; outputs: Bm25DataMinerInput."""
    with pytest.raises(ValidationError):
        Bm25DataMinerInput(chunks=[])


def test_input_rejects_tuple_of_chunks(corpus: List[ChunkCase]) -> None:
    """acceptance MUST 1; outputs: Bm25DataMinerInput; constraints 5.

    The pydantic model between stages converts no type: a tuple is refused.
    """
    with pytest.raises(ValidationError):
        Bm25DataMinerInput(chunks=tuple(case.chunk for case in corpus))


def test_input_rejects_single_chunk_id_string() -> None:
    """acceptance MUST 1; outputs: Bm25DataMinerInput (a str)."""
    with pytest.raises(ValidationError):
        Bm25DataMinerInput(chunks=f"{RAW}/CODE_OF_CONDUCT.md:1-450")


def test_input_rejects_none() -> None:
    """acceptance MUST 1; outputs: Bm25DataMinerInput (None)."""
    with pytest.raises(ValidationError):
        Bm25DataMinerInput(chunks=None)


def test_input_rejects_list_holding_minimal_source(
    corpus: List[ChunkCase],
) -> None:
    """acceptance MUST 1; outputs: Bm25DataMinerInput (not a chunk)."""
    chunks: List[Any] = [corpus[0].chunk, corpus[1].chunk.source]
    with pytest.raises(ValidationError):
        Bm25DataMinerInput(chunks=chunks)


def test_input_rejects_chunking_dict_by_path(
    corpus: List[ChunkCase],
) -> None:
    """acceptance MUST 1; definition: the chunking dict must be flattened."""
    by_path: Dict[str, List[Chunk]] = {}
    for case in corpus:
        by_path.setdefault(case.chunk.source.file_path, []).append(
            case.chunk
        )
    with pytest.raises(ValidationError):
        Bm25DataMinerInput(chunks=by_path)


def test_input_rejects_nested_lists_per_file(
    corpus: List[ChunkCase],
) -> None:
    """acceptance MUST 1; definition: one flat list, not a list per file."""
    nested: List[List[Chunk]] = [[case.chunk] for case in corpus]
    with pytest.raises(ValidationError):
        Bm25DataMinerInput(chunks=nested)


def test_input_accepts_dict_with_chunk_fields(
    corpus: List[ChunkCase],
) -> None:
    """outputs: Bm25DataMinerInput (a dict with the fields of Chunk)."""
    dumped: Dict[str, Any] = corpus[0].chunk.model_dump()
    data: Bm25DataMinerInput = Bm25DataMinerInput(chunks=[dumped])
    assert isinstance(data.chunks[0], Chunk)
    assert data.chunks[0] == corpus[0].chunk


def test_input_ignores_unknown_file_hashes_field(
    corpus: List[ChunkCase],
) -> None:
    """outputs: Bm25DataMinerInput (unknown fields ignored).

    definition: paths and hashes are left out by the index builder.
    """
    data: Bm25DataMinerInput = Bm25DataMinerInput(
        chunks=[corpus[0].chunk],
        file_hashes={f"{RAW}/benchmarks/benchmark_dataset.py": "0" * 64},
    )
    assert data.chunks == [corpus[0].chunk]
    assert not hasattr(data, "file_hashes")


# ------------------------------------------------ get_stats failure cases


def test_get_stats_rejects_plain_list_with_attribute_error(
    corpus: List[ChunkCase],
) -> None:
    """outputs: Bm25DataMiner.get_stats (a list without the model)."""
    chunks: List[Chunk] = [case.chunk for case in corpus]
    with pytest.raises(AttributeError):
        Bm25DataMiner().get_stats(chunks)


def test_get_stats_lets_memory_error_go_up_unchanged(
    corpus: List[ChunkCase], monkeypatch: pytest.MonkeyPatch
) -> None:
    """outputs: Bm25DataMiner.get_stats (MemoryError goes up unchanged)."""
    error: MemoryError = MemoryError("no memory left while tokenizing")

    def exhausted_tokenize(data: TokenizeInput) -> List[str]:
        """Double of tokenize that runs out of memory."""
        raise error

    module: ModuleType = sys.modules[Bm25DataMiner.__module__]
    monkeypatch.setattr(module, "tokenize", exhausted_tokenize)
    with pytest.raises(MemoryError) as caught:
        run_miner(corpus)
    assert caught.value is error


# ---------------------------------------------- output shape (MUST 5)


def test_output_is_named_tuple_with_exact_fields(
    corpus: List[ChunkCase],
) -> None:
    """acceptance MUST 5; outputs: Bm25DataMinerOutput."""
    output: Bm25DataMinerOutput = run_miner(corpus)
    assert isinstance(output, Bm25DataMinerOutput)
    assert output._fields == ("tf", "idf", "lengths", "avgdl", "keywords")
    assert not hasattr(output, "df")
    assert not hasattr(output, "n")


def test_output_values_have_declared_types(corpus: List[ChunkCase]) -> None:
    """outputs: Bm25DataMinerOutput; constraints 2 (typed fields)."""
    output: Bm25DataMinerOutput = run_miner(corpus)
    assert isinstance(output.tf, dict)
    for word, postings in output.tf.items():
        assert type(word) is str
        assert isinstance(postings, dict)
        for chunk_id, count in postings.items():
            assert type(chunk_id) is str
            assert type(count) is int
    assert isinstance(output.idf, dict)
    assert all(type(value) is float for value in output.idf.values())
    assert isinstance(output.lengths, dict)
    assert all(type(value) is int for value in output.lengths.values())
    assert type(output.avgdl) is float
    assert isinstance(output.keywords, frozenset)
    assert all(type(word) is str for word in output.keywords)


# ----------------------------------------------- tokens and keywords (MUST 2)


def test_stats_of_mixed_corpus_match_independent_computation(
    corpus: List[ChunkCase],
) -> None:
    """acceptance MUST 2-5; descriptions 1 (.py, .md and .txt chunks)."""
    output: Bm25DataMinerOutput = run_miner(corpus)
    expected: ExpectedStats = expected_stats(corpus)
    assert output.keywords == expected.keywords
    assert output.tf == expected.tf
    assert output.lengths == expected.lengths
    assert_idf_close(output.idf, expected.idf)
    assert close(output.avgdl, expected.avgdl)


def test_keywords_equal_find_keywords_of_header_and_text(
    corpus: List[ChunkCase],
) -> None:
    """acceptance MUST 2 (keywords); outputs: Bm25DataMinerOutput."""
    output: Bm25DataMinerOutput = run_miner(corpus)
    assert output.keywords == expected_keywords(corpus)
    assert {"qwen", "minilm", "loras"} <= output.keywords


def test_split_word_counted_across_chunks_stays_whole() -> None:
    """acceptance MUST 2; outputs of block 1: find_keywords over all texts.

    50 split spellings in each of two chunks reach the limit of 100 only
    when every chunk goes to one find_keywords call.
    """
    cases: List[ChunkCase] = [
        plain_case(f"{RAW}/docs/serving/a.md", 0, RUN_LINE * 50),
        plain_case(f"{RAW}/docs/serving/b.md", 0, RUN_LINE * 50),
        plain_case(BASIC_PY, 0, "import vllm\n"),
    ]
    output: Bm25DataMinerOutput = run_miner(cases)
    assert "vllm" in output.keywords
    assert output.tf["vllm"] == {
        cases[0].chunk.id: 50,
        cases[1].chunk.id: 50,
        cases[2].chunk.id: 1,
    }
    assert "llm" not in output.tf
    assert "v" not in output.tf


def test_split_word_in_header_counts_for_keywords() -> None:
    """acceptance MUST 2 (find_keywords gets header, line break, text)."""
    cases: List[ChunkCase] = [
        ChunkCase(
            make_chunk(BENCH_README, 0, RUN_LINE * 99,
                       "belongs to: # vLLM benchmark suite"),
            "# vLLM benchmark suite",
        ),
        plain_case(BASIC_PY, 0, "import vllm\n"),
    ]
    output: Bm25DataMinerOutput = run_miner(cases)
    assert "vllm" in output.keywords
    assert output.tf["vllm"] == {
        cases[0].chunk.id: 100,
        cases[1].chunk.id: 1,
    }
    assert output.tf == expected_stats(cases).tf


def test_split_word_just_below_threshold_is_not_counted_twice() -> None:
    """acceptance MUST 2 (99 split spellings, just before the limit)."""
    cases: List[ChunkCase] = [
        ChunkCase(
            make_chunk(BENCH_README, 0, RUN_LINE * 99,
                       "belongs to: # Benchmark suite"),
            "# Benchmark suite",
        ),
        plain_case(BASIC_PY, 0, "import vllm\n"),
    ]
    output: Bm25DataMinerOutput = run_miner(cases)
    assert output.keywords == expected_keywords(cases)
    assert "vllm" not in output.keywords
    assert output.tf["llm"] == {cases[0].chunk.id: 99}
    assert output.tf["vllm"] == {cases[1].chunk.id: 1}


def test_py_header_drops_belongs_to_class_and_function_labels() -> None:
    """acceptance MUST 2 (labels "belongs to: ", "class ", "function ")."""
    case: ChunkCase = ChunkCase(
        make_chunk(f"{RAW}/benchmarks/benchmark_dataset.py", 12840,
                   PY_SAMPLE_TEXT, PY_HEADER),
        "RandomDataset, sample",
    )
    output: Bm25DataMinerOutput = run_miner([case])
    assert "belongs" not in output.tf
    assert "class" not in output.tf
    assert "function" not in output.tf
    assert output.tf == expected_stats([case]).tf


def test_md_header_drops_label_on_every_line() -> None:
    """acceptance MUST 2 ("belongs to: " at each line start of the header)."""
    case: ChunkCase = ChunkCase(
        make_chunk(BENCH_README, 310, MD_BENCH_TEXT, MD_HEADER),
        "# vLLM benchmark suite\n## Performance benchmark details",
    )
    output: Bm25DataMinerOutput = run_miner([case])
    expected: ExpectedStats = expected_stats([case])
    assert "belongs" not in output.tf
    assert output.lengths == expected.lengths
    assert output.tf == expected.tf


def test_md_title_keeps_function_word() -> None:
    """acceptance MUST 2 ("function " is a label only before a name)."""
    case: ChunkCase = ChunkCase(
        make_chunk(f"{RAW}/docs/features/tool_calling.md", 2210,
                   "vLLM supports named function calling in the chat "
                   "completion API.\n",
                   "belongs to: # Tool Calling\n"
                   "belongs to: ## Function calling"),
        "# Tool Calling\n## Function calling",
    )
    output: Bm25DataMinerOutput = run_miner([case])
    assert output.tf["function"] == {case.chunk.id: 2}
    assert output.tf == expected_stats([case]).tf


def test_md_title_keeps_capitalized_operator_word() -> None:
    """acceptance MUST 2 (only uppercase CMake operators are removed)."""
    case: ChunkCase = ChunkCase(
        make_chunk(f"{RAW}/docs/design/prefix_caching.md", 0,
                   "Prefix caching reuses the KV cache of shared prompts.\n",
                   "belongs to: # Benchmark Results\n"
                   "belongs to: ## Greater Throughput with Prefix Caching"),
        "# Benchmark Results\n## Greater Throughput with Prefix Caching",
    )
    output: Bm25DataMinerOutput = run_miner([case])
    assert case.chunk.id in output.tf["greater"]
    assert output.tf == expected_stats([case]).tf


def test_cmake_header_drops_uppercase_operators() -> None:
    """acceptance MUST 2 (STREQUAL, VERSION_GREATER_EQUAL, AND removed)."""
    case: ChunkCase = ChunkCase(
        make_chunk(f"{RAW}/CMakeLists.txt", 20481, CMAKE_MACHETE_TEXT,
                   CMAKE_MACHETE_HEADER),
        CMAKE_MACHETE_CLEANED,
    )
    output: Bm25DataMinerOutput = run_miner([case])
    assert "strequal" not in output.tf
    assert "equal" not in output.tf
    assert "greater" not in output.tf
    assert output.tf == expected_stats([case]).tf


def test_cmake_operator_inside_a_longer_word_is_kept() -> None:
    """acceptance MUST 2 (operators removed only as whole words)."""
    case: ChunkCase = ChunkCase(
        make_chunk(f"{RAW}/CMakeLists.txt", 8100,
                   '  message(FATAL_ERROR "CUTLASS source directory not '
                   'found")\n',
                   "belongs to: if(NOT CUTLASS_DIR STREQUAL "
                   '"CUTLASS_DIR-NOTFOUND" OR DEFINED '
                   "ENV{VLLM_CUTLASS_SRC_DIR})"),
        'if( CUTLASS_DIR  "CUTLASS_DIR-NOTFOUND"   '
        "ENV{VLLM_CUTLASS_SRC_DIR})",
    )
    output: Bm25DataMinerOutput = run_miner([case])
    expected: ExpectedStats = expected_stats([case])
    assert "defined" not in output.tf
    assert output.tf == expected.tf
    assert output.lengths == expected.lengths


def test_txt_header_drops_description_label() -> None:
    """acceptance MUST 2 ("description: " at a line start)."""
    case: ChunkCase = ChunkCase(
        make_chunk(f"{RAW}/requirements/common.txt", 0,
                   TXT_REQUIREMENTS_TEXT,
                   "belongs to: requirements\n"
                   "description: Common dependencies for all platforms"),
        "requirements\nCommon dependencies for all platforms",
    )
    output: Bm25DataMinerOutput = run_miner([case])
    assert "description" not in output.tf
    assert "belongs" not in output.tf
    assert output.tf == expected_stats([case]).tf


def test_text_keeps_label_and_operator_words() -> None:
    """acceptance MUST 2 (the text of the chunk is not changed)."""
    py_case: ChunkCase = ChunkCase(
        make_chunk(f"{RAW}/benchmarks/benchmark_dataset.py", 9000,
                   "class RandomDataset(BenchmarkDataset):\n"
                   "    # description: synthetic prompts, function of "
                   "the seed\n"
                   "    DEFAULT_SEED = 0\n",
                   "belongs to: class RandomDataset"),
        "RandomDataset",
    )
    cmake_case: ChunkCase = plain_case(
        f"{RAW}/CMakeLists.txt", 400,
        'if(VLLM_GPU_LANG STREQUAL "HIP" AND NOT DEFINED ROCM_PATH)\n'
        "  set(ROCM_PATH /opt/rocm)\n"
        "endif()\n",
    )
    cases: List[ChunkCase] = [py_case, cmake_case]
    output: Bm25DataMinerOutput = run_miner(cases)
    assert output.tf["class"] == {py_case.chunk.id: 1}
    assert output.tf["description"] == {py_case.chunk.id: 1}
    assert output.tf["function"] == {py_case.chunk.id: 1}
    assert output.tf["strequal"] == {cmake_case.chunk.id: 1}
    assert output.tf["defined"] == {cmake_case.chunk.id: 1}
    assert output.tf == expected_stats(cases).tf


def test_empty_header_adds_no_tokens() -> None:
    """acceptance MUST 2 (header "" is not None); outputs of block 1: Chunk."""
    case: ChunkCase = ChunkCase(
        make_chunk(f"{RAW}/requirements/cuda.txt", 0,
                   "torch==2.7.1\nxformers==0.0.31\n", ""),
        "",
    )
    output: Bm25DataMinerOutput = run_miner([case])
    expected: ExpectedStats = expected_stats([case])
    assert output.keywords == expected.keywords
    assert output.tf == expected.tf
    assert output.lengths == expected.lengths


# ---------------------------------------------------- tf and lengths (MUST 3)


def test_lengths_has_exactly_one_key_per_chunk_id(
    corpus: List[ChunkCase],
) -> None:
    """acceptance MUST 3 (lengths keys)."""
    output: Bm25DataMinerOutput = run_miner(corpus)
    assert set(output.lengths) == {case.chunk.id for case in corpus}
    assert len(output.lengths) == len(corpus)


def test_chunk_without_tokens_has_length_zero_and_no_tf_entry(
    corpus: List[ChunkCase],
) -> None:
    """acceptance MUST 3 (0 when no token is left)."""
    rule_id: str = corpus[-1].chunk.id
    output: Bm25DataMinerOutput = run_miner(corpus)
    assert output.lengths[rule_id] == 0
    assert all(rule_id not in postings for postings in output.tf.values())


def test_tf_counts_of_each_chunk_add_up_to_its_length(
    corpus: List[ChunkCase],
) -> None:
    """acceptance MUST 3 (counts of a chunk add up to its length)."""
    output: Bm25DataMinerOutput = run_miner(corpus)
    totals: Dict[str, int] = {case.chunk.id: 0 for case in corpus}
    for postings in output.tf.values():
        for chunk_id, count in postings.items():
            totals[chunk_id] += count
    assert totals == output.lengths


def test_tf_holds_no_zero_counts_and_no_empty_words(
    corpus: List[ChunkCase],
) -> None:
    """acceptance MUST 3 (present only when the count is 1 or more)."""
    output: Bm25DataMinerOutput = run_miner(corpus)
    for word, postings in output.tf.items():
        assert word != ""
        assert postings != {}
        assert all(count >= 1 for count in postings.values())


# --------------------------------------------------------------- idf (MUST 4)


def test_idf_has_same_keys_as_tf(corpus: List[ChunkCase]) -> None:
    """acceptance MUST 4 (idf keys)."""
    output: Bm25DataMinerOutput = run_miner(corpus)
    assert set(output.idf) == set(output.tf)


def test_idf_follows_formula_from_tf_and_chunk_count(
    corpus: List[ChunkCase],
) -> None:
    """acceptance MUST 4 (ln(1 + (N - df + 0.5) / (df + 0.5)))."""
    output: Bm25DataMinerOutput = run_miner(corpus)
    n: int = len(corpus)
    for word, postings in output.tf.items():
        df: int = len(postings)
        expected: float = math.log(1 + (n - df + 0.5) / (df + 0.5))
        assert close(output.idf[word], expected), word


def test_idf_of_word_in_every_chunk_stays_positive() -> None:
    """acceptance MUST 4 (every value greater than 0, also with df = N)."""
    cases: List[ChunkCase] = [
        plain_case(f"{RAW}/docs/serving/env_vars.md", index * 100,
                   f"Set VLLM_PORT for server {index}.\n")
        for index in range(40)
    ]
    output: Bm25DataMinerOutput = run_miner(cases)
    assert len(output.tf["server"]) == 40
    assert output.idf["server"] > 0
    assert close(output.idf["server"], math.log(1 + 0.5 / 40.5))
    assert all(value > 0 for value in output.idf.values())


def test_single_chunk_corpus() -> None:
    """acceptance MUST 4 and 5 (minimum: N = 1)."""
    case: ChunkCase = ChunkCase(
        make_chunk(f"{RAW}/vllm/sampling_params.py", 1032, PY_GUIDED_TEXT,
                   "belongs to: class GuidedDecodingParams"),
        "GuidedDecodingParams",
    )
    output: Bm25DataMinerOutput = run_miner([case])
    expected: ExpectedStats = expected_stats([case])
    assert output.tf == expected.tf
    assert all(
        close(value, math.log(4 / 3)) for value in output.idf.values()
    )
    assert close(output.avgdl, float(output.lengths[case.chunk.id]))


# ------------------------------------------------------------- avgdl (MUST 5)


def test_avgdl_counts_chunks_without_tokens(corpus: List[ChunkCase]) -> None:
    """acceptance MUST 5 (sum of lengths divided by the number of chunks)."""
    output: Bm25DataMinerOutput = run_miner(corpus)
    expected: float = sum(output.lengths.values()) / len(corpus)
    assert close(output.avgdl, expected)


def test_corpus_without_any_token_gives_empty_tf_and_zero_avgdl() -> None:
    """acceptance MUST 3, 4 and 5 (every chunk left with 0 tokens)."""
    cases: List[ChunkCase] = [
        plain_case(f"{RAW}/docs/index.md", 0, "---\n"),
        plain_case(f"{RAW}/docs/usage/faq.md", 40, "```\n```\n"),
        ChunkCase(make_chunk(f"{RAW}/vllm/__init__.py", 900, "}", None, 1),
                  None),
    ]
    output: Bm25DataMinerOutput = run_miner(cases)
    assert output.tf == {}
    assert output.idf == {}
    assert output.lengths == {case.chunk.id: 0 for case in cases}
    assert type(output.avgdl) is float
    assert output.avgdl == 0.0


# -------------------------------------------------------- MUST NOT 1 and 2


def test_reads_and_writes_no_file(
    corpus: List[ChunkCase],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """acceptance MUST NOT 1 (files); prohibitions 3 (no path used)."""
    opened: List[str] = []
    original_open: Callable[..., Any] = builtins.open
    original_os_open: Callable[..., int] = os.open

    def recording_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        """Record a file open and let it happen."""
        opened.append(str(file))
        return original_open(file, *args, **kwargs)

    def recording_os_open(path: Any, *args: Any, **kwargs: Any) -> int:
        """Record a low level open and let it happen."""
        opened.append(str(path))
        return original_os_open(path, *args, **kwargs)

    data: Bm25DataMinerInput = Bm25DataMinerInput(
        chunks=[case.chunk for case in corpus]
    )
    miner: Bm25DataMiner = Bm25DataMiner()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtins, "open", recording_open)
    monkeypatch.setattr(io, "open", recording_open)
    monkeypatch.setattr(os, "open", recording_os_open)
    miner.get_stats(data)
    monkeypatch.undo()
    assert opened == []
    assert list(tmp_path.iterdir()) == []


def test_writes_nothing_to_stdout_or_stderr(
    corpus: List[ChunkCase], capfd: pytest.CaptureFixture[str]
) -> None:
    """acceptance MUST NOT 1 (stdout and stderr)."""
    run_miner(corpus)
    captured: Any = capfd.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_emits_no_log_record(
    corpus: List[ChunkCase], caplog: pytest.LogCaptureFixture
) -> None:
    """acceptance MUST NOT 1 (no call to the logs)."""
    caplog.set_level(logging.DEBUG)
    run_miner(corpus)
    assert caplog.records == []


def test_chunks_are_unchanged_after_call(corpus: List[ChunkCase]) -> None:
    """acceptance MUST NOT 2 (every chunk equals its copy taken before)."""
    chunks: List[Chunk] = [case.chunk for case in corpus]
    before: List[Chunk] = copy.deepcopy(chunks)
    data: Bm25DataMinerInput = Bm25DataMinerInput(chunks=chunks)
    Bm25DataMiner().get_stats(data)
    assert data.chunks == before
    assert [chunk.model_dump() for chunk in data.chunks] == [
        chunk.model_dump() for chunk in before
    ]


# ---------------------------------------------------------------- sequences


def test_repeated_calls_give_equal_output(corpus: List[ChunkCase]) -> None:
    """acceptance MUST 2-5 (same input, same instance, same result)."""
    data: Bm25DataMinerInput = Bm25DataMinerInput(
        chunks=[case.chunk for case in corpus]
    )
    miner: Bm25DataMiner = Bm25DataMiner()
    first: Bm25DataMinerOutput = miner.get_stats(data)
    second: Bm25DataMinerOutput = miner.get_stats(data)
    assert first == second


def test_previous_call_leaves_no_keywords_or_counts_behind() -> None:
    """acceptance MUST 2 and 3 (keywords and tf of the current input only)."""
    keyword_chunks: List[Chunk] = [
        make_chunk(f"{RAW}/docs/serving/a.md", 0, RUN_LINE * 100, None),
        make_chunk(BASIC_PY, 0, "import vllm\n", None),
    ]
    plain_chunks: List[Chunk] = [
        make_chunk(f"{RAW}/README.md", 0,
                   "vLLM is a fast and easy-to-use library.\n", None),
        make_chunk(BASIC_PY, 0, "import vllm\n", None),
    ]
    miner: Bm25DataMiner = Bm25DataMiner()
    miner.get_stats(Bm25DataMinerInput(chunks=keyword_chunks))
    after: Bm25DataMinerOutput = miner.get_stats(
        Bm25DataMinerInput(chunks=plain_chunks)
    )
    fresh: Bm25DataMinerOutput = Bm25DataMiner().get_stats(
        Bm25DataMinerInput(chunks=plain_chunks)
    )
    assert after == fresh
    assert "vllm" not in after.keywords
    assert set(after.lengths) == {chunk.id for chunk in plain_chunks}


def test_chunk_order_does_not_change_stats(corpus: List[ChunkCase]) -> None:
    """acceptance MUST 2-5 (statistics over all chunks, not their order)."""
    forward: Bm25DataMinerOutput = run_miner(corpus)
    backward: Bm25DataMinerOutput = run_miner(list(reversed(corpus)))
    assert forward.tf == backward.tf
    assert forward.lengths == backward.lengths
    assert forward.keywords == backward.keywords
    assert_idf_close(backward.idf, forward.idf)
    assert close(forward.avgdl, backward.avgdl)


# ------------------------------------------------------ limits and load


def test_maximum_size_chunks_at_volume() -> None:
    """prohibitions 2 (300 chunks of 2000 characters, the maximum size).

    acceptance MUST 3-5 checked over the whole load.
    """
    long_text: str = VOLUME_PARAGRAPH * 8
    cases: List[ChunkCase] = [
        ChunkCase(
            make_chunk(f"{RAW}/docs/design/arch_overview.md", index * 2000,
                       long_text[index % 50:index % 50 + 2000],
                       "belongs to: # Architecture Overview\n"
                       "belongs to: ## Scheduler and KV cache"),
            "# Architecture Overview\n## Scheduler and KV cache",
        )
        for index in range(300)
    ]
    assert all(len(case.chunk.text) == 2000 for case in cases)
    output: Bm25DataMinerOutput = run_miner(cases)
    expected: ExpectedStats = expected_stats(cases)
    assert output.lengths == expected.lengths
    assert output.tf == expected.tf
    assert_idf_close(output.idf, expected.idf)
    assert close(output.avgdl, expected.avgdl)


def test_one_character_chunk_next_to_maximum_chunk() -> None:
    """prohibitions 2; outputs of block 1: Chunk (sizes 1 and 2000)."""
    cases: List[ChunkCase] = [
        ChunkCase(make_chunk(f"{RAW}/vllm/py.typed", 0, "x", None, 1), None),
        plain_case(f"{RAW}/docs/design/arch_overview.md", 0,
                   (VOLUME_PARAGRAPH * 7)[:2000]),
    ]
    output: Bm25DataMinerOutput = run_miner(cases)
    expected: ExpectedStats = expected_stats(cases)
    assert output.lengths == expected.lengths
    assert output.tf == expected.tf
    assert close(output.avgdl, expected.avgdl)


def test_unicode_crlf_and_tabs_do_not_fail() -> None:
    """prohibitions 5 (valid input never fails); descriptions 3."""
    case: ChunkCase = ChunkCase(
        make_chunk(f"{RAW}/docs/community/meetups.md", 0,
                   "Throughput ≈ 2× faster — see 📈 results\r\n"
                   "\tZürich meetup: “Qwen3 on CPU” ünïcödé\r\n",
                   "belongs to: # Résumé of meetups\n"
                   "belongs to: ## Zürich"),
        "# Résumé of meetups\n## Zürich",
    )
    output: Bm25DataMinerOutput = run_miner([case])
    expected: ExpectedStats = expected_stats([case])
    assert output.tf == expected.tf
    assert output.lengths == expected.lengths


# ----------------------------------------- HEADER_LABELS and CMAKE_OPERATORS


CMAKE_OPERATOR_WORDS: List[str] = [
    "STREQUAL", "STRLESS", "STRGREATER", "EQUAL", "LESS", "GREATER",
    "LESS_EQUAL", "GREATER_EQUAL", "VERSION_EQUAL", "VERSION_LESS",
    "VERSION_GREATER", "VERSION_LESS_EQUAL", "VERSION_GREATER_EQUAL",
    "MATCHES", "DEFINED", "EXISTS", "IN_LIST", "AND", "OR", "NOT",
]


def test_header_labels_is_compiled_and_finds_every_label() -> None:
    """outputs: HEADER_LABELS (compiled; each label where it applies)."""
    assert isinstance(HEADER_LABELS, re.Pattern)
    assert HEADER_LABELS.search("belongs to: # vLLM benchmark suite")
    assert HEADER_LABELS.search(
        "# Tool Calling\nbelongs to: ## Function calling"
    )
    assert HEADER_LABELS.search(
        "requirements\ndescription: Common dependencies"
    )
    assert HEADER_LABELS.search("RandomDataset, function sample")
    assert HEADER_LABELS.search("RandomDataset, class SampleRequest")


def test_header_labels_ignores_titles_without_labels() -> None:
    """outputs: HEADER_LABELS ("## Function calling" keeps "function")."""
    assert HEADER_LABELS.search("## Function calling") is None
    assert HEADER_LABELS.search("# Class hierarchy of the runner") is None


def test_cmake_operators_match_each_operator_as_whole_word() -> None:
    """outputs: CMAKE_OPERATORS (compiled; each one a whole word)."""
    assert isinstance(CMAKE_OPERATORS, re.Pattern)
    for operator in CMAKE_OPERATOR_WORDS:
        condition: str = f"if(VLLM_GPU_LANG {operator} MACHETE_ARCHS)"
        found: List[str] = [
            match.group(0).strip()
            for match in CMAKE_OPERATORS.finditer(condition)
        ]
        assert found == [operator], operator


def test_cmake_operators_skip_lowercase_and_longer_words() -> None:
    """outputs: CMAKE_OPERATORS (case-sensitive, never inside a word)."""
    texts: List[str] = [
        "## Greater Throughput with Prefix Caching",
        "strequal and not",
        "${CMAKE_CUDA_COMPILER_VERSION}",
        '"CUTLASS_DIR-NOTFOUND"',
        "add_custom_command(COMMAND ${Python_EXECUTABLE}) $ORIGIN",
    ]
    for text in texts:
        assert CMAKE_OPERATORS.search(text) is None, text
