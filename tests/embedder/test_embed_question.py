"""Tests of Embedder.embed_question (block 6).

The project imports (Embedder, EmbedQuestionInput, EmbedQuestionOutput,
EmbedIndexInput and Chunk) are added by the work agent.
"""

import math
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import pytest
from numpy.typing import NDArray

from src.indexing.embedder import Embedder
from src.shared.models import (Chunk, EmbedIndexInput, EmbedQuestionInput,
                               EmbedQuestionOutput)

FileEntry = Tuple[str, List[Chunk]]
BuildFile = Callable[[str, List[Tuple[Optional[str], str]]], FileEntry]
RowsOf = Callable[[str], NDArray[np.float32]]
CountOf = Callable[[str], int]
CutTo = Callable[[str, int], str]
Action = Callable[[], object]

DOCS_QUESTION: str = "How do I install vLLM on a machine with only a CPU?"
CODE_QUESTION: str = (
    "What does `get_model(vllm_config=vllm_config)` return in "
    "vllm/model_executor/model_loader/__init__.py?"
)
LOG_LINE: str = (
    "INFO 08-20 10:15:32 [scheduler.py:1102] Running: 12 reqs, Waiting: "
    "3 reqs, GPU KV cache usage: 41.2%, Prefix cache hit rate: 0.0%.\n"
)
PASTED_LOG: str = "Why does my server print this?\n" + LOG_LINE * 40
PROSE: str = (
    "How does the scheduler decide which requests to preempt when the "
    "key value cache runs out of free blocks, and how does the maximum "
    "number of batched tokens interact with chunked prefill during "
    "continuous batching? "
) * 12
INSTALL_PATH: str = (
    "data/raw/vllm-0.10.1/docs/getting_started/installation/README.md"
)
INSTALL_TEXT: str = (
    "vLLM supports the following hardware platforms: NVIDIA CUDA, "
    "AMD ROCm, Intel XPU and CPU.\n"
)
TOLERANCE: float = 1e-5


def question_rows(embedder: Embedder, question: str) -> NDArray[np.float32]:
    """Matrix the embedder gives for a question."""
    output: EmbedQuestionOutput = embedder.embed_question(
        EmbedQuestionInput(question=question)
    )
    return output.vectors


def expected_windows(tokens: int) -> int:
    """Windows of 254 tokens: tokens divided by 254, rounded up, min 1."""
    return max(1, math.ceil(tokens / 254))


def test_returns_embed_question_output(embedder: Embedder) -> None:
    """outputs: Embedder.embed_question returns an EmbedQuestionOutput."""
    output: Any = embedder.embed_question(
        EmbedQuestionInput(question=DOCS_QUESTION)
    )
    assert isinstance(output, EmbedQuestionOutput)


def test_short_question_gives_one_row(embedder: Embedder) -> None:
    """outputs: Embedder.embed_question, a short query gives one row."""
    assert question_rows(embedder, DOCS_QUESTION).shape == (1, 384)


def test_docs_question_matches_reference_model(
    embedder: Embedder, reference_rows: RowsOf
) -> None:
    """acceptance MUST 4: the row is the one of all-MiniLM-L6-v2."""
    np.testing.assert_allclose(
        question_rows(embedder, DOCS_QUESTION),
        reference_rows(DOCS_QUESTION),
        atol=TOLERANCE,
    )


def test_code_question_matches_reference_model(
    embedder: Embedder, reference_rows: RowsOf
) -> None:
    """descriptions 3: code questions about vLLM, with backticks and paths."""
    np.testing.assert_allclose(
        question_rows(embedder, CODE_QUESTION),
        reference_rows(CODE_QUESTION),
        atol=TOLERANCE,
    )


def test_empty_question_gives_the_row_of_the_empty_text(
    embedder: Embedder, reference_rows: RowsOf
) -> None:
    """outputs: Embedder.embed_question, one window for an empty query."""
    np.testing.assert_allclose(
        question_rows(embedder, ""), reference_rows(""), atol=TOLERANCE
    )


@pytest.mark.parametrize(
    ("tokens", "windows"),
    [(1, 1), (254, 1), (255, 2), (508, 2), (509, 3)],
    ids=["1_token", "254_tokens", "255_tokens", "508_tokens", "509_tokens"],
)
def test_question_window_count_at_token_limits(
    tokens: int, windows: int, embedder: Embedder, exact_tokens: CutTo
) -> None:
    """acceptance MUST 3: windows = tokens / 254 rounded up, at least 1."""
    question: str = exact_tokens(PASTED_LOG, tokens)
    assert question_rows(embedder, question).shape == (windows, 384)


def test_pasted_log_rows_match_reference_windows(
    embedder: Embedder, reference_rows: RowsOf
) -> None:
    """acceptance MUST 4: each row is the model vector of its window."""
    np.testing.assert_allclose(
        question_rows(embedder, PASTED_LOG),
        reference_rows(PASTED_LOG),
        atol=TOLERANCE,
    )


def test_long_prose_question_is_cut_by_tokens_not_characters(
    embedder: Embedder, exact_tokens: CutTo
) -> None:
    """outputs: Embedder.embed_question, not the txt chunker cut.

    A question above 1000 characters that holds 254 tokens fits in one
    window (user decision, 2026-12-08).
    """
    question: str = exact_tokens(PROSE, 254)
    assert len(question) > 1000, "the question must pass 1000 characters"
    assert question_rows(embedder, question).shape == (1, 384)


def test_question_rows_are_float32_ndarray(embedder: Embedder) -> None:
    """acceptance MUST 3: the question matrix is a numpy float32 array."""
    vectors: Any = question_rows(embedder, PASTED_LOG)
    assert isinstance(vectors, np.ndarray) and vectors.dtype == np.float32


def test_question_rows_have_unit_length(embedder: Embedder) -> None:
    """acceptance MUST 3: every row has length 1 within 1e-5."""
    norms: NDArray[Any] = np.linalg.norm(
        question_rows(embedder, PASTED_LOG), axis=1
    )
    np.testing.assert_allclose(norms, 1.0, atol=TOLERANCE)


@pytest.mark.parametrize(
    "question",
    [
        "?",
        " \n\t ",
        "\U0001F680\U0001F680\U0001F680",
        "\u0000",
        "vllm" * 300,
        "¿Cómo instalo vLLM en Windows?",
    ],
    ids=[
        "question_mark",
        "only_blanks",
        "emoji",
        "nul_character",
        "one_1200_character_word",
        "spanish_accents",
    ],
)
def test_odd_question_gives_its_windows_without_failing(
    question: str, embedder: Embedder, token_count: CountOf
) -> None:
    """prohibitions 5: odd inputs of evaluators never end in a traceback."""
    rows: NDArray[np.float32] = question_rows(embedder, question)
    assert rows.shape == (expected_windows(token_count(question)), 384)


def test_same_question_twice_gives_equal_rows(embedder: Embedder) -> None:
    """outputs: Embedder.embed_question, no state kept between calls."""
    first: NDArray[np.float32] = question_rows(embedder, PASTED_LOG)
    second: NDArray[np.float32] = question_rows(embedder, PASTED_LOG)
    assert np.array_equal(first, second)


def test_index_run_between_questions_does_not_change_rows(
    embedder: Embedder, build_file: BuildFile
) -> None:
    """outputs: Embedder(), one object reused for index and search calls."""
    entry: FileEntry = build_file(INSTALL_PATH, [("Installation",
                                                  INSTALL_TEXT)])
    before: NDArray[np.float32] = question_rows(embedder, DOCS_QUESTION)
    embedder.embed_index(
        EmbedIndexInput(
            new_index={INSTALL_PATH: entry},
            new_added={INSTALL_PATH: entry},
            old_vectors={},
        )
    )
    after: NDArray[np.float32] = question_rows(embedder, DOCS_QUESTION)
    assert np.array_equal(before, after)


def test_plain_str_raises_attribute_error(embedder: Embedder) -> None:
    """outputs: Embedder.embed_question, a str without the model fails."""
    raw: Any = DOCS_QUESTION
    with pytest.raises(AttributeError):
        embedder.embed_question(raw)


def test_embed_question_writes_nothing_to_stdout_or_stderr(
    capfd: pytest.CaptureFixture[str],
    token_count: CountOf,
    reference_model: Any,
) -> None:
    """acceptance MUST NOT 1: a query above 512 tokens prints nothing.

    A fresh Embedder is used because the tokenizer warns about long texts
    only once per object.
    """
    assert token_count(PASTED_LOG) > 512, "the query must pass 512 tokens"
    fresh: Embedder = Embedder()
    capfd.readouterr()
    fresh.embed_question(EmbedQuestionInput(question=PASTED_LOG))
    captured: Any = capfd.readouterr()
    assert (captured.out, captured.err) == ("", "")


def test_embed_question_opens_no_file_outside_library(
    embedder: Embedder,
    opened_outside_library: Callable[[Action], List[str]],
) -> None:
    """acceptance MUST NOT 1, prohibitions 3: no file read or written."""

    def ask() -> None:
        embedder.embed_question(EmbedQuestionInput(question=PASTED_LOG))

    assert opened_outside_library(ask) == []
