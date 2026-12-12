"""Tests of QwenGenerator and the answer constants (block 15).

These load the real Qwen/Qwen3-0.6B once for the module, on CPU, as the
answer command does.
"""
from typing import List

import pytest
from src.services.generator import (QwenGenerator)
from src.shared.defaults import (
    ANSWER_INSTRUCTIONS,
    ANSWER_TOKENS,
    GENERATION_MODEL,
    PROMPT_TOKEN_LIMIT,
)

LONG_SOURCE: str = (
    "vLLM supports basic model inference and serving on x86 CPU platforms. "
    "First, install the recommended compiler. Then build and install the "
    "CPU backend with VLLM_TARGET_DEVICE=cpu python setup.py install.")
ESSAY_QUESTION: str = (
    "Write a very long and detailed essay, at least 2000 words, about every "
    "step needed to build and run vLLM on CPU.")


@pytest.fixture(scope="module")
def qwen() -> QwenGenerator:
    """The real generator, loaded once for the module."""
    return QwenGenerator()


def test_generation_model_is_qwen3_0_6b() -> None:
    """constraints 8, outputs defaults: the default model is Qwen3-0.6B."""
    assert GENERATION_MODEL == "Qwen/Qwen3-0.6B"


def test_answer_tokens_is_200() -> None:
    """outputs defaults: 200 tokens are reserved for the answer."""
    assert ANSWER_TOKENS == 200


def test_prompt_token_limit_is_3200() -> None:
    """outputs defaults: the whole prompt has at most 3200 tokens."""
    assert PROMPT_TOKEN_LIMIT == 3200


def test_answer_instructions_are_the_tested_ones() -> None:
    """decided 2026-12-11: the instructions of the 5-question test."""
    assert ANSWER_INSTRUCTIONS == (
        "Answer the question using only the sources. Be short and precise.")


def test_context_tokens_is_the_model_maximum(qwen: QwenGenerator) -> None:
    """decided 2026-12-11, outputs QwenGenerator: 40960 for Qwen3-0.6B."""
    assert qwen.context_tokens == 40960


def test_count_tokens_returns_positive_int(qwen: QwenGenerator) -> None:
    """outputs QwenGenerator.count_tokens: an int above 0."""
    count: int = qwen.count_tokens(ANSWER_INSTRUCTIONS, LONG_SOURCE)
    assert isinstance(count, int) and count > 0


def test_count_tokens_grows_with_each_source(qwen: QwenGenerator) -> None:
    """decided 2026-12-11: a source added to the content costs tokens."""
    counts: List[int] = [
        qwen.count_tokens(ANSWER_INSTRUCTIONS, ESSAY_QUESTION),
        qwen.count_tokens(ANSWER_INSTRUCTIONS,
                          LONG_SOURCE + "\n\n" + ESSAY_QUESTION)]
    assert counts[1] > counts[0]


def test_generate_returns_text_without_think_tags(
        qwen: QwenGenerator) -> None:
    """acceptance MUST 2: thinking mode off, no think block in the text."""
    reply: str = qwen.generate(ANSWER_INSTRUCTIONS, LONG_SOURCE
                               + "\n\nHow do I build the vLLM CPU backend?")
    assert "<think>" not in reply and "</think>" not in reply


def test_unloadable_model_raises_runtime_error(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """outputs QwenGenerator: a model that cannot be loaded, offline."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr("src.services.generator.GENERATION_MODEL",
                        "Qwen/Qwen3-0.6B-not-downloaded")
    with pytest.raises(RuntimeError):
        QwenGenerator()


def test_generate_stops_within_answer_tokens(qwen: QwenGenerator) -> None:
    """acceptance MUST 2: at most 200 new tokens (so at most 200 words)."""
    reply: str = qwen.generate(ANSWER_INSTRUCTIONS,
                               LONG_SOURCE + "\n\n" + ESSAY_QUESTION)
    assert len(reply.split()) <= ANSWER_TOKENS
