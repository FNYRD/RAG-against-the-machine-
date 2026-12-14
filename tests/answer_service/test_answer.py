"""Tests of AnswerInput and AnswerService.answer (block 15, answer service).

The generator and the search service are doubles (answer_doubles); the cache,
the store keeper and the run log are the real blocks 10, 7 and 9.
"""
import os
import re
import uuid
from pathlib import Path
from typing import List

import pytest

from answer_doubles import (CPU_BUILD_SNIPPET, CPU_DOC,
                            CPU_REQUIREMENTS_SNIPPET, KV_DOC, PARTS_FILE,
                            PREFILLS_SNIPPET, PROCESSED_DIR, README,
                            README_SNIPPET, SCHEDULER, SEARCH_TARGET,
                            SWAPPED_SNIPPET, Corpus, GeneratorState,
                            SearchDouble, SearchState, messages, set_active)
from src.logs.run_log import (RunLog)
from src.services.answer_service import (AnswerService)
from src.shared.defaults import (ANSWER_INSTRUCTIONS)
from src.shared.models import (
    AnswerInput,
    AnswerOutput,
    MinimalAnswer,
    MinimalSource,
    RunLogInput,
    SearchInput,
)

CPU_QUESTION: str = "How do I build the vLLM CPU backend from source?"
SCHEDULER_QUESTION: str = (
    "What does schedule_prefills do in the vLLM scheduler?")
BUDGET_QUESTION: str = "Which vLLM features are listed in the design notes?"


def ask(run_log: RunLog, query: str, k: int,
        method: str = "lexical") -> MinimalAnswer:
    """Run one answer command with a new service, as one CLI call does.

    Args:
        run_log: Run log of the command.
        query: Question.
        k: Number of sources.
        method: Retrieval method.

    Returns:
        The MinimalAnswer delivered.
    """
    data: AnswerInput = AnswerInput(k=k, query=query, method=method,
                                    processed_dir=PROCESSED_DIR)
    output: AnswerOutput = AnswerService(run_log).answer(data)
    return output.answer


def prompt_content(generator: GeneratorState, call: int = 0) -> str:
    """Return the user message of one call to the model.

    Args:
        generator: Generator double state.
        call: Index of the call.

    Returns:
        The content sent to generate.
    """
    return generator.prompts[call]["content"]


# AnswerInput (acceptance MUST 1, outputs: AnswerInput)

def test_answer_input_rejects_k_zero() -> None:
    """acceptance MUST 1: k = 0 raises 'k must be >= 1 for answer'."""
    with pytest.raises(ValueError, match="k must be >= 1 for answer"):
        AnswerInput(k=0, query=CPU_QUESTION, method="lexical",
                    processed_dir=PROCESSED_DIR)


def test_answer_input_rejects_negative_k() -> None:
    """acceptance MUST 1, outputs AnswerInput: k = -1 gives k must be >= 0."""
    with pytest.raises(ValueError, match="k must be >= 0"):
        AnswerInput(k=-1, query=CPU_QUESTION, method="lexical",
                    processed_dir=PROCESSED_DIR)


def test_answer_input_accepts_k_one() -> None:
    """acceptance MUST 1 (edge): k = 1, the minimum, is accepted."""
    data: AnswerInput = AnswerInput(k=1, query=CPU_QUESTION,
                                    method="lexical",
                                    processed_dir=PROCESSED_DIR)
    assert data.k == 1


@pytest.mark.parametrize("query", ["", "   ", "\n\t "])
def test_answer_input_rejects_blank_query(query: str) -> None:
    """acceptance MUST 1: a blank query raises the spec 4.2 message."""
    with pytest.raises(ValueError, match="query must not be empty"):
        AnswerInput(k=5, query=query, method="lexical",
                    processed_dir=PROCESSED_DIR)


@pytest.mark.parametrize("method", ["bm25", "dense", ""])
def test_answer_input_rejects_unknown_method(method: str) -> None:
    """acceptance MUST 1: a method outside METHODS raises the 4.2 message."""
    with pytest.raises(ValueError,
                       match="method must be lexical, semantic or hybrid"):
        AnswerInput(k=5, query=CPU_QUESTION, method=method,
                    processed_dir=PROCESSED_DIR)


@pytest.mark.parametrize("k", ["5", True, 5.0, None])
def test_answer_input_rejects_k_of_wrong_type(k: object) -> None:
    """outputs AnswerInput (strict): k is never converted from str, bool."""
    with pytest.raises(ValueError):
        AnswerInput(k=k, query=CPU_QUESTION, method="lexical",
                    processed_dir=PROCESSED_DIR)


@pytest.mark.parametrize("query", [None, 42, b"How do I build vLLM?"])
def test_answer_input_rejects_query_of_wrong_type(query: object) -> None:
    """outputs AnswerInput (strict): the query must be a str."""
    with pytest.raises(ValueError):
        AnswerInput(k=5, query=query, method="lexical",
                    processed_dir=PROCESSED_DIR)


def test_answer_input_rejects_path_processed_dir() -> None:
    """outputs AnswerInput (strict): a Path is not converted to str."""
    with pytest.raises(ValueError):
        AnswerInput(k=5, query=CPU_QUESTION, method="lexical",
                    processed_dir=Path(PROCESSED_DIR))


def test_answer_input_requires_processed_dir() -> None:
    """definition: all values required, no default (processed folder)."""
    with pytest.raises(ValueError):
        AnswerInput(k=5, query=CPU_QUESTION, method="lexical")


# Creation and output shape (outputs: AnswerService.answer)

def test_creating_service_loads_no_model(
        generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """outputs AnswerService: creating it loads no model."""
    AnswerService(run_log)
    assert generator.created == 0


def test_answer_returns_minimal_answer(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """outputs answer, constraints 12: it returns a MinimalAnswer model."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    output: AnswerOutput = AnswerService(run_log).answer(AnswerInput(
        k=1, query=CPU_QUESTION, method="lexical",
        processed_dir=PROCESSED_DIR))
    assert isinstance(output.answer, MinimalAnswer)


def test_answer_question_id_is_a_new_uuid_on_each_call(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 1: each call gets a new uuid, also on a cache hit."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    first: MinimalAnswer = ask(run_log, CPU_QUESTION, 1)
    second: MinimalAnswer = ask(run_log, CPU_QUESTION, 1)
    ids: List[str] = [str(uuid.UUID(first.question_id)),
                      str(uuid.UUID(second.question_id))]
    assert ids[0] != ids[1]


def test_answer_echoes_query_as_question(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 1: the MinimalAnswer carries the query."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    assert ask(run_log, CPU_QUESTION, 1).question == CPU_QUESTION


def test_answer_text_is_the_model_reply(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """descriptions 1, outputs answer: the generated text is the answer."""
    generator.reply = "Run VLLM_TARGET_DEVICE=cpu python setup.py install."
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    assert ask(run_log, CPU_QUESTION, 1).answer == generator.reply


def test_retrieved_sources_follow_ranking_order(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 1: readable sources come back in ranking order."""
    ranked: List[MinimalSource] = [
        corpus.source(SCHEDULER, SWAPPED_SNIPPET),
        corpus.source(CPU_DOC, CPU_BUILD_SNIPPET),
        corpus.source(SCHEDULER, PREFILLS_SNIPPET)]
    search.sources = ranked
    assert ask(run_log, SCHEDULER_QUESTION, 3).retrieved_sources == ranked


# Prompt (acceptance MUST 2)

def test_prompt_instructions_are_answer_instructions(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2: the system message is ANSWER_INSTRUCTIONS."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    ask(run_log, CPU_QUESTION, 1)
    assert generator.prompts[0]["instructions"] == ANSWER_INSTRUCTIONS


def test_prompt_carries_exact_corpus_text_of_each_source(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """definition a2: the text of each range is read from the corpus."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET),
                      corpus.source(SCHEDULER, PREFILLS_SNIPPET)]
    ask(run_log, CPU_QUESTION, 2)
    content: str = prompt_content(generator)
    assert CPU_BUILD_SNIPPET in content and PREFILLS_SNIPPET in content


def test_prompt_lists_sources_in_ranking_order_not_file_order(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2: a later range of a file ranked first goes first."""
    search.sources = [corpus.source(SCHEDULER, SWAPPED_SNIPPET),
                      corpus.source(SCHEDULER, PREFILLS_SNIPPET)]
    ask(run_log, SCHEDULER_QUESTION, 2)
    content: str = prompt_content(generator)
    assert content.index(SWAPPED_SNIPPET) < content.index(PREFILLS_SNIPPET)


def test_prompt_puts_question_after_sources(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2: instructions, then sources, then the question."""
    search.sources = [corpus.source(CPU_DOC, CPU_REQUIREMENTS_SNIPPET),
                      corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    ask(run_log, CPU_QUESTION, 2)
    content: str = prompt_content(generator)
    assert content.rindex(CPU_QUESTION) > content.index(CPU_BUILD_SNIPPET)


def test_prompt_leaves_out_text_outside_the_source_range(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2 (no chunk header): the section title stays out."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    ask(run_log, CPU_QUESTION, 1)
    assert "## Build wheel from source" not in prompt_content(generator)


def test_prompt_slices_ranges_by_characters_not_bytes(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """definition a2, outputs Chunk (characters, not bytes): emoji file."""
    search.sources = [corpus.source(README, README_SNIPPET)]
    ask(run_log, "Where was vLLM originally developed?", 1)
    assert README_SNIPPET in prompt_content(generator)


def test_source_ending_at_last_character_is_kept(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 1 (edge): a range ending at the last char is valid."""
    whole: MinimalSource = corpus.whole(README)
    search.sources = [whole]
    answer: MinimalAnswer = ask(run_log, "What is vLLM?", 1)
    assert answer.retrieved_sources == [whole]


def test_source_one_past_last_character_is_left_out(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """decided 2026-12-11: a range past the end (in chars) is left out."""
    length: int = len(corpus.text(README))
    search.sources = [corpus.span(README, 0, length + 1),
                      corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    answer: MinimalAnswer = ask(run_log, "What is vLLM?", 2)
    assert answer.retrieved_sources == [search.sources[1]]


# Token budget (acceptance MUST 2, decided 2026-12-11)

def test_prompt_fills_budget_up_to_exactly_3200_tokens(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2: 1 + 8 x 398 + 15 = 3200 tokens all fit."""
    search.sources = corpus.write_parts(PARTS_FILE, [398] * 8 + [15])
    ask(run_log, BUDGET_QUESTION, 9)
    assert "part09" in prompt_content(generator)


def test_source_one_token_over_3200_is_left_out_of_prompt(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2: 3201 tokens, the last source stays out."""
    search.sources = corpus.write_parts(PARTS_FILE, [398] * 8 + [16])
    ask(run_log, BUDGET_QUESTION, 9)
    content: str = prompt_content(generator)
    assert "part08" in content and "part09" not in content


def test_sources_after_first_overflow_stay_out_even_if_they_fit(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2: all sources after the first that does not fit."""
    search.sources = corpus.write_parts(PARTS_FILE, [398] * 8 + [16, 1])
    ask(run_log, BUDGET_QUESTION, 10)
    assert "part10" not in prompt_content(generator)


def test_overflow_sources_stay_in_retrieved_sources(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2, case 9: sources out of the prompt are returned."""
    search.sources = corpus.write_parts(PARTS_FILE, [398] * 8 + [16, 1])
    answer: MinimalAnswer = ask(run_log, BUDGET_QUESTION, 10)
    assert answer.retrieved_sources == search.sources


def test_overflow_event_says_n_of_m_sources_used(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2: an event says only 8 of 10 sources were used."""
    search.sources = corpus.write_parts(PARTS_FILE, [398] * 8 + [16, 1])
    ask(run_log, BUDGET_QUESTION, 10)
    found: List[str] = [
        message for kind in ("warning", "info")
        for message in messages(run_log, kind)
        if re.search(r"\b8\b", message) and re.search(r"\b10\b", message)]
    assert found


def test_budget_never_passes_model_maximum_minus_answer_tokens(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2, constraints 8: a 1200-token model gives 1000."""
    generator.context_tokens = 1200
    search.sources = corpus.write_parts(PARTS_FILE, [398, 398, 398])
    ask(run_log, BUDGET_QUESTION, 3)
    content: str = prompt_content(generator)
    assert "part02" in content and "part03" not in content


# Think block and empty answer (acceptance MUST 2, cases 5 and 6)

def test_think_block_is_removed_from_answer(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2: a <think> block never reaches the answer."""
    generator.reply = ("<think>\nThe user asks about the CPU backend.\n"
                       "</think>\n\nRun python setup.py install.")
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    answer: str = ask(run_log, CPU_QUESTION, 1).answer
    assert "think>" not in answer and "The user asks" not in answer


def test_think_block_removal_keeps_the_answer_text(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2: the text after the think block is the answer."""
    generator.reply = ("<think>\n\n</think>\n\n"
                       "Run python setup.py install.")
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    answer: str = ask(run_log, CPU_QUESTION, 1).answer
    assert answer == "Run python setup.py install."


@pytest.mark.parametrize("reply", ["<think>\n\n</think>\n\n", "", " \n"])
def test_empty_model_answer_gives_empty_string(
        reply: str, corpus: Corpus, generator: GeneratorState,
        search: SearchState, run_log: RunLog) -> None:
    """acceptance MUST 2, case 6: an empty answer is ''."""
    generator.reply = reply
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    assert ask(run_log, CPU_QUESTION, 1).answer == ""


def test_empty_model_answer_records_warning(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 2, outputs: an empty answer is a warning, no error."""
    generator.reply = "<think>\n\n</think>\n\n"
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    ask(run_log, CPU_QUESTION, 1)
    assert messages(run_log, "warning")


# Unreadable sources in answer (decided 2026-12-11, MUST NOT 1)

def test_missing_file_source_left_out_of_retrieved_sources(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 1: a file removed after index is not returned."""
    kept: MinimalSource = corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)
    search.sources = [corpus.source(SCHEDULER, PREFILLS_SNIPPET), kept]
    corpus.remove(SCHEDULER)
    assert ask(run_log, CPU_QUESTION, 2).retrieved_sources == [kept]


def test_missing_file_source_records_warning(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """decided 2026-12-11, outputs: a broken source gives a warning."""
    search.sources = [corpus.source(SCHEDULER, PREFILLS_SNIPPET),
                      corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    corpus.remove(SCHEDULER)
    ask(run_log, CPU_QUESTION, 2)
    assert messages(run_log, "warning")


def test_unreadable_file_source_left_out(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 1, prohibitions 5: a file without read permission."""
    kept: MinimalSource = corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)
    search.sources = [corpus.source(KV_DOC, "PagedAttention splits"), kept]
    locked: Path = corpus.root / corpus.path(KV_DOC)
    os.chmod(locked, 0)
    try:
        answer: MinimalAnswer = ask(run_log, CPU_QUESTION, 2)
    finally:
        os.chmod(locked, 0o644)
    assert answer.retrieved_sources == [kept]


def test_no_readable_source_skips_the_model(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """MUST NOT 1: without a valid source the model is never called."""
    search.sources = [corpus.source(SCHEDULER, PREFILLS_SNIPPET)]
    corpus.remove(SCHEDULER)
    ask(run_log, SCHEDULER_QUESTION, 1)
    assert generator.prompts == []


def test_no_readable_source_answers_empty_without_sources(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """decided 2026-12-11: answer '' and no retrieved source."""
    search.sources = [corpus.source(SCHEDULER, PREFILLS_SNIPPET)]
    corpus.remove(SCHEDULER)
    answer: MinimalAnswer = ask(run_log, SCHEDULER_QUESTION, 1)
    assert (answer.answer, answer.retrieved_sources) == ("", [])


# Search service (definition r1, outputs: errors of answer)

def test_search_receives_the_answer_input(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """definition r1: query, k, method and processed folder go to search."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    ask(run_log, CPU_QUESTION, 4, method="hybrid")
    sent: SearchInput = search.calls[0]
    assert (sent.query, sent.k, sent.method, sent.processed_dir) == (
        CPU_QUESTION, 4, "hybrid", PROCESSED_DIR)


def test_search_value_error_reaches_the_caller(
        generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """outputs answer: ValueError('no indexed term matches the query')."""
    search.error = ValueError("no indexed term matches the query")
    with pytest.raises(ValueError,
                       match="no indexed term matches the query"):
        ask(run_log, "zxqv wplk", 5)


def test_search_runtime_error_reaches_the_caller(
        generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """outputs answer: RuntimeError when the semantic part is missing."""
    search.error = RuntimeError(
        "method semantic is not available: run index to add the vectors")
    with pytest.raises(RuntimeError, match="method semantic"):
        ask(run_log, CPU_QUESTION, 5, method="semantic")


def test_answer_before_index_raises_run_index_first(
        workspace: Path, generator: GeneratorState,
        run_log: RunLog) -> None:
    """outputs answer: real search service, no index: 'run index first'."""
    data: AnswerInput = AnswerInput(k=5, query=CPU_QUESTION,
                                    method="lexical",
                                    processed_dir="data/processed_new")
    with pytest.raises(FileNotFoundError, match="run index first"):
        AnswerService(run_log).answer(data)


def test_answer_before_index_loads_no_model(
        workspace: Path, generator: GeneratorState,
        run_log: RunLog) -> None:
    """outputs answer: a failed search never loads the generation model."""
    data: AnswerInput = AnswerInput(k=5, query=CPU_QUESTION,
                                    method="lexical",
                                    processed_dir="data/processed_new")
    with pytest.raises(FileNotFoundError):
        AnswerService(run_log).answer(data)
    assert generator.created == 0


def test_search_log_receives_the_search_warnings_only(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog, dataset_run_log: RunLog,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """definition: search_log gets the search events, run_log the rest."""
    def build(search_run_log: RunLog) -> SearchDouble:
        """Create a search double that warns in the log it receives."""
        def warn() -> None:
            """Record one warning of the search service."""
            search_run_log.record(RunLogInput(
                type="warning", message="search warning",
                question_id=None))

        search.during_search = warn
        return SearchDouble(search)

    monkeypatch.setattr(SEARCH_TARGET, build)
    generator.reply = ""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    AnswerService(run_log, dataset_run_log).answer(AnswerInput(
        k=1, query=CPU_QUESTION, method="lexical",
        processed_dir=PROCESSED_DIR))
    first: List[str] = messages(run_log, "warning")
    assert messages(dataset_run_log, "warning") == ["search warning"]
    assert first and "search warning" not in first


def test_search_service_gets_run_log_without_search_log(
        generator: GeneratorState, search: SearchState,
        run_log: RunLog, monkeypatch: pytest.MonkeyPatch) -> None:
    """definition: without search_log the search events go to run_log."""
    received: List[RunLog] = []

    def build(search_run_log: RunLog) -> SearchDouble:
        """Create a search double and keep the log it receives."""
        received.append(search_run_log)
        return SearchDouble(search)

    monkeypatch.setattr(SEARCH_TARGET, build)
    AnswerService(run_log)
    assert len(received) == 1 and received[0] is run_log


# Answer cache (acceptance MUST 3, constraints 13, descriptions 2)

def test_repeated_answer_loads_no_model(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 3: a cache hit does not load the generation model."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    ask(run_log, CPU_QUESTION, 1)
    ask(run_log, CPU_QUESTION, 1)
    assert generator.created == 1


def test_cache_hit_returns_the_stored_text(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 3: the hit returns the first generated answer."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    first: str = ask(run_log, CPU_QUESTION, 1).answer
    generator.reply = "A different reply that must not be returned."
    assert ask(run_log, CPU_QUESTION, 1).answer == first


def test_cache_is_read_after_the_search(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 3, cache: answer always calls search first."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    ask(run_log, CPU_QUESTION, 1)
    ask(run_log, CPU_QUESTION, 1)
    assert len(search.calls) == 2


def test_cache_misses_when_k_changes(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """cache (key: processed folder, method, query, k): k=2 then k=1."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET),
                      corpus.source(CPU_DOC, CPU_REQUIREMENTS_SNIPPET)]
    ask(run_log, CPU_QUESTION, 2)
    ask(run_log, CPU_QUESTION, 1)
    assert len(generator.prompts) == 2


def test_cache_misses_when_method_changes(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """cache (key: processed folder, method, query, k): lexical, hybrid."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    ask(run_log, CPU_QUESTION, 1, method="lexical")
    ask(run_log, CPU_QUESTION, 1, method="hybrid")
    assert len(generator.prompts) == 2


def test_answer_over_token_limit_is_not_stored(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 3: a source left out by the budget blocks storing."""
    search.sources = corpus.write_parts(PARTS_FILE, [398] * 8 + [16])
    ask(run_log, BUDGET_QUESTION, 9)
    ask(run_log, BUDGET_QUESTION, 9)
    assert len(generator.prompts) == 2


def test_answer_with_missing_source_is_not_stored(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 3: a broken source left out blocks storing."""
    search.sources = [corpus.source(SCHEDULER, PREFILLS_SNIPPET),
                      corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    corpus.remove(SCHEDULER)
    ask(run_log, CPU_QUESTION, 2)
    ask(run_log, CPU_QUESTION, 2)
    assert len(generator.prompts) == 2


def test_answer_is_stored_with_version_active_before_search(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """acceptance MUST 3, constraints 13: index ran during the search."""
    def reindex() -> None:
        """Another command activates v2_2000 while answer searches."""
        set_active(corpus.root, "v2_2000")

    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)]
    search.during_search = reindex
    ask(run_log, CPU_QUESTION, 1)
    search.during_search = None
    ask(run_log, CPU_QUESTION, 1)
    assert len(generator.prompts) == 2


def test_cached_answer_kept_after_source_file_removed(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """decided 2026-12-11: the stored answer is returned as it is."""
    search.sources = [corpus.source(CPU_DOC, CPU_BUILD_SNIPPET),
                      corpus.source(SCHEDULER, PREFILLS_SNIPPET)]
    first: str = ask(run_log, CPU_QUESTION, 2).answer
    corpus.remove(SCHEDULER)
    generator.reply = "A different reply that must not be returned."
    assert ask(run_log, CPU_QUESTION, 2).answer == first


def test_removed_source_left_out_on_cache_hit(
        corpus: Corpus, generator: GeneratorState, search: SearchState,
        run_log: RunLog) -> None:
    """decided 2026-12-11: on a hit the removed source is not returned."""
    kept: MinimalSource = corpus.source(CPU_DOC, CPU_BUILD_SNIPPET)
    search.sources = [kept, corpus.source(SCHEDULER, PREFILLS_SNIPPET)]
    ask(run_log, CPU_QUESTION, 2)
    corpus.remove(SCHEDULER)
    assert ask(run_log, CPU_QUESTION, 2).retrieved_sources == [kept]
