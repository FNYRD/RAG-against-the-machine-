"""Tests of src.shared.defaults (block 1, acceptance MUST 3)."""
import os
import re
import sys

from src.shared.defaults import (
    DEFAULT_LOG_DIR,
    DEFAULT_METHOD,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    MAX_CHUNK_SIZE,
    METHODS,
)


def test_max_chunk_size_is_the_int_2000() -> None:
    """acceptance MUST 3; outputs: MAX_CHUNK_SIZE; prohibitions 2."""
    assert type(MAX_CHUNK_SIZE) is int
    assert MAX_CHUNK_SIZE == 2000


def test_methods_are_exactly_lexical_semantic_hybrid() -> None:
    """acceptance MUST 3; outputs: METHODS."""
    assert type(METHODS) is tuple
    assert METHODS == ("lexical", "semantic", "hybrid")


def test_default_method_is_lexical_and_valid() -> None:
    """acceptance MUST 3; outputs: DEFAULT_METHOD."""
    assert DEFAULT_METHOD == "lexical"
    assert DEFAULT_METHOD in METHODS


def test_default_folders_match_the_repository_layout() -> None:
    """acceptance MUST 3; outputs: DEFAULT_*_DIR; constraints 14."""
    assert DEFAULT_RAW_DIR == "data/raw"
    assert DEFAULT_PROCESSED_DIR == "data/processed"
    assert DEFAULT_LOG_DIR == "logs"


def test_default_folders_are_relative_defaults_not_fixed_paths() -> None:
    """prohibitions 3: defaults allowed, never a hard-coded absolute path."""
    for folder in (DEFAULT_RAW_DIR, DEFAULT_PROCESSED_DIR, DEFAULT_LOG_DIR):
        assert not os.path.isabs(folder)


def test_embedding_model_is_all_minilm_l6_v2() -> None:
    """acceptance MUST 3; outputs: EMBEDDING_MODEL; constraints 7."""
    assert EMBEDDING_MODEL == "all-MiniLM-L6-v2"


def test_generation_model_is_qwen3_0_6b() -> None:
    """acceptance MUST 3; outputs: GENERATION_MODEL; constraints 8."""
    assert GENERATION_MODEL == "Qwen/Qwen3-0.6B"


def test_no_default_value_for_k() -> None:
    """acceptance MUST 3; outputs: there is no default value for k."""
    defaults = sys.modules.get("src.shared.defaults")
    assert defaults is not None, "src.shared.defaults must be imported"
    names = [name for name in vars(defaults) if not name.startswith("__")]
    k_names = [
        name for name in names if re.search(r"(^|_)K($|_)", name.upper())
    ]
    assert k_names == []
