"""Tests of the internal models of block 1 (acceptance MUST 2, outputs)."""
import json
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from pydantic import ValidationError

from src.shared.defaults import EMBEDDING_MODEL, MAX_CHUNK_SIZE
from src.shared.models import (
    Chunk,
    ChunkTextInput,
    ContentHashInput,
    FindKeywordsInput,
    IndexSettings,
    KeywordsHashInput,
    MinimalSource,
    TokenizeInput,
)

SCHEDULER = "vllm-0.10.1/vllm/core/scheduler.py"
CODE_LINE = "        self.block_manager.free(seq)\n"


def source(first: int, last: int, file_path: str = SCHEDULER) -> Any:
    """Return a MinimalSource of the scheduler file."""
    return MinimalSource(
        file_path=file_path,
        first_character_index=first,
        last_character_index=last,
    )


def source_dict(first: int, last: int) -> Dict[str, Any]:
    """Return the fields of a MinimalSource as a dict."""
    return {
        "file_path": SCHEDULER,
        "first_character_index": first,
        "last_character_index": last,
    }


def chunk_id(first: int, last: int, file_path: str = SCHEDULER) -> str:
    """Return the id a Chunk of the range must have: path:first-last."""
    return f"{file_path}:{first}-{last}"


def code_text(length: int) -> str:
    """Return scheduler-like code of exactly length characters."""
    repeats = length // len(CODE_LINE) + 1
    return (CODE_LINE * repeats)[:length]


# --- Chunk ------------------------------------------------------------------


@pytest.mark.parametrize("size", [1, 2, 500, 1999, 2000])
def test_chunk_is_created_at_the_size_limits(size: int) -> None:
    """acceptance MUST 2: text length equals the range, size 1..2000.

    The required header is None when the chunk has none, accepts any str
    (also empty, a subclass or longer than 2000) and is not counted in
    max_chunk_size nor in the text length.
    """
    chunk = Chunk(
        id=chunk_id(40, 40 + size),
        text=code_text(size), source=source(40, 40 + size),
        max_chunk_size=size, header=None,
    )
    assert chunk.max_chunk_size == size
    assert chunk.text == code_text(size)
    assert chunk.source == source(40, 40 + size)
    assert chunk.header is None
    assert "header" in chunk.model_fields_set
    for header in ["", "class Scheduler:", Word("scheduler.py"),
                   code_text(size + 1), code_text(MAX_CHUNK_SIZE + 1)]:
        with_header = Chunk(
            id=chunk_id(40, 40 + size),
            text=code_text(size), source=source(40, 40 + size),
            max_chunk_size=size, header=header,
        )
        assert with_header.header == header
        assert with_header.text == code_text(size)
        assert "header" in with_header.model_fields_set


@pytest.mark.parametrize(
    "max_chunk_size",
    [0, -1, 2001, 3000, True, 500.0, "500", None],
    ids=["zero", "negative", "2001", "3000", "bool", "float", "str", "none"],
)
def test_chunk_rejects_max_chunk_size_outside_1_to_2000(
    max_chunk_size: Any,
) -> None:
    """acceptance MUST 2; outputs: Chunk; prohibitions 2."""
    with pytest.raises(ValidationError):
        Chunk(id=chunk_id(0, 1), text="x", source=source(0, 1),
              max_chunk_size=max_chunk_size, header=None)


def test_chunk_requires_max_chunk_size() -> None:
    """acceptance MUST 2: max_chunk_size is required, no default."""
    with pytest.raises(ValidationError):
        Chunk(id=chunk_id(0, 10), text=code_text(10),  # type: ignore
              source=source(0, 10), header=None)


def test_chunk_requires_header() -> None:
    """acceptance MUST 2; outputs: Chunk; a missing header raises.

    The header has no default, not even None: it is required in the
    constructor, in model_validate and in model_validate_json.
    """
    data: Dict[str, Any] = {"id": chunk_id(0, 10), "text": code_text(10),
                            "source": source_dict(0, 10),
                            "max_chunk_size": 10}
    with pytest.raises(ValidationError):
        Chunk(**data)
    with pytest.raises(ValidationError):
        Chunk.model_validate(data)
    with pytest.raises(ValidationError):
        Chunk.model_validate_json(json.dumps(data))


def test_chunk_header_does_not_count_in_max_chunk_size() -> None:
    """acceptance MUST 2: a header longer than the range is accepted.

    A text of exactly max_chunk_size characters with a non-empty header
    is valid, and the header does not join the text.
    """
    chunk = Chunk(
        id=chunk_id(0, 10),
        text=code_text(10), source=source(0, 10), max_chunk_size=10,
        header="class Scheduler:",
    )
    assert chunk.text == code_text(10)
    assert len(chunk.text) == 10
    assert chunk.header == "class Scheduler:"


def test_chunk_header_does_not_fix_a_wrong_text_length() -> None:
    """acceptance MUST 2: text plus header matching the range is rejected."""
    with pytest.raises(ValidationError):
        Chunk(id=chunk_id(0, 10), text=code_text(4), source=source(0, 10),
              max_chunk_size=10, header=code_text(6))


def test_chunk_rejects_a_range_wider_than_its_max_chunk_size() -> None:
    """acceptance MUST 2: source.has_valid_range(max_chunk_size) is True."""
    with pytest.raises(ValidationError):
        Chunk(id=chunk_id(0, 501), text=code_text(501),
              source=source(0, 501), max_chunk_size=500, header=None)


def test_chunk_rejects_a_source_wider_than_2000_characters() -> None:
    """prohibitions 2: no source wider than 2000 characters."""
    with pytest.raises(ValidationError):
        Chunk(
            id=chunk_id(0, 2001),
            text=code_text(2001), source=source(0, 2001),
            max_chunk_size=2000, header=None,
        )


def test_chunk_rejects_an_empty_range_with_empty_text() -> None:
    """acceptance MUST 2: an empty range is not a valid range."""
    with pytest.raises(ValidationError):
        Chunk(id=chunk_id(300, 300), text="", source=source(300, 300),
              max_chunk_size=2000, header=None)


def test_chunk_rejects_a_negative_first_index() -> None:
    """acceptance MUST 2: first_character_index >= 0."""
    with pytest.raises(ValidationError):
        Chunk(id=chunk_id(-1, 9), text=code_text(10), source=source(-1, 9),
              max_chunk_size=2000, header=None)


def test_chunk_accepts_first_index_zero() -> None:
    """acceptance MUST 2: first_character_index 0 is the minimum."""
    chunk = Chunk(id=chunk_id(0, 10), text=code_text(10),
                  source=source(0, 10), max_chunk_size=10, header=None)
    assert chunk.source.first_character_index == 0


@pytest.mark.parametrize("length", [99, 101], ids=["shorter", "longer"])
def test_chunk_rejects_text_length_different_from_the_range(
    length: int,
) -> None:
    """acceptance MUST 2: len(text) equals last minus first index."""
    with pytest.raises(ValidationError):
        Chunk(id=chunk_id(200, 300), text=code_text(length),
              source=source(200, 300), max_chunk_size=2000, header=None)


def test_chunk_measures_text_in_characters_not_bytes() -> None:
    """outputs: Chunk; text length is characters, not bytes."""
    text = "Qwen3 ✓ — 多模态 🚀"
    assert len(text.encode("utf-8")) != len(text)
    chunk = Chunk(id=chunk_id(0, len(text)), text=text,
                  source=source(0, len(text)), max_chunk_size=20, header=None)
    assert chunk.text == text


def test_chunk_rejects_a_range_matching_the_byte_length() -> None:
    """outputs: Chunk; a byte-sized range does not match the text."""
    text = "Qwen3 ✓ — 多模态 🚀"
    byte_length = len(text.encode("utf-8"))
    with pytest.raises(ValidationError):
        Chunk(id=chunk_id(0, byte_length), text=text,
              source=source(0, byte_length), max_chunk_size=2000, header=None)


def test_chunk_counts_windows_line_endings_as_two_characters() -> None:
    """outputs: Chunk; a .txt chunk with CRLF keeps exact lengths."""
    text = "max_model_len: 4096\r\nswap_space: 4\r\n"
    chunk = Chunk(id=chunk_id(0, len(text)), text=text,
                  source=source(0, len(text)), max_chunk_size=50, header=None)
    assert len(chunk.text) == 36


@pytest.mark.parametrize(
    "field, value",
    [("text", code_text(10).encode()), ("header", b"class Scheduler:"),
     ("header", 7), ("header", ["class Scheduler:"])],
    ids=["text_bytes", "header_bytes", "header_int", "header_list"],
)
def test_chunk_rejects_text_bytes(field: str, value: Any) -> None:
    """outputs: Chunk rejects text bytes and header bytes, int and list."""
    data: Dict[str, Any] = {"id": chunk_id(0, 10), "text": code_text(10),
                            "source": source(0, 10),
                            "max_chunk_size": 10, "header": None}
    data[field] = value
    with pytest.raises(ValidationError):
        Chunk.model_validate(data)


def test_chunk_requires_id() -> None:
    """outputs: Chunk; a missing id raises, it has no default."""
    data: Dict[str, Any] = {"text": code_text(10),
                            "source": source_dict(0, 10),
                            "max_chunk_size": 10, "header": None}
    with pytest.raises(ValidationError):
        Chunk.model_validate(data)
    with pytest.raises(ValidationError):
        Chunk.model_validate_json(json.dumps(data))


@pytest.mark.parametrize(
    "value", [7, b"vllm-0.10.1/vllm/core/scheduler.py:0-10", None],
    ids=["int", "bytes", "none"],
)
def test_chunk_rejects_an_id_that_is_not_a_str(value: Any) -> None:
    """outputs: Chunk; id is a strict str."""
    with pytest.raises(ValidationError):
        Chunk(id=value, text=code_text(10), source=source(0, 10),
              max_chunk_size=10, header=None)


@pytest.mark.parametrize(
    "wrong",
    [f"{SCHEDULER}:0-11", f"{SCHEDULER}:1-10", "other.py:0-10", "",
     f"{SCHEDULER}:0-10 "],
    ids=["last", "first", "path", "empty", "trailing_space"],
)
def test_chunk_rejects_an_id_that_differs_from_path_first_last(
    wrong: str,
) -> None:
    """outputs: Chunk; id must equal path:first-last of its source."""
    with pytest.raises(ValidationError):
        Chunk(id=wrong, text=code_text(10), source=source(0, 10),
              max_chunk_size=10, header=None)


def test_chunk_accepts_the_id_made_of_path_and_range() -> None:
    """outputs: Chunk; the id path:first-last is accepted and kept."""
    chunk = Chunk(id=f"{SCHEDULER}:0-10", text=code_text(10),
                  source=source(0, 10), max_chunk_size=10, header=None)
    assert chunk.id == f"{SCHEDULER}:0-10"


def test_chunk_accepts_a_source_dict() -> None:
    """outputs: Chunk source accepts a dict with the MinimalSource fields.

    In model_validate_json the header also accepts a str or null.
    """
    data: Dict[str, Any] = {"id": chunk_id(0, 10), "text": code_text(10),
                            "source": source_dict(0, 10),
                            "max_chunk_size": 10, "header": None}
    chunk = Chunk.model_validate(data)
    assert isinstance(chunk.source, MinimalSource)
    assert chunk.header is None
    for header in ["class Scheduler:", "", None]:
        data["header"] = header
        with_header = Chunk.model_validate_json(json.dumps(data))
        assert isinstance(with_header.source, MinimalSource)
        assert with_header.header == header
        assert "header" in with_header.model_fields_set
        assert Chunk.model_validate_json(
            with_header.model_dump_json()
        ) == with_header


def test_chunk_validates_a_source_dict_strictly() -> None:
    """outputs: Chunk; a source dict with a float index is rejected."""
    data = source_dict(0, 10)
    data["first_character_index"] = 0.0
    with pytest.raises(ValidationError):
        Chunk.model_validate(
            {"id": chunk_id(0, 10), "text": code_text(10), "source": data,
             "max_chunk_size": 10, "header": None}
        )


def test_chunk_checks_the_range_of_a_source_dict() -> None:
    """acceptance MUST 2: the range rules also apply to a source dict."""
    with pytest.raises(ValidationError):
        Chunk.model_validate(
            {"id": chunk_id(10, 10), "text": "",
             "source": source_dict(10, 10),
             "max_chunk_size": 10, "header": None}
        )


@pytest.mark.parametrize(
    "other",
    [
        (SCHEDULER, 0, 10),
        SimpleNamespace(file_path=SCHEDULER, first_character_index=0,
                        last_character_index=10),
        None,
    ],
    ids=["tuple", "object_with_fields", "none"],
)
def test_chunk_rejects_a_source_of_another_type(other: Any) -> None:
    """outputs: Chunk source rejects objects other than MinimalSource/dict."""
    with pytest.raises(ValidationError):
        Chunk(id=chunk_id(0, 10), text=code_text(10), source=other,
              max_chunk_size=10, header=None)


def test_chunk_accepts_a_source_changed_after_its_creation() -> None:
    """outputs: a nested instance changed after creation is not rechecked."""
    changed = source(0, 10)
    changed.first_character_index = 0.0  # type: ignore[assignment]
    chunk = Chunk(id=f"{SCHEDULER}:0.0-10", text=code_text(10),
                  source=changed, max_chunk_size=10, header=None)
    assert chunk.source.first_character_index == 0.0


def test_chunk_ignores_unknown_fields() -> None:
    """outputs: rule for every pydantic model, unknown fields ignored."""
    chunk = Chunk.model_validate(
        {"id": chunk_id(0, 10), "text": code_text(10),
         "source": source_dict(0, 10),
         "max_chunk_size": 10, "header": "class Scheduler:",
         "bm25_score": 3.2}
    )
    assert "bm25_score" not in chunk.model_dump()
    assert chunk.model_dump()["header"] == "class Scheduler:"


# --- IndexSettings ---


@pytest.mark.parametrize(
    "max_chunk_size, embedding_model",
    [(1, None), (2000, "all-MiniLM-L6-v2"), (500, ""), (1999, "custom")],
)
def test_index_settings_accepts_valid_values(
    max_chunk_size: int, embedding_model: Any
) -> None:
    """acceptance MUST 2; outputs: IndexSettings."""
    settings = IndexSettings(
        max_chunk_size=max_chunk_size, embedding_model=embedding_model
    )
    assert settings.max_chunk_size == max_chunk_size
    assert settings.embedding_model == embedding_model


@pytest.mark.parametrize(
    "max_chunk_size",
    [0, -1, 2001, True, 500.0, "500", None],
    ids=["zero", "negative", "2001", "bool", "float", "str", "none"],
)
def test_index_settings_rejects_max_chunk_size_outside_1_to_2000(
    max_chunk_size: Any,
) -> None:
    """acceptance MUST 2; outputs: IndexSettings; prohibitions 2."""
    with pytest.raises(ValidationError):
        IndexSettings(max_chunk_size=max_chunk_size, embedding_model=None)


@pytest.mark.parametrize("missing", ["max_chunk_size", "embedding_model"])
def test_index_settings_requires_both_fields(missing: str) -> None:
    """acceptance MUST 2: embedding_model is required, even if None."""
    data: Dict[str, Any] = {"max_chunk_size": 800, "embedding_model": None}
    del data[missing]
    with pytest.raises(ValidationError):
        IndexSettings.model_validate(data)


@pytest.mark.parametrize("embedding_model", [384, b"all-MiniLM-L6-v2"])
def test_index_settings_rejects_embedding_model_of_another_type(
    embedding_model: Any,
) -> None:
    """outputs: IndexSettings embedding_model rejects int and bytes."""
    with pytest.raises(ValidationError):
        IndexSettings(max_chunk_size=800, embedding_model=embedding_model)


@pytest.mark.parametrize("embedding_model", [None, "all-MiniLM-L6-v2"])
def test_index_settings_survive_a_json_round_trip(
    embedding_model: Any,
) -> None:
    """constraints 11: build settings of a version are stored and read."""
    settings = IndexSettings(max_chunk_size=1200,
                             embedding_model=embedding_model)
    restored = IndexSettings.model_validate_json(settings.model_dump_json())
    assert restored == settings


def test_index_settings_store_the_default_embedding_model_name() -> None:
    """constraints 7: every index version stores the embedding model name."""
    settings = IndexSettings(max_chunk_size=MAX_CHUNK_SIZE,
                             embedding_model=EMBEDDING_MODEL)
    assert settings.model_dump()["embedding_model"] == "all-MiniLM-L6-v2"


# --- Hash input models ---


class FileBytes(bytes):
    """A bytes subclass, as returned by some readers."""


class Word(str):
    """A str subclass holding a keyword."""


@pytest.mark.parametrize(
    "content",
    [b"", b"# vLLM\n", FileBytes(b"import torch\n")],
    ids=["empty", "bytes", "bytes_subclass"],
)
def test_content_hash_input_accepts_bytes(content: bytes) -> None:
    """outputs: ContentHashInput accepts bytes and subclasses, also empty."""
    assert ContentHashInput(content=content).content == content


@pytest.mark.parametrize(
    "content",
    ["# vLLM\n", bytearray(b"# vLLM\n"), memoryview(b"# vLLM\n"), 7, None],
    ids=["str", "bytearray", "memoryview", "int", "none"],
)
def test_content_hash_input_rejects_other_types(content: Any) -> None:
    """outputs: ContentHashInput rejects str, bytearray, memoryview..."""
    with pytest.raises(ValidationError):
        ContentHashInput(content=content)


def test_content_hash_input_from_json_accepts_a_string() -> None:
    """outputs: model_validate_json accepts a JSON string for bytes."""
    model = ContentHashInput.model_validate_json('{"content": "# vLLM"}')
    assert model.content == b"# vLLM"


@pytest.mark.parametrize(
    "keywords",
    [frozenset(), frozenset({"qwen", "minilm", "loras"}),
     frozenset({Word("pagedattention")})],
    ids=["empty", "str", "str_subclass"],
)
def test_keywords_hash_input_accepts_frozensets_of_str(
    keywords: frozenset,
) -> None:
    """outputs: KeywordsHashInput accepts a frozenset of str, also empty."""
    assert KeywordsHashInput(keywords=keywords).keywords == keywords


@pytest.mark.parametrize(
    "keywords",
    [["qwen"], {"qwen"}, ("qwen",), "qwen", None, frozenset({1}),
     frozenset({b"qwen"})],
    ids=["list", "set", "tuple", "str", "none", "frozenset_int",
         "frozenset_bytes"],
)
def test_keywords_hash_input_rejects_other_types(keywords: Any) -> None:
    """outputs: KeywordsHashInput rejects list, set, tuple, str, None..."""
    with pytest.raises(ValidationError):
        KeywordsHashInput(keywords=keywords)


def test_keywords_hash_input_from_json_accepts_an_array() -> None:
    """outputs: KeywordsHashInput model_validate_json accepts an array."""
    model = KeywordsHashInput.model_validate_json(
        '{"keywords": ["qwen", "minilm", "loras"]}'
    )
    assert model.keywords == frozenset({"qwen", "minilm", "loras"})


# --- Tokenizer input models ---


@pytest.mark.parametrize(
    "text", [b"PagedAttention", 7, None], ids=["bytes", "int", "none"]
)
def test_tokenize_input_rejects_text_of_another_type(text: Any) -> None:
    """outputs: TokenizeInput rejects text bytes, int or None."""
    with pytest.raises(ValidationError):
        TokenizeInput(text=text, keywords=frozenset())


@pytest.mark.parametrize(
    "keywords",
    [["qwen"], {"qwen"}, None, frozenset({1})],
    ids=["list", "set", "none", "frozenset_int"],
)
def test_tokenize_input_rejects_keywords_of_another_type(
    keywords: Any,
) -> None:
    """outputs: TokenizeInput rejects keywords list, set, None or int."""
    with pytest.raises(ValidationError):
        TokenizeInput(text="PagedAttention", keywords=keywords)


def test_tokenize_input_requires_keywords() -> None:
    """outputs: rule for every model, a missing required field raises."""
    with pytest.raises(ValidationError):
        TokenizeInput.model_validate({"text": "PagedAttention"})


def test_tokenize_input_from_json_accepts_an_array_of_keywords() -> None:
    """outputs: TokenizeInput model_validate_json accepts a JSON array."""
    model = TokenizeInput.model_validate_json(
        '{"text": "PagedAttention", "keywords": ["pagedattention"]}'
    )
    assert model.keywords == frozenset({"pagedattention"})


class ChunkTexts(List[str]):
    """A list subclass holding chunk texts."""


@pytest.mark.parametrize(
    "texts",
    [[], ["# vLLM"], ChunkTexts(["# vLLM", "import torch"])],
    ids=["empty", "list", "list_subclass"],
)
def test_find_keywords_input_accepts_lists_of_str(texts: List[str]) -> None:
    """outputs: FindKeywordsInput accepts a list of str, also empty."""
    assert FindKeywordsInput(texts=texts).texts == list(texts)


@pytest.mark.parametrize(
    "texts",
    ["# vLLM", ("# vLLM",), {"# vLLM"}, (t for t in ["# vLLM"]), None, [1],
     [b"# vLLM"]],
    ids=["str", "tuple", "set", "generator", "none", "list_int",
         "list_bytes"],
)
def test_find_keywords_input_rejects_other_types(texts: Any) -> None:
    """outputs: FindKeywordsInput rejects str, tuple, set, generator..."""
    with pytest.raises(ValidationError):
        FindKeywordsInput(texts=texts)


# --- ChunkTextInput ---


README = "vllm-0.10.1/README.md"


def chunk_text_data() -> Dict[str, Any]:
    """Return valid ChunkTextInput fields for the vLLM README."""
    return {"text": "# vLLM\n", "file_path": README, "max_chunk_size": 500}


@pytest.mark.parametrize(
    "file_path",
    [SCHEDULER, README, "vllm-0.10.1/requirements/common.txt", ".txt",
     Word("vllm-0.10.1/setup.py")],
    ids=["py", "md", "txt", "bare_txt", "str_subclass"],
)
def test_chunk_text_input_accepts_indexed_extensions(file_path: str) -> None:
    """acceptance MUST 2: file_path ends in one of INDEXED_EXTENSIONS."""
    model = ChunkTextInput(text="# vLLM\n", file_path=file_path,
                           max_chunk_size=500)
    assert model.file_path == file_path


@pytest.mark.parametrize(
    "file_path",
    ["vllm-0.10.1/README.MD", "vllm-0.10.1/setup.PY", "notes.Txt",
     "vllm-0.10.1/docs/index.rst", "vllm-0.10.1/setup.pyc",
     "vllm-0.10.1/setup.py.bak", "vllm-0.10.1/README.md ", "setup_py",
     "readmemd", "", "vllm-0.10.1/LICENSE"],
    ids=["upper_md", "upper_py", "mixed_txt", "rst", "pyc", "py_bak",
         "trailing_space", "no_dot_py", "no_dot_md", "empty",
         "no_extension"],
)
def test_chunk_text_input_rejects_other_extensions(file_path: str) -> None:
    """acceptance MUST 2; outputs: any other file_path raises.

    The extension check stays on with strict=False.
    """
    data = chunk_text_data()
    data["file_path"] = file_path
    with pytest.raises(ValidationError):
        ChunkTextInput.model_validate(data)
    with pytest.raises(ValidationError):
        ChunkTextInput.model_validate(data, strict=False)


@pytest.mark.parametrize(
    "text",
    ["", "# vLLM\n", code_text(500), code_text(MAX_CHUNK_SIZE + 1),
     Word("import torch\n")],
    ids=["empty", "short", "equal_to_size", "longer_than_2000",
         "str_subclass"],
)
def test_chunk_text_input_accepts_any_text(text: str) -> None:
    """outputs: text is any str, also empty or longer than max_chunk_size."""
    model = ChunkTextInput(text=text, file_path=SCHEDULER,
                           max_chunk_size=500)
    assert model.text == text


@pytest.mark.parametrize("size", [1, 2, 500, 1999, MAX_CHUNK_SIZE])
def test_chunk_text_input_accepts_max_chunk_size_1_to_2000(size: int) -> None:
    """acceptance MUST 2: max_chunk_size from 1 to MAX_CHUNK_SIZE."""
    model = ChunkTextInput(text="# vLLM\n", file_path=README,
                           max_chunk_size=size)
    assert model.max_chunk_size == size


@pytest.mark.parametrize(
    "max_chunk_size",
    [0, -1, 2001, "500", 5.0, True, None],
    ids=["zero", "negative", "2001", "str", "float", "bool", "none"],
)
def test_chunk_text_input_rejects_max_chunk_size_outside_1_to_2000(
    max_chunk_size: Any,
) -> None:
    """acceptance MUST 2; outputs: ChunkTextInput max_chunk_size."""
    data = chunk_text_data()
    data["max_chunk_size"] = max_chunk_size
    with pytest.raises(ValidationError):
        ChunkTextInput.model_validate(data)


@pytest.mark.parametrize(
    "field, value",
    [("text", b"# vLLM\n"), ("file_path", None), ("file_path", 7),
     ("file_path", README.encode())],
    ids=["text_bytes", "file_path_none", "file_path_int",
         "file_path_bytes"],
)
def test_chunk_text_input_rejects_values_of_another_type(
    field: str, value: Any
) -> None:
    """outputs: rejects text bytes and file_path None, int or bytes."""
    data = chunk_text_data()
    data[field] = value
    with pytest.raises(ValidationError):
        ChunkTextInput.model_validate(data)


@pytest.mark.parametrize("missing", ["text", "file_path", "max_chunk_size"])
def test_chunk_text_input_requires_the_three_fields(missing: str) -> None:
    """acceptance MUST 2: ChunkTextInput requires the three fields."""
    data = chunk_text_data()
    del data[missing]
    with pytest.raises(ValidationError):
        ChunkTextInput(**data)
    with pytest.raises(ValidationError):
        ChunkTextInput.model_validate_json(json.dumps(data))


def test_chunk_text_input_strict_false_converts_the_size() -> None:
    """outputs: with strict=False the size "5" becomes 5."""
    data = chunk_text_data()
    data["max_chunk_size"] = "5"
    model = ChunkTextInput.model_validate(data, strict=False)
    assert model.max_chunk_size == 5


def test_chunk_text_input_from_json_converts_no_number() -> None:
    """outputs: model_validate_json does not accept "5" as an int."""
    data = chunk_text_data()
    assert ChunkTextInput.model_validate_json(
        json.dumps(data)
    ) == ChunkTextInput(**data)
    data["max_chunk_size"] = "5"
    with pytest.raises(ValidationError):
        ChunkTextInput.model_validate_json(json.dumps(data))


def test_chunk_text_input_validation_error_is_a_value_error() -> None:
    """outputs: ValidationError is a ValueError."""
    data = chunk_text_data()
    data["file_path"] = "vllm-0.10.1/docs/index.rst"
    with pytest.raises(ValueError):
        ChunkTextInput.model_validate(data)
    assert issubclass(ValidationError, ValueError)


def test_chunk_text_input_ignores_unknown_fields() -> None:
    """outputs: rule for every pydantic model, unknown fields ignored."""
    data = chunk_text_data()
    data["encoding"] = "utf-8"
    model = ChunkTextInput.model_validate(data)
    assert "encoding" not in model.model_dump()
    assert model.model_dump() == chunk_text_data()


def test_chunk_text_input_field_changed_after_creation() -> None:
    """outputs: a field changed after creation is not validated."""
    model = ChunkTextInput(**chunk_text_data())
    model.file_path = "vllm-0.10.1/docs/index.rst"
    assert model.file_path == "vllm-0.10.1/docs/index.rst"
