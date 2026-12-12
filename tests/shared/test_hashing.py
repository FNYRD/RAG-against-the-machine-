"""Tests of src.shared.hashing (block 1, acceptance MUST 5)."""
import hashlib
import re
from typing import List

import pytest

from src.shared.hashing import content_hash, keywords_hash
from src.shared.models import ContentHashInput, KeywordsHashInput

HEX_64 = re.compile(r"[0-9a-f]{64}")
ARG_UTILS_BYTES = (
    b"from dataclasses import dataclass\n\n\n@dataclass\nclass EngineArgs:\n"
    b'    """Arguments for vLLM engine."""\n    model: str = "facebook/opt-'
    b'125m"\n    max_num_seqs: int = 256\n'
)
BASE_KEYWORDS = frozenset({"qwen", "minilm", "loras"})


def hash_of(content: bytes) -> str:
    """Return content_hash of the given file bytes."""
    return content_hash(ContentHashInput(content=content))


def keywords_hash_of(keywords: frozenset) -> str:
    """Return keywords_hash of the given keyword set."""
    return keywords_hash(KeywordsHashInput(keywords=keywords))


# --- content_hash ---


@pytest.mark.parametrize(
    "content",
    [b"", ARG_UTILS_BYTES, "# vLLM — easy, fast 🚀\n".encode("utf-8"),
     b"\x00\xff\xfe binary"],
    ids=["empty_file", "python_file", "utf8_markdown", "binary"],
)
def test_content_hash_is_the_sha256_of_the_bytes(content: bytes) -> None:
    """acceptance MUST 5.1; outputs: content_hash."""
    assert hash_of(content) == hashlib.sha256(content).hexdigest()


def test_content_hash_is_64_lowercase_hex_characters() -> None:
    """acceptance MUST 5.1: 64 hexadecimal characters, lowercase."""
    digest = hash_of(ARG_UTILS_BYTES)
    assert isinstance(digest, str)
    assert HEX_64.fullmatch(digest)


def test_content_hash_same_bytes_give_the_same_hash() -> None:
    """acceptance MUST 5.1: repeated calls on the same bytes agree."""
    hashes = {hash_of(bytes(ARG_UTILS_BYTES)) for _ in range(5)}
    assert len(hashes) == 1


@pytest.mark.parametrize("position", [0, len(ARG_UTILS_BYTES) // 2, -1],
                         ids=["first", "middle", "last"])
def test_content_hash_changes_when_one_byte_changes(position: int) -> None:
    """acceptance MUST 5.1: changing one byte changes the hash."""
    changed = bytearray(ARG_UTILS_BYTES)
    changed[position] ^= 0x01
    assert hash_of(bytes(changed)) != hash_of(ARG_UTILS_BYTES)


def test_content_hash_hashes_path_bytes_and_reads_no_file() -> None:
    """acceptance MUST 5.1; MUST NOT 2: the bytes are hashed, not a file."""
    path_bytes = b"data/raw/vllm-0.10.1/README.md"
    assert hash_of(path_bytes) == hashlib.sha256(path_bytes).hexdigest()


def test_content_hash_of_a_large_file_matches_sha256() -> None:
    """acceptance MUST 5.1: the whole content is hashed, not a prefix."""
    content = ARG_UTILS_BYTES * 20000
    changed = content[:-1] + b"?"
    assert hash_of(content) == hashlib.sha256(content).hexdigest()
    assert hash_of(changed) != hash_of(content)


def test_content_hash_without_the_model_raises_attribute_error() -> None:
    """outputs: plain bytes without the model raise AttributeError."""
    with pytest.raises(AttributeError):
        content_hash(ARG_UTILS_BYTES)  # type: ignore[arg-type]


# --- keywords_hash ---


class OrderedWord(str):
    """A keyword whose set hash is fixed, to force a set iteration order.

    Attributes:
        rank: Value returned as the hash of the word.
    """

    rank: int = 0

    def __new__(cls, value: str, rank: int) -> "OrderedWord":
        """Create the word with its rank."""
        word = super().__new__(cls, value)
        word.rank = rank
        return word

    def __hash__(self) -> int:
        """Return the rank, which fixes the position inside a set."""
        return self.rank


def ordered_set(words: List[str]) -> frozenset:
    """Return a frozenset that iterates the words in the given order."""
    return frozenset(OrderedWord(word, rank) for rank, word in
                     enumerate(words, start=1))


def test_keywords_hash_is_64_lowercase_hex_characters() -> None:
    """acceptance MUST 5.2; outputs: keywords_hash."""
    digest = keywords_hash_of(BASE_KEYWORDS)
    assert isinstance(digest, str)
    assert HEX_64.fullmatch(digest)


def test_keywords_hash_of_an_empty_set_is_a_valid_hash() -> None:
    """outputs: KeywordsHashInput accepts an empty frozenset."""
    assert HEX_64.fullmatch(keywords_hash_of(frozenset()))


def test_keywords_hash_ignores_the_set_iteration_order() -> None:
    """acceptance MUST 5.2: the same words in any order, same hash."""
    words = ["qwen", "minilm", "loras", "vllm", "pagedattention"]
    forward = ordered_set(words)
    backward = ordered_set(list(reversed(words)))
    assert [str(w) for w in forward] != [str(w) for w in backward]
    assert keywords_hash_of(forward) == keywords_hash_of(backward)
    assert keywords_hash_of(forward) == keywords_hash_of(frozenset(words))


def test_keywords_hash_changes_when_a_word_is_added() -> None:
    """acceptance MUST 5.2: adding a word changes the hash."""
    assert keywords_hash_of(BASE_KEYWORDS | {"vllm"}) != keywords_hash_of(
        BASE_KEYWORDS)


def test_keywords_hash_changes_when_a_word_is_removed() -> None:
    """acceptance MUST 5.2: removing a word changes the hash."""
    assert keywords_hash_of(BASE_KEYWORDS - {"loras"}) != keywords_hash_of(
        BASE_KEYWORDS)


def test_keywords_hash_changes_from_one_word_to_an_empty_set() -> None:
    """acceptance MUST 5.2: edge, a single word against no word."""
    assert keywords_hash_of(frozenset({"qwen"})) != keywords_hash_of(
        frozenset())


def test_keywords_hash_does_not_merge_two_words_into_one() -> None:
    """acceptance MUST 5.2: {"paged", "attention"} is not one word."""
    assert keywords_hash_of(frozenset({"paged", "attention"})) != (
        keywords_hash_of(frozenset({"pagedattention"})))


def test_keywords_hash_of_a_large_keyword_list_is_stable() -> None:
    """acceptance MUST 5.2: a find_keywords sized list, built twice."""
    words = ["keyword%d" % index for index in range(5000)]
    first = keywords_hash_of(frozenset(words))
    second = keywords_hash_of(frozenset(reversed(words)))
    assert first == second


def test_keywords_hash_with_a_lone_surrogate_raises() -> None:
    """outputs: a lone surrogate raises UnicodeEncodeError."""
    with pytest.raises(UnicodeEncodeError):
        keywords_hash_of(frozenset({"\ud800"}))
