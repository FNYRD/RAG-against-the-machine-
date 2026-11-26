"""Tokenizer shared by the chunks at index time and the query at search time
(pending 44).
"""

import re
from collections import Counter
from string import digits
from typing import FrozenSet, Iterator, List, Set

from src.shared.models import FindKeywordsInput, TokenizeInput

_WORD: re.Pattern[str] = re.compile(r"[^\W_]+")

_ALWAYS_WHOLE: FrozenSet[str] = frozenset({"qwen", "minilm", "loras"})
_MIN_SPLITS: int = 100
_STOP_WORDS: FrozenSet[str] = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)


def find_keywords(data: FindKeywordsInput) -> FrozenSet[str]:
    """Find the words of a knowledge base that must stay whole.

    Args:
        data: The texts of the knowledge base.

    Returns:
        The words of _ALWAYS_WHOLE, plus each word that the tokenizer would
        split at least _MIN_SPLITS times and that also appears written whole
        in lowercase. All of them in lowercase.
    """
    counts: Counter[str] = Counter()
    for text in data.texts:
        counts.update(_WORD.findall(text))
    lowercase: Set[str] = {word for word in counts if word.islower()}
    splits: Counter[str] = Counter()
    for word, times in counts.items():
        if word.lower() in lowercase and len(_split_camel_case(word)) > 1:
            splits[word.lower()] += times
    found: Set[str] = {
        word for word, times in splits.items() if times >= _MIN_SPLITS
    }
    return _ALWAYS_WHOLE | found


def tokenize(data: TokenizeInput) -> List[str]:
    """Split a text into lowercase tokens, without common words.

    Args:
        data: The chunk text or query, and the lowercase words that stay
            whole, the ones of find_keywords.

    Returns:
        The tokens in their order in the text, repetitions included and the
        words of _STOP_WORDS left out.
    """
    tokens: Iterator[str] = (
        part.lower()
        for word in _WORD.findall(data.text)
        for part in _join_keywords(_split_camel_case(word), data.keywords)
    )
    return [token for token in tokens if token not in _STOP_WORDS]


def _join_keywords(parts: List[str], keywords: FrozenSet[str]) -> List[str]:
    """Put together again the parts that spell a keyword.

    Args:
        parts: Parts of one word, in order.
        keywords: Lowercase words that stay whole.

    Returns:
        The parts, where each run of consecutive parts that spells a word to
        keep whole, in any case, is a single part. The longest run wins.
    """
    joined: List[str] = []
    start: int = 0
    while start < len(parts):
        end: int = len(parts)
        while (end > start + 1
               and not _is_whole("".join(parts[start:end]), keywords)):
            end -= 1
        joined.append("".join(parts[start:end]))
        start = end
    return joined


def _is_whole(word: str, keywords: FrozenSet[str]) -> bool:
    """Tell if a word must stay whole.

    Args:
        word: Run of letters and digits.
        keywords: Lowercase words that stay whole.

    Returns:
        True for a keyword, and for a word of _ALWAYS_WHOLE followed by a
        number (Qwen3).
    """
    lower: str = word.lower()
    return lower in keywords or lower.rstrip(digits) in _ALWAYS_WHOLE


def _split_camel_case(word: str) -> List[str]:
    """Split a word where a new capitalised part starts.

    Args:
        word: Run of letters and digits.

    Returns:
        The parts of the word, in order.
    """
    cuts: List[int] = [0]
    cuts += [i for i in range(1, len(word)) if _starts_part(word, i)]
    cuts.append(len(word))
    return [word[start:end] for start, end in zip(cuts, cuts[1:])]


def _starts_part(word: str, i: int) -> bool:
    """Tell if a new part of a word starts at a position.

    Args:
        word: Run of letters and digits.
        i: Position in the word, greater than 0.

    Returns:
        True for a capital after a lowercase letter or a digit, and for the
        last capital of an acronym followed by a word (HTTPServer). The "s"
        of a plural acronym (GPUs) is not a word.
    """
    if not word[i].isupper():
        return False
    previous: str = word[i - 1]
    if previous.islower() or previous.isdigit():
        return True
    rest: str = word[i + 1:]
    plural: bool = rest[:1] == "s" and not rest[1:2].islower()
    return previous.isupper() and rest[:1].islower() and not plural
