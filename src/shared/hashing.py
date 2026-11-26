"""File content hash shared by chunking and the source check of answer_dataset,
and the hash of the keyword list of an index version.
"""

import hashlib

from src.shared.models import ContentHashInput, KeywordsHashInput


def content_hash(data: ContentHashInput) -> str:
    """Hash the content of a file.

    Args:
        data: The bytes of the file, as read in binary mode.

    Returns:
        The SHA-256 of the bytes, as 64 hexadecimal characters.
    """
    return hashlib.sha256(data.content).hexdigest()


def keywords_hash(data: KeywordsHashInput) -> str:
    """Hash a keyword list of the tokenizer.

    Args:
        data: The words that stay whole.

    Returns:
        The same hash for the same words, in whatever order the set holds
        them.
    """
    words: bytes = "\n".join(sorted(data.keywords)).encode("utf-8")
    return content_hash(ContentHashInput(content=words))
