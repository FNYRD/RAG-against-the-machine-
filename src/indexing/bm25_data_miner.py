"""Bm25 data miner: computes the BM25 data of all chunks."""

import math
from typing import Dict, FrozenSet, List

from src.shared.defaults import CMAKE_OPERATORS, HEADER_LABELS
from src.shared.models import (Bm25DataMinerInput, Bm25DataMinerOutput,
                               Chunk, FindKeywordsInput, TokenizeInput)
from src.shared.tokenizer import find_keywords, tokenize


class Bm25DataMiner:
    """Receives every chunk of the index, tokenizes them and delivers tf,
    idf, lengths, avgdl and the keywords; it never scores.
    """

    def get_stats(self, data: Bm25DataMinerInput) -> Bm25DataMinerOutput:
        """Compute the BM25 data of every chunk.

        Args:
            data: Every chunk of the index, at least one.

        Returns:
            tf, idf, lengths, avgdl and the keywords used to tokenize.
        """
        keywords: FrozenSet[str] = self._find_keywords(data.chunks)
        tokens: Dict[str, List[str]] = {}
        chunk: Chunk
        for chunk in data.chunks:
            tokens[chunk.id] = self._tokenize_chunk(chunk, keywords)
        tf: Dict[str, Dict[str, int]] = self._term_frequencies(tokens)
        lengths: Dict[str, int] = self._lengths(tokens)
        return Bm25DataMinerOutput(
            tf=tf,
            idf=self._idf(tf, len(data.chunks)),
            lengths=lengths,
            avgdl=self._avgdl(lengths),
            keywords=keywords,
        )

    @staticmethod
    def _chunk_text(chunk: Chunk) -> str:
        """Join the header and the text of a chunk.

        Args:
            chunk: The chunk.

        Returns:
            The header, a line break and the text, or only the text when
            the chunk has no header.
        """
        if chunk.header is None:
            return chunk.text
        return chunk.header + "\n" + chunk.text

    def _find_keywords(self, chunks: List[Chunk]) -> FrozenSet[str]:
        """Find the words that tokenize keeps whole in these chunks.

        Args:
            chunks: Every chunk of the index.

        Returns:
            The keywords of find_keywords over the text of every chunk.
        """
        texts: List[str] = [self._chunk_text(chunk) for chunk in chunks]
        return find_keywords(FindKeywordsInput(texts=texts))

    def _tokenize_chunk(
        self, chunk: Chunk, keywords: FrozenSet[str]
    ) -> List[str]:
        """Tokenize the header and the text of one chunk.

        Args:
            chunk: The chunk.
            keywords: Words that stay whole.

        Returns:
            The tokens of the header without its labels, then the tokens
            of the text, in order, repetitions included.
        """
        tokens: List[str] = []
        if chunk.header is not None:
            tokens = self._header_tokens(chunk.header, keywords)
        return tokens + tokenize(TokenizeInput(
            text=chunk.text, keywords=keywords))

    def _header_tokens(
        self, header: str, keywords: FrozenSet[str]
    ) -> List[str]:
        """Tokenize a header without the words the chunkers add.

        Args:
            header: The header of a chunk.
            keywords: Words that stay whole.

        Returns:
            The tokens of the header, in order, repetitions included.
        """
        text: str = self._strip_cmake_operators(self._strip_labels(header))
        return tokenize(TokenizeInput(text=text, keywords=keywords))

    @staticmethod
    def _strip_labels(header: str) -> str:
        """Remove the labels of the chunkers from a header.

        Args:
            header: The header of a chunk.

        Returns:
            The header without "belongs to: " and "description: " at the
            start of a line, nor "class " and "function " right after
            ": " or ", ".
        """
        return HEADER_LABELS.sub("", header)

    @staticmethod
    def _strip_cmake_operators(header: str) -> str:
        """Remove the comparison and logic operators of CMake.

        Args:
            header: The header of a chunk, without its labels.

        Returns:
            The header with each uppercase CMake operator replaced by a
            space.
        """
        return CMAKE_OPERATORS.sub(" ", header)

    @staticmethod
    def _term_frequencies(
        tokens: Dict[str, List[str]]
    ) -> Dict[str, Dict[str, int]]:
        """Count each word in each chunk.

        Args:
            tokens: Chunk id to its tokens.

        Returns:
            Word to {chunk id: times the word is in that chunk}; a chunk
            without the word is not in its dict.
        """
        tf: Dict[str, Dict[str, int]] = {}
        chunk_id: str
        chunk_tokens: List[str]
        for chunk_id, chunk_tokens in tokens.items():
            token: str
            for token in chunk_tokens:
                counts: Dict[str, int] = tf.setdefault(token, {})
                counts[chunk_id] = counts.get(chunk_id, 0) + 1
        return tf

    @staticmethod
    def _lengths(tokens: Dict[str, List[str]]) -> Dict[str, int]:
        """Count the tokens of each chunk.

        Args:
            tokens: Chunk id to its tokens.

        Returns:
            Chunk id to its number of tokens.
        """
        lengths: Dict[str, int] = {}
        chunk_id: str
        chunk_tokens: List[str]
        for chunk_id, chunk_tokens in tokens.items():
            lengths[chunk_id] = len(chunk_tokens)
        return lengths

    @staticmethod
    def _idf(tf: Dict[str, Dict[str, int]], n: int) -> Dict[str, float]:
        """Compute the idf of each word with the BM25 formula of Lucene.

        Args:
            tf: Word to {chunk id: count}; its size per word is df.
            n: Number of chunks.

        Returns:
            Word to ln(1 + (n - df + 0.5) / (df + 0.5)), always above 0.
        """
        idf: Dict[str, float] = {}
        word: str
        counts: Dict[str, int]
        for word, counts in tf.items():
            df: int = len(counts)
            idf[word] = math.log(1 + (n - df + 0.5) / (df + 0.5))
        return idf

    @staticmethod
    def _avgdl(lengths: Dict[str, int]) -> float:
        """Compute the average number of tokens of a chunk.

        Args:
            lengths: Chunk id to its number of tokens; at least one.

        Returns:
            The sum of the lengths divided by the number of chunks.
        """
        return sum(lengths.values()) / len(lengths)
