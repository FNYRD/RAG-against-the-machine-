"""Bm25 retriever: the lexical search of one index version."""

from typing import Dict, List, Tuple

from src.retrieval.bm25_ranking import Bm25Ranking
from src.shared.models import (Bm25DataMinerOutput, Bm25RankingInput, Chunk,
                               MinimalSource, TokenizeInput)
from src.shared.tokenizer import tokenize


class Bm25Retriever:
    """Splits the query into words, ranks with BM25 and returns sources."""

    def __init__(self, chunks: Dict[str, Tuple[str, List[Chunk]]],
                 bm25: Bm25DataMinerOutput) -> None:
        """Keep the BM25 data and the source of every chunk.

        Args:
            chunks: Every file of the version, path to (hash, chunks).
            bm25: BM25 data of the version.
        """
        self._bm25: Bm25DataMinerOutput = bm25
        self._sources: Dict[str, MinimalSource] = {
            chunk.id: chunk.source
            for entry in chunks.values() for chunk in entry[1]}

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """Find the best sources of a query by its words.

        Args:
            query: Text of the question.
            k: How many sources to return at most.

        Returns:
            At most k sources that hold a query word, best first.
        """
        words: List[str] = tokenize(
            TokenizeInput(text=query, keywords=self._bm25.keywords))
        ranking: List[Tuple[str, float]] = Bm25Ranking().rank(
            Bm25RankingInput(
                query=words, tf=self._bm25.tf, idf=self._bm25.idf,
                lengths=self._bm25.lengths, avgdl=self._bm25.avgdl,
                k=k)).ranking
        return [self._sources[pair[0]] for pair in ranking]
