"""Hybrid retriever: BM25 and embedding search fused."""

from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray

from src.retrieval.hybrid_ranking import HybridRanking
from src.shared.models import (Bm25DataMinerOutput, Chunk,
                               EmbedQuestionInput, HybridRankingInput,
                               MinimalSource, TokenizeInput)
from src.shared.tokenizer import tokenize

if TYPE_CHECKING:
    from src.indexing.embedder import Embedder


class HybridRetriever:
    """Prepares the query as words and as vectors, ranks with the hybrid
    ranking and returns sources.
    """

    def __init__(
        self,
        chunks: Dict[str, Tuple[str, List[Chunk]]],
        bm25: Bm25DataMinerOutput,
        vectors: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]],
        embedder: "Embedder",
    ) -> None:
        """Keep the index data, the embedder and the source of every chunk.

        Args:
            chunks: Every file of the version, path to (hash, chunks).
            bm25: BM25 data of the version.
            vectors: Every file of the version, path to (hash, matrices).
            embedder: Turns the query into vectors.
        """
        self._bm25: Bm25DataMinerOutput = bm25
        self._vectors: Dict[
            str, Tuple[str, Dict[str, NDArray[np.float32]]]] = vectors
        self._embedder: "Embedder" = embedder
        self._sources: Dict[str, MinimalSource] = {
            chunk.id: chunk.source
            for entry in chunks.values() for chunk in entry[1]}

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """Find the best sources of a query by its words and its meaning.

        Args:
            query: Text of the question.
            k: How many sources to return at most.

        Returns:
            At most k sources, best first.
        """
        words: List[str] = tokenize(
            TokenizeInput(text=query, keywords=self._bm25.keywords))
        query_vectors: NDArray[np.float32] = self._embedder.embed_question(
            EmbedQuestionInput(question=query)).vectors
        ranking: List[Tuple[str, float]] = HybridRanking().rank(
            HybridRankingInput(
                query=words, query_vectors=query_vectors, tf=self._bm25.tf,
                idf=self._bm25.idf, lengths=self._bm25.lengths,
                avgdl=self._bm25.avgdl, vectors=self._vectors, k=k)).ranking
        return [self._sources[pair[0]] for pair in ranking]
