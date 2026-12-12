"""Semantic retriever: the embedding search of one index version."""

from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray

from src.retrieval.semantic_ranking import SemanticRanking
from src.shared.models import (Chunk, EmbedQuestionInput, MinimalSource,
                               SemanticRankingInput)

if TYPE_CHECKING:
    from src.indexing.embedder import Embedder


class SemanticRetriever:
    """Turns the query into vectors, ranks by cosine and returns sources."""

    def __init__(
        self,
        vectors: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]],
        chunks: Dict[str, Tuple[str, List[Chunk]]],
        embedder: "Embedder",
    ) -> None:
        """Keep the vectors, the embedder and the source of every chunk.

        Args:
            vectors: Every file of the version, path to (hash, matrices).
            chunks: Every file of the version, path to (hash, chunks).
            embedder: Turns the query into vectors.
        """
        self._vectors: Dict[
            str, Tuple[str, Dict[str, NDArray[np.float32]]]] = vectors
        self._embedder: "Embedder" = embedder
        self._sources: Dict[str, MinimalSource] = {
            chunk.id: chunk.source
            for entry in chunks.values() for chunk in entry[1]}

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """Find the best sources of a query by its meaning.

        Args:
            query: Text of the question.
            k: How many sources to return at most.

        Returns:
            At most k sources, best first.
        """
        query_vectors: NDArray[np.float32] = self._embedder.embed_question(
            EmbedQuestionInput(question=query)).vectors
        ranking: List[Tuple[str, float]] = SemanticRanking().rank(
            SemanticRankingInput(
                query=query_vectors, vectors=self._vectors, k=k)).ranking
        return [self._sources[pair[0]] for pair in ranking]
