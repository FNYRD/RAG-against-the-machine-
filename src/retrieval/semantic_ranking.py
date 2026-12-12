"""Semantic k ranking: scores chunks by cosine similarity."""

import heapq
from typing import List, Tuple

import numpy as np
from numpy.typing import NDArray

from src.shared.models import SemanticRankingInput, SemanticRankingOutput


class SemanticRanking:
    """Receives the query vectors, the chunk vectors and k, scores each
    chunk, delivers the k best chunks with their score.
    """

    def rank(self, data: SemanticRankingInput) -> SemanticRankingOutput:
        """Rank the chunks by their highest cosine with any query window.

        All vectors have length 1, so the cosine is one dot product.

        Args:
            data: The query vectors, the chunk vectors and k.

        Returns:
            At most k (chunk id, score) pairs, highest score first, equal
            scores by chunk id ascending; empty when k is 0 or there are no
            chunks.
        """
        if data.k == 0:
            return SemanticRankingOutput(ranking=[])
        chunk_ids: List[str] = []
        matrices: List[NDArray[np.float32]] = []
        chunk_id: str
        matrix: NDArray[np.float32]
        for entry in data.vectors.values():
            for chunk_id, matrix in entry[1].items():
                chunk_ids.append(chunk_id)
                matrices.append(matrix)
        if not matrices:
            return SemanticRankingOutput(ranking=[])
        scores: NDArray[np.float32] = self._chunk_scores(
            data.query, matrices)
        keys: List[Tuple[float, str]] = []
        index: int
        for index, chunk_id in enumerate(chunk_ids):
            keys.append((-float(scores[index]), chunk_id))
        best: List[Tuple[float, str]] = heapq.nsmallest(data.k, keys)
        ranking: List[Tuple[str, float]] = []
        negative: float
        for negative, chunk_id in best:
            ranking.append((chunk_id, -negative))
        return SemanticRankingOutput(ranking=ranking)

    @staticmethod
    def _chunk_scores(
        query: NDArray[np.float32], matrices: List[NDArray[np.float32]]
    ) -> NDArray[np.float32]:
        """Stack the chunk matrices, multiply once and keep the highest
        product of each chunk.

        Args:
            query: The query vectors (windows, 384).
            matrices: One matrix (windows, 384) per chunk.

        Returns:
            One score per chunk, in the order of matrices.
        """
        stacked: NDArray[np.float32] = np.vstack(matrices)
        per_row: NDArray[np.float32] = (query @ stacked.T).max(axis=0)
        sizes: List[int] = []
        matrix: NDArray[np.float32]
        for matrix in matrices:
            sizes.append(matrix.shape[0])
        starts: NDArray[np.intp] = np.cumsum([0] + sizes[:-1])
        return np.maximum.reduceat(per_row, starts)
