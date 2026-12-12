"""Hybrid k ranking: Reciprocal Rank Fusion of BM25 and semantic."""

import heapq
from typing import Dict, List, Tuple

from src.retrieval.bm25_ranking import Bm25Ranking
from src.retrieval.semantic_ranking import SemanticRanking
from src.shared.defaults import RRF_C
from src.shared.models import (Bm25RankingInput, HybridRankingInput,
                               HybridRankingOutput, SemanticRankingInput)


class HybridRanking:
    """Receives the tokenized query, the query vectors, the BM25 data, the
    chunk vectors and k, fuses both lists with RRF, delivers the k best
    chunks.
    """

    def rank(self, data: HybridRankingInput) -> HybridRankingOutput:
        """Rank the chunks of the BM25 and semantic lists of k chunks each.

        Args:
            data: The query as words and as vectors, the BM25 data, the
                chunk vectors and k.

        Returns:
            At most k (chunk id, fused score) pairs, highest score first,
            equal scores by chunk id ascending; empty when k is 0.
        """
        if data.k == 0:
            return HybridRankingOutput(ranking=[])
        lexical: List[Tuple[str, float]] = Bm25Ranking().rank(
            Bm25RankingInput(
                query=data.query, tf=data.tf, idf=data.idf,
                lengths=data.lengths, avgdl=data.avgdl, k=data.k)).ranking
        semantic: List[Tuple[str, float]] = SemanticRanking().rank(
            SemanticRankingInput(
                query=data.query_vectors, vectors=data.vectors,
                k=data.k)).ranking
        return HybridRankingOutput(
            ranking=self._fuse([lexical, semantic], data.k))

    @staticmethod
    def _fuse(
        rankings: List[List[Tuple[str, float]]], k: int
    ) -> List[Tuple[str, float]]:
        """Add 1 / (RRF_C + place) for each list that holds a chunk and keep
        the k highest sums.

        Args:
            rankings: Ranked (chunk id, score) lists; the scores are ignored.
            k: How many chunks to return at most.

        Returns:
            At most k (chunk id, fused score) pairs, highest score first,
            equal scores by chunk id ascending.
        """
        scores: Dict[str, float] = {}
        ranking: List[Tuple[str, float]]
        for ranking in rankings:
            place: int
            pair: Tuple[str, float]
            for place, pair in enumerate(ranking, start=1):
                scores[pair[0]] = scores.get(pair[0], 0.0) + 1 / (
                    RRF_C + place)
        keys: List[Tuple[float, str]] = []
        chunk_id: str
        score: float
        for chunk_id, score in scores.items():
            keys.append((-score, chunk_id))
        fused: List[Tuple[str, float]] = []
        negative: float
        for negative, chunk_id in heapq.nsmallest(k, keys):
            fused.append((chunk_id, -negative))
        return fused
