"""Bm25 k ranking: scores chunks with BM25."""

import heapq
from typing import Dict, List, Set, Tuple

from src.shared.defaults import BM25_B, BM25_K1
from src.shared.models import Bm25RankingInput, Bm25RankingOutput


class Bm25Ranking:
    """Receives the tokenized query, the BM25 data and k, scores each chunk,
    delivers the k best chunks with their score.
    """

    def rank(self, data: Bm25RankingInput) -> Bm25RankingOutput:
        """Rank the chunks that hold at least one query word.

        Args:
            data: The tokenized query, tf, idf, lengths, avgdl and k.

        Returns:
            At most k (chunk id, score) pairs, highest score first, equal
            scores by chunk id ascending; empty when k is 0, the query is
            empty or no query word is in idf.
        """
        if data.k == 0:
            return Bm25RankingOutput(ranking=[])
        scores: Dict[str, float] = self._scores(data)
        keys: List[Tuple[float, str]] = []
        chunk_id: str
        score: float
        for chunk_id, score in scores.items():
            keys.append((-score, chunk_id))
        best: List[Tuple[float, str]] = heapq.nsmallest(data.k, keys)
        ranking: List[Tuple[str, float]] = []
        negative: float
        for negative, chunk_id in best:
            ranking.append((chunk_id, -negative))
        return Bm25RankingOutput(ranking=ranking)

    @staticmethod
    def _scores(data: Bm25RankingInput) -> Dict[str, float]:
        """Add, for each distinct query word, its score to the chunks that
        tf lists for it.

        Args:
            data: The ranking input.

        Returns:
            Chunk id to its score, only chunks that hold a query word.
        """
        scores: Dict[str, float] = {}
        words: Set[str] = set(data.query)
        word: str
        for word in words:
            if word not in data.idf:
                continue
            idf: float = data.idf[word]
            chunk_id: str
            count: int
            for chunk_id, count in data.tf.get(word, {}).items():
                norm: float = 1 - BM25_B + BM25_B * (
                    data.lengths[chunk_id] / data.avgdl)
                part: float = count * (BM25_K1 + 1) / (
                    count + BM25_K1 * norm)
                scores[chunk_id] = scores.get(chunk_id, 0.0) + idf * part
        return scores
