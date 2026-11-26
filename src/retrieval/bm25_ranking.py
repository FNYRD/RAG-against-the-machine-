"""Bm25 k ranking: scores chunks with BM25."""


class Bm25Ranking:
    """Receives the tokenized query, the BM25 data and k, scores each chunk,
    delivers the k best chunks with their score.
    """
