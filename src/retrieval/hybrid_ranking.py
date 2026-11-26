"""Hybrid k ranking: Reciprocal Rank Fusion of BM25 and semantic."""


class HybridRanking:
    """Receives the tokenized query, the query vector, the BM25 data, the chunk
    vectors and k, fuses both lists with RRF, delivers the k best chunks.
    """
