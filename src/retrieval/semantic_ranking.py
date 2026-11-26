"""Semantic k ranking: cosine similarity, brute force."""


class SemanticRanking:
    """Receives the query vector, the chunk vectors and k, compares them by
    cosine, delivers the k most similar chunks with their score.
    """
