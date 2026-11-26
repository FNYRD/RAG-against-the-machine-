"""Bm25 data miner: computes the BM25 data of all chunks."""


class Bm25DataMiner:
    """Receives the full dict of chunks, tokenizes them, delivers tf, df,
    lengths, avgdl and N.
    """
