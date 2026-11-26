"""Index builder: chains the index pieces."""


class IndexBuilder:
    """Receives the raw folder, max_chunk_size and the processed folder, chains
    storekeeper, path finder, chunking, bm25 data miner and embedder,
    delivers the final message data or an error.
    """
