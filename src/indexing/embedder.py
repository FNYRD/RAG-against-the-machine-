"""Embedder: turns texts into vectors with all-MiniLM-L6-v2."""


class Embedder:
    """Receives chunks at index time or a query at search time, embeds them,
    delivers the vectors.
    """
