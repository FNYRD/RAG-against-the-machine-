"""Cache: query results on disk per index version."""


class Cache:
    """Receives the processed folder, method, query and k (and a result to
    store), looks only in the active version, delivers the stored result or
    not cached.
    """
