"""Search service: search and search_dataset."""


class SearchService:
    """Receives the query or dataset, k, method and folders, validates, loads
    the index, checks the cache and ranks, delivers the k sources, the final
    message data, the index state or an error.
    """
