"""Retriever: the interface the three retrievers share."""

from typing import List, Protocol

from src.shared.models import MinimalSource


class Retriever(Protocol):
    """Turns the text of a query into the best sources of one index
    version.
    """

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """Find the best sources of a query.

        Args:
            query: Text of the question.
            k: How many sources to return at most.

        Returns:
            At most k sources, best first.
        """
        ...
