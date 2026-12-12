"""Registry of chunkers keyed by extension."""

from typing import Dict, List

from src.indexing.chunking.chunker import Chunker
from src.indexing.chunking.md_chunker import MdChunker
from src.indexing.chunking.py_chunker import PyChunker
from src.indexing.chunking.txt_chunker import TxtChunker
from src.shared.models import Chunk, ChunkTextInput


class ChunkerMachine:
    """Receives a file extension, delivers the chunker of that type."""

    def __init__(self) -> None:
        """Make one chunker for each indexed extension."""
        self.chunkers: Dict[str, Chunker] = {
            ".py": PyChunker(),
            ".md": MdChunker(),
            ".txt": TxtChunker(),
        }

    def chunk_text(self, data: ChunkTextInput) -> List[Chunk]:
        """Cut one file with the chunker of its extension.

        ChunkTextInput already rejects any other extension, so a chunker
        is always found.

        Args:
            data: Text of the file, its path and the maximum chunk size.

        Returns:
            The chunks of the file, sorted by position.
        """
        chunker: Chunker = next(
            chunker
            for extension, chunker in self.chunkers.items()
            if data.file_path.endswith(extension)
        )
        chunks: List[Chunk] = chunker.find_chunks(data)
        return sorted(chunks, key=self._position)

    @staticmethod
    def _position(chunk: Chunk) -> int:
        """Give the position where a chunk starts, to sort the chunks.

        Args:
            chunk: A chunk of the file.

        Returns:
            The index of its first character in the file.
        """
        return chunk.source.first_character_index
