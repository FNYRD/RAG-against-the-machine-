"""Base class of the chunkers."""

import re
from abc import ABC, abstractmethod
from typing import List

from src.shared.models import Chunk, ChunkTextInput, MinimalSource


class Chunker(ABC):
    """What the chunkers share; each one decides where to cut its files."""

    @abstractmethod
    def find_chunks(self, data: ChunkTextInput) -> List[Chunk]:
        """Decide where to cut one file and which header applies.

        Args:
            data: Text of the file, its path and the maximum chunk size.

        Returns:
            The chunks of the file, each one made with build_chunk.
        """

    @staticmethod
    def line_finder(text: str) -> List[int]:
        """Find where every line of a text starts.

        A line break is \\r\\n, \\r or \\n, the same rule as ast.

        Args:
            text: The text of the file.

        Returns:
            The index of the first character of each line.
        """
        return [0] + [
            match.end() for match in re.finditer(r"\r\n|\r|\n", text)
        ]

    @staticmethod
    def build_chunk(
        data: ChunkTextInput,
        first_character_index: int,
        last_character_index: int,
        header: str | None,
    ) -> Chunk:
        """Make the chunk of one character range of the file.

        Args:
            data: Text of the file, its path and the maximum chunk size.
            first_character_index: Position of the first character.
            last_character_index: Position after the last character.
            header: Context of the chunk, or None when it has none.

        Returns:
            The chunk, with its id made of the file path and the range, and
            its text copied from the file text.

        Raises:
            ValidationError: If the range starts below 0, is empty, is
                wider than the maximum chunk size or ends after the text.
        """
        return Chunk(
            id=f"{data.file_path}:{first_character_index}"
               f"-{last_character_index}",
            text=data.text[first_character_index:last_character_index],
            source=MinimalSource(
                file_path=data.file_path,
                first_character_index=first_character_index,
                last_character_index=last_character_index,
            ),
            max_chunk_size=data.max_chunk_size,
            header=header,
        )

    @staticmethod
    def cut_by_sentence(
        data: ChunkTextInput,
        first_character_index: int,
        last_character_index: int,
        header: str | None,
        line_ends: bool = False,
    ) -> List[Chunk]:
        """Cut a range that does not fit into chunks of the maximum size.

        Each chunk ends at the last sentence period that fits (a period
        followed by a space or a line break), else, only with line_ends,
        at the last line end that fits, else at the last comma that fits
        (same condition as the period), else exactly at the maximum chunk
        size. Spaces, tabs and line breaks between chunks are skipped, so
        no chunk is made only of them.

        Args:
            data: Text of the file, its path and the maximum chunk size.
            first_character_index: Position of the first character.
            last_character_index: Position after the last character.
            header: Context of every chunk, or None when it has none.
            line_ends: True to cut at the last line end before trying a
                comma, as plain .txt files do.

        Returns:
            The chunks of the range, sorted by position.
        """
        text: str = data.text
        chunks: List[Chunk] = []
        start: int = first_character_index
        while True:
            while start < last_character_index and text[start] in " \t\r\n":
                start += 1
            if start >= last_character_index:
                return chunks
            limit: int = min(start + data.max_chunk_size, last_character_index)
            end: int = limit
            if limit < last_character_index:
                end = Chunker._last_mark(text, ".", start, limit)
                if not end and line_ends:
                    end = Chunker._last_line_end(text, start, limit)
                if not end:
                    end = Chunker._last_mark(text, ",", start, limit)
                if not end:
                    end = limit
            chunks.append(Chunker.build_chunk(data, start, end, header))
            start = end

    @staticmethod
    def _last_mark(text: str, mark: str, start: int, limit: int) -> int:
        """Find the end of the last mark that fits, followed by a blank.

        Args:
            text: The text of the file.
            mark: A period or a comma.
            start: Index where the chunk starts.
            limit: Index after the last character that fits.

        Returns:
            The index after the mark, or 0 when there is none.
        """
        index: int = text.rfind(mark, start, limit)
        while index != -1 and text[index + 1:index + 2] not in (
            " ",
            "\r",
            "\n",
        ):
            index = text.rfind(mark, start, index)
        return index + 1 if index != -1 else 0

    @staticmethod
    def _last_line_end(text: str, start: int, limit: int) -> int:
        """Find the last line end that fits, after some text.

        Args:
            text: The text of the file.
            start: Index where the chunk starts.
            limit: Index after the last character that fits.

        Returns:
            The index where the blanks before that line break start, so
            the chunk ends just before them, or 0 when there is none.
        """
        index: int = max(
            text.rfind("\n", start, limit + 1),
            text.rfind("\r", start, limit + 1),
        )
        while index > start and text[index - 1] in " \t\r\n":
            index -= 1
        return index if index > start else 0
