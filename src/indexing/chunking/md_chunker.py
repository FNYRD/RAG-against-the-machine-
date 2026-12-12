"""Chunker of .md files (documentation)."""

import re
from bisect import bisect_left, bisect_right
from typing import Dict, List, NamedTuple, Optional, Tuple

from src.indexing.chunking.chunker import Chunker
from src.indexing.chunking.py_chunker import PyChunker, _Code
from src.shared.defaults import (MD_ADMONITION, MD_NOT_PARAGRAPH,
                                 MD_PYTHON_LABELS, MD_TITLE)
from src.shared.models import Chunk, ChunkTextInput


class _Part(NamedTuple):
    """A part of a section, or a chunk-sized unit made of parts."""

    start: int
    end: int
    kind: str
    fence: int
    text: str


class _Markdown:
    """The text of one .md file with its lines, code blocks and titles."""

    def __init__(self, data: ChunkTextInput) -> None:
        """Find the lines, the code blocks and the titles of the text.

        A line break is \\n, \\r\\n or \\r. A code block goes from a line
        that starts with three backticks (after its spaces) to the next
        one, or to the end of the file. A title is a line that starts in
        the first column with one or more # and a space, outside a code
        block.

        Args:
            data: Text of the file, its path and the maximum chunk size.
        """
        self.data: ChunkTextInput = data
        self.text: str = data.text
        self.starts: List[int] = Chunker.line_finder(data.text)
        if len(self.starts) > 1 and self.starts[-1] == len(data.text):
            self.starts.pop()
        self.count: int = len(self.starts)
        self.fences: List[Tuple[int, int, str, bool]] = []
        self.opened: Dict[int, int] = {}
        self.inside: List[bool] = [False] * self.count
        self._find_fences()
        self.title_starts: List[int] = []
        self.chains: List[Tuple[str, ...]] = []
        self._find_titles()

    def _find_fences(self) -> None:
        """Find the code blocks of the text."""
        open_line: int = -1
        label: str = ""
        index: int
        for index in range(self.count):
            stripped: str = self.line(index).strip()
            if not stripped.startswith("```"):
                continue
            if open_line < 0:
                open_line = index
                rest: str = stripped[3:].strip()
                label = rest.split()[0].lower() if rest else ""
            else:
                self._add_fence(open_line, index, label, True)
                open_line = -1
        if open_line >= 0:
            self._add_fence(open_line, self.count - 1, label, False)

    def _add_fence(
        self, open_line: int, close_line: int, label: str, closed: bool
    ) -> None:
        """Save one code block.

        Args:
            open_line: Line where the block opens.
            close_line: Line where the block closes.
            label: The language written after the opening backticks.
            closed: False when the block never closes.
        """
        self.opened[open_line] = len(self.fences)
        self.fences.append((open_line, close_line, label, closed))
        index: int
        for index in range(open_line, close_line + 1):
            self.inside[index] = True

    def _find_titles(self) -> None:
        """Find the titles and the chain of titles that holds each one."""
        stack: List[Tuple[int, str]] = []
        index: int
        for index in range(self.count):
            match: Optional[re.Match[str]] = MD_TITLE.match(self.line(index))
            if self.inside[index] or match is None:
                continue
            level: int = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, self.line(index).rstrip()))
            self.title_starts.append(self.starts[index])
            self.chains.append(tuple(title for _, title in stack))

    def line(self, index: int) -> str:
        """Give the text of a line, without its line break.

        Args:
            index: Number of the line, counted from 0.

        Returns:
            The text of that line.
        """
        return self.text[self.starts[index]:self.content_end(index)]

    def content_end(self, index: int) -> int:
        """Give the index after the last character of a line's text.

        Args:
            index: Number of the line, counted from 0.

        Returns:
            The index where the line break of that line starts.
        """
        end: int = (
            self.starts[index + 1]
            if index + 1 < self.count
            else len(self.text)
        )
        while end > self.starts[index] and self.text[end - 1] in "\r\n":
            end -= 1
        return end

    def blank(self, index: int) -> bool:
        """Say if a line has only spaces and tabs.

        Args:
            index: Number of the line, counted from 0.

        Returns:
            True when the line has no other character.
        """
        return not self.line(index).strip()

    def is_title(self, index: int) -> bool:
        """Say if a line is a title.

        Args:
            index: Number of the line, counted from 0.

        Returns:
            True when the line is a title.
        """
        position: int = bisect_left(self.title_starts, self.starts[index])
        return (
            position < len(self.title_starts)
            and self.title_starts[position] == self.starts[index]
        )

    def line_of(self, position: int) -> int:
        """Give the line that holds an index of the text.

        Args:
            position: Index of a character.

        Returns:
            The number of its line, counted from 0.
        """
        return bisect_right(self.starts, position) - 1

    def trim(self, start: int, end: int) -> Optional[Tuple[int, int]]:
        """Drop the blank lines before and the blanks after a range.

        The first line keeps its indentation.

        Args:
            start: Index of the first character of the range.
            end: Index after the last character of the range.

        Returns:
            The trimmed range, or None when the range is only blanks.
        """
        first: int = start
        while first < end and self.text[first] in " \t\r\n":
            first += 1
        if first >= end:
            return None
        last: int = end
        while self.text[last - 1] in " \t\r\n":
            last -= 1
        line_start: int = self.starts[self.line_of(first)]
        return max(start, line_start), last

    def header(
        self, position: int, description: str, python: str | None
    ) -> str | None:
        """Write the header of a chunk that starts at a position.

        Args:
            position: Index of the first character of the chunk.
            description: Paragraph before the code block of the chunk,
                or an empty text.
            python: Header that PyChunker gave to a chunk of a Python
                block, or None.

        Returns:
            The header, or None when the chunk has none. A chunk that
            starts at a title carries only the titles that contain
            that title.
        """
        index: int = bisect_left(self.title_starts, position)
        if index < len(self.title_starts) and (
            self.title_starts[index] == position
        ):
            titles: Tuple[str, ...] = self.chains[index][:-1]
        else:
            titles = self._chain(index)
        lines: List[str] = ["belongs to: " + title for title in titles]
        if description:
            lines.append("description: " + description)
        if python:
            lines.append(python)
        return "\n".join(lines) if lines else None

    def _chain(self, index: int) -> Tuple[str, ...]:
        """Give the titles that hold a position.

        Args:
            index: Number of titles that start before the position.

        Returns:
            The titles, from the outermost to the innermost.
        """
        return self.chains[index - 1] if index > 0 else ()


class MdChunker(Chunker):
    """Receives the text of a .md file, cuts it into sections and parts,
    delivers them.
    """

    def __init__(self) -> None:
        """Make the chunker of Python code blocks."""
        self._python: PyChunker = PyChunker()

    def find_chunks(self, data: ChunkTextInput) -> List[Chunk]:
        """Cut a .md file by its sections.

        An admonition line (!!! or ???) that would be alone in a chunk
        goes in no chunk. Any failure while reading its structure ends in
        cutting the whole file between lines, with no header.

        Args:
            data: Text of the file, its path and the maximum chunk size.

        Returns:
            The chunks of the file, sorted by position.
        """
        chunks: List[Chunk] = []
        try:
            md: _Markdown = _Markdown(data)
            start: int
            end: int
            for start, end in self._sections(md):
                chunks += self._cut_section(md, start, end)
        except Exception:
            return self._python._cut_lines(
                _Code(data), 0, len(data.text), ()
            )
        return [chunk for chunk in chunks if not self._alone(chunk)]

    @staticmethod
    def _alone(chunk: Chunk) -> bool:
        """Say if a chunk is only an admonition line.

        Args:
            chunk: A chunk of the file.

        Returns:
            True when its text is one line that starts with !!! or ???.
        """
        text: str = chunk.text.strip()
        return len(text.splitlines()) == 1 and bool(
            MD_ADMONITION.match(text)
        )

    def _sections(self, md: _Markdown) -> List[Tuple[int, int]]:
        """Split the text into sections.

        A section goes from a title to just before the next one. The text
        before the first title is a section. A section that is only its
        title joins the next one.

        Args:
            md: The text with its lines and titles.

        Returns:
            The range of each section.
        """
        bounds: List[int] = [0] + [
            start for start in md.title_starts if start > 0
        ]
        ends: List[int] = bounds[1:] + [len(md.text)]
        sections: List[Tuple[int, int]] = []
        carry: Optional[int] = None
        index: int
        start: int
        end: int
        for index, (start, end) in enumerate(zip(bounds, ends)):
            if md.trim(start, end) is None:
                continue
            if carry is not None:
                start, carry = carry, None
            if index < len(bounds) - 1 and self._only_titles(md, start, end):
                carry = start
                continue
            sections.append((start, end))
        return sections

    @staticmethod
    def _only_titles(md: _Markdown, start: int, end: int) -> bool:
        """Say if a range has no line that is not blank or a title.

        Args:
            md: The text with its lines and titles.
            start: Index where the range starts.
            end: Index after the end of the range.

        Returns:
            True when every line with text in the range is a title.
        """
        index: int
        for index in range(md.line_of(start), md.line_of(end - 1) + 1):
            if not md.blank(index) and not md.is_title(index):
                return False
        return True

    def _cut_section(
        self, md: _Markdown, start: int, end: int
    ) -> List[Chunk]:
        """Make the chunk of a section, or cut it by parts if it is big.

        Args:
            md: The text with its lines and titles.
            start: Index where the section starts.
            end: Index after the end of the section.

        Returns:
            The chunks of the section, sorted by position.
        """
        span: Optional[Tuple[int, int]] = md.trim(start, end)
        if span is None:
            return []
        first: int
        last: int
        first, last = span
        if last - first <= md.data.max_chunk_size:
            return [self.build_chunk(
                md.data, first, last, md.header(first, "", None)
            )]
        chunks: List[Chunk] = []
        unit: _Part
        for unit in self._units(md, self._parts(md, first, last)):
            chunks += self._cut_unit(md, unit)
        return chunks

    @staticmethod
    def _parts(md: _Markdown, start: int, end: int) -> List[_Part]:
        """Split a section into parts.

        A part is a group of lines between blank lines, or a whole code
        block. A part of one line that starts with !!! or ??? is an
        admonition line.

        Args:
            md: The text with its lines and titles.
            start: Index where the section starts.
            end: Index after the end of the section.

        Returns:
            The parts, sorted by position.
        """
        parts: List[_Part] = []
        index: int = md.line_of(start)
        last: int = md.line_of(end - 1)
        while index <= last:
            if md.blank(index):
                index += 1
                continue
            if index in md.opened:
                fence: int = md.opened[index]
                close: int = md.fences[fence][1]
                parts.append(_Part(
                    md.starts[index], md.content_end(close), "code",
                    fence, "",
                ))
                index = close + 1
                continue
            first: int = index
            while (
                index <= last
                and not md.blank(index)
                and index not in md.opened
            ):
                index += 1
            end_of_part: int = md.content_end(index - 1)
            text: str = md.text[md.starts[first]:end_of_part]
            if index - first == 1 and md.is_title(first):
                kind: str = "title"
            elif index - first == 1 and MD_ADMONITION.match(md.line(first)):
                kind = "admonition"
            elif MD_NOT_PARAGRAPH.match(md.line(first)):
                kind = "other"
            else:
                kind = "paragraph"
            parts.append(_Part(md.starts[first], end_of_part, kind, -1, text))
        return parts

    @staticmethod
    def _units(md: _Markdown, parts: List[_Part]) -> List[_Part]:
        """Join the parts that go together into chunk-sized units.

        A part that is only a title joins the next part, and so does an
        admonition line just after a title. A code block that does not
        fit with the titles before it leaves them out. The paragraph
        before a code block is its description: both make one unit when
        they fit together, and when they do not, the code block keeps
        the paragraph as its description.

        Args:
            md: The text with its lines and titles.
            parts: The parts of a section.

        Returns:
            The units, sorted by position.
        """
        units: List[_Part] = []
        carry: Optional[_Part] = None
        index: int = 0
        while index < len(parts):
            part: _Part = parts[index]
            if part.kind == "title" or (
                part.kind == "admonition" and carry is not None
            ):
                carry = part if carry is None else _Part(
                    carry.start, part.end, "title", -1, ""
                )
                index += 1
                continue
            start: int = carry.start if carry is not None else part.start
            carry = None
            if part.kind == "code" and start < part.start:
                span: Optional[Tuple[int, int]] = md.trim(start, part.end)
                if span and span[1] - span[0] > md.data.max_chunk_size:
                    start = part.start
            following: Optional[_Part] = (
                parts[index + 1] if index + 1 < len(parts) else None
            )
            if part.kind == "paragraph" and (
                following is not None and following.kind == "code"
            ):
                span = md.trim(start, following.end)
                if span and span[1] - span[0] <= md.data.max_chunk_size:
                    units.append(_Part(start, following.end, "pair", -1, ""))
                    index += 2
                    continue
            if part.kind == "code":
                before: Optional[_Part] = (
                    parts[index - 1] if index > 0 else None
                )
                description: str = (
                    before.text
                    if before is not None and before.kind == "paragraph"
                    else ""
                )
                units.append(
                    _Part(start, part.end, "code", part.fence, description)
                )
            else:
                units.append(_Part(start, part.end, part.kind, -1, ""))
            index += 1
        if carry is not None:
            units.append(_Part(carry.start, carry.end, "paragraph", -1, ""))
        return units

    def _cut_unit(self, md: _Markdown, unit: _Part) -> List[Chunk]:
        """Make the chunk of a unit, or cut it if it does not fit.

        A paragraph is cut at the last sentence period, else comma, that
        fits. A Python code block is cut with PyChunker. Another code
        block is cut at the last blank line that fits, else between
        lines. Lists, tables, HTML and the like are cut between lines.

        Args:
            md: The text with its lines and titles.
            unit: The unit to cut.

        Returns:
            The chunks of the unit, sorted by position.
        """
        span: Optional[Tuple[int, int]] = md.trim(unit.start, unit.end)
        if span is None:
            return []
        first: int
        last: int
        first, last = span
        description: str = unit.text if unit.kind == "code" else ""
        if last - first <= md.data.max_chunk_size:
            return [self.build_chunk(
                md.data, first, last, md.header(first, description, None)
            )]
        if unit.kind == "paragraph":
            return self._rebuild(
                md, self.cut_by_sentence(md.data, first, last, None), ""
            )
        if unit.kind == "code":
            open_line: int
            close_line: int
            label: str
            closed: bool
            open_line, close_line, label, closed = md.fences[unit.fence]
            inner: Optional[Tuple[int, int]] = md.trim(
                md.starts[open_line + 1]
                if open_line + 1 < md.count
                else len(md.text),
                md.starts[close_line] if closed else len(md.text),
            )
            if inner is None:
                return []
            if label in MD_PYTHON_LABELS:
                return self._cut_python(md, inner, description)
            return self._cut_lines(
                md, inner[0], inner[1], True, True, False, description
            )
        return self._cut_lines(md, first, last, False, False, True, "")

    @staticmethod
    def _rebuild(
        md: _Markdown, chunks: List[Chunk], description: str
    ) -> List[Chunk]:
        """Give each chunk the header of its own position.

        Args:
            md: The text with its lines and titles.
            chunks: Chunks of one range, made without a header.
            description: Paragraph before their code block, or empty.

        Returns:
            The same chunks with their header.
        """
        return [
            MdChunker.build_chunk(
                md.data,
                chunk.source.first_character_index,
                chunk.source.last_character_index,
                md.header(chunk.source.first_character_index, description,
                          None),
            )
            for chunk in chunks
        ]

    def _cut_python(
        self,
        md: _Markdown,
        inner: Tuple[int, int],
        description: str,
    ) -> List[Chunk]:
        """Cut the code of a Python code block with PyChunker.

        The opening and closing lines of the block go in no chunk.

        Args:
            md: The text with its lines and titles.
            inner: Range of the code between the opening and closing
                lines.
            description: Paragraph before the block, or empty.

        Returns:
            The chunks of the block, sorted by position.
        """
        first: int
        last: int
        first, last = inner
        pieces: List[Chunk] = self._python.find_chunks(ChunkTextInput(
            text=md.text[first:last],
            file_path="block.py",
            max_chunk_size=md.data.max_chunk_size,
        ))
        return [
            self.build_chunk(
                md.data,
                piece.source.first_character_index + first,
                piece.source.last_character_index + first,
                md.header(
                    piece.source.first_character_index + first,
                    description,
                    piece.header,
                ),
            )
            for piece in pieces
        ]

    def _cut_lines(
        self,
        md: _Markdown,
        start: int,
        end: int,
        prefer_blank: bool,
        keep_commands: bool,
        sentence_long: bool,
        description: str,
    ) -> List[Chunk]:
        """Cut a range between lines, each chunk as big as it can be.

        Args:
            md: The text with its lines and titles.
            start: Index where the range starts.
            end: Index after the end of the range.
            prefer_blank: Cut at the last blank line that fits, if any.
            keep_commands: Do not cut inside a command joined with a
                trailing backslash, unless the command alone is too big.
            sentence_long: Cut a line that does not fit like a paragraph,
                else cut it exactly at the maximum chunk size.
            description: Paragraph before the code block, or empty.

        Returns:
            The chunks of the range, sorted by position.
        """
        chunks: List[Chunk] = []
        size: int = md.data.max_chunk_size
        position: int = start
        while True:
            span: Optional[Tuple[int, int]] = md.trim(position, end)
            if span is None:
                return chunks
            first: int
            last: int
            first, last = span
            stop: Optional[int]
            if last - first <= size:
                stop = last
            else:
                stop = self._line_stop(
                    md, first, prefer_blank, keep_commands
                )
                if stop is None:
                    line_end: int = min(md.content_end(md.line_of(first)), end)
                    if sentence_long and line_end - first > size:
                        pieces: List[Chunk] = self.cut_by_sentence(
                            md.data, first, line_end, None
                        )
                        chunks += self._rebuild(md, pieces, description)
                        position = line_end
                        continue
                    stop = first + size
            trimmed: Optional[Tuple[int, int]] = md.trim(first, stop)
            if trimmed is not None:
                chunks.append(self.build_chunk(
                    md.data, trimmed[0], trimmed[1],
                    md.header(trimmed[0], description, None),
                ))
            position = stop

    @staticmethod
    def _line_stop(
        md: _Markdown, first: int, prefer_blank: bool, keep_commands: bool
    ) -> Optional[int]:
        """Find where to end a chunk that does not fit, at a line start.

        Args:
            md: The text with its lines and titles.
            first: Index where the chunk starts.
            prefer_blank: Prefer the start of a blank line.
            keep_commands: Avoid a line start that follows a line that
                ends with a backslash.

        Returns:
            The index where the chunk ends, or None when the first line
            alone does not fit.
        """
        low: int = bisect_right(md.starts, first)
        high: int = bisect_right(md.starts, first + md.data.max_chunk_size)
        candidates: List[int] = list(range(low, high))
        if not candidates:
            return None
        allowed: List[int] = candidates
        if keep_commands:
            allowed = [
                index for index in candidates
                if not md.line(index - 1).rstrip().endswith("\\")
            ] or candidates
        if prefer_blank:
            blanks: List[int] = [index for index in allowed if md.blank(index)]
            if blanks:
                return md.starts[blanks[-1]]
        return md.starts[allowed[-1]]
