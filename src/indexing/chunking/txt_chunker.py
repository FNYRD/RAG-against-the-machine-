"""Chunker of .txt files: CMakeLists.txt as code, any other as plain text."""

from bisect import bisect_right
from pathlib import PurePosixPath
from typing import List, NamedTuple, Optional, Tuple, TypeAlias, Union

from src.indexing.chunking.chunker import Chunker
from src.shared.defaults import (BLANKS, CMAKE_BLOCK_COMMANDS,
                                 CMAKE_FILE_NAME, CMAKE_MIDDLES,
                                 CMAKE_PAIRS)
from src.shared.models import Chunk, ChunkTextInput


class _Statement:
    """One command or one comment of a CMakeLists.txt, with its range."""

    def __init__(
        self,
        kind: str,
        start: int,
        end: int,
        first_line: int,
        last_line: int,
        word: str,
    ) -> None:
        """Keep the kind, the range and the lines of the statement.

        Args:
            kind: "open", "middle", "close", "command" or "comment".
            start: Index of its first character.
            end: Index after its last character.
            first_line: Number of its first line, counted from 0.
            last_line: Number of its last line, counted from 0.
            word: The block command it starts with, or an empty text.
        """
        self.kind: str = kind
        self.start: int = start
        self.end: int = end
        self.first_line: int = first_line
        self.last_line: int = last_line
        self.word: str = word


class _Block:
    """An opening command, its branches and its closing command."""

    def __init__(self, opening: _Statement) -> None:
        """Start a block at its opening command, with one empty branch.

        Args:
            opening: The opening command (if, foreach, while...).
        """
        self.opening: _Statement = opening
        self.branches: List[Tuple[Optional[_Statement], List[_Item]]] = [
            (None, [])
        ]
        self.closing: Optional[_Statement] = None

    @property
    def start(self) -> int:
        """Index of the first character of the opening command."""
        return self.opening.start

    @property
    def end(self) -> int:
        """Index after the last character of the closing command."""
        assert self.closing is not None
        return self.closing.end

    @property
    def first_line(self) -> int:
        """Number of the line of the opening command, counted from 0."""
        return self.opening.first_line


_Item: TypeAlias = Union[_Statement, _Block]
_Unit: TypeAlias = Tuple[Optional[_Statement], _Item]


class _Context(NamedTuple):
    """What the header of a chunk says."""

    lines: Tuple[str, ...]
    descriptions: Tuple[str, ...]


class _CMake:
    """The text of one CMakeLists.txt with its line starts and its blocks."""

    def __init__(self, data: ChunkTextInput) -> None:
        """Read the commands, the comments and the blocks of the text.

        Args:
            data: Text of the file, its path and the maximum chunk size.

        Raises:
            ValueError: If a command does not close, a line holds no
                command, or the blocks do not match.
        """
        self.data: ChunkTextInput = data
        self.text: str = data.text
        self.starts: List[int] = Chunker.line_finder(data.text)
        self.items: List[_Item] = self._tree(self._statements())

    def _statements(self) -> List[_Statement]:
        """List the commands and the comment lines of the text, in order.

        A command goes from its name to its closing parenthesis, over
        several lines when needed. A line belongs to the first block
        command of CMAKE_BLOCK_COMMANDS it starts with, after its spaces
        and tabs.

        Returns:
            The statements, sorted by position.

        Raises:
            ValueError: If a command does not close or a line holds no
                command.
        """
        statements: List[_Statement] = []
        count: int = len(self.starts)
        line: int = 0
        while line < count:
            first: int = self.starts[line]
            last: int = self.starts[line + 1] if line + 1 < count else len(
                self.text
            )
            stripped: str = self.text[first:last].strip(BLANKS)
            if not stripped:
                line += 1
                continue
            start: int = self.text.index(stripped[0], first)
            if stripped.startswith("#"):
                statements.append(
                    _Statement(
                        "comment", start, start + len(stripped), line, line, ""
                    )
                )
                line += 1
                continue
            close: int = self._command_end(start)
            end_line: int = bisect_right(self.starts, close - 1) - 1
            line_end: int = (
                self.starts[end_line + 1]
                if end_line + 1 < count
                else len(self.text)
            )
            end: int = close + len(self.text[close:line_end].rstrip(BLANKS))
            word: str = next(
                (name for name in CMAKE_BLOCK_COMMANDS
                 if stripped.startswith(name)),
                "",
            )
            kind: str = "command"
            if word in CMAKE_PAIRS:
                kind = "open"
            elif word in CMAKE_PAIRS.values():
                kind = "close"
            elif word in CMAKE_MIDDLES:
                kind = "middle"
            else:
                word = ""
            statements.append(
                _Statement(kind, start, end, line, end_line, word)
            )
            line = end_line + 1
        return statements

    def _command_end(self, start: int) -> int:
        """Find the end of the command that starts at a position.

        The command ends at the parenthesis that closes its first one.
        Parentheses inside quotes or after a # comment do not count.

        Args:
            start: Index of the first character of the command name.

        Returns:
            The index after its closing parenthesis.

        Raises:
            ValueError: If the line has no parenthesis or it never closes.
        """
        depth: int = 0
        quoted: bool = False
        position: int = start
        while position < len(self.text):
            char: str = self.text[position]
            if quoted:
                if char == "\\":
                    position += 1
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char == "#" and depth > 0:
                while position < len(self.text) and (
                    self.text[position] not in "\r\n"
                ):
                    position += 1
                continue
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    return position + 1
            elif depth == 0 and char in "\r\n":
                break
            position += 1
        raise ValueError("command without closing parenthesis")

    @staticmethod
    def _tree(statements: List[_Statement]) -> List[_Item]:
        """Put each statement inside the block and branch that hold it.

        The closing command of a block is found by nesting: each opening
        command is added to a list, and each closing command takes the
        last one.

        Args:
            statements: The statements of the text, in order.

        Returns:
            The statements and blocks of the outer level.

        Raises:
            ValueError: If a closing, else or elseif command has no
                matching opening, or a block never closes.
        """
        root: List[_Item] = []
        open_blocks: List[_Block] = []
        statement: _Statement
        for statement in statements:
            target: List[_Item] = (
                open_blocks[-1].branches[-1][1] if open_blocks else root
            )
            if statement.kind == "open":
                block: _Block = _Block(statement)
                target.append(block)
                open_blocks.append(block)
            elif statement.kind == "middle":
                if not open_blocks or open_blocks[-1].opening.word != "if":
                    raise ValueError("else or elseif outside an if")
                open_blocks[-1].branches.append((statement, []))
            elif statement.kind == "close":
                if not open_blocks or (
                    CMAKE_PAIRS[open_blocks[-1].opening.word] != statement.word
                ):
                    raise ValueError("closing command without its opening")
                open_blocks.pop().closing = statement
            else:
                target.append(statement)
        if open_blocks:
            raise ValueError("opening command without its closing")
        return root

    def flat(self, statement: _Statement) -> str:
        """Write a statement in one line, one space between its words.

        Args:
            statement: A command or a comment.

        Returns:
            Its text in one line.
        """
        return " ".join(self.text[statement.start:statement.end].split())

    @staticmethod
    def units(items: List[_Item]) -> List[_Unit]:
        """Join the comment lines and pair each piece with its description.

        Consecutive comment lines form one comment. A comment on the line
        just before a piece is the description of that piece.

        Args:
            items: The statements and blocks of one level.

        Returns:
            Pairs of a description (or None) and its piece.
        """
        joined: List[_Item] = []
        item: _Item
        for item in items:
            previous: Optional[_Item] = joined[-1] if joined else None
            if (
                isinstance(item, _Statement)
                and item.kind == "comment"
                and isinstance(previous, _Statement)
                and previous.kind == "comment"
                and previous.last_line + 1 == item.first_line
            ):
                joined[-1] = _Statement(
                    "comment",
                    previous.start,
                    item.end,
                    previous.first_line,
                    item.last_line,
                    "",
                )
            else:
                joined.append(item)
        units: List[_Unit] = []
        description: Optional[_Statement] = None
        for item in joined:
            if isinstance(item, _Statement) and item.kind == "comment":
                if description is not None:
                    units.append((None, description))
                description = item
                continue
            if description is not None and (
                description.last_line + 1 == item.first_line
            ):
                units.append((description, item))
            else:
                if description is not None:
                    units.append((None, description))
                units.append((None, item))
            description = None
        if description is not None:
            units.append((None, description))
        return units


class TxtChunker(Chunker):
    """Receives the text of a .txt file, cuts it into chunks, delivers
    them.
    """

    def find_chunks(self, data: ChunkTextInput) -> List[Chunk]:
        """Cut a CMakeLists.txt as code and any other .txt as plain text.

        Any failure while reading its structure ends in cutting the whole
        file between lines, with no header.

        Args:
            data: Text of the file, its path and the maximum chunk size.

        Returns:
            The chunks of the file, sorted by position.
        """
        try:
            if PurePosixPath(data.file_path).name == CMAKE_FILE_NAME:
                return self._cut_cmake(data)
            return self._cut_plain(data)
        except Exception:
            return self._cut_lines(
                data,
                Chunker.line_finder(data.text),
                0,
                len(data.text),
                _Context((), ()),
            )

    def _cut_plain(self, data: ChunkTextInput) -> List[Chunk]:
        """Cut plain text by paragraphs, with no header.

        A paragraph is a group of lines between blank lines or the start
        or end of the file.

        Args:
            data: Text of the file, its path and the maximum chunk size.

        Returns:
            The chunks of the file, sorted by position.
        """
        text: str = data.text
        starts: List[int] = Chunker.line_finder(text) + [len(text)]
        chunks: List[Chunk] = []
        first: int = -1
        last: int = -1
        index: int
        for index in range(len(starts) - 1):
            line: str = text[starts[index]:starts[index + 1]]
            if line.strip(BLANKS):
                if first < 0:
                    first = starts[index] + len(line) - len(
                        line.lstrip(BLANKS)
                    )
                last = starts[index] + len(line.rstrip(BLANKS))
            elif first >= 0:
                chunks += self.cut_by_sentence(data, first, last, None, True)
                first = -1
        if first >= 0:
            chunks += self.cut_by_sentence(data, first, last, None, True)
        return chunks

    def _cut_cmake(self, data: ChunkTextInput) -> List[Chunk]:
        """Cut a CMakeLists.txt by its blocks.

        A whole block is a piece, and so is a group of consecutive lines
        outside the blocks.

        Args:
            data: Text of the file, its path and the maximum chunk size.

        Returns:
            The chunks of the file, sorted by position.

        Raises:
            ValueError: If the structure of the text cannot be read;
                find_chunks then cuts the file between lines.
        """
        code: _CMake = _CMake(data)
        empty: _Context = _Context((), ())
        chunks: List[Chunk] = []
        group: List[_Unit] = []
        unit: _Unit
        for unit in code.units(code.items):
            if isinstance(unit[1], _Block):
                chunks += self._group(code, group, empty)
                group = []
                chunks += self._piece(code, unit, empty)
            else:
                group.append(unit)
        return chunks + self._group(code, group, empty)

    def _group(
        self, code: _CMake, units: List[_Unit], context: _Context
    ) -> List[Chunk]:
        """Make one chunk of consecutive lines, or one per piece.

        Args:
            code: The CMakeLists.txt with its blocks.
            units: The pieces of the group, each with its description.
            context: What the header of every chunk says.

        Returns:
            The chunks of the group, sorted by position.
        """
        if not units:
            return []
        first: Optional[_Statement] = units[0][0]
        start: int = first.start if first is not None else units[0][1].start
        end: int = units[-1][1].end
        if end - start <= code.data.max_chunk_size:
            return self._emit(code, start, end, context)
        chunks: List[Chunk] = []
        unit: _Unit
        for unit in units:
            chunks += self._piece(code, unit, context)
        return chunks

    def _piece(
        self, code: _CMake, unit: _Unit, context: _Context
    ) -> List[Chunk]:
        """Make the chunk of a piece with its description, or cut it.

        A description that does not fit with its piece is its own chunk
        and is also written in the header of every chunk of the piece.

        Args:
            code: The CMakeLists.txt with its blocks.
            unit: The description (or None) and the piece.
            context: What the header of every chunk says.

        Returns:
            The chunks of the piece, sorted by position.
        """
        description: Optional[_Statement]
        item: _Item
        description, item = unit
        size: int = code.data.max_chunk_size
        start: int = description.start if description else item.start
        if item.end - start <= size:
            return self._emit(code, start, item.end, context)
        chunks: List[Chunk] = []
        if description is not None:
            chunks += self._cut_lines(
                code.data, code.starts, description.start, description.end,
                context,
            )
            context = _Context(
                context.lines,
                context.descriptions + (code.flat(description),),
            )
        if item.end - item.start <= size:
            return chunks + self._emit(code, item.start, item.end, context)
        if isinstance(item, _Block):
            return chunks + self._block(code, item, context)
        return chunks + self._cut_lines(
            code.data, code.starts, item.start, item.end, context
        )

    def _block(
        self, code: _CMake, block: _Block, context: _Context
    ) -> List[Chunk]:
        """Cut a block that does not fit between the pieces inside it.

        The opening, else and elseif lines go with the part that follows
        them, or in no chunk when it does not fit with them. The closing
        line goes in no chunk.

        Args:
            code: The CMakeLists.txt with its blocks.
            block: The block to cut.
            context: What the header of every chunk says.

        Returns:
            The chunks of the block, sorted by position.
        """
        opening: str = code.flat(block.opening)
        negations: Tuple[str, ...] = ("not " + opening,)
        chunks: List[Chunk] = []
        middle: Optional[_Statement]
        children: List[_Item]
        for middle, children in block.branches:
            lead: _Statement = block.opening
            lead_lines: Tuple[str, ...] = ()
            inner_lines: Tuple[str, ...] = (opening,)
            if middle is not None and middle.word == "elseif":
                lead = middle
                lead_lines = (opening,)
                inner_lines = (opening, code.flat(middle))
                negations += ("not if" + code.flat(middle)[len("elseif"):],)
            elif middle is not None:
                lead = middle
                lead_lines = negations
                inner_lines = negations
            inner: _Context = _Context(
                context.lines + inner_lines, context.descriptions
            )
            units: List[_Unit] = code.units(children)
            if not units:
                continue
            if units[0][1].end - lead.start <= code.data.max_chunk_size:
                chunks += self._emit(
                    code,
                    lead.start,
                    units[0][1].end,
                    _Context(context.lines + lead_lines, context.descriptions),
                )
                units = units[1:]
            unit: _Unit
            for unit in units:
                chunks += self._piece(code, unit, inner)
        return chunks

    def _emit(
        self, code: _CMake, start: int, end: int, context: _Context
    ) -> List[Chunk]:
        """Make the chunk of a range, unless it holds only # lines.

        Args:
            code: The CMakeLists.txt with its blocks.
            start: Index of the first character of the chunk.
            end: Index after its last character.
            context: What the header of the chunk says.

        Returns:
            The chunk in a list, or an empty list.
        """
        if self._only_hashes(code.text, code.starts, start, end):
            return []
        return [self.build_chunk(code.data, start, end, self._header(context))]

    def _cut_lines(
        self,
        data: ChunkTextInput,
        starts: List[int],
        start: int,
        end: int,
        context: _Context,
    ) -> List[Chunk]:
        """Cut a range between lines, each chunk as big as it can be.

        A line bigger than the maximum chunk size is cut exactly at that
        size. A chunk that holds only # lines is not made.

        Args:
            data: Text of the file, its path and the maximum chunk size.
            starts: The index where each line of the text starts.
            start: Index where the range starts.
            end: Index after the end of the range.
            context: What the header of every chunk says.

        Returns:
            The chunks of the range, sorted by position.
        """
        text: str = data.text
        size: int = data.max_chunk_size
        header: str | None = self._header(context)
        chunks: List[Chunk] = []
        position: int = start
        while True:
            while position < end and text[position] in BLANKS:
                position += 1
            if position >= end:
                return chunks
            stop: int = end
            if stop - position > size:
                stop = position + size
                line: int = starts[bisect_right(starts, stop) - 1]
                if line > position:
                    stop = line
            last: int = stop
            while text[last - 1] in BLANKS:
                last -= 1
            if not self._only_hashes(text, starts, position, last):
                chunks.append(self.build_chunk(data, position, last, header))
            position = stop

    @staticmethod
    def _only_hashes(
        text: str, starts: List[int], start: int, end: int
    ) -> bool:
        """Tell whether every line a range touches is only # or blank.

        Whole lines are read, so a piece of a longer comment line is not
        taken for a line that is only #.

        Args:
            text: The text of the file.
            starts: The index where each line of the text starts.
            start: Index of the first character of the range.
            end: Index after its last character.

        Returns:
            True when the range holds nothing but # lines.
        """
        first: int = bisect_right(starts, start) - 1
        last: int = bisect_right(starts, end - 1) - 1
        bounds: List[int] = starts + [len(text)]
        return all(
            text[bounds[line]:bounds[line + 1]].strip(BLANKS) in ("", "#")
            for line in range(first, last + 1)
        )

    @staticmethod
    def _header(context: _Context) -> str | None:
        """Write the header of a chunk.

        Args:
            context: The block lines and the descriptions that hold it.

        Returns:
            The header, or None when nothing holds the chunk.
        """
        lines: List[str] = []
        if context.lines:
            lines.append("belongs to: " + ", ".join(context.lines))
        lines += ["description: " + text for text in context.descriptions]
        return "\n".join(lines) if lines else None
