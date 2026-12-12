"""Chunker of .py files (code)."""

import ast
from bisect import bisect_right
from typing import List, Optional, Tuple, TypeAlias

from src.indexing.chunking.chunker import Chunker
from src.shared.defaults import BLANKS, PY_FUNCTION_NODES, PY_TRY_NODES
from src.shared.models import Chunk, ChunkTextInput

Names: TypeAlias = Tuple[str, ...]
Unit: TypeAlias = Tuple[int, ast.stmt]


class _Code:
    """The text of one file with the table of its line starts."""

    def __init__(self, data: ChunkTextInput) -> None:
        """Find where every line starts.

        A line break is \\n, \\r\\n or \\r, the same rule as ast.

        Args:
            data: Text of the file, its path and the maximum chunk size.
        """
        self.data: ChunkTextInput = data
        self.text: str = data.text
        self.starts: List[int] = Chunker.line_finder(data.text)

    def position(self, lineno: int, column: int) -> int:
        """Turn the line and byte column of ast into a character index.

        Args:
            lineno: Line number, counted from 1.
            column: Column in bytes of UTF-8, counted from 0.

        Returns:
            The index of that character in the text.
        """
        first: int = self.starts[lineno - 1]
        last: int = (
            self.starts[lineno]
            if lineno < len(self.starts)
            else len(self.text)
        )
        line: bytes = self.text[first:last].encode("utf-8")
        return first + len(line[:column].decode("utf-8"))

    def first_line(self, node: ast.stmt) -> int:
        """Give the first line of a statement, its decorators included.

        Args:
            node: A statement of the tree.

        Returns:
            The line number, counted from 1.
        """
        decorators: List[ast.expr] = getattr(node, "decorator_list", [])
        return min([node.lineno] + [item.lineno for item in decorators])

    def start_of(self, node: ast.stmt) -> int:
        """Give the index where the first line of a statement starts.

        Args:
            node: A statement of the tree.

        Returns:
            The index of the first character of that line.
        """
        return self.starts[self.first_line(node) - 1]

    def end_of(self, node: ast.stmt) -> int:
        """Give the index after the last character of a statement.

        Args:
            node: A statement of the tree.

        Returns:
            The index after its last character.
        """
        assert node.end_lineno is not None
        assert node.end_col_offset is not None
        return self.position(node.end_lineno, node.end_col_offset)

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
        while first < end and self.text[first] in BLANKS:
            first += 1
        if first == end:
            return None
        last: int = end
        while self.text[last - 1] in BLANKS:
            last -= 1
        line_start: int = self.starts[bisect_right(self.starts, first) - 1]
        return max(start, line_start), last

    def clause_start(self, body: List[ast.stmt], keyword: str) -> int | None:
        """Find the line of an else or finally that comes before a body.

        Args:
            body: The statements of the clause.
            keyword: The word that opens the clause.

        Returns:
            The index where that line starts, or None when it is not found.
        """
        if not body:
            return None
        lineno: int
        for lineno in range(self.first_line(body[0]) - 1, 0, -1):
            line: str = self.text[self.starts[lineno - 1]:self.starts[lineno]]
            stripped: str = line.strip()
            if stripped.startswith(keyword):
                return self.starts[lineno - 1]
            if stripped and not stripped.startswith("#"):
                return None
        return None


class PyChunker(Chunker):
    """Receives the text of a .py file, cuts it into code chunks, delivers
    them.
    """

    def find_chunks(self, data: ChunkTextInput) -> List[Chunk]:
        """Cut a .py file by its structure.

        Args:
            data: Text of the file, its path and the maximum chunk size.

        Returns:
            The chunks of the file, sorted by position. A file that Python
            cannot read is cut between lines.
        """
        code: _Code = _Code(data)
        try:
            tree: ast.Module = ast.parse(data.text)
        except Exception:
            return self._cut_lines(code, 0, len(data.text), ())
        return self._cut_body(code, tree.body, 0, len(data.text), ())

    @staticmethod
    def _header(names: Names) -> str | None:
        """Write the header of a chunk.

        Args:
            names: The classes and the function that contain the chunk,
                from outer to inner, like "class A".

        Returns:
            The header, or None when no class or function contains it.
        """
        if not names:
            return None
        return "belongs to: " + ", ".join(names)

    @staticmethod
    def _enter(names: Names, node: ast.stmt) -> Names:
        """Add the class or function of a statement that is being cut.

        A function inside a function stays with the outer one.

        Args:
            names: The classes and the function already in the header.
            node: The statement that does not fit.

        Returns:
            The names for the chunks inside that statement.
        """
        if isinstance(node, ast.ClassDef):
            return names + (f"class {node.name}",)
        has_function: bool = any(
            name.startswith("function ") for name in names
        )
        if isinstance(node, PY_FUNCTION_NODES) and not has_function:
            return names + (f"function {node.name}",)
        return names

    def _cut_body(
        self,
        code: _Code,
        stmts: List[ast.stmt],
        start: int,
        end: int,
        names: Names,
    ) -> List[Chunk]:
        """Cut the body of a file or of a class.

        Each function and each method is a piece. The code between them
        forms the other pieces, with the part of a class outside its
        methods. A class is always split.

        Args:
            code: The text of the file with its line starts.
            stmts: The statements of the body.
            start: Index where the body range starts.
            end: Index after the end of the body range.
            names: The classes that contain the body.

        Returns:
            The chunks of the range, sorted by position.
        """
        chunks: List[Chunk] = []
        cursor: int = start
        rest: List[ast.stmt] = []
        stmt: ast.stmt
        for stmt in stmts:
            if not isinstance(stmt, (ast.ClassDef, *PY_FUNCTION_NODES)):
                rest.append(stmt)
                continue
            first: int = code.start_of(stmt)
            last: int = code.end_of(stmt)
            chunks += self._cut_piece(code, cursor, first, rest, names)
            rest = []
            if isinstance(stmt, ast.ClassDef):
                chunks += self._cut_body(
                    code, stmt.body, first, last, self._enter(names, stmt)
                )
            else:
                chunks += self._cut_piece(code, first, last, [stmt], names)
            cursor = last
        return chunks + self._cut_piece(code, cursor, end, rest, names)

    def _cut_piece(
        self,
        code: _Code,
        start: int,
        end: int,
        stmts: List[ast.stmt],
        names: Names,
    ) -> List[Chunk]:
        """Make the chunk of a piece, or cut it by levels if it is big.

        A piece that does not fit is cut so that each statement is its own
        chunk, and the first line of the piece goes with the first one. A
        statement that does not fit and holds other statements is cut
        between them. Without statements inside, it is cut between lines.

        Args:
            code: The text of the file with its line starts.
            start: Index where the piece range starts.
            end: Index after the end of the piece range.
            stmts: The statements that make the piece.
            names: The classes and the function that contain the piece.

        Returns:
            The chunks of the piece, sorted by position.
        """
        span: Optional[Tuple[int, int]] = code.trim(start, end)
        if span is None:
            return []
        start, end = span
        if end - start <= code.data.max_chunk_size:
            return [
                self.build_chunk(code.data, start, end, self._header(names))
            ]
        units: List[Unit] = []
        if len(stmts) == 1:
            units = self._children(code, stmts[0])
            names = self._enter(names, stmts[0])
        else:
            units = [(code.start_of(stmt), stmt) for stmt in stmts]
        groups: List[Tuple[int, List[ast.stmt]]] = []
        last: int = start
        position: int
        stmt: ast.stmt
        for position, stmt in units:
            if groups and position > last:
                groups.append((position, [stmt]))
            elif groups:
                groups[-1][1].append(stmt)
            else:
                groups.append((start, [stmt]))
            last = position
        if not groups or (len(groups) == 1 and len(groups[0][1]) > 1):
            return self._cut_lines(code, start, end, names)
        chunks: List[Chunk] = []
        index: int
        first: int
        members: List[ast.stmt]
        for index, (first, members) in enumerate(groups):
            stop: int = (
                groups[index + 1][0] if index + 1 < len(groups) else end
            )
            chunks += self._cut_piece(code, first, stop, members, names)
        return chunks

    def _children(self, code: _Code, node: ast.stmt) -> List[Unit]:
        """List the statements inside a statement, with where each starts.

        The line of an else, except, finally or case goes with the first
        statement that follows it.

        Args:
            code: The text of the file with its line starts.
            node: A statement that holds other statements.

        Returns:
            Pairs of the index where the unit starts and its statement.
        """
        clauses: List[Tuple[int | None, List[ast.stmt]]] = []
        if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            clauses = [
                (None, node.body),
                (code.clause_start(node.orelse, "else"), node.orelse),
            ]
        elif isinstance(node, PY_TRY_NODES):
            clauses = [(None, node.body)]
            handler: ast.ExceptHandler
            for handler in node.handlers:
                clauses.append((code.starts[handler.lineno - 1], handler.body))
            clauses.append(
                (code.clause_start(node.orelse, "else"), node.orelse)
            )
            clauses.append(
                (code.clause_start(node.finalbody, "finally"), node.finalbody)
            )
        elif isinstance(node, ast.Match):
            case: ast.match_case
            for case in node.cases:
                line: int = code.starts[case.pattern.lineno - 1]
                clauses.append((line, case.body))
        elif isinstance(node, (ast.With, ast.AsyncWith, ast.ClassDef,
                               *PY_FUNCTION_NODES)):
            clauses = [(None, node.body)]
        units: List[Unit] = []
        clause_start: int | None
        body: List[ast.stmt]
        for clause_start, body in clauses:
            index: int
            stmt: ast.stmt
            for index, stmt in enumerate(body):
                position: int = code.start_of(stmt)
                if index == 0 and clause_start is not None:
                    position = clause_start
                units.append((position, stmt))
        return units

    def _cut_lines(
        self, code: _Code, start: int, end: int, names: Names
    ) -> List[Chunk]:
        """Cut a range between lines, each chunk as big as it can be.

        A line bigger than the maximum chunk size is cut exactly at that
        size.

        Args:
            code: The text of the file with its line starts.
            start: Index where the range starts.
            end: Index after the end of the range.
            names: The classes and the function that contain the range.

        Returns:
            The chunks of the range, sorted by position.
        """
        chunks: List[Chunk] = []
        size: int = code.data.max_chunk_size
        position: int = start
        while True:
            span: Optional[Tuple[int, int]] = code.trim(position, end)
            if span is None:
                return chunks
            first: int
            last: int
            first, last = span
            stop: int = last
            offset: int = first
            while code.text[offset] in BLANKS:
                offset += 1
            if offset - first >= size:
                first = offset
            if last - first > size:
                stop = first + size
                line: int = code.starts[bisect_right(code.starts, stop) - 1]
                if line > first:
                    stop = line
            chunks.append(
                self.build_chunk(code.data, first, stop, self._header(names))
            )
            position = stop
