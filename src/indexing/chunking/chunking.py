"""Chunking: reads each file, compares hashes and cuts only new or changed
files.
"""

import errno
from typing import Dict, List, Optional, Tuple, Union

from src.indexing.chunking.registry import ChunkerMachine
from src.shared.hashing import content_hash
from src.shared.models import (Chunk, ChunkingOutput, ChunkInput,
                               ChunkTextInput, ContentHashInput)


class Chunking:
    """Receives the list of paths and the previous version, copies unchanged
    chunks or cuts the file, delivers the full dict and the new or changed
    dict.
    """

    def __init__(self) -> None:
        """Make the one ChunkerMachine used for every file."""
        self.machine: ChunkerMachine = ChunkerMachine()

    def chunking(self, data: ChunkInput) -> ChunkingOutput:
        """Chunk every usable file, reusing the chunks of unchanged ones.

        Args:
            data: Paths to index, previous index version and chunk size.

        Returns:
            new_index with every usable file, new_added with only the new
            or changed ones, and logs with each skipped file and its
            reason. Empty files are left out of all three.

        Raises:
            OSError: A read error that is not one of the four reasons.
            MemoryError: The machine has no memory left.
        """
        new_index: Dict[str, Tuple[str, List[Chunk]]] = {}
        new_added: Dict[str, Tuple[str, List[Chunk]]] = {}
        logs: Dict[str, str] = {}
        path: str
        for path in data.paths:
            result: Union[Tuple[bytes, str], str] = self._read_file(path)
            if isinstance(result, str):
                logs[path] = result
                continue
            raw: bytes = result[0]
            text: str = result[1]
            if len(raw) == 0:
                continue
            file_hash: str = content_hash(ContentHashInput(content=raw))
            old: Optional[Tuple[str, List[Chunk]]] = data.old_index.get(path)
            if old is not None and old[0] == file_hash:
                new_index[path] = old
                continue
            chunks: List[Chunk] = self.machine.chunk_text(ChunkTextInput(
                text=text, file_path=path,
                max_chunk_size=data.max_chunk_size))
            new_index[path] = (file_hash, chunks)
            new_added[path] = (file_hash, chunks)
        return ChunkingOutput(new_index=new_index, new_added=new_added,
                              logs=logs)

    @staticmethod
    def _read_file(path: str) -> Union[Tuple[bytes, str], str]:
        """Read a file once in binary and decode it as UTF-8.

        Args:
            path: Path of the file to read.

        Returns:
            (bytes, text) when it works; the reason the file cannot be
            used when it fails: "no permission", "not found",
            "damaged file" or "not UTF-8".

        Raises:
            OSError: Any OSError that is not EIO, re-raised by the OSError
                branch.
            Exception: Any other error, including MemoryError, passes
                through a general except Exception that only re-raises it.
        """
        try:
            with open(path, "rb") as file:
                raw: bytes = file.read()
        except PermissionError:
            return "no permission"
        except (FileNotFoundError, IsADirectoryError):
            return "not found"
        except OSError as error:
            if error.errno == errno.EIO:
                return "damaged file"
            raise
        except Exception:
            raise
        try:
            text: str = raw.decode("utf-8")
        except UnicodeDecodeError:
            return "not UTF-8"
        return raw, text
