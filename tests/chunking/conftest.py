"""Shared fixtures and automatic close of the tests of block 4 (Chunking).

Project names used here (imported by the work agent): Chunk, Chunking,
ChunkInput, ChunkingOutput, ChunkerMachine, ChunkTextInput, content_hash,
ContentHashInput.
"""

import builtins
import io
import os
import sqlite3
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import pytest
from src.indexing.chunking.chunking import Chunking
from src.indexing.chunking.registry import ChunkerMachine
from src.shared.hashing import content_hash
from src.shared.models import Chunk, ChunkInput, ChunkTextInput, ChunkingOutput, ContentHashInput

PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)

OldIndex = Dict[str, Tuple[str, List["Chunk"]]]
WriteFile = Callable[[str, bytes], str]
RunChunking = Callable[[List[str], OldIndex, int], "ChunkingOutput"]
ExpectedChunks = Callable[[str, bytes, int], List["Chunk"]]
HashOf = Callable[[bytes], str]
FailingRead = Callable[[str, BaseException], None]


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Mark block 4 rows as checked only when the whole run passed.

    Args:
        session: The pytest session that just finished.
        exitstatus: The exit status of the run.
    """
    if exitstatus == 0 and session.testscollected > 0:
        connection: sqlite3.Connection = sqlite3.connect(PROJECT_DB)
        connection.execute(
            "UPDATE blocks SET constraints = 1, prohibitions = 1, "
            "descriptions = 1 WHERE id = 4"
        )
        connection.commit()
        connection.close()


@pytest.fixture
def vllm_samples() -> Dict[str, bytes]:
    """Give small files shaped like the vllm-0.10.1 corpus.

    Returns:
        The bytes of each sample, keyed by its path inside the corpus.
    """
    python_source: bytes = (
        b'"""Sampling parameters for text generation."""\n'
        b"\n\n"
        b"class SamplingParams:\n"
        b'    """Holds the sampling settings of one request."""\n'
        b"\n"
        b"    def __init__(self, temperature: float = 1.0,\n"
        b"                 top_p: float = 1.0) -> None:\n"
        b"        self.temperature = temperature\n"
        b"        self.top_p = top_p\n"
        b"\n"
        b'    def clone(self) -> "SamplingParams":\n'
        b"        return SamplingParams(self.temperature, self.top_p)\n"
    )
    markdown_source: bytes = (
        b"# PagedAttention\n"
        b"\n"
        b"vLLM stores the KV cache in fixed-size blocks. Each block holds "
        b"the keys and values of a fixed number of tokens.\n"
        b"\n"
        b"## Block tables\n"
        b"\n"
        b"The scheduler maps logical blocks to physical blocks, so a "
        b"sequence never needs contiguous memory.\n"
        b"\n"
        b"```python\n"
        b"from vllm import LLM\n"
        b'llm = LLM(model="Qwen/Qwen3-0.6B")\n'
        b"```\n"
    )
    requirements_source: bytes = (
        b"torch==2.7.1\n"
        b"transformers>=4.55.0\n"
        b"xformers==0.0.31; platform_system == 'Linux'\n"
    )
    cmake_source: bytes = (
        b"cmake_minimum_required(VERSION 3.26)\n"
        b"project(vllm_extensions LANGUAGES CXX)\n"
        b"# Build the CUDA kernels only when CUDA is found\n"
        b'if(VLLM_GPU_LANG STREQUAL "CUDA")\n'
        b'  set(VLLM_EXT_SRC "csrc/cache_kernels.cu")\n'
        b"else()\n"
        b'  set(VLLM_EXT_SRC "csrc/cpu/cache.cpp")\n'
        b"endif()\n"
    )
    samples: Dict[str, bytes] = {
        "vllm/sampling_params.py": python_source,
        "docs/design/paged_attention.md": markdown_source,
        "requirements/cuda.txt": requirements_source,
        "CMakeLists.txt": cmake_source,
    }
    return samples


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    """Give the folder of a corpus placed outside the default data/raw.

    Args:
        tmp_path: The temporary folder of the test.

    Returns:
        The corpus folder, already created.
    """
    folder: Path = tmp_path / "vllm-0.10.1"
    folder.mkdir()
    return folder


@pytest.fixture
def write_file(corpus_dir: Path) -> WriteFile:
    """Give a writer of corpus files.

    Args:
        corpus_dir: The corpus folder.

    Returns:
        A function that writes bytes at a corpus path and returns its path.
    """

    def _write(relative_path: str, content: bytes) -> str:
        target: Path = corpus_dir / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return str(target)

    return _write


@pytest.fixture
def run_chunking() -> RunChunking:
    """Give a runner of Chunking.chunking over a fresh Chunking.

    Returns:
        A function taking paths, old_index and max_chunk_size.
    """

    def _run(
        paths: List[str], old_index: OldIndex, max_chunk_size: int
    ) -> "ChunkingOutput":
        data: ChunkInput = ChunkInput(
            paths=paths, old_index=old_index, max_chunk_size=max_chunk_size
        )
        return Chunking().chunking(data)

    return _run


@pytest.fixture
def expected_chunks() -> ExpectedChunks:
    """Give the chunks ChunkerMachine.chunk_text makes for raw file bytes.

    Returns:
        A function taking the path, the raw bytes and max_chunk_size.
    """

    def _expected(path: str, raw: bytes, max_chunk_size: int) -> List["Chunk"]:
        data: ChunkTextInput = ChunkTextInput(
            text=raw.decode("utf-8"),
            file_path=path,
            max_chunk_size=max_chunk_size,
        )
        return ChunkerMachine().chunk_text(data)

    return _expected


@pytest.fixture
def hash_of() -> HashOf:
    """Give content_hash over raw bytes.

    Returns:
        A function from bytes to their content_hash.
    """

    def _hash(raw: bytes) -> str:
        return content_hash(ContentHashInput(content=raw))

    return _hash


class _FailingFile:
    """Double of an opened file whose read fails like a broken disk."""

    def __init__(self, error: BaseException) -> None:
        """Keep the error to raise.

        Args:
            error: The error raised by every read.
        """
        self._error: BaseException = error

    def __enter__(self) -> "_FailingFile":
        """Enter the with block.

        Returns:
            The same double.
        """
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Leave the with block without hiding the error.

        Args:
            exc_info: The error of the block, if any.
        """
        return None

    def read(self, *args: object) -> bytes:
        """Fail as the disk does.

        Args:
            args: Ignored read arguments.

        Raises:
            BaseException: The error given to the double.
        """
        raise self._error

    def readall(self) -> bytes:
        """Fail as the disk does.

        Raises:
            BaseException: The error given to the double.
        """
        raise self._error

    def readinto(self, buffer: object) -> int:
        """Fail as the disk does.

        Args:
            buffer: Ignored target buffer.

        Raises:
            BaseException: The error given to the double.
        """
        raise self._error

    def close(self) -> None:
        """Close nothing."""
        return None


@pytest.fixture
def failing_read(monkeypatch: pytest.MonkeyPatch) -> FailingRead:
    """Give an installer of a read error on one file (a damaged disk).

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        A function taking the path that fails and the error it raises.
    """
    original_open: Callable[..., Any] = builtins.open

    def _install(path: str, error: BaseException) -> None:
        target: str = os.path.abspath(path)

        def fake_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(file, (str, bytes, os.PathLike)):
                opened: str = os.path.abspath(os.fsdecode(file))
                if opened == target:
                    return _FailingFile(error)
            return original_open(file, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", fake_open)
        monkeypatch.setattr(io, "open", fake_open)

    return _install
