"""Shared fixtures and the automatic close of the block 6 embedder tests.

The project imports (Embedder, Chunk and MinimalSource) are added by the
work agent.
"""

import contextlib
import hashlib
import os
import site
import sqlite3
import sys
from pathlib import Path
from typing import (Any, Callable, Dict, List, Optional, Set, Tuple,
                    Union)

import numpy as np
import pytest
import torch
from huggingface_hub import constants as hf_constants
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from src.indexing.embedder import Embedder
from src.shared.models import Chunk, MinimalSource

PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)
REFERENCE_MODEL_NAME: str = "all-MiniLM-L6-v2"
WINDOW_SIZE: int = 254
CHUNK_LIMIT: int = 2000
CODE_SUFFIXES: Tuple[str, ...] = (".py", ".pyc", ".so", ".pth")

FilePieces = List[Tuple[Optional[str], str]]
FileEntry = Tuple[str, List[Chunk]]
VectorEntry = Tuple[str, Dict[str, NDArray[np.float32]]]
EncodeCall = Tuple[List[str], str, Optional[str], Set[str]]
Action = Callable[[], object]


def pytest_sessionfinish(
    session: pytest.Session, exitstatus: Union[int, pytest.ExitCode]
) -> None:
    """Mark the rows of block 6 as met when every collected test passed."""
    if exitstatus == 0 and session.testscollected > 0:
        with contextlib.closing(sqlite3.connect(PROJECT_DB)) as connection:
            connection.execute(
                "UPDATE blocks SET constraints = 1, prohibitions = 1, "
                "descriptions = 1 WHERE id = 6"
            )
            connection.commit()


class AccessRecorder:
    """Keeps the files opened and the sockets connected while it is on."""

    def __init__(self) -> None:
        """Start switched off, with nothing recorded."""
        self.active: bool = False
        self.opened: List[str] = []
        self.connections: List[str] = []

    def hook(self, event: str, args: Tuple[Any, ...]) -> None:
        """Audit hook of the interpreter: record opens and connects."""
        if not self.active:
            return
        if event == "open" and isinstance(
            args[0], (str, bytes, os.PathLike)
        ):
            self.opened.append(os.fsdecode(args[0]))
        elif event == "socket.connect":
            self.connections.append(str(args[1]))

    def run(self, action: Action) -> None:
        """Run the action with the recorder on, starting from empty lists."""
        self.opened.clear()
        self.connections.clear()
        self.active = True
        try:
            action()
        finally:
            self.active = False


ACCESS_RECORDER: AccessRecorder = AccessRecorder()
sys.addaudithook(ACCESS_RECORDER.hook)


def library_roots() -> List[Path]:
    """Folders of Python, its packages and the model caches of the library."""
    raw: List[str] = [
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        *site.getsitepackages(),
        hf_constants.HF_HOME,
        hf_constants.HF_HUB_CACHE,
        str(Path(torch.hub.get_dir()).parent),
    ]
    sentence_home: Optional[str] = os.environ.get(
        "SENTENCE_TRANSFORMERS_HOME"
    )
    if sentence_home is not None:
        raw.append(sentence_home)
    return [Path(folder).resolve() for folder in raw]


def outside_library(paths: List[str]) -> List[str]:
    """Paths that are not library code, device nodes or the model cache."""
    roots: List[Path] = library_roots()
    found: List[str] = []
    for raw_path in paths:
        if raw_path.startswith("/dev/") or raw_path.endswith(CODE_SUFFIXES):
            continue
        resolved: Path = Path(raw_path).resolve()
        if not any(resolved.is_relative_to(root) for root in roots):
            found.append(raw_path)
    return found


def token_offsets(
    model: SentenceTransformer, text: str
) -> List[Tuple[int, int]]:
    """Character offsets of each token of the text, no special tokens."""
    encoding: Any = model.tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        verbose=False,
    )
    return [
        (int(start), int(end)) for start, end in encoding["offset_mapping"]
    ]


def window_texts(model: SentenceTransformer, text: str) -> List[str]:
    """Pieces of the text cut every 254 tokens on token limits."""
    offsets: List[Tuple[int, int]] = token_offsets(model, text)
    if not offsets:
        return [text]
    windows: List[str] = []
    for start in range(0, len(offsets), WINDOW_SIZE):
        last: int = min(start + WINDOW_SIZE, len(offsets)) - 1
        windows.append(text[offsets[start][0]:offsets[last][1]])
    return windows


def reference_rows_of(
    model: SentenceTransformer, text: str
) -> NDArray[np.float32]:
    """Rows all-MiniLM-L6-v2 gives on the CPU for each window, one by one."""
    rows: List[NDArray[np.float32]] = []
    for window in window_texts(model, text):
        vector: Any = model.encode(
            [window], normalize_embeddings=True, convert_to_numpy=True
        )
        rows.append(np.asarray(vector, dtype=np.float32))
    return np.vstack(rows)


def chunk_text_of(chunk: Chunk) -> str:
    """Header, a line break and the text, or only the text without header."""
    if chunk.header is None:
        return chunk.text
    return f"{chunk.header}\n{chunk.text}"


def build_file_entry(path: str, pieces: FilePieces) -> FileEntry:
    """(content hash, chunks) of a file made of consecutive chunks."""
    chunks: List[Chunk] = []
    first: int = 0
    for header, text in pieces:
        last: int = first + len(text)
        chunks.append(
            Chunk(
                id=f"{path}:{first}-{last}",
                text=text,
                source=MinimalSource(
                    file_path=path,
                    first_character_index=first,
                    last_character_index=last,
                ),
                max_chunk_size=CHUNK_LIMIT,
                header=header,
            )
        )
        first = last
    content: str = "".join(text for _, text in pieces)
    return (hashlib.sha256(content.encode("utf-8")).hexdigest(), chunks)


@pytest.fixture(scope="session")
def reference_model() -> SentenceTransformer:
    """all-MiniLM-L6-v2 loaded by the tests, outside the project code."""
    return SentenceTransformer(REFERENCE_MODEL_NAME, device="cpu")


@pytest.fixture(scope="session")
def embedder() -> Embedder:
    """One Embedder kept for the whole run, as the API server keeps it."""
    return Embedder()


@pytest.fixture(scope="session")
def token_count(
    reference_model: SentenceTransformer,
) -> Callable[[str], int]:
    """Number of tokens of a text with the tokenizer of the model."""

    def count(text: str) -> int:
        return len(token_offsets(reference_model, text))

    return count


@pytest.fixture(scope="session")
def exact_tokens(
    reference_model: SentenceTransformer,
) -> Callable[[str, int], str]:
    """Start of a source text holding exactly the given number of tokens."""

    def cut(source: str, count: int) -> str:
        offsets: List[Tuple[int, int]] = token_offsets(
            reference_model, source
        )
        assert len(offsets) >= count, "the source text has too few tokens"
        text: str = source[:offsets[count - 1][1]]
        assert len(token_offsets(reference_model, text)) == count
        return text

    return cut


@pytest.fixture(scope="session")
def reference_rows(
    reference_model: SentenceTransformer,
) -> Callable[[str], NDArray[np.float32]]:
    """Expected matrix of a text: one reference row per window."""

    def rows(text: str) -> NDArray[np.float32]:
        return reference_rows_of(reference_model, text)

    return rows


@pytest.fixture(scope="session")
def chunk_text() -> Callable[[Chunk], str]:
    """Text embedded for a chunk."""
    return chunk_text_of


@pytest.fixture(scope="session")
def chunk_rows(
    reference_model: SentenceTransformer,
) -> Callable[[Chunk], NDArray[np.float32]]:
    """Expected matrix of a chunk."""

    def rows(chunk: Chunk) -> NDArray[np.float32]:
        return reference_rows_of(reference_model, chunk_text_of(chunk))

    return rows


@pytest.fixture(scope="session")
def file_vectors(
    chunk_rows: Callable[[Chunk], NDArray[np.float32]],
) -> Callable[[FileEntry], VectorEntry]:
    """Vectors a previous index version saved for a file."""

    def vectors(entry: FileEntry) -> VectorEntry:
        return (entry[0], {chunk.id: chunk_rows(chunk) for chunk in entry[1]})

    return vectors


@pytest.fixture(scope="session")
def build_file() -> Callable[[str, FilePieces], FileEntry]:
    """Builder of a file entry as chunking gives it."""
    return build_file_entry


@pytest.fixture
def opened_outside_library() -> Callable[[Action], List[str]]:
    """Files outside library code and model cache opened by an action."""

    def run(action: Action) -> List[str]:
        ACCESS_RECORDER.run(action)
        return outside_library(list(ACCESS_RECORDER.opened))

    return run


@pytest.fixture
def connections_during() -> Callable[[Action], List[str]]:
    """Network connections an action opens."""

    def run(action: Action) -> List[str]:
        ACCESS_RECORDER.run(action)
        return list(ACCESS_RECORDER.connections)

    return run


@pytest.fixture
def encode_calls(
    monkeypatch: pytest.MonkeyPatch, reference_model: SentenceTransformer
) -> List[EncodeCall]:
    """Calls of the project to the model: texts, devices of the model."""
    calls: List[EncodeCall] = []
    original: Callable[..., Any] = SentenceTransformer.encode

    def spy(model: SentenceTransformer, *args: Any, **kwargs: Any) -> Any:
        if model is not reference_model:
            sentences: Any = args[0] if args else kwargs.get("sentences")
            texts: List[str] = (
                [sentences]
                if isinstance(sentences, str)
                else [str(sentence) for sentence in sentences]
            )
            requested: Any = kwargs.get("device")
            calls.append(
                (
                    texts,
                    str(model.device),
                    None if requested is None else str(requested),
                    {weight.device.type for weight in model.parameters()},
                )
            )
        return original(model, *args, **kwargs)

    monkeypatch.setattr(SentenceTransformer, "encode", spy)
    return calls


@pytest.fixture
def model_loads(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """Names of the models loaded through sentence-transformers."""
    loads: List[str] = []
    original: Callable[..., None] = SentenceTransformer.__init__

    def counting(model: SentenceTransformer, *args: Any,
                 **kwargs: Any) -> None:
        loads.append(
            str(args[0] if args else kwargs.get("model_name_or_path"))
        )
        original(model, *args, **kwargs)

    monkeypatch.setattr(SentenceTransformer, "__init__", counting)
    return loads
