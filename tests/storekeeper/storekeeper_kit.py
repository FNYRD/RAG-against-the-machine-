"""Data builders and helpers shared by the block 7 (storekeeper) tests.

Every builder produces data shaped like the real flow of the project:
chunks of files of the vLLM corpus (data/raw/vllm-0.10.1) as the
chunkers deliver them (ChunkingOutput.new_index), the BM25 data of the
BM25 data miner, the settings of a version and the vectors of the
embedder (EmbedIndexOutput.vectors).
"""
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest
from numpy.typing import NDArray

# Project imports: added by the work agent.
from src.shared.models import (ActiveVersionInput, ActiveVersionOutput,
                               AddVectorsInput, AddVectorsOutput,
                               Bm25DataMinerOutput, Chunk, IndexSettings,
                               LoadVersionInput, LoadVersionOutput,
                               MinimalSource, SaveVersionInput,
                               SaveVersionOutput)
from src.store.storekeeper import StoreKeeper

RAW_ROOT: str = "data/raw/vllm-0.10.1"
MODEL_NAME: str = "all-MiniLM-L6-v2"
DIMENSION: int = 384

README_PATH: str = RAW_ROOT + "/README.md"
ARG_UTILS_PATH: str = RAW_ROOT + "/vllm/engine/arg_utils.py"
REQUIREMENTS_PATH: str = RAW_ROOT + "/requirements/common.txt"
EMPTY_INIT_PATH: str = RAW_ROOT + "/vllm/__init__.py"

README_TEXT: str = (
    "# vLLM\n\n"
    "Easy, fast, and cheap LLM serving for everyone \U0001f680\n\n"
    "## Getting Started\n\n"
    "Install vLLM with `pip install vllm` \u2014 see the docs.\n"
    "vLLM is fast with: PagedAttention, continuous batching, "
    "CUDA/HIP graph and quantizations (GPTQ, AWQ, INT4, INT8, FP8).\n"
)
ARG_UTILS_TEXT: str = (
    "import argparse\n"
    "import json\n\n\n"
    "def parse_block_size(value: str) -> int:\n"
    '    """Parse the --block-size flag."""\n'
    "    if not value.isdigit():\n"
    "        raise ValueError(f\"invalid block size: {value!r}\\n\")\n"
    "    return int(value)\n\n\n"
    "class EngineArgs:\n"
    "    model: str = 'facebook/opt-125m'\n"
    "    tokenizer_mode: str = \"auto\"\n"
    "    path_hint: str = 'C:\\\\models\\\\qwen'\n"
)
REQUIREMENTS_TEXT: str = (
    "regex # Replace re for higher-performance regex matching\n"
    "cachetools\npsutil\nsentencepiece  # Required for LLaMA tokenizer.\n"
    "numpy\nrequests >= 2.26.0\ntqdm\n"
)

ChunkIndex = Dict[str, Tuple[str, List["Chunk"]]]
VectorIndex = Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]


def file_hash(content: str) -> str:
    """Return the sha256 of a file content, as the indexer stores it."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def base_corpus() -> Dict[str, str]:
    """Return four files of the vLLM corpus, one of them empty."""
    return {
        README_PATH: README_TEXT,
        ARG_UTILS_PATH: ARG_UTILS_TEXT,
        REQUIREMENTS_PATH: REQUIREMENTS_TEXT,
        EMPTY_INIT_PATH: "",
    }


def header_for(path: str) -> Optional[str]:
    """Return the header a chunker would keep for a file, if any."""
    if path.endswith(".md"):
        return "# vLLM\n## Getting Started"
    return None


def chunk_file(path: str, content: str,
               max_chunk_size: int) -> List["Chunk"]:
    """Cut one file into consecutive chunks of at most max_chunk_size."""
    chunks: List["Chunk"] = []
    first: int = 0
    while first < len(content):
        last: int = min(first + max_chunk_size, len(content))
        source: "MinimalSource" = MinimalSource(
            file_path=path,
            first_character_index=first,
            last_character_index=last,
        )
        chunks.append(
            Chunk(
                id=f"{path}:{first}-{last}",
                text=content[first:last],
                source=source,
                max_chunk_size=max_chunk_size,
                header=header_for(path),
            )
        )
        first = last
    return chunks


def build_chunks(corpus: Dict[str, str], max_chunk_size: int) -> ChunkIndex:
    """Build ChunkingOutput.new_index for a corpus: {path: (hash, chunks)}."""
    index: ChunkIndex = {}
    path: str
    content: str
    for path, content in corpus.items():
        index[path] = (file_hash(content),
                       chunk_file(path, content, max_chunk_size))
    return index


def build_bm25(chunks: ChunkIndex) -> "Bm25DataMinerOutput":
    """Build the BM25 data of the chunks, shaped as the BM25 data miner.

    tf is word -> {chunk id: count}, lengths is chunk id -> tokens, idf
    is word -> float, avgdl the mean length and keywords a frozenset.
    """
    tf: Dict[str, Dict[str, int]] = {}
    lengths: Dict[str, int] = {}
    _hash: str
    file_chunks: List["Chunk"]
    for _hash, file_chunks in chunks.values():
        chunk: "Chunk"
        for chunk in file_chunks:
            words: List[str] = re.findall(r"[a-z0-9]+", chunk.text.lower())
            lengths[chunk.id] = len(words)
            word: str
            for word in words:
                counts: Dict[str, int] = tf.setdefault(word, {})
                counts[chunk.id] = counts.get(chunk.id, 0) + 1
    total: int = len(lengths)
    idf: Dict[str, float] = {}
    for word in tf:
        present: int = len(tf[word])
        idf[word] = math.log(1.0 + (total - present + 0.5) / (present + 0.5))
    avgdl: float = sum(lengths.values()) / total if total else 0.0
    return Bm25DataMinerOutput(
        tf=tf,
        idf=idf,
        lengths=lengths,
        avgdl=avgdl,
        keywords=frozenset({"qwen", "minilm", "loras"}),
    )


def build_vectors(chunks: ChunkIndex, rows: int = 1) -> VectorIndex:
    """Build EmbedIndexOutput.vectors: one (rows, 384) matrix per chunk."""
    vectors: VectorIndex = {}
    seed: int = 0
    path: str
    file_sha: str
    file_chunks: List["Chunk"]
    for path, (file_sha, file_chunks) in chunks.items():
        matrices: Dict[str, NDArray[np.float32]] = {}
        chunk: "Chunk"
        for chunk in file_chunks:
            seed += 1
            base: NDArray[np.float32] = np.arange(
                rows * DIMENSION, dtype=np.float32).reshape(rows, DIMENSION)
            matrices[chunk.id] = (base / np.float32(seed * 1000)).astype(
                np.float32)
        vectors[path] = (file_sha, matrices)
    return vectors


def settings(max_chunk_size: int,
             model: Optional[str] = MODEL_NAME) -> "IndexSettings":
    """Return the IndexSettings of a version."""
    return IndexSettings(max_chunk_size=max_chunk_size, embedding_model=model)


def save(store: "StoreKeeper", processed_dir: Path, chunks: ChunkIndex,
         index_settings: "IndexSettings") -> "SaveVersionOutput":
    """Save a version through StoreKeeper.save_version."""
    return store.save_version(
        SaveVersionInput(
            processed_dir=str(processed_dir),
            chunks=chunks,
            bm25=build_bm25(chunks),
            settings=index_settings,
        )
    )


def load(store: "StoreKeeper", processed_dir: Path) -> "LoadVersionOutput":
    """Load the active version through StoreKeeper.load_version."""
    return store.load_version(
        LoadVersionInput(processed_dir=str(processed_dir)))


def active(store: "StoreKeeper", processed_dir: Path) -> Optional[str]:
    """Return the active version name through StoreKeeper.active_version."""
    output: "ActiveVersionOutput" = store.active_version(
        ActiveVersionInput(processed_dir=str(processed_dir))
    )
    return output.version


def add(store: "StoreKeeper", processed_dir: Path, version: str,
        vectors: VectorIndex) -> "AddVectorsOutput":
    """Add vectors to a version through StoreKeeper.add_vectors."""
    return store.add_vectors(
        AddVectorsInput(processed_dir=str(processed_dir), version=version,
                        vectors=vectors)
    )


def snapshot(folder: Path) -> Dict[str, Tuple[bytes, int]]:
    """Map every file under folder to its content and modification time."""
    state: Dict[str, Tuple[bytes, int]] = {}
    root: str
    files: List[str]
    for root, _dirs, files in os.walk(folder):
        name: str
        for name in files:
            full: Path = Path(root) / name
            state[str(full.relative_to(folder))] = (
                full.read_bytes(), full.stat().st_mtime_ns)
    return state


def folders(processed_dir: Path) -> List[str]:
    """Return the sorted names of the folders inside the processed folder."""
    return sorted(entry.name for entry in processed_dir.iterdir()
                  if entry.is_dir())


def vectors_equal(left: VectorIndex, right: VectorIndex) -> bool:
    """Compare two vector indexes path by path and matrix by matrix."""
    if left.keys() != right.keys():
        return False
    path: str
    for path in left:
        if left[path][0] != right[path][0]:
            return False
        if left[path][1].keys() != right[path][1].keys():
            return False
        chunk_id: str
        for chunk_id in left[path][1]:
            matrix: NDArray[np.float32] = right[path][1][chunk_id]
            if matrix.dtype != np.float32:
                return False
            if not np.array_equal(left[path][1][chunk_id], matrix):
                return False
    return True


def drop_one_bm25_length(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make json.dump write the BM25 data with one chunk id missing.

    The written bm25.json then differs from what was given, so the
    verification of v_writing must fail.
    """
    real_dump: Callable[..., None] = json.dump

    def dump(obj: Any, fp: Any, *args: Any, **kwargs: Any) -> None:
        """Remove the first chunk id from lengths before writing."""
        if isinstance(obj, dict) and isinstance(obj.get("lengths"), dict):
            lengths: Dict[str, Any] = dict(obj["lengths"])
            if lengths:
                lengths.pop(sorted(lengths)[0])
            obj = dict(obj)
            obj["lengths"] = lengths
        real_dump(obj, fp, *args, **kwargs)

    monkeypatch.setattr(json, "dump", dump)


def raise_on_dump(monkeypatch: pytest.MonkeyPatch,
                  error: BaseException) -> None:
    """Make every json.dump raise error (Ctrl+C or a full disk)."""

    def dump(obj: Any, fp: Any, *args: Any, **kwargs: Any) -> None:
        """Fail as the write is interrupted."""
        raise error

    monkeypatch.setattr(json, "dump", dump)


def raise_on_rename_of_writing(monkeypatch: pytest.MonkeyPatch,
                               error: BaseException) -> None:
    """Make the rename of v_writing to its final name raise error."""
    real_rename: Callable[..., None] = os.rename

    def rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        """Fail only when v_writing is renamed."""
        if os.path.basename(os.fsdecode(src)) == "v_writing":
            raise error
        real_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "rename", rename)


def raise_on_replace_to(monkeypatch: pytest.MonkeyPatch, target: str,
                        error: BaseException) -> None:
    """Make os.replace raise error when it moves a file onto target."""
    real_replace: Callable[..., None] = os.replace

    def replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        """Fail only when the destination is the given file name."""
        if os.path.basename(os.fsdecode(dst)) == target:
            raise error
        real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
