"""Helpers shared by the tests of block 8 index builder.

Project imports (IndexInput, StoreKeeper, LoadVersionInput,
LoadVersionOutput, VersionData, Chunk, BACKGROUND_PID_FILE and
BACKGROUND_MODULE) are added by the work agent.
"""
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from numpy.typing import NDArray

from src.shared.defaults import (
    BACKGROUND_MODULE,
    BACKGROUND_PID_FILE,
)
from src.shared.models import (
    Chunk,
    IndexInput,
    LoadVersionInput,
    LoadVersionOutput,
    VersionData,
)
from src.store.storekeeper import (
    StoreKeeper,
)

FULL_SIZE: int = 2000
BACKGROUND_TIMEOUT: float = 600.0
STOP_TIMEOUT: float = 30.0
POLL_SECONDS: float = 0.2
VERSION_PATTERN: str = r"v(\d+)_(\d+)"
CORPUS_ROOT: str = "vllm-0.10.1"
SPDX_HEADER: str = (
    "# SPDX-License-Identifier: Apache-2.0\n"
    "# SPDX-FileCopyrightText: Copyright contributors to the vLLM project\n"
)
ENGINE_PY: str = SPDX_HEADER + '''"""Main engine of vLLM."""


class LLMEngine:
    """An LLM engine that receives requests and generates texts."""

    def __init__(self, model: str, max_num_seqs: int = 256) -> None:
        """Keep the model name and the limit of sequences per step."""
        self.model = model
        self.max_num_seqs = max_num_seqs

    def step(self) -> list:
        """Perform one decoding iteration and return its outputs."""
        return []
'''
QUICKSTART_MD: str = """# Quickstart

This guide will help you quickly get started with vLLM to perform
offline batched inference and online serving.

## Offline Batched Inference

Use the `LLM` class to run offline inference on a list of prompts
with the default sampling parameters.

## OpenAI-Compatible Server

Run `vllm serve Qwen/Qwen3-0.6B` to start a server that implements
the OpenAI API protocol on port 8000.
"""
REQUIREMENTS_TXT: str = """regex
cachetools
psutil
sentencepiece
numpy
requests >= 2.26.0
tqdm
"""
PR_TEMPLATE_MD: str = """## Purpose

Describe the change and the issue it fixes.

## Test Plan

List the commands used to test the change.
"""
CORPUS: Dict[str, str] = {
    "vllm/engine/llm_engine.py": ENGINE_PY,
    "docs/getting_started/quickstart.md": QUICKSTART_MD,
    "requirements/common.txt": REQUIREMENTS_TXT,
    ".github/PULL_REQUEST_TEMPLATE.md": PR_TEMPLATE_MD,
}
CORPUS_NAMES: Set[str] = {
    "llm_engine.py",
    "quickstart.md",
    "common.txt",
    "PULL_REQUEST_TEMPLATE.md",
}
CHANGED_LINE: str = "transformers >= 4.55.0\n"


@dataclass
class Workspace:
    """Raw, processed and log folders of one indexed project."""

    raw: Path
    processed: Path
    log: Path

    def path(self, relative: str) -> Path:
        """Return the path of a corpus file inside the raw folder."""
        return self.raw / CORPUS_ROOT / relative

    def write(self, relative: str, text: str) -> Path:
        """Write a UTF-8 corpus file, creating its folders."""
        target: Path = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return target

    def write_bytes(self, relative: str, content: bytes) -> Path:
        """Write a corpus file with raw bytes, creating its folders."""
        target: Path = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return target

    def write_corpus(self) -> List[Path]:
        """Write the four non-empty files of the small vLLM corpus."""
        written: List[Path] = []
        relative: str
        text: str
        for relative, text in CORPUS.items():
            written.append(self.write(relative, text))
        return written

    def change_requirements(self) -> Path:
        """Append one requirement to requirements/common.txt."""
        target: Path = self.path("requirements/common.txt")
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(CHANGED_LINE)
        return target

    def index_input(
        self,
        max_chunk_size: int = FULL_SIZE,
        raw_dir: Optional[str] = None,
    ) -> "IndexInput":
        """Build the IndexInput the CLI would give for this project."""
        return IndexInput(
            raw_dir=str(self.raw) if raw_dir is None else raw_dir,
            max_chunk_size=max_chunk_size,
            processed_dir=str(self.processed),
            log_dir=str(self.log),
        )


def make_workspace(root: Path) -> Workspace:
    """Create the raw folder of a project under root."""
    space: Workspace = Workspace(
        raw=root / "data" / "raw",
        processed=root / "data" / "processed",
        log=root / "logs",
    )
    space.raw.mkdir(parents=True)
    return space


def read_pid(processed: Path) -> Optional[int]:
    """Return the pid named by EMBEDDING.pid, or None."""
    pid_file: Path = processed / BACKGROUND_PID_FILE
    try:
        return int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def runs_background(pid: int) -> bool:
    """Tell whether pid is a live process running the background module."""
    result: "subprocess.CompletedProcess[str]" = subprocess.run(
        ["ps", "-p", str(pid), "-o", "stat=", "-o", "command="],
        capture_output=True,
        text=True,
        check=False,
    )
    line: str = result.stdout.strip()
    if result.returncode != 0 or not line or line.startswith("Z"):
        return False
    return BACKGROUND_MODULE in line


def wait_until_stopped(pid: int, timeout: float) -> bool:
    """Wait until pid no longer runs the background module."""
    deadline: float = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not runs_background(pid):
            return True
        time.sleep(POLL_SECONDS)
    return not runs_background(pid)


def stop_background(processed: Path) -> None:
    """Kill the background process of processed, if one runs."""
    pid: Optional[int] = read_pid(processed)
    if pid is not None and runs_background(pid):
        os.kill(pid, signal.SIGKILL)
        wait_until_stopped(pid, STOP_TIMEOUT)


def wait_for_background(processed: Path) -> None:
    """Wait until the background process of processed has ended."""
    deadline: float = time.monotonic() + BACKGROUND_TIMEOUT
    while time.monotonic() < deadline:
        pid: Optional[int] = read_pid(processed)
        if pid is None or not runs_background(pid):
            return
        time.sleep(POLL_SECONDS)
    raise AssertionError("the background process did not end in time")


def unlock_tree(root: Path) -> None:
    """Give back the permissions removed by a test so tmp can be cleaned."""
    folder: str
    dirs: List[str]
    name: str
    for folder, dirs, _files in os.walk(root):
        for name in dirs:
            os.chmod(os.path.join(folder, name), 0o755)


def snapshot(folder: Path) -> Dict[str, bytes]:
    """Return every file of folder with its bytes."""
    files: Dict[str, bytes] = {}
    path: Path
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            files[str(path.relative_to(folder))] = path.read_bytes()
    return files


def listing(folder: Path) -> Set[Tuple[str, int]]:
    """Return every entry of folder with its modification time."""
    if not folder.exists():
        return set()
    entries: Set[Tuple[str, int]] = set()
    path: Path
    for path in folder.rglob("*"):
        entries.add((str(path), path.stat().st_mtime_ns))
    return entries


def load_active(processed: Path) -> "LoadVersionOutput":
    """Load the active version of processed with a fresh StoreKeeper."""
    return StoreKeeper().load_version(
        LoadVersionInput(processed_dir=str(processed))
    )


def loaded_data(processed: Path) -> "VersionData":
    """Return the data of the active version, failing if it is missing."""
    output: "LoadVersionOutput" = load_active(processed)
    assert output.data is not None, output.failure
    return output.data


def chunks_of(data: "VersionData") -> List["Chunk"]:
    """Return every chunk of a version."""
    chunks: List["Chunk"] = []
    file_chunks: Tuple[str, List["Chunk"]]
    for file_chunks in data.chunks.values():
        chunks.extend(file_chunks[1])
    return chunks


def chunk_ids(data: "VersionData") -> Set[str]:
    """Return the chunk ids of a version."""
    return {chunk.id for chunk in chunks_of(data)}


def vector_ids(data: "VersionData") -> Set[str]:
    """Return the chunk ids that have vectors in a version."""
    assert data.vectors is not None, "the version has no vectors"
    ids: Set[str] = set()
    entry: Tuple[str, Dict[str, NDArray[np.float32]]]
    for entry in data.vectors.values():
        ids.update(entry[1].keys())
    return ids


def names_of(paths: List[str]) -> Set[str]:
    """Return the file names of a list of paths."""
    return {os.path.basename(path) for path in paths}


def key_named(keys: List[str], name: str) -> str:
    """Return the only path of keys whose file name is name."""
    matches: List[str] = [key for key in keys if os.path.basename(key) == name]
    assert len(matches) == 1, matches
    return matches[0]
