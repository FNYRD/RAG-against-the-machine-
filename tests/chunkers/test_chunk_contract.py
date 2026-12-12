"""Contract shared by every file type of block 3.

Sources: acceptance MUST 2, MUST NOT 1 and 2, outputs
(ChunkerMachine.chunk_text), constraints 5, prohibitions 3 and 5 and
descriptions 3. The project imports (ChunkerMachine, ChunkTextInput,
Chunk) are added by the work agent.
"""

import builtins
import io
import os
import pathlib
from typing import Any, Callable, Dict, List, NoReturn, TypeAlias

import pytest

from src.indexing.chunking.registry import ChunkerMachine
from src.shared.models import Chunk, ChunkTextInput

ContractCheck: TypeAlias = Callable[[ChunkTextInput, List[Chunk]], None]

PATHS: List[str] = [
    "data/raw/vllm-0.10.1/vllm/engine/llm_engine.py",
    "data/raw/vllm-0.10.1/docs/getting_started/quickstart.md",
    "data/raw/vllm-0.10.1/requirements/common.txt",
    "data/raw/vllm-0.10.1/CMakeLists.txt",
]
SAMPLES: Dict[str, str] = {
    PATHS[0]: (
        "import torch\n\n\nclass LLMEngine:\n"
        '    """Engine that receives requests."""\n\n'
        "    def step(self) -> None:\n"
        "        for request in self.waiting:\n"
        "            self.running.append(request)\n"
    ),
    PATHS[1]: (
        "# Quickstart\n\nInstall vLLM, then run a model.\n\n"
        "```bash\npip install vllm\n```\n\n## Offline\n\nUse LLM.\n"
    ),
    PATHS[2]: "regex\ncachetools\n\nsentencepiece\nnumpy\n",
    PATHS[3]: (
        "cmake_minimum_required(VERSION 3.26)\n\n"
        'if(VLLM_GPU_LANG STREQUAL "CUDA")\n'
        "  find_package(CUDAToolkit REQUIRED)\nendif()\n"
    ),
}


def refuse_file_access(*args: Any, **kwargs: Any) -> NoReturn:
    """Stand in for every file opener and fail if it is called.

    Args:
        args: Ignored positional arguments.
        kwargs: Ignored keyword arguments.

    Raises:
        AssertionError: Always, a file was opened.
    """
    raise AssertionError("the chunker opened a file")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("text", ["", " ", "\n", "\r\n\r\n", " \t \n\t\n  "])
def test_empty_or_blank_text_gives_empty_list(
    machine: ChunkerMachine, path: str, text: str
) -> None:
    """acceptance MUST 2.5: empty or blank text, no chunk at all."""
    data: ChunkTextInput = ChunkTextInput(
        text=text, file_path=path, max_chunk_size=500
    )
    assert machine.chunk_text(data) == []


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("size", [1, 7, 40, 2000])
def test_chunks_respect_the_contract_at_every_size(
    machine: ChunkerMachine,
    assert_full_contract: ContractCheck,
    assert_md_contract: ContractCheck,
    assert_cmake_contract: ContractCheck,
    path: str,
    size: int,
) -> None:
    """acceptance MUST 2.1 to 2.5: slices, sizes, order and coverage."""
    data: ChunkTextInput = ChunkTextInput(
        text=SAMPLES[path], file_path=path, max_chunk_size=size
    )
    chunks: List[Chunk] = machine.chunk_text(data)
    assert chunks != []
    if path.endswith(".md"):
        assert_md_contract(data, chunks)
    elif path.endswith("CMakeLists.txt"):
        assert_cmake_contract(data, chunks)
    else:
        assert_full_contract(data, chunks)


@pytest.mark.parametrize("path", PATHS)
def test_header_is_str_or_none(machine: ChunkerMachine, path: str) -> None:
    """outputs: ChunkerMachine.chunk_text, header is a str or None."""
    chunks: List[Chunk] = machine.chunk_text(
        ChunkTextInput(text=SAMPLES[path], file_path=path, max_chunk_size=12)
    )
    assert all(c.header is None or isinstance(c.header, str) for c in chunks)


@pytest.mark.parametrize("path", PATHS)
def test_chunk_id_is_path_first_last(
    machine: ChunkerMachine, path: str
) -> None:
    """outputs: every chunk id is file_path:first-last of its source."""
    chunks: List[Chunk] = machine.chunk_text(
        ChunkTextInput(text=SAMPLES[path], file_path=path, max_chunk_size=12)
    )
    assert chunks != []
    chunk: Chunk
    for chunk in chunks:
        first: int = chunk.source.first_character_index
        last: int = chunk.source.last_character_index
        assert chunk.id == f"{path}:{first}-{last}"


@pytest.mark.parametrize("path", PATHS)
def test_chunks_survive_a_json_round_trip(
    machine: ChunkerMachine, path: str
) -> None:
    """constraints 5: each chunk is a valid pydantic Chunk as JSON."""
    chunks: List[Chunk] = machine.chunk_text(
        ChunkTextInput(text=SAMPLES[path], file_path=path, max_chunk_size=12)
    )
    chunk: Chunk
    for chunk in chunks:
        again: Chunk = Chunk.model_validate_json(chunk.model_dump_json())
        assert again == chunk


def test_same_input_gives_same_chunks(machine: ChunkerMachine) -> None:
    """acceptance MUST 2: chunking is deterministic."""
    data: ChunkTextInput = ChunkTextInput(
        text=SAMPLES[PATHS[1]], file_path=PATHS[1], max_chunk_size=20
    )
    first: List[Chunk] = machine.chunk_text(data)
    second: List[Chunk] = machine.chunk_text(data)
    assert first == second


def test_reused_machine_keeps_no_state_between_files(
    machine: ChunkerMachine,
) -> None:
    """outputs: ChunkerMachine, calls in any order give the same chunks."""
    inputs: List[ChunkTextInput] = [
        ChunkTextInput(text=SAMPLES[path], file_path=path, max_chunk_size=size)
        for path in PATHS
        for size in (2000, 15)
    ]
    forward: List[List[Chunk]] = [machine.chunk_text(d) for d in inputs]
    backward: List[List[Chunk]] = [
        machine.chunk_text(d) for d in reversed(inputs)
    ]
    fresh: List[List[Chunk]] = [
        ChunkerMachine().chunk_text(d) for d in inputs
    ]
    assert forward == list(reversed(backward))
    assert forward == fresh


def test_chunks_never_open_any_file(
    machine: ChunkerMachine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """acceptance MUST NOT 1 and prohibitions 3: only the received text."""
    inputs: List[ChunkTextInput] = [
        ChunkTextInput(
            text=SAMPLES[path],
            file_path="/nonexistent/" + path,
            max_chunk_size=30,
        )
        for path in PATHS
    ]
    monkeypatch.setattr(builtins, "open", refuse_file_access)
    monkeypatch.setattr(io, "open", refuse_file_access)
    monkeypatch.setattr(os, "open", refuse_file_access)
    monkeypatch.setattr(pathlib.Path, "open", refuse_file_access)
    monkeypatch.setattr(pathlib.Path, "read_text", refuse_file_access)
    monkeypatch.setattr(pathlib.Path, "read_bytes", refuse_file_access)
    data: ChunkTextInput
    for data in inputs:
        assert machine.chunk_text(data) != []


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize(
    "text",
    [
        "﻿import torch\n",
        "\x00\x01\x02 binary garbage \xff\xfe\n",
        "!!!\n???\n```\n#\n",
        "))))]]]]}}}}\n" * 50,
        "café 你好 \U0001f680 rocket\n\n line par",
        "\t\t\tdeep tab\n" + " " * 1500 + "x\n",
        "x" * 4500,
    ],
)
def test_strange_content_never_raises(
    machine: ChunkerMachine, path: str, text: str
) -> None:
    """acceptance MUST NOT 2, prohibitions 5 and descriptions 3."""
    data: ChunkTextInput = ChunkTextInput(
        text=text, file_path=path, max_chunk_size=13
    )
    chunks: List[Chunk] = machine.chunk_text(data)
    chunk: Chunk
    for chunk in chunks:
        first: int = chunk.source.first_character_index
        last: int = chunk.source.last_character_index
        assert chunk.text == text[first:last]
        assert 1 <= len(chunk.text) <= 13
