"""Python chunking of block 3 (acceptance MUST 3).

The project imports (ChunkerMachine, ChunkTextInput, Chunk) are added by
the work agent.
"""

import textwrap
from typing import Callable, List, Optional, TypeAlias

import pytest

from src.indexing.chunking.registry import ChunkerMachine
from src.shared.models import Chunk, ChunkTextInput

ContractCheck: TypeAlias = Callable[[ChunkTextInput, List[Chunk]], None]

PY_PATH: str = "data/raw/vllm-0.10.1/vllm/worker/worker.py"
WORKER_MODULE: str = '''import torch
from vllm.config import ModelConfig


def get_dtype(config: ModelConfig) -> torch.dtype:
    return config.dtype


class Worker:
    """Runs one model shard."""

    def __init__(self, rank: int) -> None:
        self.rank = rank

    @torch.inference_mode()
    def execute_model(self) -> None:
        pass


if __name__ == "__main__":
    Worker(0)
'''
LOAD_DEF: str = "def load_weights(path: str) -> dict:"
LOAD_FIRST: str = "    weights = {}"
LOAD_FOR: str = (
    '    for name in ("q_proj", "k_proj"):\n'
    "        weights[name] = path"
)
LOAD_RETURN: str = "    return weights"
LOAD_WEIGHTS: str = "\n".join([LOAD_DEF, LOAD_FIRST, LOAD_FOR, LOAD_RETURN])
PICK_BACKEND: str = '''def pick_backend(use_flash: bool) -> str:
    if use_flash:
        backend = "FLASH_ATTN"
        logger.info("flash attention selected")
    else:
        backend = "XFORMERS"
        logger.info("xformers selected")
    return backend'''


def py_input(text: str, size: int) -> ChunkTextInput:
    """Build a .py input.

    Args:
        text: The file text.
        size: The max_chunk_size.

    Returns:
        The validated input.
    """
    return ChunkTextInput(text=text, file_path=PY_PATH, max_chunk_size=size)


def test_module_pieces_are_one_chunk_each(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 3.1 to 3.3: functions, methods and code apart."""
    data: ChunkTextInput = py_input(WORKER_MODULE, 2000)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [c.text.strip() for c in chunks] == [
        "import torch\nfrom vllm.config import ModelConfig",
        "def get_dtype(config: ModelConfig) -> torch.dtype:\n"
        "    return config.dtype",
        'class Worker:\n    """Runs one model shard."""',
        "def __init__(self, rank: int) -> None:\n"
        "        self.rank = rank",
        "@torch.inference_mode()\n"
        "    def execute_model(self) -> None:\n"
        "        pass",
        'if __name__ == "__main__":\n    Worker(0)',
    ]
    assert_full_contract(data, chunks)


def test_module_headers_name_only_the_class(machine: ChunkerMachine) -> None:
    """acceptance MUST 3.8: class pieces and methods, never outside code."""
    chunks: List[Chunk] = machine.chunk_text(py_input(WORKER_MODULE, 2000))
    expected: List[Optional[str]] = [
        None,
        None,
        "belongs to: class Worker",
        "belongs to: class Worker",
        "belongs to: class Worker",
        None,
    ]
    assert [c.header for c in chunks] == expected


def test_inner_function_stays_with_outer_one(machine: ChunkerMachine) -> None:
    """acceptance MUST 3.1: a closure is not a piece of its own."""
    text: str = (
        "def make_hook(name: str):\n"
        "    def hook(module, inputs):\n"
        "        return name\n"
        "    return hook\n"
    )
    chunks: List[Chunk] = machine.chunk_text(py_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [text.strip()]
    assert chunks[0].header is None


def test_two_classes_are_never_mixed(machine: ChunkerMachine) -> None:
    """acceptance MUST 3.2: consecutive small classes stay apart."""
    text: str = (
        "class CacheConfig:\n"
        "    block_size = 16\n"
        "\n"
        "\n"
        "class ParallelConfig:\n"
        "    world_size = 1\n"
    )
    chunks: List[Chunk] = machine.chunk_text(py_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [
        "class CacheConfig:\n    block_size = 16",
        "class ParallelConfig:\n    world_size = 1",
    ]


def test_class_code_is_never_mixed_with_outside_code(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 3.2: class attributes and module code stay apart."""
    text: str = (
        "class CacheConfig:\n"
        "    block_size = 16\n"
        "DEFAULT_BLOCK_SIZE = CacheConfig.block_size\n"
    )
    chunks: List[Chunk] = machine.chunk_text(py_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [
        "class CacheConfig:\n    block_size = 16",
        "DEFAULT_BLOCK_SIZE = CacheConfig.block_size",
    ]


def test_nested_class_method_header_lists_both_classes(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 3.8: nested classes, from outer to inner."""
    text: str = (
        "class SamplingParams:\n"
        "    class Config:\n"
        "        frozen = True\n"
        "\n"
        "        def describe(self) -> str:\n"
        '            return "frozen"\n'
    )
    chunks: List[Chunk] = machine.chunk_text(py_input(text, 2000))
    method: List[Chunk] = [c for c in chunks if "def describe" in c.text]
    assert len(method) == 1
    assert "frozen = True" not in method[0].text
    assert method[0].header == (
        "belongs to: class SamplingParams, class Config"
    )


def test_async_method_is_its_own_piece(machine: ChunkerMachine) -> None:
    """acceptance MUST 3.1: an async def is a method like any other."""
    text: str = (
        "class AsyncLLMEngine:\n"
        '    """Async wrapper of the engine."""\n'
        "\n"
        "    async def generate(self, prompt: str) -> str:\n"
        "        return prompt\n"
    )
    chunks: List[Chunk] = machine.chunk_text(py_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [
        'class AsyncLLMEngine:\n    """Async wrapper of the engine."""',
        "async def generate(self, prompt: str) -> str:\n"
        "        return prompt",
    ]
    assert chunks[1].header == "belongs to: class AsyncLLMEngine"


def test_decorated_class_keeps_its_decorator(machine: ChunkerMachine) -> None:
    """acceptance MUST 3.4 and 3.8: @dataclass goes with its class."""
    text: str = (
        "@dataclass\n"
        "class EngineArgs:\n"
        '    model: str = "facebook/opt-125m"\n'
    )
    chunks: List[Chunk] = machine.chunk_text(py_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [text.strip()]
    assert chunks[0].header == "belongs to: class EngineArgs"


def test_function_of_exactly_max_size_is_one_chunk(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 3.3: the limit itself still fits."""
    text: str = "def get_rank() -> int:\n    rank = 0\n    return rank"
    chunks: List[Chunk] = machine.chunk_text(py_input(text, len(text)))
    assert [c.text for c in chunks] == [text]
    assert chunks[0].header is None


def test_function_one_above_max_is_split_by_statement(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 3.4 and 3.8: one char over, def with first line."""
    text: str = "def get_rank() -> int:\n    rank = 0\n    return rank"
    chunks: List[Chunk] = machine.chunk_text(py_input(text, len(text) - 1))
    assert [c.text.strip() for c in chunks] == [
        "def get_rank() -> int:\n    rank = 0",
        "return rank",
    ]
    assert [c.header for c in chunks] == [
        "belongs to: function get_rank",
        "belongs to: function get_rank",
    ]


def test_big_function_gives_one_chunk_per_statement(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 3.4: statements never joined, loop kept whole."""
    size: int = max(len(LOAD_DEF) + 1 + len(LOAD_FIRST), len(LOAD_FOR)) + 2
    assert len(LOAD_WEIGHTS) > size
    data: ChunkTextInput = py_input(LOAD_WEIGHTS, size)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [c.text.strip() for c in chunks] == [
        LOAD_DEF + "\n" + LOAD_FIRST,
        LOAD_FOR.strip(),
        LOAD_RETURN.strip(),
    ]
    assert all(
        c.header == "belongs to: function load_weights" for c in chunks
    )
    assert_full_contract(data, chunks)


def test_split_method_header_names_class_and_function(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 3.8: each part of a split method, class first."""
    text: str = "class ModelLoader:\n" + textwrap.indent(LOAD_WEIGHTS, "    ")
    size: int = (
        max(len(LOAD_DEF) + 1 + len(LOAD_FIRST), len(LOAD_FOR)) + 2 + 8
    )
    data: ChunkTextInput = py_input(text, size)
    chunks: List[Chunk] = machine.chunk_text(data)
    parts: List[Chunk] = [
        c for c in chunks if "class ModelLoader" not in c.text
    ]
    assert len(parts) == 3
    assert all(
        c.header == "belongs to: class ModelLoader, function load_weights"
        for c in parts
    )
    assert_full_contract(data, chunks)


def test_if_else_is_cut_with_else_on_its_branch(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 3.5: else goes with the part that follows it."""
    data: ChunkTextInput = py_input(PICK_BACKEND, 95)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [c.text.strip() for c in chunks] == [
        "def pick_backend(use_flash: bool) -> str:\n"
        "    if use_flash:\n"
        '        backend = "FLASH_ATTN"',
        'logger.info("flash attention selected")',
        'else:\n        backend = "XFORMERS"',
        'logger.info("xformers selected")',
        "return backend",
    ]
    assert_full_contract(data, chunks)


def test_except_goes_with_the_part_that_follows_it(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 3.5: except lines never stand alone."""
    text: str = (
        "try:\n"
        "    import flash_attn\n"
        '    logger.info("flash-attn found, using it")\n'
        "except ImportError:\n"
        "    flash_attn = None\n"
        '    logger.warning("flash-attn missing, falling back")\n'
    )
    data: ChunkTextInput = py_input(text, 60)
    chunks: List[Chunk] = machine.chunk_text(data)
    texts: List[str] = [c.text.strip() for c in chunks]
    assert "except ImportError:\n    flash_attn = None" in texts
    assert "except ImportError:" not in texts
    assert_full_contract(data, chunks)


def test_long_statement_without_inner_is_cut_between_lines(
    machine: ChunkerMachine,
    assert_full_contract: ContractCheck,
    assert_line_cuts: ContractCheck,
) -> None:
    """acceptance MUST 3.6: a long list literal, line by line."""
    text: str = (
        "SUPPORTED_ARCHS = [\n"
        '    "LlamaForCausalLM",\n'
        '    "MistralForCausalLM",\n'
        '    "Qwen2ForCausalLM",\n'
        '    "Qwen3ForCausalLM",\n'
        "]\n"
    )
    data: ChunkTextInput = py_input(text, 45)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) > 1
    assert_line_cuts(data, chunks)
    assert_full_contract(data, chunks)


def test_line_bigger_than_max_is_cut_exactly(machine: ChunkerMachine) -> None:
    """acceptance MUST 3.6: a hash constant over max is cut at max."""
    text: str = (
        'VLLM_SHA256="9f86d081884c7d659a2feaa0c55ad015'
        'a3bf4f1b2b0b822cd15d6c15b0f00a08"'
    )
    chunks: List[Chunk] = machine.chunk_text(py_input(text, 16))
    assert [len(c.text) for c in chunks] == [16, 16, 16, 16, len(text) - 64]


@pytest.mark.parametrize(
    "text",
    [
        "def broken(:\n    pass\n",
        'print "hello from python 2"\n',
        "import os\x00\nimport sys\n",
        "def f():\n\tif True:\n        return 1\n",
        "class Worker:\n    def run(self):\n",
        'DOC = """never closed\nmore text\n',
    ],
)
def test_unreadable_python_never_raises(
    machine: ChunkerMachine, assert_full_contract: ContractCheck, text: str
) -> None:
    """acceptance MUST 3.7 and MUST NOT 2: any read failure, no error."""
    data: ChunkTextInput = py_input(text, 12)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert chunks != []
    assert_full_contract(data, chunks)


def test_unreadable_python_is_cut_between_lines(
    machine: ChunkerMachine, assert_line_cuts: ContractCheck
) -> None:
    """acceptance MUST 3.7: a syntax error falls back to line cuts."""
    data: ChunkTextInput = py_input("def broken(:\n    pass\nx = 1\n", 12)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) > 1
    assert_line_cuts(data, chunks)


def test_comments_are_never_lost(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 2.4: comments outside the AST are still chunked."""
    text: str = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# SPDX-FileCopyrightText: Copyright contributors to the vLLM\n"
        "\n"
        "import torch\n"
        "\n"
        "\n"
        "class Sampler:\n"
        "    # Greedy when temperature is zero.\n"
        "    def sample(self) -> None:\n"
        "        pass\n"
        "\n"
        "    # TODO: add top-k\n"
        "# end of file\n"
    )
    data: ChunkTextInput = py_input(text, 2000)
    assert_full_contract(data, machine.chunk_text(data))


def test_crlf_module_keeps_exact_slices(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 2.1: \\r\\n line breaks in a .py are unchanged."""
    text: str = (
        "import os\r\n"
        "\r\n"
        "\r\n"
        "def get_device() -> str:\r\n"
        '    return os.environ.get("VLLM_DEVICE", "cuda")\r\n'
    )
    data: ChunkTextInput = py_input(text, 2000)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) == 2
    assert "\r\n" in chunks[1].text
    assert_full_contract(data, chunks)


def test_module_docstring_only_is_one_chunk(machine: ChunkerMachine) -> None:
    """acceptance MUST 3.2: a module of only a docstring is outside code."""
    text: str = '"""Utilities for the vLLM worker."""\n'
    chunks: List[Chunk] = machine.chunk_text(py_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [text.strip()]
    assert chunks[0].header is None


def test_size_one_module_puts_each_character_alone(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 2.2 and 3.6: the minimum size on real code."""
    data: ChunkTextInput = py_input(WORKER_MODULE, 1)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) == len("".join(WORKER_MODULE.split()))
    assert_full_contract(data, chunks)


def test_big_module_at_max_size(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """prohibitions 2 and descriptions 1: a large vLLM-like module."""
    functions: List[str] = [
        f"def kernel_{index}(x: int) -> int:\n    return x + {index}\n"
        for index in range(400)
    ]
    text: str = "\n\n".join(functions)
    data: ChunkTextInput = py_input(text, 2000)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) == 400
    assert_full_contract(data, chunks)
