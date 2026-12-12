"""CMakeLists.txt chunking of block 3 (acceptance MUST 5.1 to 5.3).

The project imports (ChunkerMachine, ChunkTextInput, Chunk) are added by
the work agent.
"""

from typing import Callable, List, Set, TypeAlias

import pytest

from src.indexing.chunking.registry import ChunkerMachine
from src.shared.models import Chunk, ChunkTextInput

ContractCheck: TypeAlias = Callable[[ChunkTextInput, List[Chunk]], None]
LeftOut: TypeAlias = Callable[[ChunkTextInput, List[Chunk]], Set[str]]

CMAKE_PATH: str = "data/raw/vllm-0.10.1/CMakeLists.txt"
IF_LINE: str = 'if(VLLM_GPU_LANG STREQUAL "CUDA")'
ELSEIF_LINE: str = 'elseif(VLLM_GPU_LANG STREQUAL "HIP")'
CUDA_SET: str = '  set(VLLM_EXT_SRC "csrc/attention/paged_attention_v1.cu")'
HIP_SET: str = '  set(VLLM_EXT_SRC "csrc/rocm/attention/paged_attn_v1.cu")'
CPU_SET: str = '  set(VLLM_EXT_SRC "csrc/cpu/attention/paged_attn_v1.cpp")'
BRANCHES: str = "\n".join(
    [IF_LINE, CUDA_SET, ELSEIF_LINE, HIP_SET, "else()", CPU_SET, "endif()"]
) + "\n"
NESTED: str = (
    "foreach(KERNEL_SRC ${VLLM_EXT_SRC})\n"
    '  if(KERNEL_SRC MATCHES "marlin")\n'
    "    list(APPEND MARLIN_SRCS ${KERNEL_SRC})\n"
    "\n"
    '    message(STATUS "Adding Marlin kernel ${KERNEL_SRC}")\n'
    "  endif()\n"
    "endforeach()\n"
)
MARLIN_BLOCK: str = (
    'if(VLLM_GPU_LANG STREQUAL "CUDA")\n'
    '  list(APPEND VLLM_EXT_SRC "csrc/quantization/marlin.cu")\n'
    "endif()"
)
MARLIN_FILE: str = (
    'set(VLLM_EXT_SRC "csrc/cache_kernels.cu")\n'
    "\n"
    "# Marlin kernels only build for CUDA\n"
    + MARLIN_BLOCK
    + "\n"
)


def cmake_input(text: str, size: int) -> ChunkTextInput:
    """Build a CMakeLists.txt input.

    Args:
        text: The file text.
        size: The max_chunk_size.

    Returns:
        The validated input.
    """
    return ChunkTextInput(text=text, file_path=CMAKE_PATH, max_chunk_size=size)


def branch_size() -> int:
    """Size where each branch body fits alone but not with its line.

    Returns:
        The max_chunk_size for BRANCHES.
    """
    size: int = max(len(CUDA_SET), len(HIP_SET), len(CPU_SET)) + 2
    shortest: int = min(len(CUDA_SET), len(HIP_SET), len(CPU_SET))
    assert shortest + len("else()") + 1 > size
    return size


def chunk_with(chunks: List[Chunk], fragment: str) -> Chunk:
    """Return the only chunk whose text holds the fragment.

    Args:
        chunks: The chunks of a file.
        fragment: A piece of text expected in exactly one chunk.

    Returns:
        The chunk that holds the fragment.
    """
    found: List[Chunk] = [c for c in chunks if fragment in c.text]
    assert len(found) == 1
    return found[0]


def test_block_and_lines_outside_are_separate_pieces(
    machine: ChunkerMachine, assert_cmake_contract: ContractCheck
) -> None:
    """acceptance MUST 5.1: a block never shares a chunk with lines out."""
    text: str = (
        "cmake_minimum_required(VERSION 3.26)\n"
        "project(vllm_extensions LANGUAGES CXX)\n"
        'if(VLLM_TARGET_DEVICE STREQUAL "cuda")\n'
        "  find_package(CUDAToolkit REQUIRED)\n"
        "endif()\n"
        'set(VLLM_PYTHON_PATH "${CMAKE_SOURCE_DIR}")\n'
    )
    data: ChunkTextInput = cmake_input(text, 2000)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [c.text.strip() for c in chunks] == [
        "cmake_minimum_required(VERSION 3.26)\n"
        "project(vllm_extensions LANGUAGES CXX)",
        'if(VLLM_TARGET_DEVICE STREQUAL "cuda")\n'
        "  find_package(CUDAToolkit REQUIRED)\n"
        "endif()",
        'set(VLLM_PYTHON_PATH "${CMAKE_SOURCE_DIR}")',
    ]
    assert_cmake_contract(data, chunks)


def test_top_level_pieces_have_no_header(machine: ChunkerMachine) -> None:
    """acceptance MUST 5.3: nothing contains them and no comment: None."""
    text: str = (
        "project(vllm_extensions LANGUAGES CXX)\n"
        "\n"
        'if(VLLM_TARGET_DEVICE STREQUAL "cuda")\n'
        "  find_package(CUDAToolkit REQUIRED)\n"
        "endif()\n"
    )
    chunks: List[Chunk] = machine.chunk_text(cmake_input(text, 2000))
    assert [c.header for c in chunks] == [None, None]


@pytest.mark.parametrize(
    "opening, closing",
    [
        ("function(define_gpu_extension_target GPU_MOD_NAME)",
         "endfunction()"),
        ("macro(clear_cuda_arches CUDA_ARCH_FLAGS)", "endmacro()"),
        ("foreach(KERNEL_SRC ${VLLM_EXT_SRC})", "endforeach()"),
        ("while(NOT KERNELS_DONE)", "endwhile()"),
        ("block(SCOPE_FOR VARIABLES)", "endblock()"),
    ],
)
def test_every_block_pair_is_one_piece(
    machine: ChunkerMachine, opening: str, closing: str
) -> None:
    """acceptance MUST 5.1: each pair, blank lines inside, stays whole."""
    block: str = (
        opening + "\n"
        '  message(STATUS "Configuring kernels")\n'
        "\n"
        '  list(APPEND VLLM_EXT_SRC "csrc/cache_kernels.cu")\n'
        + closing
    )
    text: str = block + "\nadd_subdirectory(csrc)\n"
    chunks: List[Chunk] = machine.chunk_text(cmake_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [
        block, "add_subdirectory(csrc)"
    ]


def test_opening_else_and_elseif_go_with_following_part(
    machine: ChunkerMachine, assert_cmake_contract: ContractCheck
) -> None:
    """acceptance MUST 5.2: branch lines join the part after them."""
    size: int = len(ELSEIF_LINE) + 1 + len(HIP_SET)
    assert len(BRANCHES) > size
    data: ChunkTextInput = cmake_input(BRANCHES, size)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [c.text.strip() for c in chunks] == [
        IF_LINE + "\n" + CUDA_SET,
        ELSEIF_LINE + "\n" + HIP_SET,
        "else()\n" + CPU_SET,
    ]
    assert_cmake_contract(data, chunks)


def test_lines_that_do_not_fit_with_their_part_go_in_no_chunk(
    machine: ChunkerMachine, left_out: LeftOut
) -> None:
    """acceptance MUST 5.2: opening, elseif, else and endif left out."""
    data: ChunkTextInput = cmake_input(BRANCHES, branch_size())
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [c.text.strip() for c in chunks] == [
        CUDA_SET.strip(), HIP_SET.strip(), CPU_SET.strip()
    ]
    assert left_out(data, chunks) == {
        IF_LINE, ELSEIF_LINE, "else()", "endif()"
    }


def test_if_branch_header_is_its_opening_line(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 5.3: the if branch carries its opening line."""
    chunks: List[Chunk] = machine.chunk_text(
        cmake_input(BRANCHES, branch_size())
    )
    chunk: Chunk = chunk_with(chunks, "paged_attention_v1.cu")
    assert chunk.header == "belongs to: " + IF_LINE


def test_elseif_branch_header_is_if_then_elseif(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 5.3: an elseif branch carries its if and elseif."""
    chunks: List[Chunk] = machine.chunk_text(
        cmake_input(BRANCHES, branch_size())
    )
    chunk: Chunk = chunk_with(chunks, "rocm")
    assert chunk.header == "belongs to: " + IF_LINE + ", " + ELSEIF_LINE


def test_else_branch_header_negates_if_and_elseif(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 5.3: else writes not if, not if(elseif cond)."""
    chunks: List[Chunk] = machine.chunk_text(
        cmake_input(BRANCHES, branch_size())
    )
    chunk: Chunk = chunk_with(chunks, "paged_attn_v1.cpp")
    assert chunk.header == (
        'belongs to: not if(VLLM_GPU_LANG STREQUAL "CUDA"), '
        'not if(VLLM_GPU_LANG STREQUAL "HIP")'
    )


def test_nested_blocks_header_goes_outer_to_inner(
    machine: ChunkerMachine, assert_cmake_contract: ContractCheck
) -> None:
    """acceptance MUST 5.2 and 5.3: foreach then if, level by level."""
    message: str = '    message(STATUS "Adding Marlin kernel ${KERNEL_SRC}")'
    data: ChunkTextInput = cmake_input(NESTED, len(message) + 2)
    chunks: List[Chunk] = machine.chunk_text(data)
    chunk: Chunk = chunk_with(chunks, "message(STATUS")
    assert chunk.header == (
        "belongs to: foreach(KERNEL_SRC ${VLLM_EXT_SRC}), "
        'if(KERNEL_SRC MATCHES "marlin")'
    )
    assert_cmake_contract(data, chunks)


def test_no_chunk_is_only_closing_lines(machine: ChunkerMachine) -> None:
    """acceptance MUST 5.2: endif() and endforeach() never alone."""
    message: str = '    message(STATUS "Adding Marlin kernel ${KERNEL_SRC}")'
    chunks: List[Chunk] = machine.chunk_text(
        cmake_input(NESTED, len(message) + 2)
    )
    closings: Set[str] = {"endif()", "endforeach()"}
    chunk: Chunk
    for chunk in chunks:
        lines: Set[str] = {
            line.strip() for line in chunk.text.splitlines() if line.strip()
        }
        assert not lines <= closings


def test_description_goes_with_its_piece_when_both_fit(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 5.3: the comment just before a block joins it."""
    chunks: List[Chunk] = machine.chunk_text(cmake_input(MARLIN_FILE, 2000))
    assert [c.text.strip() for c in chunks] == [
        'set(VLLM_EXT_SRC "csrc/cache_kernels.cu")',
        "# Marlin kernels only build for CUDA\n" + MARLIN_BLOCK,
    ]


def test_description_that_does_not_fit_is_its_own_chunk(
    machine: ChunkerMachine, assert_cmake_contract: ContractCheck
) -> None:
    """acceptance MUST 5.3: comment alone, and in the piece header."""
    data: ChunkTextInput = cmake_input(MARLIN_FILE, len(MARLIN_BLOCK) + 1)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [c.text.strip() for c in chunks] == [
        'set(VLLM_EXT_SRC "csrc/cache_kernels.cu")',
        "# Marlin kernels only build for CUDA",
        MARLIN_BLOCK,
    ]
    header: str = chunks[2].header or ""
    descriptions: List[str] = [
        line for line in header.splitlines()
        if line.startswith("description: ")
    ]
    assert len(descriptions) == 1
    assert "Marlin kernels only build for CUDA" in descriptions[0]
    assert_cmake_contract(data, chunks)


def test_description_is_in_every_chunk_of_a_cut_block(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 5.3: each part of a cut block carries the comment."""
    text: str = "# Pick the attention kernels of the device\n" + BRANCHES
    chunks: List[Chunk] = machine.chunk_text(
        cmake_input(text, branch_size())
    )
    body: str
    for body in ("paged_attention_v1.cu", "rocm", "paged_attn_v1.cpp"):
        header: str = chunk_with(chunks, body).header or ""
        assert any(
            line.startswith("description: ")
            and "Pick the attention kernels of the device" in line
            for line in header.splitlines()
        )


def test_hash_only_comment_lines_make_no_chunk(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 5.3: a comment of only # lines is not a chunk."""
    text: str = "#\n#\n\nproject(vllm_extensions LANGUAGES CXX)\n"
    chunks: List[Chunk] = machine.chunk_text(cmake_input(text, 2000))
    assert len(chunks) == 1
    assert "project(vllm_extensions LANGUAGES CXX)" in chunks[0].text


def test_cut_banner_comment_leaves_no_hash_only_chunk(
    machine: ChunkerMachine, assert_cmake_contract: ContractCheck
) -> None:
    """acceptance MUST 5.3: a banner cut by lines drops lone # lines."""
    command: str = 'set(VLLM_TARGET_DEVICE "cuda")'
    banner: str = "#\n# Target device of the build\n#"
    assert len(banner) > len(command)
    data: ChunkTextInput = cmake_input(
        banner + "\n" + command + "\n", len(command)
    )
    chunks: List[Chunk] = machine.chunk_text(data)
    assert all(c.text.strip() != "#" for c in chunks)
    assert any("# Target device of the build" in c.text for c in chunks)
    assert chunk_with(chunks, command).text.strip() == command
    assert_cmake_contract(data, chunks)


def test_command_bigger_than_max_is_cut_between_lines(
    machine: ChunkerMachine,
    assert_cmake_contract: ContractCheck,
    assert_line_cuts: ContractCheck,
) -> None:
    """acceptance MUST 5.2: a long multi-line command, line by line."""
    text: str = (
        "set(VLLM_EXT_SRC\n"
        '  "csrc/cache_kernels.cu"\n'
        '  "csrc/attention/paged_attention_v1.cu"\n'
        '  "csrc/pos_encoding_kernels.cu")\n'
    )
    data: ChunkTextInput = cmake_input(text, 45)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) > 1
    assert_line_cuts(data, chunks)
    assert_cmake_contract(data, chunks)


def test_line_bigger_than_max_is_cut_exactly(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 5.2: a single line over max is cut at max."""
    line: str = (
        'set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DENABLE_FP8 -DUSE_ROCM")'
    )
    chunks: List[Chunk] = machine.chunk_text(cmake_input(line, 16))
    full: int = len(line) // 16
    rest: int = len(line) % 16
    expected: List[int] = [16] * full + ([rest] if rest else [])
    assert [len(c.text) for c in chunks] == expected


@pytest.mark.parametrize(
    "text",
    [
        'if(VLLM_GPU_LANG STREQUAL "CUDA")\n  add_subdirectory(csrc)\n',
        "endif()\nendforeach()\nproject(vllm_extensions LANGUAGES CXX)\n",
        'if(VLLM_GPU_LANG STREQUAL "CUDA"\n  message(STATUS "open"\n',
    ],
)
def test_unbalanced_cmake_never_raises(
    machine: ChunkerMachine, assert_cmake_contract: ContractCheck, text: str
) -> None:
    """acceptance MUST NOT 2: a broken CMakeLists.txt is cut, no error."""
    data: ChunkTextInput = cmake_input(text, 25)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert chunks != []
    assert_cmake_contract(data, chunks)
