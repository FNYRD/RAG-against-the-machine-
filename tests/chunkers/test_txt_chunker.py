"""Plain .txt chunking of block 3 (acceptance MUST 5.4, 5.5).

The project imports (ChunkerMachine, ChunkTextInput, Chunk) are added by
the work agent.
"""

from typing import Callable, List, TypeAlias

from src.indexing.chunking.registry import ChunkerMachine
from src.shared.models import Chunk, ChunkTextInput

ContractCheck: TypeAlias = Callable[[ChunkTextInput, List[Chunk]], None]

TXT_PATH: str = "requirements/notes.txt"


def chunk_txt(machine: ChunkerMachine, text: str, size: int) -> List[Chunk]:
    """Chunk a plain .txt text.

    Args:
        machine: The entry point of the block.
        text: The file text.
        size: The max_chunk_size.

    Returns:
        The chunks of the text.
    """
    return machine.chunk_text(
        ChunkTextInput(text=text, file_path=TXT_PATH, max_chunk_size=size)
    )


def test_each_paragraph_is_its_own_chunk(machine: ChunkerMachine) -> None:
    """acceptance MUST 5.4: paragraphs are never joined."""
    text: str = (
        "vLLM is a fast library for LLM inference.\n"
        "It was built at UC Berkeley.\n"
        "\n"
        "It supports PagedAttention.\n"
    )
    chunks: List[Chunk] = chunk_txt(machine, text, 2000)
    assert [c.text.strip() for c in chunks] == [
        "vLLM is a fast library for LLM inference.\n"
        "It was built at UC Berkeley.",
        "It supports PagedAttention.",
    ]


def test_several_blank_lines_between_paragraphs(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 5.4 and MUST 2.5: blank runs make no chunk."""
    text: str = "\n\n  \ntorch==2.7.1\n\n\t\n\n\nxformers==0.0.31\n \n"
    data: ChunkTextInput = ChunkTextInput(
        text=text, file_path=TXT_PATH, max_chunk_size=2000
    )
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [c.text.strip() for c in chunks] == [
        "torch==2.7.1", "xformers==0.0.31"
    ]
    assert_full_contract(data, chunks)


def test_crlf_paragraphs_keep_their_line_breaks(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 2.1: \\r\\n stays unchanged inside the chunks."""
    text: str = (
        "ray>=2.48.0\r\nnumba==0.61.2\r\n\r\nopencv-python-headless\r\n"
    )
    data: ChunkTextInput = ChunkTextInput(
        text=text, file_path=TXT_PATH, max_chunk_size=2000
    )
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) == 2
    assert "ray>=2.48.0\r\nnumba==0.61.2" in chunks[0].text
    assert_full_contract(data, chunks)


def test_paragraph_of_exactly_max_size_is_one_chunk(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 5.4: the limit itself still fits."""
    text: str = "Paged attention splits the KV cache. Blocks are reused."
    chunks: List[Chunk] = chunk_txt(machine, text, len(text))
    assert [c.text for c in chunks] == [text]


def test_paragraph_one_above_max_size_is_cut(machine: ChunkerMachine) -> None:
    """acceptance MUST 5.5: one character over the limit cuts."""
    text: str = "Paged attention splits the KV cache. Blocks are reused."
    chunks: List[Chunk] = chunk_txt(machine, text, len(text) - 1)
    assert [c.text.strip() for c in chunks] == [
        "Paged attention splits the KV cache.", "Blocks are reused."
    ]


def test_cuts_at_last_sentence_period_that_fits(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 5.5: the last period that fits, not the first."""
    text: str = "vLLM is fast. It is easy to use. It is flexible."
    chunks: List[Chunk] = chunk_txt(machine, text, 35)
    assert chunks[0].text.strip() == "vLLM is fast. It is easy to use."


def test_period_without_space_is_not_a_sentence_end(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 5.5: a module path dot does not cut."""
    text: str = "Module vllm.engine.arg_utils.EngineArgs holds flags"
    chunks: List[Chunk] = chunk_txt(machine, text, 30)
    assert len(chunks[0].text) == 30


def test_period_before_line_break_is_a_sentence_end(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 5.5: a period followed by a line break cuts."""
    text: str = "Install it first.\nThen start\nthe API server on port 8000"
    chunks: List[Chunk] = chunk_txt(machine, text, 40)
    assert chunks[0].text.strip() == "Install it first."


def test_cuts_at_line_end_before_comma(machine: ChunkerMachine) -> None:
    """acceptance MUST 5.5: without a period, the last line end wins."""
    text: str = (
        "The scheduler, worker\nand executor\ncooperate in the engine loop"
    )
    chunks: List[Chunk] = chunk_txt(machine, text, 30)
    assert [c.text.strip() for c in chunks] == [
        "The scheduler, worker",
        "and executor",
        "cooperate in the engine loop",
    ]


def test_cuts_at_last_comma_without_period_or_line_end(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 5.5: the comma is the third choice."""
    text: str = "tokenizer, scheduler, worker, executor, engine"
    chunks: List[Chunk] = chunk_txt(machine, text, 20)
    assert chunks[0].text.strip() == "tokenizer,"


def test_cuts_exactly_at_max_without_any_mark(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 5.5: the last resort is exactly max_chunk_size."""
    text: str = (
        "--hash=sha256:9f86d081884c7d659a2feaa0c55ad015"
        "a3bf4f1b2b0b822cd15d6c15b0f00a08"
    )
    data: ChunkTextInput = ChunkTextInput(
        text=text, file_path=TXT_PATH, max_chunk_size=30
    )
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [len(c.text) for c in chunks] == [30, 30, len(text) - 60]
    assert_full_contract(data, chunks)


def test_plain_text_has_no_header(machine: ChunkerMachine) -> None:
    """outputs: ChunkerMachine.chunk_text, any other .txt header None."""
    text: str = (
        "# Common dependencies\n"
        "regex\n"
        "\n"
        "if this were CMake it would be a block.\n"
    )
    chunks: List[Chunk] = chunk_txt(machine, text, 20)
    assert chunks != []
    assert all(c.header is None for c in chunks)


def test_size_one_puts_each_character_alone(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 2.2 and 2.4: the minimum size, one char a chunk."""
    text: str = "vLLM, v0.10.1.\nFast!\n\nCheap."
    data: ChunkTextInput = ChunkTextInput(
        text=text, file_path=TXT_PATH, max_chunk_size=1
    )
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) == len("".join(text.split()))
    assert_full_contract(data, chunks)


def test_bare_txt_path_is_plain_text(machine: ChunkerMachine) -> None:
    """outputs: ChunkTextInput accepts the bare ".txt" path."""
    chunks: List[Chunk] = chunk_txt(machine, "Release notes.\n", 2000)
    bare: List[Chunk] = machine.chunk_text(
        ChunkTextInput(
            text="Release notes.\n", file_path=".txt", max_chunk_size=2000
        )
    )
    assert [c.text for c in bare] == [c.text for c in chunks]
    assert bare[0].source.file_path == ".txt"


def test_long_requirements_file_at_max_size(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """prohibitions 2: no chunk above 2000 in a big file without blanks."""
    line: str = "nvidia-cublas-cu12==12.8.4.1 ; platform_system == 'Linux'"
    text: str = "\n".join([line] * 400)
    data: ChunkTextInput = ChunkTextInput(
        text=text, file_path=TXT_PATH, max_chunk_size=2000
    )
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) > 1
    assert_full_contract(data, chunks)


def test_paragraph_without_breaks_longer_than_max(
    machine: ChunkerMachine, assert_full_contract: ContractCheck
) -> None:
    """acceptance MUST 5.5 and prohibitions 2: one huge line at 2000."""
    text: str = "a" * 2000 + "b" * 2001
    data: ChunkTextInput = ChunkTextInput(
        text=text, file_path=TXT_PATH, max_chunk_size=2000
    )
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [len(c.text) for c in chunks] == [2000, 2000, 1]
    assert_full_contract(data, chunks)
