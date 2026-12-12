"""Markdown chunking of block 3 (acceptance MUST 4).

The project imports (ChunkerMachine, ChunkTextInput, Chunk) are added by
the work agent.
"""

from typing import Callable, List, Set, TypeAlias

from src.indexing.chunking.registry import ChunkerMachine
from src.shared.models import Chunk, ChunkTextInput

ContractCheck: TypeAlias = Callable[[ChunkTextInput, List[Chunk]], None]
LeftOut: TypeAlias = Callable[[ChunkTextInput, List[Chunk]], Set[str]]

MD_PATH: str = "data/raw/vllm-0.10.1/docs/serving/openai_server.md"
QUANTIZATION: str = (
    "## Quantization\n"
    "\n"
    "AWQ is supported.\n"
    "\n"
    "GPTQ is supported.\n"
    "\n"
    "FP8 is supported."
)
BASH_BLOCK: str = "```bash\nvllm serve facebook/opt-125m --dtype float16\n```"
SERVE_BLOCK: str = "```bash\nvllm serve Qwen/Qwen3-0.6B\n```"
CONTINUED: str = (
    "vllm serve facebook/opt-125m \\\n"
    "    --tensor-parallel-size 2 \\\n"
    "    --dtype float16"
)
WORKER_DOC: str = '''## Writing a worker

The worker below loads the model:

```python
class TinyWorker:

    def load_model(self) -> None:
        self.model = build_model()

    def execute_model(self) -> None:
        self.model.run()
```
'''
SERVING_DOC: str = (
    "# Serving\n"
    "\n"
    "Overview of serving.\n"
    "\n"
    "## OpenAI server\n"
    "\n"
    "Start it with vllm serve.\n"
    "\n"
    "### Chat API\n"
    "\n"
    "The chat endpoint accepts messages.\n"
    "\n"
    "It streams tokens back.\n"
)


def md_input(text: str, size: int) -> ChunkTextInput:
    """Build a .md input.

    Args:
        text: The file text.
        size: The max_chunk_size.

    Returns:
        The validated input.
    """
    return ChunkTextInput(text=text, file_path=MD_PATH, max_chunk_size=size)


def header_lines(chunk: Chunk) -> List[str]:
    """Return the lines of a chunk header, none when it has no header.

    Args:
        chunk: A chunk.

    Returns:
        The header lines.
    """
    return (chunk.header or "").splitlines()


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


def test_each_section_is_its_own_chunk(machine: ChunkerMachine) -> None:
    """acceptance MUST 4.1 and 4.3: small sections are never joined."""
    text: str = (
        "# vLLM\n\nEasy, fast and cheap LLM serving.\n\n"
        "## Installation\n\nRun pip install vllm.\n"
    )
    chunks: List[Chunk] = machine.chunk_text(md_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [
        "# vLLM\n\nEasy, fast and cheap LLM serving.",
        "## Installation\n\nRun pip install vllm.",
    ]


def test_section_header_names_only_the_parent_title(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.8: a chunk that starts at a title, parents only."""
    text: str = (
        "# vLLM\n\nEasy, fast and cheap LLM serving.\n\n"
        "## Installation\n\nRun pip install vllm.\n"
    )
    chunks: List[Chunk] = machine.chunk_text(md_input(text, 2000))
    assert chunks[0].header is None
    lines: List[str] = header_lines(chunks[1])
    assert len(lines) == 1
    assert lines[0].startswith("belongs to: ")
    assert "vLLM" in lines[0]
    assert "Installation" not in lines[0]


def test_text_before_first_title_is_a_section(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.1: the preamble is a section of its own."""
    text: str = (
        "Preamble about the docs.\n\n# Quickstart\n\nStart the server.\n"
    )
    chunks: List[Chunk] = machine.chunk_text(md_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [
        "Preamble about the docs.",
        "# Quickstart\n\nStart the server.",
    ]
    assert chunks[0].header is None


def test_file_without_title_is_one_section(machine: ChunkerMachine) -> None:
    """acceptance MUST 4.1 and 4.3: no title, one section, one chunk."""
    text: str = "vLLM docs index.\n\nSee the guides below.\n"
    chunks: List[Chunk] = machine.chunk_text(md_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [text.strip()]
    assert chunks[0].header is None


def test_hash_inside_code_block_is_not_a_title(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.1: a # comment in a code block opens nothing."""
    text: str = (
        "# Usage\n\n```bash\n# start the server\n"
        "vllm serve facebook/opt-125m\n```\n"
    )
    chunks: List[Chunk] = machine.chunk_text(md_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [text.strip()]


def test_title_only_section_joins_the_next(machine: ChunkerMachine) -> None:
    """acceptance MUST 4.2: a bare title is never a chunk by itself."""
    text: str = (
        "# Quickstart\n## Offline inference\n\nUse LLM.generate for batches.\n"
    )
    chunks: List[Chunk] = machine.chunk_text(md_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [text.strip()]
    assert chunks[0].header is None


def test_last_title_only_section_stays_alone(machine: ChunkerMachine) -> None:
    """acceptance MUST 4.2: with no following section it is its chunk."""
    text: str = "# Models\n\nSupported models.\n\n# Roadmap\n"
    chunks: List[Chunk] = machine.chunk_text(md_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [
        "# Models\n\nSupported models.", "# Roadmap"
    ]


def test_section_of_exactly_max_size_is_one_chunk(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.3: the limit itself still fits."""
    chunks: List[Chunk] = machine.chunk_text(
        md_input(QUANTIZATION, len(QUANTIZATION))
    )
    assert [c.text for c in chunks] == [QUANTIZATION]


def test_section_one_above_max_gives_one_chunk_per_part(
    machine: ChunkerMachine, assert_md_contract: ContractCheck
) -> None:
    """acceptance MUST 4.4: parts never joined, title with the first."""
    data: ChunkTextInput = md_input(QUANTIZATION, len(QUANTIZATION) - 1)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [c.text.strip() for c in chunks] == [
        "## Quantization\n\nAWQ is supported.",
        "GPTQ is supported.",
        "FP8 is supported.",
    ]
    assert_md_contract(data, chunks)


def test_later_parts_carry_their_own_section_title(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.8: split parts name the title of the section."""
    chunks: List[Chunk] = machine.chunk_text(
        md_input(QUANTIZATION, len(QUANTIZATION) - 1)
    )
    assert chunks[0].header is None
    chunk: Chunk
    for chunk in chunks[1:]:
        lines: List[str] = header_lines(chunk)
        assert len(lines) == 1
        assert lines[0].startswith("belongs to: ")
        assert "Quantization" in lines[0]


def test_nested_titles_header_goes_outer_to_inner(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.8: three levels, in order, for a later part."""
    size: int = len("### Chat API\n\nThe chat endpoint accepts messages.") + 1
    chunks: List[Chunk] = machine.chunk_text(md_input(SERVING_DOC, size))
    lines: List[str] = header_lines(chunk_with(chunks, "It streams tokens"))
    assert len(lines) == 3
    assert all(line.startswith("belongs to: ") for line in lines)
    assert "Serving" in lines[0]
    assert "OpenAI server" in lines[1]
    assert "Chat API" in lines[2]


def test_chunk_at_inner_title_carries_only_its_parents(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.8: the first part names only enclosing titles."""
    size: int = len("### Chat API\n\nThe chat endpoint accepts messages.") + 1
    chunks: List[Chunk] = machine.chunk_text(md_input(SERVING_DOC, size))
    lines: List[str] = header_lines(chunk_with(chunks, "### Chat API"))
    assert len(lines) == 2
    assert "Serving" in lines[0]
    assert "OpenAI server" in lines[1]


def test_title_with_fewer_hashes_closes_the_deeper_one(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.8: # FAQ is not inside ## Deployment."""
    text: str = "## Deployment\n\nUse Docker.\n\n# FAQ\n\nCommon questions.\n"
    chunks: List[Chunk] = machine.chunk_text(md_input(text, 2000))
    assert chunk_with(chunks, "# FAQ").header is None


def test_lone_admonition_line_goes_in_no_chunk(
    machine: ChunkerMachine,
    assert_md_contract: ContractCheck,
    left_out: LeftOut,
) -> None:
    """acceptance MUST 4.4: !!! warning alone in a chunk is dropped."""
    text: str = (
        "## Notes\n\nPaged attention is the core idea.\n\n!!! warning\n\n"
        "    This feature is experimental and may change.\n"
    )
    data: ChunkTextInput = md_input(text, len(text) - 5)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert all(c.text.strip() != "!!! warning" for c in chunks)
    assert "!!! warning" in left_out(data, chunks)
    assert_md_contract(data, chunks)


def test_admonition_with_text_stays_in_its_chunk(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.4: inside a chunk with more text it stays."""
    text: str = "## Tip\n\n!!! tip\n    Use --enforce-eager to debug.\n"
    chunks: List[Chunk] = machine.chunk_text(md_input(text, 2000))
    assert [c.text.strip() for c in chunks] == [text.strip()]


def test_admonition_after_title_goes_with_first_part(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.4: title, admonition and first part together."""
    first: str = "## LoRA\n\n!!! note\n\nLoRA adapters load at runtime."
    text: str = first + "\n\nThey can be swapped per request.\n"
    chunks: List[Chunk] = machine.chunk_text(md_input(text, len(first) + 1))
    assert [c.text.strip() for c in chunks] == [
        first, "They can be swapped per request."
    ]


def test_title_goes_in_no_chunk_before_a_code_block_that_does_not_fit(
    machine: ChunkerMachine,
    assert_md_contract: ContractCheck,
    left_out: LeftOut,
) -> None:
    """acceptance MUST 4.4: the title moves to the header of the block."""
    text: str = (
        "## Example\n\n" + BASH_BLOCK
        + "\n\nThe server listens on port 8000.\n"
    )
    data: ChunkTextInput = md_input(text, len(BASH_BLOCK) + 1)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [c.text.strip() for c in chunks] == [
        BASH_BLOCK, "The server listens on port 8000."
    ]
    assert left_out(data, chunks) == {"## Example"}
    lines: List[str] = header_lines(chunks[0])
    assert len(lines) == 1
    assert "Example" in lines[0]
    assert_md_contract(data, chunks)


def test_admonition_after_title_also_leaves_before_unfit_block(
    machine: ChunkerMachine, left_out: LeftOut
) -> None:
    """acceptance MUST 4.4: ??? code after the title follows the title."""
    text: str = (
        "## Example\n\n??? code\n\n" + BASH_BLOCK
        + "\n\nThe server listens on port 8000.\n"
    )
    data: ChunkTextInput = md_input(text, len(BASH_BLOCK) + 1)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert chunks[0].text.strip() == BASH_BLOCK
    assert left_out(data, chunks) == {"## Example", "??? code"}


def test_description_and_block_stay_together_when_they_fit(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.5: the paragraph before a block is one part."""
    described: str = "Run the command below:\n\n" + SERVE_BLOCK
    text: str = (
        "## Serving\n\nvLLM ships an OpenAI compatible server.\n\n"
        + described + "\n"
    )
    chunks: List[Chunk] = machine.chunk_text(
        md_input(text, len(described) + 1)
    )
    assert [c.text.strip() for c in chunks] == [
        "## Serving\n\nvLLM ships an OpenAI compatible server.",
        described,
    ]


def test_description_apart_goes_in_the_block_header(
    machine: ChunkerMachine, assert_md_contract: ContractCheck
) -> None:
    """acceptance MUST 4.5 and 4.8: a description ending in a period."""
    text: str = (
        "## Serving\n\nThis starts the OpenAI server.\n\n" + SERVE_BLOCK + "\n"
    )
    size: int = len("## Serving\n\nThis starts the OpenAI server.") + 3
    assert len("This starts the OpenAI server.\n\n" + SERVE_BLOCK) > size
    data: ChunkTextInput = md_input(text, size)
    chunks: List[Chunk] = machine.chunk_text(data)
    block: Chunk = chunk_with(chunks, "vllm serve Qwen/Qwen3-0.6B")
    assert "This starts the OpenAI server." not in block.text
    assert "description: This starts the OpenAI server." in header_lines(
        block
    )
    assert_md_contract(data, chunks)


def test_title_or_code_block_is_never_a_description(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.5: a block after a title or a block has none."""
    first: str = "```bash\npip install -e .\n```"
    second: str = "```bash\npython setup.py develop\n```"
    text: str = "## Build\n\n" + first + "\n\n" + second + "\n"
    chunks: List[Chunk] = machine.chunk_text(md_input(text, len(second) + 1))
    chunk: Chunk
    for chunk in chunks:
        assert not any(
            line.startswith("description: ") for line in header_lines(chunk)
        )


def test_paragraph_is_cut_at_last_period_that_fits(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.6: the last sentence period that fits."""
    text: str = "vLLM is fast. It is easy to use. It is flexible."
    chunks: List[Chunk] = machine.chunk_text(md_input(text, 35))
    assert chunks[0].text.strip() == "vLLM is fast. It is easy to use."


def test_paragraph_skips_line_ends_and_cuts_at_comma(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.6: in .md a line end is not a cut point."""
    text: str = (
        "The scheduler, worker\nand executor\ncooperate in the engine loop"
    )
    chunks: List[Chunk] = machine.chunk_text(md_input(text, 30))
    assert chunks[0].text.strip() == "The scheduler,"


def test_list_is_cut_between_lines(
    machine: ChunkerMachine,
    assert_md_contract: ContractCheck,
    assert_line_cuts: ContractCheck,
) -> None:
    """acceptance MUST 4.6: list items are never split in the middle."""
    text: str = (
        "- Llama 3.1 8B Instruct\n- Qwen3 0.6B. Small.\n"
        "- Mistral 7B Instruct v0.3\n- Gemma 2 9B\n"
    )
    data: ChunkTextInput = md_input(text, 30)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) > 1
    assert_line_cuts(data, chunks)
    assert_md_contract(data, chunks)


def test_list_line_bigger_than_max_follows_paragraph_rule(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.6: a long item is cut at its last period."""
    text: str = (
        "- Paged attention stores the KV cache in blocks. "
        "Blocks are shared across requests.\n"
    )
    chunks: List[Chunk] = machine.chunk_text(md_input(text, 50))
    assert chunks[0].text.strip() == (
        "- Paged attention stores the KV cache in blocks."
    )


def test_table_is_cut_between_lines(
    machine: ChunkerMachine,
    assert_md_contract: ContractCheck,
    assert_line_cuts: ContractCheck,
) -> None:
    """acceptance MUST 4.6: table rows are never split in the middle."""
    text: str = (
        "| Model | Architecture |\n"
        "|-------|--------------|\n"
        "| Llama | LlamaForCausalLM |\n"
        "| Qwen3 | Qwen3ForCausalLM |\n"
    )
    data: ChunkTextInput = md_input(text, 30)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) > 1
    assert_line_cuts(data, chunks)
    assert_md_contract(data, chunks)


def test_html_is_cut_between_lines(
    machine: ChunkerMachine,
    assert_md_contract: ContractCheck,
    assert_line_cuts: ContractCheck,
) -> None:
    """acceptance MUST 4.6: HTML lines are not cut at their periods."""
    text: str = (
        "<details>\n"
        "<summary>Supported GPUs</summary>\n"
        "<p>NVIDIA A100, H100. AMD MI300X.</p>\n"
        "</details>\n"
    )
    data: ChunkTextInput = md_input(text, 40)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) > 1
    assert_line_cuts(data, chunks)
    assert_md_contract(data, chunks)


def test_shell_block_is_cut_at_blank_line_without_fences(
    machine: ChunkerMachine,
    assert_md_contract: ContractCheck,
    left_out: LeftOut,
) -> None:
    """acceptance MUST 4.7: another language cuts at the blank line."""
    text: str = (
        "```bash\npip install vllm\npip install flash-attn\n\n"
        "vllm serve meta-llama/Llama-3.1-8B\n```\n"
    )
    size: int = len("pip install vllm\npip install flash-attn") + 1
    data: ChunkTextInput = md_input(text, size)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert [c.text.strip() for c in chunks] == [
        "pip install vllm\npip install flash-attn",
        "vllm serve meta-llama/Llama-3.1-8B",
    ]
    assert left_out(data, chunks) == {"```bash", "```"}
    assert_md_contract(data, chunks)


def test_backslash_command_is_never_split(machine: ChunkerMachine) -> None:
    """acceptance MUST 4.7: a command joined with \\ stays whole."""
    text: str = "```bash\nexport VLLM_USE_V1=1\n" + CONTINUED + "\n```\n"
    chunks: List[Chunk] = machine.chunk_text(
        md_input(text, len(CONTINUED) + 4)
    )
    assert [c.text.strip() for c in chunks] == [
        "export VLLM_USE_V1=1", CONTINUED
    ]


def test_backslash_command_over_max_is_cut_between_lines(
    machine: ChunkerMachine,
    assert_md_contract: ContractCheck,
    assert_line_cuts: ContractCheck,
) -> None:
    """acceptance MUST 4.7: alone over max, it is cut by its lines."""
    text: str = "```bash\nexport VLLM_USE_V1=1\n" + CONTINUED + "\n```\n"
    data: ChunkTextInput = md_input(text, 35)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) > 2
    assert_line_cuts(data, chunks)
    assert_md_contract(data, chunks)


def test_python_block_is_cut_by_python_structure(
    machine: ChunkerMachine,
    assert_md_contract: ContractCheck,
    left_out: LeftOut,
) -> None:
    """acceptance MUST 4.7: methods of a big Python block apart."""
    data: ChunkTextInput = md_input(WORKER_DOC, 70)
    chunks: List[Chunk] = machine.chunk_text(data)
    load: Chunk = chunk_with(chunks, "def load_model")
    run: Chunk = chunk_with(chunks, "def execute_model")
    assert "self.model = build_model()" in load.text
    assert "self.model.run()" in run.text
    assert "def execute_model" not in load.text
    assert {"```python", "```"} <= left_out(data, chunks)
    assert_md_contract(data, chunks)


def test_python_block_header_has_titles_description_and_class(
    machine: ChunkerMachine,
) -> None:
    """acceptance MUST 4.8: titles, then description, then the class."""
    chunks: List[Chunk] = machine.chunk_text(md_input(WORKER_DOC, 70))
    lines: List[str] = header_lines(chunk_with(chunks, "def execute_model"))
    assert len(lines) == 3
    assert lines[0].startswith("belongs to: ")
    assert "Writing a worker" in lines[0]
    assert lines[1] == "description: The worker below loads the model:"
    assert lines[2] == "belongs to: class TinyWorker"


def test_vllm_docs_collapsible_code_block(
    machine: ChunkerMachine,
    assert_md_contract: ContractCheck,
    left_out: LeftOut,
) -> None:
    """acceptance MUST 4.4 and 4.7: ??? code with an indented fence."""
    text: str = (
        "## Offline inference\n"
        "\n"
        "??? code\n"
        "\n"
        "    ```python\n"
        "    from vllm import LLM, SamplingParams\n"
        "\n"
        '    llm = LLM(model="facebook/opt-125m")\n'
        '    outputs = llm.generate(["Hello"], '
        "SamplingParams(temperature=0.8))\n"
        "    ```\n"
    )
    data: ChunkTextInput = md_input(text, 80)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert {"## Offline inference", "??? code", "```python", "```"} <= (
        left_out(data, chunks)
    )
    chunk: Chunk
    for chunk in chunks:
        assert any("Offline inference" in line for line in header_lines(chunk))
    assert_md_contract(data, chunks)


def test_python_block_with_placeholders_never_raises(
    machine: ChunkerMachine, assert_md_contract: ContractCheck
) -> None:
    """acceptance MUST 4.7 and MUST NOT 2: unreadable Python, by lines."""
    text: str = (
        "```python\n"
        "from vllm import LLM\n"
        "llm = LLM(model=<your-model>)\n"
        "outputs = llm.generate(<prompts>)\n"
        "```\n"
    )
    data: ChunkTextInput = md_input(text, 30)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert chunks != []
    assert_md_contract(data, chunks)


def test_unclosed_code_fence_never_raises(
    machine: ChunkerMachine, assert_md_contract: ContractCheck
) -> None:
    """acceptance MUST NOT 2: a fence never closed, no error."""
    text: str = "# Install\n\n```bash\npip install vllm\n# then serve\n"
    data: ChunkTextInput = md_input(text, 10)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert chunks != []
    assert_md_contract(data, chunks)


def test_crlf_markdown_keeps_exact_slices(
    machine: ChunkerMachine, assert_md_contract: ContractCheck
) -> None:
    """acceptance MUST 2.1: \\r\\n in a .md stays unchanged."""
    text: str = (
        "# vLLM\r\n\r\nFast serving.\r\n\r\n"
        "## Install\r\n\r\npip install vllm\r\n"
    )
    data: ChunkTextInput = md_input(text, 2000)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) == 2
    assert_md_contract(data, chunks)


def test_size_one_markdown_keeps_the_contract(
    machine: ChunkerMachine, assert_md_contract: ContractCheck
) -> None:
    """acceptance MUST 2.2 and 2.4: the minimum size on a real page."""
    data: ChunkTextInput = md_input(WORKER_DOC + SERVING_DOC, 1)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert chunks != []
    assert_md_contract(data, chunks)


def test_big_markdown_page_at_max_size(
    machine: ChunkerMachine, assert_md_contract: ContractCheck
) -> None:
    """prohibitions 2 and descriptions 1: a long docs page at 2000."""
    sentence: str = "The engine schedules requests in continuous batches. "
    sections: List[str] = [
        f"## Section {index}\n\n" + sentence * 60 + "\n"
        for index in range(30)
    ]
    data: ChunkTextInput = md_input("# Design\n\n" + "\n".join(sections), 2000)
    chunks: List[Chunk] = machine.chunk_text(data)
    assert len(chunks) > 30
    assert_md_contract(data, chunks)
