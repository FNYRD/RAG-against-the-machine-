"""Time limit of IndexBuilder.build on the whole corpus (block 8).

Project imports (IndexBuilder, IndexInput, DEFAULT_RAW_DIR) are added by the
work agent.
"""
import time
from pathlib import Path

from src.indexing.index_builder import (
    IndexBuilder,
)
from src.shared.defaults import (
    DEFAULT_RAW_DIR,
)
from src.shared.models import (
    IndexInput,
)
from index_builder_support import FULL_SIZE, Workspace

LEXICAL_LIMIT_SECONDS: float = 300.0


def test_whole_corpus_lexical_build_takes_under_five_minutes(
    workspace: Workspace,
) -> None:
    """acceptance MUST NOT 3, spec point 3 goal 2: at most 5 minutes."""
    assert Path(DEFAULT_RAW_DIR).is_dir(), "the vLLM corpus is not in place"
    start: float = time.monotonic()
    IndexBuilder().build(
        IndexInput(
            raw_dir=DEFAULT_RAW_DIR,
            max_chunk_size=FULL_SIZE,
            processed_dir=str(workspace.processed),
            log_dir=str(workspace.log),
        )
    )
    assert time.monotonic() - start < LEXICAL_LIMIT_SECONDS
