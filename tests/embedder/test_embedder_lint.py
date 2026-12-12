"""Lint of the block 6 files with the flags of the subject (constraints 2).

The project import (Embedder) is added by the work agent.
"""

import inspect
import subprocess
import sys
from pathlib import Path
from typing import List

from src.indexing.embedder import Embedder

MYPY_FLAGS: List[str] = [
    "--warn-return-any",
    "--warn-unused-ignores",
    "--ignore-missing-imports",
    "--disallow-untyped-defs",
    "--check-untyped-defs",
]


def embedder_file() -> Path:
    """src/indexing/embedder.py, found from the module of Embedder."""
    return Path(inspect.getfile(Embedder)).resolve()


def block_files() -> List[str]:
    """Files of block 6: the embedder, its models and its constants."""
    shared: Path = embedder_file().parents[1] / "shared"
    return [
        str(embedder_file()),
        str(shared / "models.py"),
        str(shared / "defaults.py"),
    ]


def test_block_files_pass_mypy_with_subject_flags() -> None:
    """constraints 2: mypy with the subject flags ends with no error."""
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-m", "mypy", *MYPY_FLAGS, *block_files()],
        cwd=embedder_file().parents[2],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_block_files_pass_flake8() -> None:
    """constraints 2: flake8 ends with no error."""
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-m", "flake8", *block_files()],
        cwd=embedder_file().parents[2],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
