"""Code rules of the project applied to src/__main__.py (block 17).

Project imports added by the work agent: Cli.
"""

import ast
import inspect
import subprocess
import sys
from pathlib import Path
from typing import List, Set

from cli_helpers import PROCESS_TIMEOUT, REPO_ROOT

from src.__main__ import Cli

MYPY_FLAGS: List[str] = [
    "--warn-return-any",
    "--warn-unused-ignores",
    "--ignore-missing-imports",
    "--disallow-untyped-defs",
    "--check-untyped-defs",
    "--follow-imports=silent",
]
FORBIDDEN_MODULE_PARTS: List[str] = [
    "retriev", "chunk", "generator", "embedder", "bm25", "ranking"
]
CONCRETE_RETRIEVERS: List[str] = [
    "Bm25Retriever", "SemanticRetriever", "HybridRetriever"
]


def cli_file() -> Path:
    """The file that defines Cli, src/__main__.py."""
    source_file: str | None = inspect.getsourcefile(Cli)
    assert source_file is not None
    return Path(source_file)


def cli_tree() -> ast.Module:
    """The parsed source of src/__main__.py."""
    return ast.parse(cli_file().read_text(encoding="utf-8"))


def imported_modules(tree: ast.Module) -> Set[str]:
    """Every module named by an import of the tree."""
    modules: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def run_tool(command: List[str]) -> "subprocess.CompletedProcess[str]":
    """Run a lint tool from the root of the repository."""
    return subprocess.run(
        command,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=PROCESS_TIMEOUT,
    )


def test_cli_file_is_src_main() -> None:
    """outputs: Cli lives in src/__main__.py, run as python -m src."""
    assert cli_file().resolve() == (REPO_ROOT / "src" / "__main__.py")


def test_cli_passes_flake8() -> None:
    """constraints 2: flake8 finds nothing in src/__main__.py."""
    result: "subprocess.CompletedProcess[str]" = run_tool(
        [sys.executable, "-m", "flake8", str(cli_file())]
    )
    assert (result.returncode, result.stdout) == (0, "")


def test_cli_passes_mypy_with_subject_flags() -> None:
    """constraints 2: mypy with the subject flags passes on the cli file."""
    command: List[str] = [sys.executable, "-m", "mypy"]
    command.extend(MYPY_FLAGS)
    command.append(str(cli_file()))
    result: "subprocess.CompletedProcess[str]" = run_tool(command)
    assert result.returncode == 0, result.stdout


def test_every_function_and_class_has_a_docstring() -> None:
    """constraints 2: PEP 257, every function, class and the module."""
    tree: ast.Module = cli_tree()
    missing: List[str] = [
        node.name for node in ast.walk(tree)
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        )
        and ast.get_docstring(node) is None
    ]
    if ast.get_docstring(tree) is None:
        missing.append("<module>")
    assert missing == []


def test_cli_imports_only_the_service_layer() -> None:
    """constraints 12: no retriever, chunker, embedder or generator import.
    """
    found: List[str] = [
        module for module in sorted(imported_modules(cli_tree()))
        if any(part in module.lower() for part in FORBIDDEN_MODULE_PARTS)
    ]
    assert found == []


def test_cli_names_no_concrete_retriever() -> None:
    """constraints 9: the cli never knows which retriever runs."""
    source: str = cli_file().read_text(encoding="utf-8")
    named: List[str] = [name for name in CONCRETE_RETRIEVERS
                        if name in source]
    assert named == []


def test_cli_never_imports_the_moulinette() -> None:
    """prohibitions 1: no import or call of the moulinette."""
    source: str = cli_file().read_text(encoding="utf-8").lower()
    assert "moulinette" not in source


def test_cli_opens_files_only_inside_with() -> None:
    """constraints 16: every open() of the cli is a with context manager."""
    tree: ast.Module = cli_tree()
    managed: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                managed.add(id(item.context_expr))
    loose: List[int] = [
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "open")
            or (isinstance(node.func, ast.Attribute)
                and node.func.attr in ("open", "fdopen"))
        )
        and id(node) not in managed
    ]
    assert loose == []
