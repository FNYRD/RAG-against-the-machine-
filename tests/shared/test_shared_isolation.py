"""Isolation and code rules of src/shared (block 1, acceptance MUST NOT)."""
import ast
import builtins
import io
import os
import socket
import sys
from pathlib import Path
from typing import Any, Callable, List, Tuple

import pytest

from src.shared.defaults import DEFAULT_PROCESSED_DIR, EMBEDDING_MODEL
from src.shared.hashing import content_hash, keywords_hash
from src.shared.models import (
    Chunk,
    ChunkTextInput,
    ContentHashInput,
    FindKeywordsInput,
    HealthStatus,
    IndexSettings,
    KeywordsHashInput,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    TokenizeInput,
)
from src.shared.tokenizer import find_keywords, tokenize

SHARED_MODULES = (
    "src.shared.models",
    "src.shared.defaults",
    "src.shared.tokenizer",
    "src.shared.hashing",
)


def shared_files() -> List[Path]:
    """Return every .py file of the src/shared package."""
    models = sys.modules.get("src.shared.models")
    assert models is not None, "src.shared.models must be imported"
    folder = Path(str(models.__file__)).parent
    files = sorted(folder.glob("*.py"))
    assert files, "src/shared holds no .py file"
    return files


def parsed_files() -> List[Tuple[Path, ast.Module]]:
    """Return each src/shared file with its syntax tree."""
    return [(path, ast.parse(path.read_text(encoding="utf-8")))
            for path in shared_files()]


def is_allowed_module(name: str) -> bool:
    """Tell if an absolute import is stdlib, pydantic, numpy or src.shared."""
    top = name.split(".")[0]
    return (
        top in sys.stdlib_module_names
        or top == "__future__"
        or top == "pydantic"
        or top == "numpy"
        or name == "src.shared"
        or name.startswith("src.shared.")
    )


# --- MUST NOT 1: no dependency on other blocks ---


def test_the_four_shared_modules_live_in_src_shared() -> None:
    """acceptance MUST 1, 3, 4, 5: models, defaults, tokenizer, hashing."""
    for name in SHARED_MODULES:
        module = sys.modules.get(name)
        assert module is not None, name
        expected = os.path.join("src", "shared", name.split(".")[-1] + ".py")
        assert str(module.__file__).endswith(expected)


def test_shared_imports_only_stdlib_pydantic_and_shared() -> None:
    """acceptance MUST NOT 1; prohibitions 1."""
    wrong: List[str] = []
    for path, tree in parsed_files():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level == 1:
                    continue
                if node.level > 1:
                    wrong.append("%s: relative level %d" % (path.name,
                                                            node.level))
                    continue
                names = [node.module or ""]
            else:
                continue
            wrong += ["%s: %s" % (path.name, name) for name in names
                      if not is_allowed_module(name)]
    assert wrong == []


def test_shared_never_mentions_the_moulinette() -> None:
    """prohibitions 1: no import or call of the moulinette."""
    for path in shared_files():
        assert "moulinette" not in path.read_text(encoding="utf-8").lower()


# --- MUST NOT 2: no files, no folders, no network ---


def forbidden(*args: Any, **kwargs: Any) -> Any:
    """Fail the test when shared touches files or the network."""
    raise AssertionError("shared touched the file system or the network")


@pytest.fixture
def no_io(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block file, folder and network access during one test."""
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    monkeypatch.setattr(os, "open", forbidden)
    monkeypatch.setattr(os, "mkdir", forbidden)
    monkeypatch.setattr(os, "makedirs", forbidden)
    monkeypatch.setattr(os, "listdir", forbidden)
    monkeypatch.setattr(os, "scandir", forbidden)
    monkeypatch.setattr(os, "remove", forbidden)
    monkeypatch.setattr(os, "replace", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


README_PATH = "data/raw/vllm-0.10.1/README.md"

SHARED_CALLS: List[Tuple[str, Callable[[], Any]]] = [
    ("tokenize", lambda: tokenize(TokenizeInput(
        text="vLLM serves Qwen3 with PagedAttention",
        keywords=frozenset({"pagedattention"})))),
    ("find_keywords", lambda: find_keywords(FindKeywordsInput(
        texts=["vLLM"] * 100 + ["pip install vllm", README_PATH]))),
    ("content_hash", lambda: content_hash(ContentHashInput(
        content=README_PATH.encode()))),
    ("keywords_hash", lambda: keywords_hash(KeywordsHashInput(
        keywords=frozenset({"qwen", "minilm", "loras"})))),
    ("has_valid_range", lambda: MinimalSource(
        file_path=README_PATH, first_character_index=0,
        last_character_index=10).has_valid_range(10)),
    ("chunk", lambda: Chunk(
        id=f"{README_PATH}:0-10", text="# vLLM\n\nEa", max_chunk_size=10,
        header=README_PATH,
        source={"file_path": README_PATH, "first_character_index": 0,
                "last_character_index": 10})),
    ("chunk_text_input", lambda: ChunkTextInput(
        text="# vLLM\n\nEasy, fast LLM serving", file_path=README_PATH,
        max_chunk_size=10)),
    ("index_settings", lambda: IndexSettings(
        max_chunk_size=2000, embedding_model=EMBEDDING_MODEL)),
    ("rag_dataset", lambda: RagDataset.model_validate_json(
        '{"rag_questions": [{"question": "%s"}]}' % README_PATH)),
    ("student_results", lambda: StudentSearchResults(
        search_results=[], k=5, processed_dir=DEFAULT_PROCESSED_DIR)),
    ("health_status", lambda: HealthStatus(
        index_loaded=False, loaded_version=None, active_version=None,
        action_suggest=None)),
]


@pytest.mark.parametrize("name, call", SHARED_CALLS,
                         ids=[name for name, _ in SHARED_CALLS])
def test_shared_works_without_files_or_network(
    no_io: None, name: str, call: Callable[[], Any]
) -> None:
    """acceptance MUST NOT 2: works only with what it receives."""
    assert call() is not None


def test_shared_code_never_calls_open() -> None:
    """acceptance MUST NOT 2; constraints 16: no open() in src/shared."""
    calls = []
    for path, tree in parsed_files():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = getattr(func, "id", getattr(func, "attr", ""))
                if name in {"open", "read_text", "read_bytes", "write_text",
                            "write_bytes", "mkdir", "makedirs", "touch"}:
                    calls.append("%s:%d %s" % (path.name, node.lineno, name))
    assert calls == []


# --- constraints 2: type hints and docstrings ---


def test_every_shared_module_class_and_function_has_a_docstring() -> None:
    """constraints 2: PEP 257 docstrings on the whole of src/shared."""
    missing: List[str] = []
    for path, tree in parsed_files():
        if path.name != "__init__.py" and ast.get_docstring(tree) is None:
            missing.append(path.name)
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
                if ast.get_docstring(node) is None:
                    missing.append("%s:%s" % (path.name, node.name))
    assert missing == []


def test_every_shared_function_has_type_hints() -> None:
    """constraints 2: type hints on parameters and returns."""
    untyped: List[str] = []
    for path, tree in parsed_files():
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            arguments = (node.args.posonlyargs + node.args.args
                         + node.args.kwonlyargs)
            if node.args.vararg:
                arguments.append(node.args.vararg)
            if node.args.kwarg:
                arguments.append(node.args.kwarg)
            for index, argument in enumerate(arguments):
                if index == 0 and argument.arg in {"self", "cls"}:
                    continue
                if argument.annotation is None:
                    untyped.append("%s:%s(%s)" % (path.name, node.name,
                                                  argument.arg))
            typed_init = node.name == "__init__" and len(arguments) > 1
            if node.returns is None and not typed_init:
                untyped.append("%s:%s -> ?" % (path.name, node.name))
    assert untyped == []
