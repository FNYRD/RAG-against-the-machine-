"""Tests of find_paths (block 2, path_finder), written to break it."""

import builtins
import io
import os
import typing
from pathlib import Path
from typing import Any, Callable, List, Tuple

import pytest

from src.indexing.path_finder import find_paths
from src.shared.models import FindPathsInput

MakeFiles = Callable[..., None]
MakeDirs = Callable[[List[str]], None]
Lock = Callable[[str], Path]

VLLM = "data/raw/vllm-0.10.1"

INDEXED_VLLM = [
    f"{VLLM}/.github/PULL_REQUEST_TEMPLATE.md",
    f"{VLLM}/CMakeLists.txt",
    f"{VLLM}/README.md",
    f"{VLLM}/docs/features/lora.md",
    f"{VLLM}/examples/offline_inference/basic/basic.py",
    f"{VLLM}/requirements/common.txt",
    f"{VLLM}/vllm/__init__.py",
    f"{VLLM}/vllm/engine/llm_engine.py",
    f"{VLLM}/vllm/lora/models.py",
]

NOT_INDEXED_VLLM = [
    f"{VLLM}/.gitignore",
    f"{VLLM}/Dockerfile",
    f"{VLLM}/pyproject.toml",
    f"{VLLM}/csrc/attention/attention_kernels.cu",
    f"{VLLM}/docs/assets/logos/vllm-logo-text-light.png",
    f"{VLLM}/vllm/__pycache__/__init__.cpython-310.pyc",
    f"{VLLM}/vllm/py.typed",
    f"{VLLM}/vllm/model_executor/layers/fused_moe/configs/"
    "E=8,N=14336,device_name=NVIDIA_H100.json",
]


def run(raw_dir: str) -> Tuple[List[str], List[str]]:
    """Call find_paths with raw_dir wrapped in its input model."""
    return find_paths(FindPathsInput(raw_dir=raw_dir))


def run_error(raw_dir: str) -> str:
    """Call find_paths expecting FileNotFoundError; return its message."""
    with pytest.raises(FileNotFoundError) as excinfo:
        run(raw_dir)
    return str(excinfo.value)


def spell(spelling: str, absolute: Path) -> str:
    """Replace the ABSOLUTE marker of a spelling with an absolute path."""
    return spelling.replace("ABSOLUTE", str(absolute))


# --- acceptance MUST 1 -------------------------------------------------


def test_returns_exactly_the_indexed_files_of_a_vllm_tree(
    make_files: MakeFiles,
) -> None:
    """Acceptance MUST 1; descriptions 1 (vllm-0.10.1 files)."""
    make_files(INDEXED_VLLM + NOT_INDEXED_VLLM)
    assert run("data/raw") == (sorted(INDEXED_VLLM), [])


def test_excludes_extensions_not_in_lowercase(make_files: MakeFiles) -> None:
    """Acceptance MUST 1 (only .py, .md or .txt in lowercase)."""
    make_files([
        f"{VLLM}/docs/README.MD",
        f"{VLLM}/tools/Setup.Py",
        f"{VLLM}/requirements/Cuda.TXT",
        f"{VLLM}/docs/index.Md",
        f"{VLLM}/docs/lora.md",
    ])
    assert run("data/raw")[0] == [f"{VLLM}/docs/lora.md"]


def test_excludes_lookalike_extensions(make_files: MakeFiles) -> None:
    """Acceptance MUST 1 (the name must end in .py, .md or .txt)."""
    make_files([
        f"{VLLM}/vllm/__pycache__/utils.cpython-310.pyc",
        f"{VLLM}/vllm/_custom_ops.pyi",
        f"{VLLM}/docs/index.mdx",
        f"{VLLM}/docs/lora.md.bak",
        f"{VLLM}/notes.txt~",
        f"{VLLM}/setup_py",
        f"{VLLM}/README",
        f"{VLLM}/docs/lora.md ",
        f"{VLLM}/vllm/utils.py",
    ])
    assert run("data/raw")[0] == [f"{VLLM}/vllm/utils.py"]


def test_lists_files_named_only_by_extension(make_files: MakeFiles) -> None:
    """Outputs: find_paths (a file named ".md" counts)."""
    names = [f"{VLLM}/.md", f"{VLLM}/.py", f"{VLLM}/.txt"]
    make_files(names)
    assert run("data/raw")[0] == names


def test_lists_name_with_two_indexed_extensions(
    make_files: MakeFiles,
) -> None:
    """Acceptance MUST 1 (a name ending in .txt is kept)."""
    names = [f"{VLLM}/docs/lora.md.txt", f"{VLLM}/docs/lora.py.md"]
    make_files(names)
    assert run("data/raw")[0] == names


def test_walks_folder_named_like_indexed_file_without_listing_it(
    make_files: MakeFiles, make_dirs: MakeDirs
) -> None:
    """Outputs: find_paths (a folder named "x.md" is not listed)."""
    make_dirs([f"{VLLM}/docs/empty.md"])
    make_files([f"{VLLM}/docs/notes.md/inner.txt"])
    assert run("data/raw") == ([f"{VLLM}/docs/notes.md/inner.txt"], [])


def test_lists_hidden_files_and_files_in_hidden_folders(
    make_files: MakeFiles,
) -> None:
    """Acceptance MUST 1 (hidden ones included)."""
    hidden = [
        f"{VLLM}/.buildkite/scripts/run-benchmarks.py",
        f"{VLLM}/.github/workflows/scripts/build.txt",
        f"{VLLM}/docs/.hidden_notes.md",
    ]
    make_files(hidden)
    assert run("data/raw")[0] == sorted(hidden)


def test_lists_empty_files(make_files: MakeFiles) -> None:
    """Outputs: find_paths (empty files are listed)."""
    make_files([f"{VLLM}/vllm/lora/__init__.py"], content="")
    assert run("data/raw")[0] == [f"{VLLM}/vllm/lora/__init__.py"]


def test_lists_deeply_nested_file(make_files: MakeFiles) -> None:
    """Acceptance MUST 1 (files of every readable subfolder)."""
    levels = "/".join(f"level{i}" for i in range(12))
    deep = f"{VLLM}/{levels}/kernel.py"
    make_files([deep])
    assert run("data/raw")[0] == [deep]


def test_reports_locked_subfolder_in_non_permission_dir(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST 1 (non_permission_dir: unreadable folders)."""
    make_files([f"{VLLM}/README.md", f"{VLLM}/docs/private/lora.md"])
    lock(f"{VLLM}/docs/private")
    assert run("data/raw")[1] == [f"{VLLM}/docs/private"]


def test_does_not_list_content_of_locked_subfolder(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST 1 (only files of the subfolders it can read)."""
    make_files([f"{VLLM}/README.md", f"{VLLM}/docs/private/lora.md"])
    lock(f"{VLLM}/docs/private")
    assert run("data/raw")[0] == [f"{VLLM}/README.md"]


def test_non_permission_dir_is_empty_list_without_locked_folders(
    make_files: MakeFiles,
) -> None:
    """Outputs: find_paths (non_permission_dir is [] when none)."""
    make_files(INDEXED_VLLM)
    result = run("data/raw")[1]
    assert isinstance(result, list) and result == []


def test_locked_file_is_never_in_non_permission_dir(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Outputs: find_paths (a file is never in non_permission_dir)."""
    make_files([f"{VLLM}/docs/lora.md", f"{VLLM}/vllm/secret.py"])
    lock(f"{VLLM}/vllm/secret.py")
    assert run("data/raw")[1] == []


def test_non_permission_dir_written_like_paths_with_absolute_raw_dir(
    project_root: Path, make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST 1 and MUST 2 (written like the paths)."""
    make_files([f"{VLLM}/README.md", f"{VLLM}/docs/private/lora.md"])
    lock(f"{VLLM}/docs/private")
    raw_dir = str(project_root / "data" / "raw")
    assert run(raw_dir)[1] == [f"{VLLM}/docs/private"]


def test_non_permission_dir_sorted_like_paths(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST 1 and MUST 3 (sorted with sorted)."""
    locked = ["data/raw/a-b", "data/raw/a", "data/raw/Z", "data/raw/docs/a_b"]
    make_files(["data/raw/lora.md"] + [f"{d}/x.md" for d in locked])
    for folder in locked:
        lock(folder)
    assert run("data/raw")[1] == sorted(locked)


# --- acceptance MUST 2 -------------------------------------------------


@pytest.mark.parametrize(
    "spelling",
    [
        "data/raw",
        "./data/raw/",
        "data/raw/",
        "./data/raw",
        "ABSOLUTE",
        "ABSOLUTE/",
    ],
)
def test_same_paths_for_each_spelling_of_raw_dir(
    project_root: Path, make_files: MakeFiles, spelling: str
) -> None:
    """Acceptance MUST 2 (data/raw, ./data/raw/ or absolute)."""
    make_files(INDEXED_VLLM)
    raw_dir = spell(spelling, project_root / "data" / "raw")
    assert run(raw_dir) == (sorted(INDEXED_VLLM), [])


def test_gives_the_acceptance_example_path(
    project_root: Path, make_files: MakeFiles
) -> None:
    """Acceptance MUST 2 (e.g. data/raw/vllm-0.10.1/docs/.../lora.md)."""
    make_files([f"{VLLM}/docs/features/lora.md"])
    assert run(str(project_root / "data" / "raw"))[0] == [
        "data/raw/vllm-0.10.1/docs/features/lora.md"
    ]


def test_raw_dir_dot_gives_paths_without_prefix(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Outputs: find_paths (raw_dir "." gives paths such as "a.md")."""
    make_files(["a.md", "docs/lora.md", "locked/x.md"])
    lock("locked")
    assert run(".") == (["a.md", "docs/lora.md"], ["locked"])


@pytest.mark.parametrize("spelling", ["../corpus", "../corpus/", "ABSOLUTE"])
def test_folder_outside_cwd_gives_parent_relative_paths(
    project_root: Path, make_files: MakeFiles, spelling: str
) -> None:
    """Outputs: find_paths (a folder outside the cwd gives ../)."""
    make_files(["../corpus/docs/lora.md"])
    raw_dir = spell(spelling, project_root.parent / "corpus")
    assert run(raw_dir)[0] == ["../corpus/docs/lora.md"]


def test_non_permission_dir_relative_for_folder_outside_cwd(
    project_root: Path, make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST 1 and MUST 2; outputs: find_paths (../)."""
    make_files(["../corpus/docs/lora.md", "../corpus/locked/x.md"])
    lock("../corpus/locked")
    raw_dir = str(project_root.parent / "corpus")
    assert run(raw_dir)[1] == ["../corpus/locked"]


# --- acceptance MUST 3 -------------------------------------------------


def test_paths_follow_python_sorted_order(make_files: MakeFiles) -> None:
    """Acceptance MUST 3 (sorted: dot and capitals before lowercase)."""
    tricky = [
        "data/raw/a-b/x.md",
        "data/raw/a/x.md",
        "data/raw/a.md",
        "data/raw/a0.md",
        "data/raw/Lora.md",
        "data/raw/_b.md",
        "data/raw/.hidden.md",
        "data/raw/Z/y.py",
        "data/raw/a/B.txt",
        "data/raw/a/c/d.py",
    ]
    make_files(tricky)
    assert run("data/raw")[0] == sorted(tricky)


def test_same_folder_gives_same_list_on_repeated_calls(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST 3 (same folder, same list in the same order)."""
    make_files(INDEXED_VLLM + [f"{VLLM}/locked/x.md"])
    lock(f"{VLLM}/locked")
    first = run("data/raw")
    assert all(run("data/raw") == first for _ in range(5))


# --- acceptance MUST 4 -------------------------------------------------


def test_missing_folder_raises_with_exact_message(
    project_root: Path,
) -> None:
    """Acceptance MUST 4 (folder does not exist); spec 4.1 case 2."""
    assert run_error("data/raw") == "data/raw not found or empty"


@pytest.mark.parametrize(
    "raw_file", [f"{VLLM}/README.md", f"{VLLM}/pyproject.toml"]
)
def test_file_instead_of_folder_raises(
    make_files: MakeFiles, raw_file: str
) -> None:
    """Acceptance MUST 4 (raw folder is not a folder)."""
    make_files([raw_file])
    assert run_error(raw_file) == f"{raw_file} not found or empty"


def test_empty_folder_raises(make_dirs: MakeDirs) -> None:
    """Acceptance MUST 4 (no .py, .md or .txt file is found)."""
    make_dirs(["data/raw"])
    assert run_error("data/raw") == "data/raw not found or empty"


def test_folder_without_indexed_file_raises(
    make_files: MakeFiles, make_dirs: MakeDirs
) -> None:
    """Acceptance MUST 4 (only non-matching files and x.md folders)."""
    make_files(NOT_INDEXED_VLLM + [f"{VLLM}/docs/README.MD"])
    make_dirs([f"{VLLM}/docs/features.md", f"{VLLM}/empty/sub"])
    assert run_error("data/raw") == "data/raw not found or empty"


def test_empty_text_raises(project_root: Path) -> None:
    """Outputs: find_paths (empty text raises FileNotFoundError)."""
    assert run_error("") == " not found or empty"


@pytest.mark.parametrize(
    "raw_dir", ["./data/raw/", "data//raw", "data/raw/."]
)
def test_message_keeps_raw_dir_exactly_as_received(
    project_root: Path, raw_dir: str
) -> None:
    """Acceptance MUST 4 (message starts with the received folder)."""
    assert run_error(raw_dir) == f"{raw_dir} not found or empty"


def test_message_keeps_absolute_raw_dir(project_root: Path) -> None:
    """Acceptance MUST 4 (an absolute folder is not rewritten)."""
    raw_dir = str(project_root / "data" / "raw")
    assert run_error(raw_dir) == f"{raw_dir} not found or empty"


@pytest.mark.parametrize(
    "raw_dir",
    [
        "data/raw/" + "n" * 300,
        "data/raw/" + "/".join(["d" * 250] * 5),
    ],
    ids=["long-name", "long-path"],
)
def test_path_too_long_raises(make_dirs: MakeDirs, raw_dir: str) -> None:
    """Outputs: find_paths (path too long raises FileNotFoundError)."""
    make_dirs(["data/raw"])
    assert run_error(raw_dir) == f"{raw_dir} not found or empty"


def test_message_lists_locked_folder_when_no_file_found(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST 4 (no permission suffix when the list is set)."""
    make_files([f"{VLLM}/pyproject.toml", f"{VLLM}/docs/lora.md"])
    lock(f"{VLLM}/docs")
    assert run_error("data/raw") == (
        f"data/raw not found or empty (no permission: {VLLM}/docs)"
    )


def test_message_lists_several_locked_folders_sorted(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST 4 (sorted, separated by a comma and a space)."""
    locked = ["data/raw/a-b", "data/raw/a", "data/raw/Z"]
    make_files(["data/raw/setup.cfg"] + [f"{d}/x.md" for d in locked])
    for folder in locked:
        lock(folder)
    assert run_error("data/raw") == (
        "data/raw not found or empty "
        "(no permission: data/raw/Z, data/raw/a, data/raw/a-b)"
    )


@pytest.mark.parametrize("spelling", ["data/raw", "./data/raw/", "ABSOLUTE"])
def test_message_when_raw_dir_itself_is_locked(
    project_root: Path, make_files: MakeFiles, lock: Lock, spelling: str
) -> None:
    """Outputs: find_paths (suffix also when raw_dir is locked)."""
    make_files(INDEXED_VLLM)
    lock("data/raw")
    raw_dir = spell(spelling, project_root / "data" / "raw")
    assert run_error(raw_dir) == (
        f"{raw_dir} not found or empty (no permission: data/raw)"
    )


def test_message_mixes_absolute_raw_dir_and_relative_locked_folder(
    project_root: Path, make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST 2 and MUST 4 (raw_dir as received)."""
    make_files([f"{VLLM}/Dockerfile", f"{VLLM}/vllm/engine/llm_engine.py"])
    lock(f"{VLLM}/vllm")
    raw_dir = str(project_root / "data" / "raw") + "/"
    assert run_error(raw_dir) == (
        f"{raw_dir} not found or empty (no permission: {VLLM}/vllm)"
    )


# --- acceptance MUST NOT 1 ---------------------------------------------


def test_locked_file_is_listed_in_paths(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST NOT 1 (a file without read permission)."""
    make_files([f"{VLLM}/docs/lora.md", f"{VLLM}/vllm/secret.py"])
    lock(f"{VLLM}/vllm/secret.py")
    assert run("data/raw")[0] == [
        f"{VLLM}/docs/lora.md",
        f"{VLLM}/vllm/secret.py",
    ]


def test_opens_no_file(
    project_root: Path,
    make_files: MakeFiles,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acceptance MUST NOT 1 (never opens or reads a file)."""
    make_files(INDEXED_VLLM + NOT_INDEXED_VLLM)
    opened: List[str] = []
    real_open = builtins.open
    real_os_open = os.open

    def spy_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        """Record the file and open it with open."""
        if not isinstance(file, int) and os.path.isfile(file):
            opened.append(os.fspath(file))
        return real_open(file, *args, **kwargs)

    def spy_os_open(
        path: Any, flags: int, *args: Any, **kwargs: Any
    ) -> int:
        """Record the file and open it with os.open."""
        if not isinstance(path, int) and os.path.isfile(path):
            opened.append(os.fspath(path))
        return real_os_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_open)
    monkeypatch.setattr(os, "open", spy_os_open)
    run("data/raw")
    monkeypatch.undo()
    assert opened == []


# --- outputs: find_paths -----------------------------------------------


def test_returns_tuple_of_two_lists_of_str(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Outputs: find_paths (returns Tuple[List[str], List[str]])."""
    make_files([f"{VLLM}/README.md", f"{VLLM}/locked/x.md"])
    lock(f"{VLLM}/locked")
    result = run("data/raw")
    assert (
        isinstance(result, tuple)
        and len(result) == 2
        and all(isinstance(part, list) for part in result)
        and all(type(item) is str for part in result for item in part)
    )


@pytest.mark.parametrize("wrong", ["data/raw", None])
def test_passing_value_instead_of_model_raises_attribute_error(
    make_files: MakeFiles, wrong: Any
) -> None:
    """Outputs: find_paths (a str or None instead of the model)."""
    make_files(INDEXED_VLLM)
    with pytest.raises(AttributeError):
        find_paths(typing.cast(Any, wrong))


def test_two_arguments_raise_type_error(make_files: MakeFiles) -> None:
    """Outputs: find_paths (two arguments raise TypeError)."""
    make_files(INDEXED_VLLM)
    data = FindPathsInput(raw_dir="data/raw")
    with pytest.raises(TypeError):
        typing.cast(Any, find_paths)(data, data)


def test_accepts_str_subclass_raw_dir(make_files: MakeFiles) -> None:
    """Outputs: FindPathsInput (accepts str subclasses) in find_paths."""

    class RawDir(str):
        """A str subclass, as a CLI layer could pass."""

    make_files(INDEXED_VLLM)
    data = FindPathsInput(raw_dir=RawDir("data/raw"))
    assert find_paths(data) == (sorted(INDEXED_VLLM), [])


def test_symlinked_subfolder_is_not_walked_and_not_reported(
    make_files: MakeFiles,
) -> None:
    """Outputs: find_paths, known limits (linked subfolder, no notice)."""
    make_files(["data/raw/docs/lora.md", "data/shared/quantization.md"])
    os.symlink("../shared", "data/raw/shared-link")
    assert run("data/raw") == (["data/raw/docs/lora.md"], [])


def test_symlinked_raw_dir_is_walked_and_keeps_link_name(
    make_files: MakeFiles,
) -> None:
    """Outputs: find_paths, known limits (raw_dir may be a link)."""
    make_files(["data/raw/docs/lora.md"])
    os.symlink("raw", "data/raw-link")
    assert run("data/raw-link") == (["data/raw-link/docs/lora.md"], [])


def test_link_to_file_is_listed(make_files: MakeFiles) -> None:
    """Outputs: find_paths, known limits (a link to a file is listed)."""
    make_files(["data/raw/docs/lora.md", "data/outside/real.md"])
    os.symlink("../../outside/real.md", "data/raw/docs/alias.md")
    assert run("data/raw")[0] == [
        "data/raw/docs/alias.md",
        "data/raw/docs/lora.md",
    ]


def test_broken_link_with_matching_name_is_listed(
    make_files: MakeFiles,
) -> None:
    """Outputs: find_paths, known limits (a matching broken link)."""
    make_files(["data/raw/docs/lora.md"])
    os.symlink("../../outside/gone.md", "data/raw/docs/broken.md")
    assert run("data/raw")[0] == [
        "data/raw/docs/broken.md",
        "data/raw/docs/lora.md",
    ]


def test_null_character_raises_value_error(make_files: MakeFiles) -> None:
    """Outputs: find_paths, known limits (null character: ValueError)."""
    make_files(INDEXED_VLLM)
    with pytest.raises(ValueError):
        run("data/raw\x00")


def test_lone_surrogate_raises_unicode_encode_error(
    make_files: MakeFiles,
) -> None:
    """Outputs: find_paths, known limits (lone surrogate)."""
    make_files(INDEXED_VLLM)
    with pytest.raises(UnicodeEncodeError):
        run("data/raw/\ud800")


def test_raw_dir_changed_to_int_after_creation_raises_type_error(
    make_files: MakeFiles,
) -> None:
    """Outputs: find_paths, known limits (raw_dir changed to int)."""
    make_files(INDEXED_VLLM)
    data = FindPathsInput(raw_dir="data/raw")
    setattr(data, "raw_dir", 5)
    with pytest.raises(TypeError):
        find_paths(data)


# --- sequences (state between calls) -----------------------------------


def test_unlocked_folder_is_walked_on_next_call(
    project_root: Path, make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST 1 (no state kept: an unlocked folder is walked)."""
    make_files([f"{VLLM}/README.md", f"{VLLM}/docs/lora.md"])
    locked = lock(f"{VLLM}/docs")
    run("data/raw")
    locked.chmod(0o755)
    assert run("data/raw") == (
        [f"{VLLM}/README.md", f"{VLLM}/docs/lora.md"],
        [],
    )


def test_new_file_appears_on_next_call(make_files: MakeFiles) -> None:
    """Acceptance MUST 1 (each call walks again, nothing cached)."""
    make_files([f"{VLLM}/README.md"])
    run("data/raw")
    make_files([f"{VLLM}/docs/lora.md"])
    assert run("data/raw")[0] == [
        f"{VLLM}/README.md",
        f"{VLLM}/docs/lora.md",
    ]


def test_consecutive_calls_on_different_folders_do_not_mix(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST 1 (each result only holds its own folder)."""
    make_files([
        "data/raw/docs/lora.md",
        "data/raw/locked/x.md",
        "corpus/vllm/a.py",
    ])
    lock("data/raw/locked")
    run("data/raw")
    assert run("corpus/vllm") == (["corpus/vllm/a.py"], [])


def test_valid_call_after_failed_call_is_unaffected(
    make_files: MakeFiles, lock: Lock
) -> None:
    """Acceptance MUST 4 (an error leaves no state for the next call)."""
    make_files(["data/broken/locked/x.md", "data/raw/docs/lora.md"])
    lock("data/broken/locked")
    run_error("data/broken")
    assert run("data/raw") == (["data/raw/docs/lora.md"], [])


# --- volume ------------------------------------------------------------


def test_large_vllm_like_tree_is_complete_and_sorted(
    make_files: MakeFiles,
) -> None:
    """Descriptions 1 and acceptance MUST 3 (thousands of files)."""
    names = (
        [f"Layer{j:02d}.py" for j in range(10)]
        + [f"layer_{j:02d}.md" for j in range(10)]
        + [f"layer-{j:02d}.txt" for j in range(10)]
    )
    indexed = [
        f"{VLLM}/vllm/model_{i:03d}/{name}"
        for i in range(100)
        for name in names
    ]
    pycache = [
        f"{VLLM}/vllm/model_{i:03d}/__pycache__/x.pyc" for i in range(100)
    ]
    make_files(indexed + pycache)
    assert run("data/raw") == (sorted(indexed), [])
