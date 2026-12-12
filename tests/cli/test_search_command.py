"""The search command of the cli (block 17): its StudentSearchResults file.

Project imports added by the work agent: StudentSearchResults, SearchOutput.
"""

import errno
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from cli_helpers import (
    QUERY,
    SEARCH_FILE_NAME,
    SEARCH_SAVED_PREFIX,
    SEARCH_STAMP_FORMAT,
    SOURCE_CODE,
    SOURCE_DOCS,
    CliRun,
    CliRunner,
    ReplaceSpy,
    Spies,
    files_under,
    saved_path,
    taken_search_stems,
)

from src.shared.models import SearchOutput, StudentSearchResults

SAVE: str = "out/search"


def run_search(cli: CliRunner, k: str = "5") -> CliRun:
    """Run search with the prefix caching question into SAVE."""
    return cli.run("search", QUERY, "--k", k, "--save_directory", SAVE)


def read_results(path: Path) -> Any:
    """Load a written file as a StudentSearchResults."""
    text: str = path.read_text(encoding="utf-8")
    return StudentSearchResults.model_validate_json(text)


def only_file(folder: Path) -> Path:
    """The single file of a folder; fails if there is not exactly one."""
    written: List[Path] = files_under(folder)
    assert len(written) == 1, written
    return written[0]


def test_search_stdout_is_only_the_confirmation(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 2: stdout is one line with the path of the file."""
    run: CliRun = run_search(cli)
    written: Path = only_file(tmp_path / SAVE)
    expected: str = SEARCH_SAVED_PREFIX
    printed: Path = saved_path(run.out, expected)
    assert (len(run.out.splitlines()), printed.resolve()) == (
        1, written.resolve()
    )


def test_search_exits_zero(cli: CliRunner, spies: Spies) -> None:
    """acceptance MUST 4: a search that writes its file exits with 0."""
    assert run_search(cli).code == 0


def test_search_file_is_valid_student_search_results(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """constraints 5: the written JSON validates as StudentSearchResults."""
    run_search(cli)
    read_results(only_file(tmp_path / SAVE))


def test_search_file_holds_question_sources_and_k(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3: one result with the question, sources and k."""
    run_search(cli, k="5")
    results: Any = read_results(only_file(tmp_path / SAVE))
    entry: Any = results.search_results[0]
    assert (
        len(results.search_results),
        entry.question,
        entry.retrieved_sources,
        results.k,
    ) == (1, QUERY, [SOURCE_DOCS, SOURCE_CODE], 5)


def test_search_result_has_only_its_three_fields(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """outputs: search; each result has question_id, question, sources."""
    run_search(cli)
    raw: Dict[str, Any] = json.loads(
        only_file(tmp_path / SAVE).read_text(encoding="utf-8")
    )
    assert set(raw["search_results"][0]) == {
        "question_id", "question", "retrieved_sources"
    }


def test_search_gives_a_new_question_id_each_run(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3: every run creates a new, non-empty question_id."""
    run_search(cli)
    run_search(cli)
    ids: List[str] = [
        read_results(path).search_results[0].question_id
        for path in files_under(tmp_path / SAVE)
    ]
    assert len(ids) == 2 and all(ids) and ids[0] != ids[1]


def test_search_k_zero_writes_empty_sources(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """outputs: block 14 search, k = 0 gives [] and the file keeps k 0."""
    spies.search.result = SearchOutput(sources=[])
    run_search(cli, k="0")
    results: Any = read_results(only_file(tmp_path / SAVE))
    assert (results.k, results.search_results[0].retrieved_sources) == (
        0, []
    )


def test_search_keeps_k_above_found_sources(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """outputs: block 14 search, k > N keeps k and the N sources found."""
    spies.search.result = SearchOutput(sources=[SOURCE_DOCS])
    run_search(cli, k="10")
    results: Any = read_results(only_file(tmp_path / SAVE))
    assert (results.k, results.search_results[0].retrieved_sources) == (
        10, [SOURCE_DOCS]
    )


def test_search_file_name_has_date_and_time(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3: named search_<YYYY-MM-DD>_<HH-MM-SS>.json now."""
    before: List[datetime] = [datetime.now(), datetime.now(timezone.utc)]
    run_search(cli)
    name: str = only_file(tmp_path / SAVE).name
    match: Any = SEARCH_FILE_NAME.match(name)
    assert match is not None and match.group("suffix") is None
    stamp: datetime = datetime.strptime(
        match.group("stamp"), SEARCH_STAMP_FORMAT
    )
    gaps: List[float] = [
        abs((stamp - moment.replace(tzinfo=None)).total_seconds())
        for moment in before
    ]
    assert min(gaps) <= 60


def precreate(folder: Path, names: List[str]) -> Dict[Path, str]:
    """Write a sentinel file for each name; return path -> content."""
    folder.mkdir(parents=True, exist_ok=True)
    contents: Dict[Path, str] = {}
    for name in names:
        target: Path = folder / name
        text: str = json.dumps({"sentinel": name})
        target.write_text(text, encoding="utf-8")
        contents[target] = text
    return contents


def new_files(folder: Path, old: Dict[Path, str]) -> List[Path]:
    """Files of folder that were not in old."""
    return [path for path in files_under(folder) if path not in old]


def test_search_takes_suffix_2_when_name_is_taken(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3: a taken search_<date>_<time>.json gives _2."""
    stems: List[str] = taken_search_stems(5, 60)
    old: Dict[Path, str] = precreate(
        tmp_path / SAVE, [stem + ".json" for stem in stems]
    )
    expected: List[str] = [stem + "_2.json" for stem in stems]
    run_search(cli)
    names: List[str] = [path.name for path in new_files(tmp_path / SAVE, old)]
    assert len(names) == 1 and names[0] in expected


def test_search_takes_suffix_3_when_2_is_taken(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3: with the name and its _2 taken, it writes _3."""
    stems: List[str] = taken_search_stems(5, 60)
    taken: List[str] = [stem + ".json" for stem in stems]
    taken.extend(stem + "_2.json" for stem in stems)
    old: Dict[Path, str] = precreate(tmp_path / SAVE, taken)
    expected: List[str] = [stem + "_3.json" for stem in stems]
    run_search(cli)
    names: List[str] = [path.name for path in new_files(tmp_path / SAVE, old)]
    assert len(names) == 1 and names[0] in expected


def test_search_never_overwrites_an_existing_file(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3: files already in the folder keep their content."""
    stems: List[str] = taken_search_stems(5, 60)
    old: Dict[Path, str] = precreate(
        tmp_path / SAVE, [stem + ".json" for stem in stems]
    )
    run_search(cli)
    current: Dict[Path, str] = {
        path: path.read_text(encoding="utf-8") for path in old
    }
    assert current == old


def test_two_searches_in_a_row_write_two_files(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3: a second run in the same second gets its own file.
    """
    run_search(cli)
    run_search(cli)
    assert len(files_under(tmp_path / SAVE)) == 2


def test_search_creates_missing_nested_save_directory(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3: a missing nested --save_directory is created."""
    nested: str = "data/output/search_results/runs/2026-12-12"
    cli.run("search", QUERY, "--k", "5", "--save_directory", nested)
    assert len(files_under(tmp_path / nested)) == 1


def test_search_writes_its_file_only_in_save_directory(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3: the only JSON written is the one of SAVE."""
    run_search(cli)
    written: List[Path] = [
        path for path in files_under(tmp_path) if path.suffix == ".json"
    ]
    assert [path.parent for path in written] == [tmp_path / SAVE]


def test_search_activates_its_file_with_os_replace(
    cli: CliRunner,
    spies: Spies,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """acceptance MUST 3: written apart, then moved in with os.replace."""
    replaced: ReplaceSpy = ReplaceSpy(monkeypatch)
    run_search(cli)
    final: Path = only_file(tmp_path / SAVE).resolve()
    moves: List[str] = [
        source for source, target in replaced.calls
        if Path(target).resolve() == final
    ]
    assert len(moves) == 1 and Path(moves[0]).resolve() != final


def test_save_directory_that_is_a_file_fails_before_searching(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3: a save path that is a file stops before search."""
    blocker: Path = tmp_path / "out"
    blocker.write_text("not a folder", encoding="utf-8")
    run: CliRun = cli.run(
        "search", QUERY, "--k", "5", "--save_directory", "out"
    )
    assert (run.code, spies.search.calls) == (1, [])


def test_read_only_save_directory_fails_before_searching(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3: a folder without write permission is an error."""
    if os.geteuid() == 0:
        pytest.skip("root writes in any folder")
    locked: Path = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        run: CliRun = cli.run(
            "search", QUERY, "--k", "5", "--save_directory", "locked"
        )
    finally:
        locked.chmod(0o755)
    assert (run.code, spies.search.calls) == (1, [])


def test_unwritable_save_directory_is_one_error_line(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 4: the folder error is one line on stderr."""
    (tmp_path / "out").write_text("not a folder", encoding="utf-8")
    run: CliRun = cli.run(
        "search", QUERY, "--k", "5", "--save_directory", "out"
    )
    assert len(run.err.splitlines()) == 1
    assert run.err.startswith("error: ")


def failing_search_case(spies: Spies, case: str) -> None:
    """Prepare the search double for one way of failing."""
    errors: Dict[str, BaseException] = {
        "no_index": FileNotFoundError("run index first"),
        "no_term": ValueError("no indexed term matches the query"),
        "semantic": RuntimeError(
            "method semantic is not available: no vectors yet"
        ),
        "ctrl_c": KeyboardInterrupt(),
    }
    spies.search.error = errors[case]


@pytest.mark.parametrize(
    "case", ["no_index", "no_term", "semantic", "ctrl_c"]
)
def test_failed_search_leaves_no_file(
    cli: CliRunner, spies: Spies, tmp_path: Path, case: str
) -> None:
    """acceptance MUST NOT 2: a failed or interrupted search writes nothing.
    """
    failing_search_case(spies, case)
    run_search(cli)
    assert files_under(tmp_path / SAVE) == []


@pytest.mark.parametrize("k", ["-1", "abc"])
def test_rejected_k_leaves_no_file(
    cli: CliRunner, spies: Spies, tmp_path: Path, k: str
) -> None:
    """acceptance MUST NOT 2: a k rejected by SearchInput writes nothing."""
    run_search(cli, k=k)
    assert files_under(tmp_path / SAVE) == []


@pytest.mark.parametrize(
    "error",
    [OSError(errno.ENOSPC, "No space left on device"), KeyboardInterrupt()],
)
def test_failure_while_activating_leaves_no_partial_file(
    cli: CliRunner,
    spies: Spies,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: BaseException,
) -> None:
    """acceptance MUST NOT 2: disk full or Ctrl+C at os.replace leaves no
    file, whole or partial, in the save folder."""
    replaced: ReplaceSpy = ReplaceSpy(monkeypatch)
    replaced.error = error
    replaced.failing_folder = tmp_path / SAVE
    run_search(cli)
    assert files_under(tmp_path / SAVE) == []


@pytest.mark.parametrize(
    "error",
    [OSError(errno.ENOSPC, "No space left on device"), KeyboardInterrupt()],
)
def test_failure_while_activating_exits_one(
    cli: CliRunner,
    spies: Spies,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: BaseException,
) -> None:
    """acceptance MUST 4: disk full or Ctrl+C while writing exits with 1."""
    replaced: ReplaceSpy = ReplaceSpy(monkeypatch)
    replaced.error = error
    replaced.failing_folder = tmp_path / SAVE
    assert run_search(cli).code == 1


def test_failed_search_keeps_earlier_file(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 3 and MUST NOT 2: a later failure keeps the earlier
    file intact and adds none."""
    run_search(cli)
    earlier: Path = only_file(tmp_path / SAVE)
    content: str = earlier.read_text(encoding="utf-8")
    spies.search.error = FileNotFoundError("run index first")
    run_search(cli)
    current: Optional[str] = (
        earlier.read_text(encoding="utf-8") if earlier.exists() else None
    )
    assert (files_under(tmp_path / SAVE), current) == ([earlier], content)
