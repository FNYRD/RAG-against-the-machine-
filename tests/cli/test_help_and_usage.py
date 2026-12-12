"""Help listing and Fire usage errors of the cli (block 17).

Project imports: none needed in this file.
"""

import re
from pathlib import Path
from typing import List

import pytest

from cli_helpers import (
    COMMANDS,
    QUERY,
    CliRun,
    CliRunner,
    ProcessRun,
    Spies,
    run_module,
)

HELP_SECTIONS: List[str] = ["COMMANDS", "GROUPS", "VALUES"]
HELP_ENTRY: "re.Pattern[str]" = re.compile(r"^ {5}([A-Za-z_]\w*)\s*$")

USAGE_ERRORS: List[List[str]] = [
    ["serach", QUERY, "--k", "5"],
    ["search", QUERY],
    ["search", "--k", "5"],
    ["search", QUERY, "--k", "5", "--top_k", "5"],
    ["index", "--chunk_size", "500"],
    ["answer", QUERY],
    ["evaluate", "--dataset_path", "data/datasets/x.json"],
    ["_embed", "data/processed"],
]


def listed_members(help_text: str) -> List[str]:
    """Names listed under the COMMANDS, GROUPS and VALUES sections."""
    members: List[str] = []
    section: str = ""
    for line in help_text.splitlines():
        if line and not line[0].isspace():
            section = line.strip()
            continue
        if section in HELP_SECTIONS:
            match: "re.Match[str] | None" = HELP_ENTRY.match(line)
            if match is not None:
                members.append(match.group(1))
    return members


def test_help_lists_only_the_six_commands(tmp_path: Path) -> None:
    """acceptance MUST 1; constraints 4; outputs: _embed is hidden.

    The help lists exactly index, search, search_dataset, answer,
    answer_dataset and evaluate: no _embed, no helper, no API server.
    """
    run: ProcessRun = run_module(["--help"], tmp_path)
    listed: List[str] = listed_members(run.out + run.err)
    assert sorted(listed) == sorted(COMMANDS)


@pytest.mark.parametrize("command", COMMANDS)
def test_each_command_answers_to_help(tmp_path: Path, command: str) -> None:
    """constraints 4: each of the six commands answers to --help."""
    run: ProcessRun = run_module([command, "--help"], tmp_path)
    assert run.code == 0


@pytest.mark.parametrize("args", USAGE_ERRORS)
def test_usage_error_exits_two(
    cli: CliRunner, spies: Spies, args: List[str]
) -> None:
    """acceptance MUST 4: a Fire usage error keeps exit code 2.

    Misspelled command, k missing (block 1: k has no default), query
    missing, unknown option, required path missing, _embed incomplete.
    """
    run: CliRun = cli.run(*args)
    assert run.code == 2


@pytest.mark.parametrize("args", USAGE_ERRORS)
def test_usage_error_runs_nothing(
    cli: CliRunner, spies: Spies, tmp_path: Path, args: List[str]
) -> None:
    """outputs: main(), on a Fire usage error nothing runs.

    No service is called and nothing (run log, output folder) is created.
    """
    cli.run(*args)
    assert spies.all_calls() == []
    assert list(tmp_path.iterdir()) == []
