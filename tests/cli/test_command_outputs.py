"""What index, search_dataset, answer, answer_dataset and evaluate print.

Project imports added by the work agent: MinimalAnswer, AnswerOutput,
EvaluateOutput.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from cli_helpers import (
    ANSWER_RESULTS_PATH,
    COMMANDS,
    REPORT_PATH,
    SEARCH_SAVE_DIRECTORY,
    SUCCESS_ARGS,
    VERSION,
    CliRun,
    CliRunner,
    Spies,
    events_of_type,
    index_output,
    minimal_answer,
)

from src.shared.models import AnswerOutput, EvaluateOutput, MinimalAnswer

INDEX_WARNINGS: Dict[str, Any] = {
    "non_permission_dir": ["data/raw/vllm-0.10.1/private_benchmarks"],
    "skipped": {
        "data/raw/vllm-0.10.1/docs/broken_page.md": "not UTF-8",
        "data/raw/vllm-0.10.1/tests/locked_test.py": "no permission",
    },
    "load_failure": "chunks of 20261211-090000 could not be read",
}
WARNING_TEXTS: List[str] = [
    "data/raw/vllm-0.10.1/private_benchmarks",
    "data/raw/vllm-0.10.1/docs/broken_page.md",
    "data/raw/vllm-0.10.1/tests/locked_test.py",
    "chunks of 20261211-090000 could not be read",
]


@pytest.mark.parametrize("command", COMMANDS)
def test_success_exits_zero(
    cli: CliRunner, spies: Spies, command: str
) -> None:
    """acceptance MUST 4; outputs: main(), every command exits 0 on success.
    """
    run: CliRun = cli.run(*SUCCESS_ARGS[command])
    assert run.code == 0


def test_index_stdout_is_the_final_message(
    cli: CliRunner, spies: Spies
) -> None:
    """acceptance MUST 2; outputs: index, its final message on stdout."""
    run: CliRun = cli.run("index")
    assert run.out == (
        "Ingestion complete! Indexed 5241 chunks under data/processed "
        "(version 20261212-101500: 12 files reprocessed, 1430 copied)\n"
    )


def test_index_up_to_date_stdout(cli: CliRunner, spies: Spies) -> None:
    """outputs: index, an unchanged corpus prints the up to date line."""
    spies.build.result = index_output(up_to_date=True)
    run: CliRun = cli.run("index")
    assert run.out == "index already up to date: " + VERSION + "\n"


def test_index_warnings_stay_out_of_stdout(
    cli: CliRunner, spies: Spies
) -> None:
    """acceptance MUST 2: with every warning, stdout is only the message."""
    spies.build.result = index_output(**INDEX_WARNINGS)
    run: CliRun = cli.run("index")
    assert run.out.splitlines() == [
        "Ingestion complete! Indexed 5241 chunks under data/processed "
        "(version 20261212-101500: 12 files reprocessed, 1430 copied)"
    ]


def test_index_warnings_go_to_stderr(cli: CliRunner, spies: Spies) -> None:
    """acceptance MUST 2: non_permission_dir, skipped and load_failure are
    each named on stderr."""
    spies.build.result = index_output(**INDEX_WARNINGS)
    run: CliRun = cli.run("index")
    missing: List[str] = [text for text in WARNING_TEXTS
                          if text not in run.err]
    assert missing == []


def test_index_warnings_go_to_run_log(
    cli: CliRunner, spies: Spies, tmp_path: Path
) -> None:
    """acceptance MUST 2: the three kinds of warning reach the run log."""
    spies.build.result = index_output(**INDEX_WARNINGS)
    cli.run("index")
    logged: str = " ".join(
        event["message"] for event in events_of_type(
            tmp_path / "logs", "warning"
        )
    )
    missing: List[str] = [text for text in WARNING_TEXTS
                          if text not in logged]
    assert missing == []


def test_search_dataset_stdout_is_the_summary(
    cli: CliRunner, spies: Spies
) -> None:
    """acceptance MUST 2; outputs: search_dataset, two summary lines."""
    run: CliRun = cli.run(*SUCCESS_ARGS["search_dataset"])
    assert run.out.splitlines() == [
        "Processed 3 questions",
        "Saved student_search_results to "
        + SEARCH_SAVE_DIRECTORY + "/dataset_docs_public.json",
    ]


def test_answer_stdout_is_one_json_line(cli: CliRunner, spies: Spies) -> None:
    """acceptance MUST 2; outputs: answer, the MinimalAnswer on one line."""
    spies.answer.result = AnswerOutput(
        answer=minimal_answer("Pass --enable-prefix-caching to vllm serve.")
    )
    run: CliRun = cli.run(*SUCCESS_ARGS["answer"])
    assert len(run.out.splitlines()) == 1


def test_answer_stdout_is_the_service_answer(
    cli: CliRunner, spies: Spies
) -> None:
    """constraints 5; descriptions 1: stdout is the MinimalAnswer of the
    service, the same result the API gives."""
    expected: Any = minimal_answer("Pass --enable-prefix-caching.")
    spies.answer.result = AnswerOutput(answer=expected)
    run: CliRun = cli.run(*SUCCESS_ARGS["answer"])
    printed: Any = MinimalAnswer.model_validate_json(run.out.strip())
    assert printed == expected


def test_answer_with_line_breaks_stays_one_line(
    cli: CliRunner, spies: Spies
) -> None:
    """outputs: answer; a multi-line answer with code is still one line."""
    text: str = (
        "Use the engine argument:\n\n```python\n"
        "llm = LLM(model=\"Qwen/Qwen3-0.6B\", enable_prefix_caching=True)\n"
        "```\n"
    )
    spies.answer.result = AnswerOutput(answer=minimal_answer(text))
    run: CliRun = cli.run(*SUCCESS_ARGS["answer"])
    lines: List[str] = run.out.splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["answer"] == text


def test_answer_empty_answer_is_printed(cli: CliRunner, spies: Spies) -> None:
    """outputs: block 15 answer may be empty; it is still printed as JSON.
    """
    spies.answer.result = AnswerOutput(answer=minimal_answer(""))
    run: CliRun = cli.run(*SUCCESS_ARGS["answer"])
    assert json.loads(run.out)["answer"] == ""


def test_answer_dataset_stdout_is_the_summary(
    cli: CliRunner, spies: Spies
) -> None:
    """acceptance MUST 2; outputs: answer_dataset, two summary lines."""
    run: CliRun = cli.run(*SUCCESS_ARGS["answer_dataset"])
    assert run.out.splitlines() == [
        "Processed 3 questions, 1 without answer",
        "Saved student_search_results_and_answer to " + ANSWER_RESULTS_PATH,
    ]


def test_evaluate_stdout_is_recalls_and_report(
    cli: CliRunner, spies: Spies
) -> None:
    """acceptance MUST 2; outputs: evaluate, one Recall@N line per N with
    three decimals, then the report; explanations stay off stdout."""
    run: CliRun = cli.run(*SUCCESS_ARGS["evaluate"])
    assert run.out.splitlines() == [
        "Recall@1: 0.500",
        "Recall@3: 0.667",
        "Recall@5: 1.000",
        "Report: " + REPORT_PATH,
    ]


def test_evaluate_without_recalls_prints_only_report(
    cli: CliRunner, spies: Spies
) -> None:
    """outputs: evaluate; a file with k = 0 has no recall, only the report.
    """
    spies.evaluate.result = EvaluateOutput(
        report_path=REPORT_PATH,
        recalls={},
        explanations=[
            "recall@1 needs k >= 1 (file has k = 0)",
            "recall@3 needs k >= 3 (file has k = 0)",
            "recall@5 needs k >= 5 (file has k = 0)",
            "recall@10 needs k >= 10 (file has k = 0)",
        ],
        log_path="no file",
    )
    run: CliRun = cli.run(*SUCCESS_ARGS["evaluate"])
    assert run.out.splitlines() == ["Report: " + REPORT_PATH]


def test_evaluate_prints_zero_recall(cli: CliRunner, spies: Spies) -> None:
    """outputs: evaluate; a recall of 0 is printed as 0.000."""
    spies.evaluate.result = EvaluateOutput(
        report_path=REPORT_PATH,
        recalls={1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0},
        explanations=[],
        log_path="no file",
    )
    run: CliRun = cli.run(*SUCCESS_ARGS["evaluate"])
    assert run.out.splitlines() == [
        "Recall@1: 0.000",
        "Recall@3: 0.000",
        "Recall@5: 0.000",
        "Recall@10: 0.000",
        "Report: " + REPORT_PATH,
    ]
