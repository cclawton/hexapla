import json
import subprocess
import sys
from pathlib import Path

import pytest

from hexapla.matrix import EvaluationMatrix, MatrixResult
from hexapla.report import comparison_report

SCREENED = {"variance": 0.0, "flagged": False, "scores": [1.0, 1.0]}
FLAGGED = {"variance": 0.8, "flagged": True, "scores": [1.0, 0.2]}
NOT_SCREENED = {"variance": 0.0, "flagged": False, "scores": []}


def _result(item_id, candidate, score, contamination=SCREENED, cost=0.000018):
    return MatrixResult(
        item_id=item_id, candidate=candidate, score=score, justification="j", cost_usd=cost,
        latency_ms=1200.0, trace_id="t", contamination=contamination,
    )


def _matrix(*results, candidates=()):
    matrix = EvaluationMatrix(
        concordance="ozrock", eval_set="eval.jsonl", rubric="rubric.md", candidates=list(candidates), matrix_version="v1"
    )
    for result in results:
        matrix.add_result(result)
    return matrix.to_dict()


def _row(report, first_cell):
    [line] = [line for line in report.splitlines() if line.startswith(f"| {first_cell} |")]
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_summary_has_one_row_per_candidate():
    report = comparison_report(_matrix(_result("q1", "alpha", 1.0), _result("q2", "alpha", 0.5), _result("q1", "beta", 0.25), _result("q2", "beta", 0.5)))
    assert _row(report, "alpha") == ["alpha", "0.75", "2", "0.000036", "0.000036", "1.20 s", "0 of 2 flagged", "0 of 2"]
    assert _row(report, "beta")[1] == "0.38"


def test_report_names_the_benchmark_and_version():
    report = comparison_report(_matrix(_result("q1", "alpha", 1.0)))
    assert report.startswith("# ozrock, v1\n")
    assert "eval.jsonl" in report


def test_items_table_puts_candidates_side_by_side():
    report = comparison_report(_matrix(_result("q1", "alpha", 1.0), _result("q1", "beta", 0.25)))
    assert "| Item | alpha | beta |" in report
    assert _row(report, "q1") == ["q1", "1.00", "0.25"]


def test_repeated_items_show_their_mean():
    report = comparison_report(_matrix(_result("q1", "alpha", 1.0), _result("q1", "alpha", 0.5)))
    assert _row(report, "q1") == ["q1", "0.75"]


def test_candidates_that_ran_different_items_are_called_out():
    same = comparison_report(_matrix(_result("q1", "alpha", 1.0), _result("q1", "beta", 1.0)))
    different = comparison_report(_matrix(_result("q1", "alpha", 1.0), _result("q2", "beta", 1.0)))
    assert "did not all run the same items" not in same
    assert "did not all run the same items" in different
    assert _row(different, "q1") == ["q1", "1.00", "not run"]


def test_candidate_with_no_results_is_not_shown_as_zero():
    report = comparison_report(_matrix(_result("q1", "alpha", 1.0), candidates=["ghost"]))
    assert _row(report, "ghost") == ["ghost", "not run", "0", "not run", "not run", "not run", "not run", "not run"]


@pytest.mark.parametrize(
    "contamination, shown",
    [(FLAGGED, "1 of 1 flagged"), (NOT_SCREENED, "not screened"), ({}, "not screened"), ({"available": False}, "not screened")],
)
def test_unscreened_results_are_never_shown_as_clean(contamination, shown):
    assert _row(comparison_report(_matrix(_result("q1", "alpha", 1.0, contamination))), "alpha")[6] == shown


def test_partly_screened_results_say_so():
    report = comparison_report(_matrix(_result("q1", "alpha", 1.0), _result("q2", "alpha", 1.0, NOT_SCREENED)))
    assert _row(report, "alpha")[6] == "0 of 1 flagged, 1 not screened"


def test_unknown_cost_and_latency_are_not_shown_as_zero():
    matrix = _matrix(_result("q1", "alpha", 1.0))
    matrix["aggregates"]["alpha"] |= {"total_cost": None, "run_cost_usd": None, "mean_latency_ms": None}
    assert _row(comparison_report(matrix), "alpha")[3:6] == ["unknown", "unknown", "unknown"]


def test_matrix_from_before_run_costs_were_recorded_says_unknown():
    matrix = _matrix(_result("q1", "alpha", 1.0))
    del matrix["aggregates"]["alpha"]["run_cost_usd"]
    assert _row(comparison_report(matrix), "alpha")[4] == "unknown"


def test_pipes_in_names_do_not_break_the_table():
    assert "| a\\|b |" in comparison_report(_matrix(_result("q1", "a|b", 1.0)))


def test_report_command_prints_and_writes(tmp_path: Path):
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(_matrix(_result("q1", "alpha", 1.0))))
    output = tmp_path / "report.md"
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, "main_benchmark.py", "report", "--matrix", str(path)]

    printed = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True).stdout
    subprocess.run([*command, "--output", str(output)], cwd=root, capture_output=True, text=True, check=True)
    assert "| alpha | 1.00 |" in printed
    assert output.read_text(encoding="utf-8") == printed
