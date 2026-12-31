"""An answer stopped by the token limit is marked, never passed off as complete."""

import json
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from hexapla.benchmark_loop import BenchmarkConfig, run_benchmark
from hexapla.config import Config
from hexapla.report import comparison_report
from hexapla.scoring import ScoreResult, score_item
from hexapla.sut_contract import OpenRouterSUT, SUTResult


def _sut(finish_reason, content="Sky"):
    response = ChatCompletion.model_construct(
        choices=[SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=content))], usage=None
    )
    sut = OpenRouterSUT("m", "openai/gpt-4o-mini", Config(api_key="unused"))
    sut.backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response))
    )
    return sut


@pytest.mark.parametrize("finish_reason, truncated", [("length", True), ("stop", False)])
def test_candidate_reports_whether_its_answer_was_cut_off(finish_reason, truncated):
    assert _sut(finish_reason).call("Who?").truncated is truncated


def test_answer_with_no_text_left_is_still_marked():
    result = _sut("length", content=None).call("Who?")
    assert (result.response, result.truncated) == ("", True)


class HalfCutSUT:
    name = "m"
    metadata: dict = {}

    def call(self, prompt, **kwargs):
        return SUTResult(response="r", latency_ms=1.0, cost_usd=0.0, trace_id="t", truncated=prompt == "long")


@pytest.fixture
def run(tmp_path):
    (tmp_path / "e.jsonl").write_text('{"id": "q1", "prompt": "long"}\n{"id": "q2", "prompt": "short"}\n')
    (tmp_path / "r.md").write_text("rubric")
    config = BenchmarkConfig("c", tmp_path / "e.jsonl", tmp_path / "r.md", tmp_path / "out", "v", contamination=False)
    return run_benchmark(config, [HalfCutSUT()], None, scorer=lambda item, response: ScoreResult(1.0, "j", []))


def test_matrix_marks_and_counts_cut_off_answers(run):
    matrix, (json_path, csv_path) = run
    saved = json.loads(json_path.read_text())
    assert [row["truncated"] for row in saved["results"]] == [True, False]
    assert saved["aggregates"]["m"]["truncated_answers"] == 1
    assert "truncated" in csv_path.read_text().splitlines()[0].split(",")


def test_report_warns_and_marks_the_item(run):
    report = comparison_report(run[0].to_dict())
    assert "1 of 2" in report
    assert "cut off by the token limit" in report
    assert "| q1 | 1.00 (cut off) |" in report
    assert "| q2 | 1.00 |" in report


def test_report_on_an_older_matrix_says_unknown(run):
    matrix = run[0].to_dict()
    for row in matrix["results"]:
        del row["truncated"]
    report = comparison_report(matrix)
    assert "| unknown |" in report
    assert "cut off by the token limit" not in report


def test_cut_off_verdict_says_so(tmp_path):
    (tmp_path / "r.md").write_text("rubric")
    reply = SimpleNamespace(text='{"score": 0.', truncated=True)
    verifier = SimpleNamespace(cost_usd=0.0, chat=lambda *args, **kwargs: reply)
    with pytest.raises(ValueError, match="q9.*cut off"):
        score_item({"id": "q9"}, "answer", tmp_path / "r.md", verifier)
