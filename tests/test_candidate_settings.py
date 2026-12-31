"""Turning reasoning off for a local model, and recording how each candidate was set up."""

import json
from types import SimpleNamespace

import pytest

from hexapla.benchmark_loop import BenchmarkConfig, run_benchmark
from hexapla.config import Config
from hexapla.report import comparison_report
from hexapla.scoring import ScoreResult
from hexapla.sut_contract import EchoSUT, load_sut_contract


def _load(**fields):
    candidate = {"name": "small", "type": "local", "model": "tiny:1b"} | fields
    [sut] = load_sut_contract({"candidates": [candidate]}, Config(api_key="unused"))
    return sut


def _answers_with(sut, **message):
    """Replace the server with one fixed reply, and return the requests it receives."""
    seen = []
    reply = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(**{"content": "56"} | message))], usage=None
    )

    def create(**kwargs):
        seen.append(kwargs)
        return reply

    sut.backend._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return seen


def test_reasoning_can_be_turned_off():
    sut = _load(reasoning=False)
    seen = _answers_with(sut)
    assert sut.call("7 x 8?").response == "56"
    assert seen[0]["reasoning_effort"] == "none"
    assert sut.metadata["reasoning"] == "off"


@pytest.mark.parametrize("fields", [{}, {"reasoning": True}])
def test_reasoning_is_left_to_the_model_otherwise(fields):
    sut = _load(**fields)
    seen = _answers_with(sut, reasoning="Let me think.")
    assert sut.call("7 x 8?").response == "56"
    assert "reasoning_effort" not in seen[0]
    assert sut.metadata["reasoning"] == "model default"


@pytest.mark.parametrize(
    "message", [{"reasoning": "Let me think."}, {"reasoning_content": "Let me think."}, {"content": "<think>Let me</think>56"}]
)
def test_a_server_that_ignores_the_switch_is_caught(message):
    sut = _load(reasoning=False)
    _answers_with(sut, **message)
    with pytest.raises(RuntimeError, match="reasoned anyway"):
        sut.call("7 x 8?")


@pytest.mark.parametrize("value", ["off", "false", 0, None])
def test_reasoning_must_be_true_or_false(value):
    with pytest.raises(ValueError, match="reasoning"):
        _load(reasoning=value)


def test_two_candidates_cannot_share_a_name():
    twin = {"type": "local", "model": "tiny:1b"}
    with pytest.raises(ValueError, match="tiny:1b"):
        load_sut_contract({"candidates": [twin, {**twin, "reasoning": False}]}, Config(api_key="unused"))


@pytest.fixture
def matrix(tmp_path):
    (tmp_path / "e.jsonl").write_text('{"id": "q1", "prompt": "p"}\n')
    (tmp_path / "r.md").write_text("rubric")
    config = BenchmarkConfig("c", tmp_path / "e.jsonl", tmp_path / "r.md", tmp_path / "out", "v", contamination=False)
    _, (json_path, _) = run_benchmark(config, [EchoSUT("e", prefix="A")], None, scorer=lambda i, r: ScoreResult(1.0, "j", []))
    return json.loads(json_path.read_text())


def test_matrix_records_how_each_candidate_was_set_up(matrix):
    assert matrix["candidate_settings"] == {"e": {"backend": "echo", "prefix": "A"}}


def test_report_shows_the_settings(matrix):
    assert "- e: backend `echo`, prefix `A`" in comparison_report(matrix)


def test_report_on_a_matrix_without_settings_still_works(matrix):
    del matrix["candidate_settings"]
    assert "| e | 1.00 |" in comparison_report(matrix)
