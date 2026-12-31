"""Every paid call counts towards the reported run cost and the cap."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hexapla.backend import Backend, Usage
from hexapla.benchmark_loop import BenchmarkConfig, run_benchmark
from hexapla.config import Config
from hexapla.sut_contract import SUTResult


class PricedSUT:
    metadata: dict = {}

    def __init__(self, price=1.0, name="sut"):
        self.price, self.name, self.calls = price, name, 0

    def call(self, prompt, **kwargs):
        self.calls += 1
        return SUTResult(response="r", latency_ms=1.0, cost_usd=self.price, trace_id="t")


class PricedVerifier:
    def __init__(self, price=0.0):
        self.price, self.cost_usd, self.calls = price, 0.0, 0

    def chat(self, messages, temperature=0.0, max_tokens=None):
        self.calls += 1
        self.cost_usd += self.price
        return SimpleNamespace(text='{"score": 0.5, "justification": "ok"}')


@pytest.fixture
def config(tmp_path: Path):
    (tmp_path / "e.jsonl").write_text("".join(f'{{"id": "q{n}", "prompt": "p"}}\n' for n in range(1, 5)))
    (tmp_path / "r.md").write_text("rubric")

    def build(**overrides):
        return BenchmarkConfig(
            concordance="c", eval_set_path=tmp_path / "e.jsonl", rubric_path=tmp_path / "r.md",
            output_dir=tmp_path / "out", matrix_version="v", **overrides,
        )

    return build


def test_run_cost_covers_answers_screening_and_verifier(config):
    sut, verifier = PricedSUT(1.0), PricedVerifier(0.1)
    matrix, _ = run_benchmark(config(max_items=2), [sut], verifier)
    totals = matrix.aggregates()["sut"]
    assert (sut.calls, verifier.calls) == (10, 10)
    assert totals["total_cost"] == 2.0
    assert totals["screening_cost_usd"] == 8.0
    assert totals["verifier_cost_usd"] == pytest.approx(1.0)
    assert totals["run_cost_usd"] == pytest.approx(11.0)


def test_costs_are_kept_apart_for_each_candidate(config):
    matrix, _ = run_benchmark(config(max_items=1), [PricedSUT(1.0, "a"), PricedSUT(2.0, "b")], PricedVerifier(0.1))
    totals = matrix.aggregates()
    assert totals["a"]["run_cost_usd"] == pytest.approx(5.5)
    assert totals["b"]["run_cost_usd"] == pytest.approx(10.5)


def test_cap_stops_the_screening_calls_too(config):
    sut = PricedSUT(1.0)
    with pytest.raises(RuntimeError, match="cost limit"):
        run_benchmark(config(max_cost_usd=2.5), [sut], PricedVerifier())
    assert sut.calls == 3


def test_cap_counts_the_verifier(config):
    sut = PricedSUT(0.0)
    with pytest.raises(RuntimeError, match="cost limit"):
        run_benchmark(config(max_cost_usd=2.0, contamination=False), [sut], PricedVerifier(1.0))
    assert sut.calls == 2


def test_cap_leaves_a_run_under_it_alone(config):
    matrix, _ = run_benchmark(config(max_cost_usd=100.0), [PricedSUT(1.0)], PricedVerifier(0.1))
    assert len(matrix.results) == 4


def test_each_saved_result_carries_its_full_cost(config):
    _, (json_path, csv_path) = run_benchmark(config(max_items=1), [PricedSUT(1.0)], PricedVerifier(0.1))
    [row] = json.loads(json_path.read_text())["results"]
    assert (row["cost_usd"], row["screening_cost_usd"]) == (1.0, 4.0)
    assert row["verifier_cost_usd"] == pytest.approx(0.5)
    assert "screening_cost_usd,verifier_cost_usd" in csv_path.read_text().splitlines()[0]


def test_billed_cost_is_used_over_the_price_table():
    usage = Usage(model="openai/gpt-4o-mini")
    usage.add({"prompt_tokens": 1_000_000, "completion_tokens": 0, "cost": 0.4})
    assert usage.cost_usd == 0.4


def test_billed_cost_covers_a_model_missing_from_the_table():
    usage = Usage(model="new/unlisted-model")
    usage.add({"prompt_tokens": 10, "completion_tokens": 10, "cost": 0.02})
    assert usage.cost_usd == 0.02


@pytest.mark.parametrize("cost", [None, "0.1", float("nan"), -1.0])
def test_price_table_is_used_when_no_usable_cost_is_billed(cost):
    usage = Usage(model="openai/gpt-4o-mini")
    usage.add({"prompt_tokens": 1_000_000, "completion_tokens": 0, "cost": cost})
    assert usage.cost_usd == pytest.approx(0.15)


def test_backend_reads_the_billed_cost_from_the_response():
    from openai.types.chat import ChatCompletion

    response = ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": 0.03},
    })
    backend = Backend(model="new/unlisted-model", config=Config(api_key="unused"))
    backend._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response)))
    assert backend.chat([{"role": "user", "content": "hi"}]).text == "hi"
    assert backend.cost_usd == 0.03
