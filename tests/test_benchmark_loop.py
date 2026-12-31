import json
from pathlib import Path

import pytest

from hexapla.benchmark_loop import BenchmarkConfig, load_eval_set, run_benchmark
from hexapla.scoring import ScoreResult
from hexapla.sut_contract import EchoSUT


class FakeVerifier:
    cost_usd = 0.0

    def chat(self, messages, temperature=0.0, max_tokens=None):
        class Result:
            text = '{"score": 0.5, "justification": "deterministic", "flags": []}'

        return Result()


def test_load_eval_set_reads_jsonl_and_requires_id_and_prompt(tmp_path: Path):
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text('{"id": "q1", "prompt": "Question?"}\n\n{"id": "q2", "prompt": "Second?"}\n')

    assert load_eval_set(eval_path) == [
        {"id": "q1", "prompt": "Question?"},
        {"id": "q2", "prompt": "Second?"},
    ]


def test_load_eval_set_rejects_missing_prompt(tmp_path: Path):
    eval_path = tmp_path / "bad.jsonl"
    eval_path.write_text('{"id": "q1"}\n')

    try:
        load_eval_set(eval_path)
    except ValueError as exc:
        assert "prompt" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_run_benchmark_writes_matrix_for_all_candidates_and_items(tmp_path: Path):
    eval_path = tmp_path / "eval.jsonl"
    rubric_path = tmp_path / "rubric.md"
    output_dir = tmp_path / "results"
    eval_path.write_text('{"id": "q1", "prompt": "A?"}\n{"id": "q2", "prompt": "B?"}\n')
    rubric_path.write_text("score 0 to 1")

    matrix, paths = run_benchmark(
        config=BenchmarkConfig(
            concordance="smoke",
            eval_set_path=eval_path,
            rubric_path=rubric_path,
            output_dir=output_dir,
            matrix_version="vtest",
            contamination=False,
        ),
        suts=[EchoSUT("echo-a", prefix="A "), EchoSUT("echo-b", prefix="B ")],
        verifier=FakeVerifier(),
    )

    assert len(matrix.results) == 4
    assert matrix.aggregates()["echo-a"]["items_run"] == 2
    assert paths[0].exists()
    assert paths[1].exists()
    data = json.loads(paths[0].read_text())
    assert data["concordance"] == "smoke"
    assert data["aggregates"]["echo-b"]["mean_score"] == 0.5


def test_run_benchmark_can_use_custom_scorer_and_limit_items(tmp_path: Path):
    eval_path = tmp_path / "eval.jsonl"
    rubric_path = tmp_path / "rubric.md"
    eval_path.write_text('{"id": "q1", "prompt": "A?"}\n{"id": "q2", "prompt": "B?"}\n')
    rubric_path.write_text("score 0 to 1")

    matrix, _ = run_benchmark(
        config=BenchmarkConfig(
            concordance="smoke",
            eval_set_path=eval_path,
            rubric_path=rubric_path,
            output_dir=tmp_path,
            max_items=1,
            contamination=False,
        ),
        suts=[EchoSUT("echo")],
        verifier=FakeVerifier(),
        scorer=lambda item, response: ScoreResult(1.0, f"scored {item['id']}", []),
    )

    assert len(matrix.results) == 1
    assert matrix.results[0].score == 1.0
    assert matrix.results[0].item_id == "q1"


def _three_item_config(tmp_path: Path, **overrides) -> BenchmarkConfig:
    eval_path = tmp_path / "eval.jsonl"
    rubric_path = tmp_path / "rubric.md"
    eval_path.write_text("".join(f'{{"id": "q{n}", "prompt": "P{n}"}}\n' for n in (1, 2, 3)))
    rubric_path.write_text("score 0 to 1")
    settings = {"matrix_version": "vtest", "contamination": False} | overrides
    return BenchmarkConfig(
        concordance="smoke", eval_set_path=eval_path, rubric_path=rubric_path, output_dir=tmp_path / "out", **settings
    )


def _fails_on(item_id: str, error: type[BaseException] = ValueError):
    def scorer(item, response):
        if item["id"] == item_id:
            raise error("stopped here")
        return ScoreResult(0.5, "ok", [])

    return scorer


def _run(config: BenchmarkConfig, scorer, sut=None):
    return run_benchmark(config, [sut or EchoSUT("echo")], FakeVerifier(), scorer=scorer)


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_stopped_run_keeps_the_results_it_already_has(tmp_path: Path, error):
    config = _three_item_config(tmp_path)

    with pytest.raises(error) as caught:
        _run(config, _fails_on("q3", error))

    partial = config.output_dir / "evaluation_matrix_vtest.partial.jsonl"
    rows = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines()]
    assert [(row["item_id"], row["score"], row["response"]) for row in rows] == [("q1", 0.5, "P1"), ("q2", 0.5, "P2")]
    assert str(partial) in " ".join(caught.value.__notes__)
    assert not (config.output_dir / "evaluation_matrix_vtest.json").exists()


def test_each_result_is_on_disk_before_the_next_item_starts(tmp_path: Path):
    config = _three_item_config(tmp_path)
    partial = config.output_dir / "evaluation_matrix_vtest.partial.jsonl"
    saved_before = []

    def scorer(item, response):
        saved_before.append(len(partial.read_text().splitlines()) if partial.exists() else 0)
        return ScoreResult(0.5, "ok", [])

    _run(config, scorer)
    assert saved_before == [0, 1, 2]


def test_finished_run_leaves_only_the_matrix(tmp_path: Path):
    config = _three_item_config(tmp_path)
    _run(config, lambda item, response: ScoreResult(0.5, "ok", []))
    assert sorted(path.name for path in config.output_dir.iterdir()) == [
        "evaluation_matrix_vtest.csv",
        "evaluation_matrix_vtest.json",
    ]


def test_run_refuses_to_overwrite_partial_results_before_calling_a_model(tmp_path: Path):
    config = _three_item_config(tmp_path)
    with pytest.raises(ValueError):
        _run(config, _fails_on("q2"))
    partial = config.output_dir / "evaluation_matrix_vtest.partial.jsonl"
    before = partial.read_text()

    class CountingSUT(EchoSUT):
        calls = 0

        def call(self, prompt, **kwargs):
            self.calls += 1
            return super().call(prompt, **kwargs)

    sut = CountingSUT("echo")
    with pytest.raises(FileExistsError, match="partial"):
        _run(config, _fails_on("q3"), sut)
    assert sut.calls == 0
    assert partial.read_text() == before


def test_run_that_fails_before_any_result_leaves_nothing_in_the_way(tmp_path: Path):
    config = _three_item_config(tmp_path)
    with pytest.raises(ValueError):
        _run(config, _fails_on("q1"))
    matrix, _ = _run(config, lambda item, response: ScoreResult(0.5, "ok", []))
    assert len(matrix.results) == 3
