import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from hexapla.inspect_log import InspectLogError, matrix_from_inspect_log


def _write_eval(path: Path, samples: list[dict], header: dict | None = None) -> None:
    header = header or {
        "status": "success",
        "eval": {"eval_id": "eval-1", "model": "openrouter/openai/gpt-4o-mini"},
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("header.json", json.dumps(header))
        for sample in samples:
            epoch = sample.get("epoch", 1)
            archive.writestr(f"samples/{sample['id']}_epoch_{epoch}.json", json.dumps(sample))


def _sample() -> dict:
    return {
        "id": "ozrock-001",
        "epoch": 1,
        "uuid": "sample-uuid",
        "output": {"completion": "Fraternity", "time": 0.68, "model": "openai/gpt-4o-mini"},
        "scores": {
            "hexapla_scorer": {
                "value": 0.25,
                "explanation": "Related, but not the expected answer.",
                "metadata": {"flags": []},
            }
        },
        "events": [
            {
                "event": "model",
                "model": "openrouter/openai/gpt-4o-mini",
                "working_time": 0.68,
                "output": {"completion": "Fraternity"},
                "call": {"response": {"id": "gen-sut", "usage": {"cost": 0.000006}}},
            },
            {
                "event": "model",
                "model": "openrouter/openai/gpt-4o-mini",
                "working_time": 1.2,
                "output": {"completion": '{"score": 0.25}'},
                "call": {"response": {"id": "gen-verifier", "usage": {"cost": 0.00011}}},
            },
        ],
    }


def test_inspect_log_maps_sut_score_cost_and_latency(tmp_path: Path):
    log_path = tmp_path / "run.eval"
    _write_eval(log_path, [_sample()])

    matrix = matrix_from_inspect_log(
        log_path,
        concordance="ozrock-side-by-side",
        eval_set="benchmarks/ozrock/eval_set.jsonl",
        rubric="benchmarks/ozrock/rubric.md",
        matrix_version="vtest",
    )

    result = matrix["results"][0]
    assert result["item_id"] == "ozrock-001"
    assert result["candidate"] == "openrouter/openai/gpt-4o-mini"
    assert result["score"] == 0.25
    assert result["justification"] == "Related, but not the expected answer."
    assert result["response"] == "Fraternity"
    assert result["cost_usd"] == 0.000006
    assert result["latency_ms"] == 680.0
    assert result["trace_id"] == "gen-sut"
    assert result["verifier_cost_usd"] == 0.00011
    assert result["contamination"]["available"] is False
    assert matrix["aggregates"]["openrouter/openai/gpt-4o-mini"]["total_cost"] == 0.000006
    assert matrix["aggregates"]["openrouter/openai/gpt-4o-mini"]["mean_score"] == 0.25


def test_inspect_log_rejects_missing_scorer(tmp_path: Path):
    sample = _sample()
    sample["scores"] = {}
    log_path = tmp_path / "run.eval"
    _write_eval(log_path, [sample])

    with pytest.raises(InspectLogError, match="ozrock-001"):
        matrix_from_inspect_log(
            log_path,
            concordance="ozrock",
            eval_set="eval.jsonl",
            rubric="rubric.md",
            matrix_version="vtest",
        )


def test_import_inspect_cli_writes_matrix_without_marking_contamination_clean(tmp_path: Path):
    log_path = tmp_path / "run.eval"
    output_dir = tmp_path / "matrix"
    _write_eval(log_path, [_sample()])

    result = subprocess.run(
        [
            sys.executable,
            "main_benchmark.py",
            "import-inspect",
            "--log",
            str(log_path),
            "--output",
            str(output_dir),
            "--concordance",
            "ozrock-side-by-side",
            "--eval-set",
            "benchmarks/ozrock/eval_set.jsonl",
            "--rubric",
            "benchmarks/ozrock/rubric.md",
            "--matrix-version",
            "vcli",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env={"PYTHONPATH": "src"},
        text=True,
        capture_output=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    json_path = output_dir / "evaluation_matrix_vcli.json"
    csv_path = output_dir / "evaluation_matrix_vcli.csv"
    assert json_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["results"][0]["score"] == 0.25
    assert payload["results"][0]["contamination"]["available"] is False
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "contamination_flagged" in csv_text
    assert ",False" not in csv_text
    assert "unavailable" in csv_text


@pytest.mark.parametrize("value", [85, 1.01, -0.1, float("nan"), float("inf"), True, "0.5", None])
def test_inspect_log_rejects_invalid_scores(tmp_path: Path, value):
    sample = _sample()
    sample["scores"]["hexapla_scorer"]["value"] = value
    log_path = tmp_path / "run.eval"
    _write_eval(log_path, [sample])

    with pytest.raises(InspectLogError, match="ozrock-001"):
        matrix_from_inspect_log(log_path, concordance="c", eval_set="e", rubric="r", matrix_version="v")


@pytest.mark.parametrize("verifier_cost, run_cost", [(0.00011, 0.000116), (None, None)])
def test_inspect_run_cost_is_unknown_unless_every_call_is_priced(tmp_path: Path, verifier_cost, run_cost):
    sample = _sample()
    sample["events"][1]["call"]["response"]["usage"]["cost"] = verifier_cost
    log_path = tmp_path / "run.eval"
    _write_eval(log_path, [sample])

    matrix = matrix_from_inspect_log(log_path, concordance="c", eval_set="e", rubric="r", matrix_version="v")
    [totals] = matrix["aggregates"].values()
    assert totals["run_cost_usd"] == run_cost


@pytest.mark.parametrize(
    "choices, truncated",
    [([{"stop_reason": "max_tokens"}], True), ([{"stop_reason": "model_length"}], True), ([{"stop_reason": "stop"}], False), ([], None)],
)
def test_inspect_log_carries_whether_the_answer_was_cut_off(tmp_path: Path, choices, truncated):
    sample = _sample()
    sample["output"]["choices"] = choices
    log_path = tmp_path / "run.eval"
    _write_eval(log_path, [sample])

    matrix = matrix_from_inspect_log(log_path, concordance="c", eval_set="e", rubric="r", matrix_version="v")
    assert matrix["results"][0]["truncated"] is truncated
