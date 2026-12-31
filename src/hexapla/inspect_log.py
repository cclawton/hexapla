"""Read Inspect AI .eval logs into a Hexapla evaluation matrix.

Importing this module does not require ``inspect_ai``. ``.eval`` files are zip
archives; the stdlib reader is enough, including zstd members on Python 3.14.
"""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Any

from .scoring import check_score


class InspectLogError(ValueError):
    """The Inspect log cannot be mapped into a Hexapla matrix."""


def matrix_from_inspect_log(
    log_path: str | Path,
    *,
    concordance: str,
    eval_set: str,
    rubric: str,
    matrix_version: str,
) -> dict[str, Any]:
    """Map an Inspect ``.eval`` log into the Hexapla matrix shape.

    ``cost_usd`` and ``latency_ms`` are the system-under-test generate call
    only. Verifier cost is kept beside them so scoring spend is not hidden
    and is not added into the Gate cost. Contamination is marked unavailable
    rather than clean: Inspect does not run Hexapla's perturbation screen.
    """

    path = Path(log_path)
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise InspectLogError(f"{path} is not an Inspect .eval zip") from exc

    header = _read_json(archive, "header.json")
    samples = [
        _read_json(archive, name)
        for name in archive.namelist()
        if name.startswith("samples/") and name.endswith(".json")
    ]
    if not samples:
        raise InspectLogError(f"{path} has no sample records")

    results = [_sample_to_result(sample) for sample in samples]
    results.sort(key=lambda row: (row["item_id"], row.get("epoch", 1)))
    candidates = list(dict.fromkeys(row["candidate"] for row in results))
    return {
        "matrix_version": matrix_version,
        "concordance": concordance,
        "eval_set": eval_set,
        "rubric": rubric,
        "candidates": candidates,
        "results": results,
        "aggregates": _aggregates(candidates, results),
        "provenance": {
            "source": "inspect_log",
            "inspect_log": str(path),
            "inspect_eval_id": (header.get("eval") or {}).get("eval_id"),
            "inspect_status": header.get("status"),
            "cost_scope": "sut_generate_only",
            "latency_scope": "sut_generate_only",
            "contamination_screen": False,
        },
    }


def _sample_to_result(sample: dict[str, Any]) -> dict[str, Any]:
    item_id = str(sample.get("id") or "")
    if not item_id:
        raise InspectLogError("Inspect sample is missing id")

    score = (sample.get("scores") or {}).get("hexapla_scorer")
    if not isinstance(score, dict):
        raise InspectLogError(f"{item_id} has no hexapla_scorer score")
    try:
        score_value = check_score(score.get("value"))
    except ValueError as exc:
        raise InspectLogError(f"{item_id}: {exc}") from exc

    completion = ((sample.get("output") or {}).get("completion")) or ""
    generate, verifier = _split_model_calls(sample, completion)
    cost = _call_cost(generate)
    latency = _call_latency_ms(generate, sample)
    trace_id = _call_trace_id(generate) or str(sample.get("uuid") or "")
    candidate = (generate or {}).get("model") or ((sample.get("output") or {}).get("model")) or "unknown"
    flags = ((score.get("metadata") or {}).get("flags")) or []

    return {
        "item_id": item_id,
        "epoch": sample.get("epoch", 1),
        "candidate": candidate,
        "score": score_value,
        "justification": score.get("explanation") or "",
        "cost_usd": cost,
        "verifier_cost_usd": _call_cost(verifier),
        "latency_ms": latency,
        "trace_id": trace_id,
        "contamination": {
            "available": False,
            "reason": "Inspect log has no Hexapla perturbation screen",
        },
        "scorer_flags": list(flags),
        "response": completion,
        "truncated": _was_cut_off(sample),
    }


def _was_cut_off(sample: dict[str, Any]) -> bool | None:
    """Whether the answer hit a token limit. None when the log does not say."""

    choices = (sample.get("output") or {}).get("choices") or []
    reason = choices[0].get("stop_reason") if choices else None
    return None if reason in (None, "unknown") else reason in ("max_tokens", "model_length")


def _split_model_calls(
    sample: dict[str, Any], completion: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    events = [event for event in sample.get("events") or [] if event.get("event") == "model"]
    generate = next(
        (event for event in events if ((event.get("output") or {}).get("completion")) == completion),
        None,
    )
    if generate is None and events:
        generate = events[0]
    verifier = next((event for event in events if event is not generate), None)
    return generate, verifier


def _call_cost(event: dict[str, Any] | None) -> float | None:
    if not event:
        return None
    usage = (((event.get("call") or {}).get("response") or {}).get("usage")) or {}
    cost = usage.get("cost")
    if isinstance(cost, (int, float)) and cost == cost:
        return float(cost)
    return None


def _call_latency_ms(event: dict[str, Any] | None, sample: dict[str, Any]) -> float | None:
    if event and isinstance(event.get("working_time"), (int, float)):
        return round(float(event["working_time"]) * 1000, 3)
    output_time = (sample.get("output") or {}).get("time")
    if isinstance(output_time, (int, float)):
        return round(float(output_time) * 1000, 3)
    return None


def _call_trace_id(event: dict[str, Any] | None) -> str:
    if not event:
        return ""
    response = ((event.get("call") or {}).get("response")) or {}
    return str(response.get("id") or "")


def _aggregates(candidates: list[str], results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    aggregates: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        rows = [row for row in results if row["candidate"] == candidate]
        count = len(rows)
        costs = [row["cost_usd"] for row in rows]
        latencies = [row["latency_ms"] for row in rows if row["latency_ms"] is not None]
        verifier_costs = [row["verifier_cost_usd"] for row in rows if row["verifier_cost_usd"] is not None]
        cost_complete = all(cost is not None for cost in costs)
        every_call_priced = cost_complete and len(verifier_costs) == count
        aggregates[candidate] = {
            "mean_score": round(sum(row["score"] for row in rows) / count, 6) if count else 0.0,
            "total_cost": round(sum(costs), 6) if cost_complete and costs else None,
            "verifier_cost_usd": round(sum(verifier_costs), 6) if verifier_costs else None,
            "run_cost_usd": round(sum(costs) + sum(verifier_costs), 6) if every_call_priced else None,
            "mean_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else None,
            "items_run": count,
            "cost_complete": cost_complete,
        }
    return aggregates


def write_inspect_matrix(matrix: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    """Write a matrix dict as JSON and CSV.

    Unknown contamination is written as ``unavailable``, never as a clean flag.
    """

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    safe_version = str(matrix["matrix_version"]).replace(":", "-").replace("/", "-")
    json_path = output / f"evaluation_matrix_{safe_version}.json"
    csv_path = output / f"evaluation_matrix_{safe_version}.csv"
    json_path.write_text(json.dumps(matrix, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fieldnames = [
        "item_id",
        "candidate",
        "score",
        "justification",
        "cost_usd",
        "verifier_cost_usd",
        "latency_ms",
        "trace_id",
        "contamination_flagged",
        "truncated",
        "response",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in matrix["results"]:
            contamination = result.get("contamination") or {}
            if contamination.get("available") is False:
                flagged = "unavailable"
            else:
                flagged = contamination.get("flagged", "")
            writer.writerow(
                {
                    "item_id": result["item_id"],
                    "candidate": result["candidate"],
                    "score": result["score"],
                    "justification": result["justification"],
                    "cost_usd": "" if result["cost_usd"] is None else result["cost_usd"],
                    "verifier_cost_usd": "" if result["verifier_cost_usd"] is None else result["verifier_cost_usd"],
                    "latency_ms": "" if result["latency_ms"] is None else result["latency_ms"],
                    "trace_id": result["trace_id"],
                    "contamination_flagged": flagged,
                    "truncated": "unknown" if result["truncated"] is None else result["truncated"],
                    "response": result["response"],
                }
            )
    return json_path, csv_path


def _read_json(archive: zipfile.ZipFile, name: str) -> dict[str, Any]:
    try:
        payload = archive.read(name)
    except KeyError as exc:
        raise InspectLogError(f"Inspect log is missing {name}") from exc
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise InspectLogError(f"{name} is not a JSON object")
    return data
