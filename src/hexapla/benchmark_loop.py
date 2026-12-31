"""Deterministic Hexapla benchmark loop.

The outer control flow is Python, not an unconstrained long-running agent:
every candidate × every item is executed exactly once, then scored by a separate
verifier. This keeps Stage 4 reliable while preserving the producer≠verifier
loop pattern.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from .contamination import screen_contamination
from .matrix import EvaluationMatrix, MatrixResult
from .schema import validate_eval_item, validate_eval_set
from .scoring import ScoreResult, VerifierBackend, score_item
from .sut_contract import SystemUnderTest


@dataclass(frozen=True)
class BenchmarkConfig:
    concordance: str
    eval_set_path: Path
    rubric_path: Path
    output_dir: Path
    matrix_version: str | None = None
    max_items: int | None = None
    max_cost_usd: float | None = None
    contamination: bool = True
    contamination_threshold: float = 0.2


def load_eval_set(path: str | Path, *, strict: bool = False) -> list[dict]:
    """Load and validate a Concordance eval set from JSONL."""

    eval_path = Path(path)
    items: list[dict] = []
    for line_number, line in enumerate(eval_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
        validate_eval_item(item, strict=strict, label=f"line {line_number}")
        items.append(item)
    validate_eval_set(items, strict=strict)
    return items


def _default_version() -> str:
    return "v" + datetime.now().strftime("%Y%m%d-%H%M%S")


def run_benchmark(
    config: BenchmarkConfig,
    suts: list[SystemUnderTest],
    verifier: VerifierBackend,
    scorer: Callable[[dict, str], ScoreResult] | None = None,
) -> tuple[EvaluationMatrix, tuple[Path, Path]]:
    """Run every SUT over every eval item and write matrix artefacts.

    Each result is saved as it arrives, so a stopped run keeps what it has. The
    partial file is removed once the full matrix is written.
    """

    if not suts:
        raise ValueError("At least one system under test is required")

    items = load_eval_set(config.eval_set_path)
    if config.max_items is not None:
        items = items[: config.max_items]

    matrix = EvaluationMatrix(
        concordance=config.concordance,
        eval_set=str(config.eval_set_path),
        rubric=str(config.rubric_path),
        candidates=[sut.name for sut in suts],
        matrix_version=config.matrix_version or _default_version(),
    )

    total_cost = 0.0

    def apply_score(item: dict, response: str) -> ScoreResult:
        if scorer is not None:
            return scorer(item, response)
        return score_item(item=item, response=response, rubric_path=config.rubric_path, verifier=verifier)

    partial_path = matrix.partial_path(config.output_dir)
    if partial_path.exists():
        raise FileExistsError(
            f"{partial_path} holds partial results from a stopped run. Move it, or use another matrix version."
        )
    partial_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        for sut in suts:
            for item in items:
                if config.max_cost_usd is not None and total_cost >= config.max_cost_usd:
                    raise RuntimeError(f"Benchmark cost limit reached: ${total_cost:.4f}")

                sut_result = sut.call(str(item["prompt"]))
                total_cost += sut_result.cost_usd
                score = apply_score(item, sut_result.response)

                contamination = {"variance": 0.0, "flagged": False, "scores": []}
                if config.contamination:
                    contamination_result = screen_contamination(
                        item=item,
                        sut=sut,
                        scorer=apply_score,
                        threshold=config.contamination_threshold,
                    )
                    contamination = contamination_result.to_dict()

                result = MatrixResult(
                    item_id=str(item["id"]),
                    candidate=sut.name,
                    score=score.score,
                    justification=score.justification,
                    cost_usd=sut_result.cost_usd,
                    latency_ms=sut_result.latency_ms,
                    trace_id=sut_result.trace_id,
                    contamination=contamination,
                    response=sut_result.response,
                )
                matrix.add_result(result)
                with partial_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
    except BaseException as exc:  # includes Ctrl-C: the results so far are paid for
        if partial_path.exists():
            exc.add_note(f"Results so far are in {partial_path}")
        raise

    paths = matrix.save(config.output_dir)
    partial_path.unlink(missing_ok=True)
    return matrix, paths
