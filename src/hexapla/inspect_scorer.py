"""Custom Inspect AI scorer using Hexapla's JSON extraction.

This scorer calls the Hexapla verifier prompt and parses the JSON response
using Hexapla's brace-depth JSON extractor, producing an Inspect-compatible Score.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from inspect_ai.scorer import Score, Target, scorer, accuracy, stderr
    from inspect_ai.solver import TaskState, generate
    from inspect_ai.model import ChatMessageUser, get_model
except ImportError:
    # Allow module to be imported without inspect_ai installed
    Score = None
    Target = None
    scorer = None
    TaskState = None
    generate = None
    get_model = None
    ChatMessageUser = None
    accuracy = None
    stderr = None


@dataclass(frozen=True)
class ScoreResult:
    """Verifier-applied score for one response."""

    score: float
    justification: str
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "justification": self.justification,
            "flags": self.flags,
        }


def _parse_first_json(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from text using brace-depth parsing.

    This is Hexapla's JSON extraction logic, copied from scoring.py.
    """
    fenced = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)

    for candidate in candidates:
        start = candidate.find("{")
        if start < 0:
            continue
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(candidate)):
            char = candidate[idx]
            if escape:
                escape = False
                continue
            if char == "\\" and in_string:
                escape = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(candidate[start : idx + 1])
                    except json.JSONDecodeError:
                        break
    return None


def _parse_score_json(text: str) -> tuple[float, str, list[str]]:
    """Parse verifier JSON into score, justification, and flags.

    Returns (score, justification, flags).
    """
    data = _parse_first_json(text)
    if data is None:
        raise ValueError("Verifier response did not contain JSON")

    if "score" not in data:
        raise ValueError("Verifier JSON must include 'score'")

    try:
        raw_score = float(data["score"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Verifier 'score' must be numeric") from exc

    score = max(0.0, min(1.0, raw_score))
    justification = str(data.get("justification", ""))
    flags_value = data.get("flags", [])
    flags = [str(flag) for flag in flags_value] if isinstance(flags_value, list) else [str(flags_value)]

    return score, justification, flags


def _build_scoring_prompt(item: dict[str, Any], response: str, rubric: str) -> str:
    """Build the verifier prompt for one benchmark item."""
    item_json = json.dumps(item, indent=2, ensure_ascii=False, sort_keys=True)
    return f"""Apply the rubric to the model response for this benchmark item.

RUBRIC:
{rubric}

EVAL ITEM:
{item_json}

MODEL RESPONSE:
{response}

Return ONLY JSON with this shape:
{{"score": <number from 0 to 1>, "justification": "<brief reason>", "flags": ["<optional flags>"]}}"""


# Module-level scorer factory that returns an async score function with Inspect
# registry metadata. Inspect serializes the decorated factory call and its simple
# string parameters, which avoids the unregistered ad-hoc scorer problem.
# The decorator is applied only when inspect_ai is installed so no-network tests
# can import this module without that optional dependency.
def _inspect_scorer(fn):
    if scorer is None or accuracy is None or stderr is None:
        return fn
    return scorer(metrics=[accuracy(), stderr()])(fn)


@_inspect_scorer
def hexapla_scorer(
    rubric_path: str = "rubric.md", verifier_model: str = "openrouter/openai/gpt-4o-mini"
):
    """Return a Hexapla-compatible Inspect scorer.

    The factory parameters are registry-serializable and are preserved by Inspect.
    """

    async def score(state: TaskState, target: Target) -> Score:
        if TaskState is None or get_model is None or Score is None or ChatMessageUser is None:
            raise RuntimeError("inspect_ai is not installed; cannot use hexapla_scorer")

        rubric = Path(rubric_path).read_text(encoding="utf-8")

        # Build the scoring prompt
        item = state.metadata if state.metadata else {}
        response = state.output.completion if state.output else ""
        prompt = _build_scoring_prompt(item, response, rubric)

        # Call the separate verifier model
        verifier = get_model(verifier_model)
        result = await verifier.generate([ChatMessageUser(content=prompt)])

        # Parse the verifier's JSON response
        score_value, justification, flags = _parse_score_json(result.completion)

        return Score(
            value=score_value,
            explanation=justification,
            metadata={"flags": flags},
        )

    return score