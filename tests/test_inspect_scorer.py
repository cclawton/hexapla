import json
import asyncio
from pathlib import Path

import pytest

from hexapla.inspect_scorer import (
    _parse_score_json,
    _build_scoring_prompt,
    hexapla_scorer,
)

VALID_ITEM = {
    "id": "ozrock-001",
    "category": "artist_lineage",
    "prompt": "Who?",
    "expected": "The Band",
    "acceptable_answers": ["The Band", "Band"],
    "source": {"title": "Source", "url": "https://example.com"},
    "scoring_notes": "Use expected answer.",
    "difficulty": "easy",
    "tags": ["tag"],
}


def test_parse_score_json_parses_verifier_output():
    """Test that _parse_score_json correctly extracts score, justification, and flags."""
    verifier_output = '''
```json
{"score": 0.25, "justification": "The response mentions Fraternity...", "flags": ["wrong_country_context"]}
```
'''

    score, justification, flags = _parse_score_json(verifier_output)

    assert score == 0.25
    assert "Fraternity" in justification
    assert flags == ["wrong_country_context"]


def test_parse_score_json_handles_no_json():
    """Test that _parse_score_json raises ValueError when no JSON is found."""
    with pytest.raises(ValueError, match="did not contain JSON"):
        _parse_score_json("This response has no JSON at all.")


def test_parse_score_json_handles_malformed_json():
    """Test that _parse_score_json raises ValueError for malformed JSON."""
    with pytest.raises(ValueError, match="did not contain JSON"):
        _parse_score_json("Here is some text {not valid json")


@pytest.mark.parametrize("score", ["85", "-3", "NaN", "true"])
def test_parse_score_json_rejects_invalid_scores(score):
    """The Inspect path applies the same verdict check as the native path."""
    with pytest.raises(ValueError, match="'score'"):
        _parse_score_json(f'{{"score": {score}, "justification": "bad"}}')


def test_build_scoring_prompt_contains_rubric_and_item():
    """Test that _build_scoring_prompt includes rubric, item, and response."""
    rubric = "Score 0-1."
    item = {"id": "q1", "prompt": "Question?"}
    response = "Answer"

    prompt = _build_scoring_prompt(item, response, rubric)

    assert "Score 0-1." in prompt
    assert "Question?" in prompt
    assert "Answer" in prompt
    assert '"score":' in prompt


def test_hexapla_scorer_factory_creates_scorer():
    """Test that hexapla_scorer is a registry-decorated Inspect scorer factory."""
    pytest.importorskip("inspect_ai")
    from hexapla.inspect_scorer import hexapla_scorer
    from inspect_ai.scorer._scorer import as_scorer_spec

    # The exported object is a registry-aware factory.
    assert callable(hexapla_scorer)
    assert hasattr(hexapla_scorer, "__wrapped__") or hasattr(hexapla_scorer, "__name__")

    # Inspect serializes the instantiated scorer, not the factory itself.
    scorer = hexapla_scorer(rubric_path="benchmarks/ozrock/rubric.md", verifier_model="openrouter/test-model")
    assert callable(scorer)
    spec = as_scorer_spec(scorer)
    assert spec.scorer.endswith("hexapla_scorer")
    assert spec.args == {
        "rubric_path": "benchmarks/ozrock/rubric.md",
        "verifier_model": "openrouter/test-model",
    }


def test_inspect_task_uses_custom_scorer():
    """Generated Inspect task should import and use the custom scorer."""
    from hexapla.inspect_adapter import build_inspect_task_source

    source = build_inspect_task_source(
        "ozrock", "benchmarks/ozrock/inspect_samples.jsonl", "benchmarks/ozrock/rubric.md"
    )

    assert "from hexapla.inspect_scorer import hexapla_scorer" in source
    assert "scorer=hexapla_scorer(" in source
    assert "rubric_path=rubric_path" in source
    assert "model_graded_qa" not in source


def test_inspect_scorer_module_imports_without_inspect_ai():
    """The scorer module should be importable without Inspect AI installed."""
    import sys

    # Remove inspect_ai from modules if present
    for mod in list(sys.modules.keys()):
        if mod.startswith("inspect_ai"):
            del sys.modules[mod]

    from hexapla.inspect_scorer import hexapla_scorer

    # Should not raise
    assert callable(hexapla_scorer)