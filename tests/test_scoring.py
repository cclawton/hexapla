from pathlib import Path

import pytest

from hexapla.scoring import ScoreResult, build_scoring_prompt, parse_score_json, score_item


class FakeVerifier:
    def __init__(self, text):
        self.text = text
        self.messages = None

    def chat(self, messages, temperature=0.0, max_tokens=None):
        self.messages = messages

        class Result:
            text = self.text

        return Result()


def test_parse_score_json_accepts_fenced_json():
    text = 'Here you go:\n```json\n{"score": 0.75, "justification": "mostly correct", "flags": ["minor"]}\n```'

    result = parse_score_json(text)

    assert result == ScoreResult(score=0.75, justification="mostly correct", flags=["minor"])


@pytest.mark.parametrize("score", ["0", "1", "0.0", "1.0", "0.4"])
def test_parse_score_json_accepts_scores_from_zero_to_one(score):
    assert parse_score_json(f'{{"score": {score}, "justification": "ok"}}').score == float(score)


@pytest.mark.parametrize("score", ["85", "7", "1.01", "-0.1", "NaN", "Infinity", "-Infinity"])
def test_parse_score_json_rejects_scores_outside_zero_to_one(score):
    with pytest.raises(ValueError, match="from 0 to 1"):
        parse_score_json(f'{{"score": {score}, "justification": "bad scale"}}')


@pytest.mark.parametrize("score", ["true", "null", '"0.8"', '"high"', "[1]"])
def test_parse_score_json_rejects_scores_that_are_not_numbers(score):
    with pytest.raises(ValueError, match="must be a number"):
        parse_score_json(f'{{"score": {score}, "justification": "wrong type"}}')


@pytest.mark.parametrize("fields", ["", ', "justification": null', ', "justification": "  "'])
def test_parse_score_json_rejects_a_score_with_no_justification(fields):
    with pytest.raises(ValueError, match="justification"):
        parse_score_json(f'{{"score": 0.5{fields}}}')


@pytest.mark.parametrize("fields", ["", ', "flags": null', ', "flags": []'])
def test_parse_score_json_defaults_flags_to_empty(fields):
    assert parse_score_json(f'{{"score": 0.5, "justification": "ok"{fields}}}').flags == []


def test_build_scoring_prompt_contains_item_response_and_rubric():
    prompt = build_scoring_prompt(
        item={"id": "q1", "prompt": "Who?", "expected": "A"},
        response="answer text",
        rubric="Score from 0 to 1",
    )

    assert "Score from 0 to 1" in prompt
    assert '"id": "q1"' in prompt
    assert "answer text" in prompt
    assert "JSON" in prompt


def test_score_item_calls_verifier_and_returns_score(tmp_path: Path):
    rubric_path = tmp_path / "rubric.md"
    rubric_path.write_text("0 to 1 rubric")
    verifier = FakeVerifier('{"score": 0.4, "justification": "weak", "flags": ["missing_evidence"]}')

    result = score_item(
        item={"id": "q1", "prompt": "Name an Australian band"},
        response="Nirvana",
        rubric_path=rubric_path,
        verifier=verifier,
    )

    assert result.score == 0.4
    assert result.flags == ["missing_evidence"]
    assert verifier.messages[0]["role"] == "user"
    assert "0 to 1 rubric" in verifier.messages[0]["content"]


def test_parse_score_json_rejects_missing_score():
    try:
        parse_score_json('{"justification": "no score"}')
    except ValueError as exc:
        assert "score" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_score_item_error_names_the_item(tmp_path: Path):
    rubric_path = tmp_path / "rubric.md"
    rubric_path.write_text("0 to 1 rubric")

    with pytest.raises(ValueError, match="q7.*85"):
        score_item(
            item={"id": "q7", "prompt": "Who?"},
            response="answer",
            rubric_path=rubric_path,
            verifier=FakeVerifier('{"score": 85, "justification": "percent"}'),
        )
