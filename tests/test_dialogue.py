"""Items with scripted follow-up turns."""

import json
from types import SimpleNamespace

import pytest

from hexapla.benchmark_loop import BenchmarkConfig, run_benchmark
from hexapla.config import Config
from hexapla.contamination import screen_contamination
from hexapla.dialogue import answer_item
from hexapla.inspect_adapter import to_inspect_samples
from hexapla.retrieval import PassageIndex
from hexapla.schema import validate_eval_item
from hexapla.scoring import ScoreResult
from hexapla.sut_contract import EchoSUT, OpenRouterSUT, RetrievalSUT, SUTResult

ITEM = {"id": "q1", "prompt": "one", "follow_ups": ["two", "three"]}


class Recorder:
    """Replies r1, r2, ... and keeps a copy of every conversation it was sent."""

    name = "rec"
    metadata: dict = {}

    def __init__(self, cost=1.0, cut_off_on=None):
        self.seen, self.cost, self.cut_off_on = [], cost, cut_off_on

    def call(self, prompt, **kwargs):
        return self.converse([{"role": "user", "content": prompt}], **kwargs)

    def converse(self, messages, **kwargs):
        self.seen.append([dict(m) for m in messages])
        n = len(self.seen)
        return SUTResult(f"r{n}", 10.0, self.cost, f"t{n}", truncated=n == self.cut_off_on)


def test_three_turns_run_against_the_echo_system():
    result = answer_item(EchoSUT(prefix="> "), ITEM)
    assert result.response == (
        "User: one\n\nAssistant: > one\n\nUser: two\n\nAssistant: > two\n\nUser: three\n\nAssistant: > three"
    )
    assert [turn["response"] for turn in result.raw["turns"]] == ["> one", "> two", "> three"]


def test_each_turn_sees_the_whole_conversation_so_far():
    sut = Recorder()
    answer_item(sut, ITEM)
    assert [[m["content"] for m in messages] for messages in sut.seen] == [
        ["one"], ["one", "r1", "two"], ["one", "r1", "two", "r2", "three"],
    ]
    assert [m["role"] for m in sut.seen[2]] == ["user", "assistant", "user", "assistant", "user"]


def test_cost_and_latency_cover_every_turn():
    result = answer_item(Recorder(cost=0.5), ITEM)
    assert (result.cost_usd, result.latency_ms) == (1.5, 30.0)


def test_one_cut_off_turn_marks_the_whole_answer():
    result = answer_item(Recorder(cut_off_on=2), ITEM)
    assert result.truncated is True
    assert [turn["truncated"] for turn in result.raw["turns"]] == [False, True, False]


def test_an_item_without_follow_ups_is_answered_as_before():
    result = answer_item(EchoSUT(), {"id": "q", "prompt": "one"})
    assert result.response == "one"
    assert "turns" not in result.raw


def test_a_candidate_that_cannot_hold_a_conversation_is_named():
    single = SimpleNamespace(name="single", metadata={}, call=lambda prompt: None)
    with pytest.raises(TypeError, match="single"):
        answer_item(single, ITEM)


def test_hosted_candidate_sends_the_conversation():
    sut = OpenRouterSUT("m", "openai/gpt-4o-mini", Config(api_key="unused"))
    seen = []

    def create(**kwargs):
        seen.append([dict(m) for m in kwargs["messages"]])
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok"))], usage=None
        )

    sut.backend._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    answer_item(sut, ITEM)
    assert [len(messages) for messages in seen] == [1, 3, 5]


def test_retrieval_looks_up_each_turn_and_keeps_passages_out_of_the_history():
    index = PassageIndex([
        {"id": "a", "text": "apples are red", "source": "s", "licence": "CC0 1.0"},
        {"id": "b", "text": "bananas are yellow", "source": "s", "licence": "CC0 1.0"},
    ])
    base = Recorder()
    item = {"id": "q", "prompt": "apples?", "follow_ups": ["bananas?", "apples again?"]}
    result = answer_item(RetrievalSUT("n", base, index, top_k=1), item)
    assert "apples are red" in base.seen[0][-1]["content"]
    assert "bananas are yellow" in base.seen[1][-1]["content"]
    assert [m["content"] for m in base.seen[1][:-1]] == ["apples?", "r1"]
    assert result.raw["retrieval"] == {"index_version": index.version, "passage_ids": ["a", "b"]}


@pytest.mark.parametrize("follow_ups", [[], "two", [""], [1], None])
def test_bad_follow_ups_are_rejected(follow_ups):
    with pytest.raises(ValueError, match="follow_ups"):
        validate_eval_item({"id": "q", "prompt": "p", "follow_ups": follow_ups})


def test_screening_repeats_the_whole_conversation():
    sut = Recorder()
    screen_contamination(ITEM, sut, lambda item, response: ScoreResult(1.0, "j"), operators=["identity"])
    assert len(sut.seen) == 3


def test_inspect_export_refuses_to_drop_the_follow_ups():
    with pytest.raises(ValueError, match="q1"):
        to_inspect_samples([ITEM])


@pytest.fixture
def config(tmp_path):
    def build(**overrides):
        (tmp_path / "e.jsonl").write_text(json.dumps(ITEM) + "\n")
        (tmp_path / "r.md").write_text("rubric")
        return BenchmarkConfig("c", tmp_path / "e.jsonl", tmp_path / "r.md", tmp_path / "out", "v", **overrides)

    return build


def _run(config, sut):
    scored = []

    def scorer(item, response):
        scored.append(response)
        return ScoreResult(1.0, "j", [])

    _, (json_path, _) = run_benchmark(config, [sut], None, scorer=scorer)
    return json.loads(json_path.read_text()), scored


def test_run_scores_the_transcript_once_and_saves_each_turn(config):
    saved, scored = _run(config(contamination=False), Recorder())
    [row] = saved["results"]
    assert scored == [row["response"]]
    assert [(t["user"], t["response"], t["trace_id"]) for t in row["turns"]] == [
        ("one", "r1", "t1"), ("two", "r2", "t2"), ("three", "r3", "t3"),
    ]


def test_follow_up_turns_are_not_counted_as_screening(config):
    saved, _ = _run(config(), Recorder(cost=1.0))
    [row] = saved["results"]
    assert (row["cost_usd"], row["screening_cost_usd"]) == (3.0, 12.0)


def test_cost_cap_can_stop_a_conversation_partway(config):
    sut = Recorder(cost=1.0)
    with pytest.raises(RuntimeError, match="cost limit"):
        run_benchmark(config(max_cost_usd=2.0), [sut], None, scorer=lambda i, r: ScoreResult(1.0, "j", []))
    assert len(sut.seen) == 2


def test_run_names_a_candidate_that_cannot_converse_before_any_call(config):
    first = Recorder()
    single = SimpleNamespace(name="single", metadata={}, call=lambda prompt: None)
    with pytest.raises(TypeError, match="single"):
        run_benchmark(config(), [first, single], None, scorer=lambda i, r: ScoreResult(1.0, "j", []))
    assert first.seen == []
