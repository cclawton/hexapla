"""A candidate that looks passages up in a pinned corpus before it answers."""

import json

import pytest

from hexapla.benchmark_loop import BenchmarkConfig, run_benchmark
from hexapla.config import Config
from hexapla.retrieval import PassageIndex
from hexapla.scoring import ScoreResult
from hexapla.sut_contract import load_sut_contract

PASSAGES = [
    {"id": "easybeats", "text": "The Easybeats released Friday on My Mind in 1966.", "source": "Notes A", "licence": "CC0 1.0"},
    {"id": "acdc", "text": "AC/DC formed in Sydney in 1973.", "source": "Notes B", "licence": "CC0 1.0"},
    {"id": "skyhooks", "text": "Skyhooks released Living in the 70's in 1974.", "source": "Notes C", "licence": "CC0 1.0"},
]


@pytest.fixture
def corpus(tmp_path):
    def write(passages=PASSAGES):
        path = tmp_path / "corpus.jsonl"
        path.write_text("".join(json.dumps(p) + "\n" for p in passages), encoding="utf-8")
        return path

    return write


def _contract(path, **fields):
    candidate = {
        "name": "looked-up", "type": "retrieval", "corpus": str(path), "index_version": PassageIndex.load(path).version,
        "top_k": 1, "base": {"name": "inner", "type": "echo"},
    } | fields
    return {"candidates": [{k: v for k, v in candidate.items() if v is not None}]}


def _load(path, **fields):
    [sut] = load_sut_contract(_contract(path, **fields), Config(api_key="unused"))
    return sut


def test_search_ranks_the_matching_passage_first(corpus):
    index = PassageIndex.load(corpus())
    assert [p["id"] for p in index.search("Who released Friday on My Mind?", 2)] == ["easybeats", "skyhooks"]


def test_search_returns_nothing_when_no_word_matches(corpus):
    assert PassageIndex.load(corpus()).search("zebra", 3) == []


def test_version_is_stable_and_changes_with_the_corpus(corpus):
    first = PassageIndex.load(corpus()).version
    assert PassageIndex.load(corpus()).version == first
    changed = [{**PASSAGES[0], "text": "Changed."}, *PASSAGES[1:]]
    assert PassageIndex.load(corpus(changed)).version != first


@pytest.mark.parametrize("name, value", [("K1", 9.0), ("B", 0.1), ("PROMPT", "{passages} {question}"), ("WORD", "[a-z]+")])
def test_version_changes_with_the_way_passages_are_found_or_shown(corpus, monkeypatch, name, value):
    before = PassageIndex.load(corpus()).version
    monkeypatch.setattr(f"hexapla.retrieval.{name}", value)
    assert PassageIndex.load(corpus()).version != before


@pytest.mark.parametrize("field", ["id", "text", "source", "licence"])
def test_every_passage_needs_its_source_and_licence(corpus, field):
    broken = [{k: v for k, v in PASSAGES[0].items() if k != field}]
    with pytest.raises(ValueError, match=field):
        PassageIndex.load(corpus(broken))


@pytest.mark.parametrize("passages, message", [([], "no passages"), ([PASSAGES[0], PASSAGES[0]], "easybeats")])
def test_empty_or_repeated_passages_are_rejected(corpus, passages, message):
    with pytest.raises(ValueError, match=message):
        PassageIndex.load(corpus(passages))


def test_model_is_given_the_passage_and_the_question(corpus):
    response = _load(corpus()).call("Who released Friday on My Mind?").response
    assert "The Easybeats released Friday on My Mind in 1966." in response
    assert "Skyhooks" not in response
    assert response.endswith("Who released Friday on My Mind?")


def test_question_is_unchanged_when_nothing_is_found(corpus):
    result = _load(corpus()).call("zebra")
    assert result.response == "zebra"
    assert result.raw["retrieval"]["passage_ids"] == []


def test_a_missing_pin_is_rejected_and_the_error_gives_the_version(corpus):
    path = corpus()
    with pytest.raises(ValueError, match=PassageIndex.load(path).version):
        _load(path, index_version=None)


def test_a_corpus_that_no_longer_matches_its_pin_is_rejected(corpus):
    contract = _contract(corpus())
    corpus([{**PASSAGES[0], "text": "Changed."}])
    with pytest.raises(ValueError, match="does not match"):
        load_sut_contract(contract, Config())


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "3"])
def test_top_k_must_be_a_positive_whole_number(corpus, top_k):
    with pytest.raises(ValueError, match="top_k"):
        _load(corpus(), top_k=top_k)


@pytest.mark.parametrize("field", ["corpus", "base"])
def test_corpus_and_base_are_required(corpus, field):
    contract = _contract(corpus())
    del contract["candidates"][0][field]
    with pytest.raises(ValueError, match=field):
        load_sut_contract(contract, Config())


def test_cost_and_cut_off_come_from_the_base_model(corpus):
    from hexapla.sut_contract import RetrievalSUT, SUTResult

    class Base:
        name = "b"
        metadata: dict = {}

        def call(self, prompt, **kwargs):
            return SUTResult("r", 1.0, 0.25, "t", raw={"usage": 1}, truncated=True)

    index = PassageIndex.load(corpus())
    result = RetrievalSUT("n", Base(), index, top_k=1).call("Friday")
    assert (result.cost_usd, result.truncated, result.raw["usage"]) == (0.25, True, 1)


def test_run_records_the_pinned_index_and_the_passages_used(corpus, tmp_path):
    path = corpus()
    (tmp_path / "e.jsonl").write_text('{"id": "q1", "prompt": "Who released Friday on My Mind?"}\n')
    (tmp_path / "r.md").write_text("rubric")
    config = BenchmarkConfig("c", tmp_path / "e.jsonl", tmp_path / "r.md", tmp_path / "out", "v")
    _, (json_path, _) = run_benchmark(config, [_load(path)], None, scorer=lambda i, r: ScoreResult(1.0, "j", []))
    saved = json.loads(json_path.read_text())
    version = PassageIndex.load(path).version
    settings = saved["candidate_settings"]["looked-up"]
    assert (settings["backend"], settings["index_version"], settings["top_k"]) == ("retrieval", version, 1)
    assert settings["base"] == {"backend": "echo", "prefix": ""}
    assert saved["results"][0]["retrieval"] == {"index_version": version, "passage_ids": ["easybeats"]}
