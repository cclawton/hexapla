"""Answering one eval item, which may carry scripted follow-up turns."""

from __future__ import annotations

import uuid
from typing import Any

from .sut_contract import SUTResult, SystemUnderTest


def check_can_answer(sut: SystemUnderTest, item: dict[str, Any]) -> None:
    if item.get("follow_ups") and not callable(getattr(sut, "converse", None)):
        raise TypeError(f"Candidate '{sut.name}' has no 'converse' method, so it cannot run item {item.get('id')}")


def answer_item(sut: SystemUnderTest, item: dict[str, Any]) -> SUTResult:
    """Run an item and return one result.

    With `follow_ups`, the turns are sent in order, each with the conversation
    so far. The response is then the whole transcript, and `raw["turns"]` holds
    each exchange. The script is fixed: it does not react to the replies.
    """

    check_can_answer(sut, item)
    if not item.get("follow_ups"):
        return sut.call(str(item["prompt"]))

    messages: list[dict[str, str]] = []
    exchanges: list[tuple[str, SUTResult]] = []
    for user in (str(item["prompt"]), *item["follow_ups"]):
        messages.append({"role": "user", "content": user})
        reply = sut.converse(messages)
        messages.append({"role": "assistant", "content": reply.response})
        exchanges.append((user, reply))

    raw: dict[str, Any] = {"turns": [_turn(user, reply) for user, reply in exchanges]}
    if lookups := [reply.raw["retrieval"] for _, reply in exchanges if "retrieval" in reply.raw]:
        used = dict.fromkeys(passage_id for lookup in lookups for passage_id in lookup["passage_ids"])
        raw["retrieval"] = {"index_version": lookups[0]["index_version"], "passage_ids": list(used)}
    return SUTResult(
        response="\n\n".join(f"User: {user}\n\nAssistant: {reply.response}" for user, reply in exchanges),
        latency_ms=sum(reply.latency_ms for _, reply in exchanges),
        cost_usd=sum(reply.cost_usd for _, reply in exchanges),
        trace_id=f"dialogue-{uuid.uuid4().hex[:12]}",
        raw=raw,
        truncated=any(reply.truncated for _, reply in exchanges),
    )


def _turn(user: str, reply: SUTResult) -> dict[str, Any]:
    turn = {
        "user": user,
        "response": reply.response,
        "cost_usd": reply.cost_usd,
        "latency_ms": reply.latency_ms,
        "trace_id": reply.trace_id,
        "truncated": reply.truncated,
    }
    return turn | ({"retrieval": reply.raw["retrieval"]} if "retrieval" in reply.raw else {})
