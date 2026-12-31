"""System-under-test contracts for Hexapla benchmark runs.

A benchmark candidate can be a frontier model, a local model, or a composed
architecture hidden behind the same tiny interface: call(prompt) -> SUTResult,
and converse(messages) -> SUTResult for items with more than one turn.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Protocol
from urllib.parse import urlsplit

from .backend import Backend
from .config import Config
from .retrieval import PassageIndex


@dataclass(frozen=True)
class SUTResult:
    """Result returned by a system under test."""

    response: str
    latency_ms: float
    cost_usd: float
    trace_id: str
    raw: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False  # stopped by the token limit, so the response is a fragment

    def to_dict(self) -> dict[str, Any]:
        return {
            "response": self.response,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
            "trace_id": self.trace_id,
            "raw": self.raw,
            "truncated": self.truncated,
        }


class SystemUnderTest(Protocol):
    """Protocol every benchmark candidate must satisfy."""

    @property
    def name(self) -> str: ...

    @property
    def metadata(self) -> dict[str, Any]: ...

    def call(self, prompt: str, **kwargs: Any) -> SUTResult: ...

    def converse(self, messages: list[dict[str, str]], **kwargs: Any) -> SUTResult:
        """Reply to the last message, given the whole conversation so far."""
        ...


def _user(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


class EchoSUT:
    """Deterministic no-network SUT for smoke tests."""

    def __init__(self, name: str = "echo", prefix: str = "") -> None:
        self._name = name
        self.prefix = prefix

    @property
    def name(self) -> str:
        return self._name

    @property
    def metadata(self) -> dict[str, Any]:
        return {"backend": "echo", "prefix": self.prefix}

    def call(self, prompt: str, **kwargs: Any) -> SUTResult:
        return self.converse(_user(prompt), **kwargs)

    def converse(self, messages: list[dict[str, str]], **kwargs: Any) -> SUTResult:
        started = time.perf_counter()
        response = f"{self.prefix}{messages[-1]['content']}"
        return SUTResult(
            response=response,
            latency_ms=(time.perf_counter() - started) * 1000,
            cost_usd=0.0,
            trace_id=f"echo-{uuid.uuid4().hex[:12]}",
            raw={"kwargs": kwargs},
        )


class OpenRouterSUT:
    """OpenRouter-backed model candidate."""

    def __init__(self, name: str, model: str, config: Config) -> None:
        self._name = name
        self.model = model
        self.backend = Backend(model=model, config=config)

    @property
    def name(self) -> str:
        return self._name

    @property
    def metadata(self) -> dict[str, Any]:
        return {"backend": "openrouter", "model": self.model}

    def call(self, prompt: str, **kwargs: Any) -> SUTResult:
        return self.converse(_user(prompt), **kwargs)

    def converse(self, messages: list[dict[str, str]], **kwargs: Any) -> SUTResult:
        started = time.perf_counter()
        cost_before = self.backend.cost_usd
        result = self.backend.chat(
            messages,
            temperature=kwargs.get("temperature", 0.0),
            max_tokens=kwargs.get("max_tokens"),
        )
        latency_ms = (time.perf_counter() - started) * 1000
        cost_delta = self.backend.cost_usd - cost_before
        return SUTResult(
            response=result.text,
            latency_ms=latency_ms,
            cost_usd=cost_delta,
            trace_id=f"{self.metadata['backend']}-{uuid.uuid4().hex[:12]}",
            raw={"usage": result.usage.to_dict(), "model": self.model},
            truncated=result.truncated,
        )


OLLAMA_URL = "http://127.0.0.1:11434/v1"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class LocalSUT(OpenRouterSUT):
    """An open-weights model served on this machine.

    Works with any server that speaks the OpenAI chat API, such as Ollama,
    llama.cpp or LM Studio. It will not use another machine's address, or an
    Ollama tag that the local server forwards to a cloud.
    """

    def __init__(
        self, name: str, model: str, config: Config, base_url: str = OLLAMA_URL, reasoning: bool = True
    ) -> None:
        if urlsplit(base_url).hostname not in LOOPBACK_HOSTS:
            raise ValueError(f"Local candidate '{name}' must use an address on this machine, got {base_url}")
        if model.endswith(("-cloud", ":cloud")):
            raise ValueError(f"Local candidate '{name}' uses {model}, which runs in a cloud")
        if not isinstance(reasoning, bool):
            raise ValueError(f"Local candidate '{name}': 'reasoning' must be true or false, got {reasoning!r}")
        self._name = name
        self.model = model
        self.base_url = base_url
        self.reasoning = reasoning
        # The hosted key stays out of requests to a local server.
        local = replace(config, base_url=base_url, api_key="local")
        self.backend = Backend(model=model, config=local, free=True, reasoning_off=not reasoning)

    @property
    def metadata(self) -> dict[str, Any]:
        reasoning = "model default" if self.reasoning else "off"
        return {"backend": "local", "model": self.model, "base_url": self.base_url, "reasoning": reasoning}


class RetrievalSUT:
    """A model given passages from a pinned index before it answers."""

    def __init__(self, name: str, base: SystemUnderTest, index: PassageIndex, top_k: int = 3) -> None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"Retrieval candidate '{name}': 'top_k' must be a positive whole number, got {top_k!r}")
        self.name = name
        self.base = base
        self.index = index
        self.top_k = top_k

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "backend": "retrieval",
            "index_version": self.index.version,
            "top_k": self.top_k,
            "base": self.base.metadata,
        }

    def call(self, prompt: str, **kwargs: Any) -> SUTResult:
        return self._answer(prompt, lambda text: self.base.call(text, **kwargs))

    def converse(self, messages: list[dict[str, str]], **kwargs: Any) -> SUTResult:
        """Look up the latest message only. Earlier passages stay out of the history."""

        earlier = messages[:-1]
        return self._answer(messages[-1]["content"], lambda text: self.base.converse([*earlier, *_user(text)], **kwargs))

    def _answer(self, question: str, ask: Callable[[str], SUTResult]) -> SUTResult:
        started = time.perf_counter()
        passages = self.index.search(question, self.top_k)
        result = ask(self.index.prompt(question, passages))
        found = {"index_version": self.index.version, "passage_ids": [p["id"] for p in passages]}
        return replace(
            result, latency_ms=(time.perf_counter() - started) * 1000, raw={**result.raw, "retrieval": found}
        )


def _load_retrieval(name: str, candidate: dict[str, Any], config: Config) -> RetrievalSUT:
    for field_name in ("corpus", "base"):
        if not candidate.get(field_name):
            raise ValueError(f"Retrieval candidate '{name}' must define '{field_name}'")
    index = PassageIndex.load(candidate["corpus"])
    pinned = candidate.get("index_version")
    if pinned is None:
        raise ValueError(f"Retrieval candidate '{name}' must pin 'index_version'. It is now {index.version}")
    if pinned != index.version:
        raise ValueError(f"Retrieval candidate '{name}': index {index.version} does not match the pinned {pinned}")
    return RetrievalSUT(name, _load_candidate(candidate["base"], config), index, candidate.get("top_k", 3))


def _load_candidate(candidate: Any, config: Config) -> SystemUnderTest:
    if not isinstance(candidate, dict):
        raise ValueError("Each candidate must be an object")
    candidate_type = candidate.get("type", "openrouter")
    name = candidate.get("name") or candidate.get("model")
    if not name:
        raise ValueError("Each candidate must define 'name' or 'model'")

    if candidate_type == "echo":
        return EchoSUT(name=name, prefix=candidate.get("prefix", ""))
    if candidate_type == "retrieval":
        return _load_retrieval(name, candidate, config)
    if candidate_type not in ("openrouter", "local"):
        raise ValueError(f"Unsupported SUT type: {candidate_type}")

    model = candidate.get("model")
    if not model:
        raise ValueError(f"Candidate '{name}' must define 'model'")
    if candidate_type == "openrouter":
        return OpenRouterSUT(name=name, model=model, config=config)
    options = {key: candidate[key] for key in ("base_url", "reasoning") if key in candidate}
    return LocalSUT(name=name, model=model, config=config, **options)


def load_sut_contract(contract: dict[str, Any], config: Config) -> list[SystemUnderTest]:
    """Build SUT instances from a contract dictionary.

    Expected shape:
        {"candidates": [{"name": "glm", "type": "openrouter", "model": "..."}]}
    """

    candidates = contract.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("SUT contract must contain a non-empty 'candidates' list")

    suts = [_load_candidate(candidate, config) for candidate in candidates]
    names = [sut.name for sut in suts]
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"Candidate names must be unique, repeated: {', '.join(repeated)}")
    return suts
