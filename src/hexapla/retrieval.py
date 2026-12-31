"""A small keyword index with a version that pins everything affecting its results.

BM25 over a JSONL corpus, with no dependencies and no network. It is a plain
baseline: the same corpus and question always give the same passages.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

REQUIRED_FIELDS = ("id", "text", "source", "licence")

# All of these are part of the index version.
WORD = r"\w+"
K1 = 1.5  # how fast repeated words stop adding weight
B = 0.75  # how much long passages are marked down
PROMPT = """These passages may help. They may not cover the question.

{passages}

Question:
{question}"""


def _words(text: str) -> list[str]:
    return re.findall(WORD, text.lower())


class PassageIndex:
    def __init__(self, passages: list[dict[str, str]]) -> None:
        self.passages = passages
        self._counts = [Counter(_words(p["text"])) for p in passages]
        self._lengths = [sum(counts.values()) for counts in self._counts]
        self._mean_length = sum(self._lengths) / len(passages) or 1.0
        self._containing = Counter(word for counts in self._counts for word in counts)
        pinned = json.dumps(["bm25", WORD, K1, B, PROMPT, passages], sort_keys=True, ensure_ascii=False)
        self.version = "sha256:" + hashlib.sha256(pinned.encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> PassageIndex:
        passages: list[dict[str, str]] = []
        seen: set[str] = set()
        for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            passage = json.loads(line)
            for field in REQUIRED_FIELDS:
                if not isinstance(passage.get(field), str) or not passage[field].strip():
                    raise ValueError(f"{path} line {number}: passage needs a non-empty '{field}'")
            if passage["id"] in seen:
                raise ValueError(f"{path} line {number}: repeated passage id {passage['id']}")
            seen.add(passage["id"])
            passages.append(passage)
        if not passages:
            raise ValueError(f"{path} has no passages")
        return cls(passages)

    def search(self, question: str, top_k: int) -> list[dict[str, str]]:
        """The best matches, best first. Passages sharing no word are left out."""

        words = set(_words(question))
        scored = [(self._score(words, i), -i) for i in range(len(self.passages))]
        best = sorted((pair for pair in scored if pair[0] > 0), reverse=True)[:top_k]
        return [self.passages[-negative] for _, negative in best]

    def _score(self, words: set[str], i: int) -> float:
        counts = self._counts[i]
        damping = K1 * (1 - B + B * self._lengths[i] / self._mean_length)
        total = 0.0
        for word in sorted(words & counts.keys()):  # sorted so rounding never varies
            having = self._containing[word]
            rarity = math.log(1 + (len(self.passages) - having + 0.5) / (having + 0.5))
            total += rarity * counts[word] * (K1 + 1) / (counts[word] + damping)
        return total

    @staticmethod
    def prompt(question: str, passages: list[dict[str, str]]) -> str:
        if not passages:
            return question
        shown = "\n\n".join(f"[{p['id']}] {p['text']}" for p in passages)
        return PROMPT.format(passages=shown, question=question)
