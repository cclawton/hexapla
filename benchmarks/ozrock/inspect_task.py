"""Inspect AI task spike for the ozrock Hexapla benchmark.

Run after installing Inspect AI, for example:
    inspect eval benchmarks/ozrock/inspect_task.py --model openrouter/openai/gpt-4o-mini
"""

from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset
from inspect_ai.solver import generate
from hexapla.inspect_scorer import hexapla_scorer

_TASK_DIR = Path(__file__).resolve().parent


@task
def ozrock():
    dataset_path = _TASK_DIR / "inspect_samples.jsonl"
    rubric_path = str(_TASK_DIR / "rubric.md")
    return Task(
        dataset=json_dataset(str(dataset_path)),
        solver=generate(),
        scorer=hexapla_scorer(
            rubric_path=rubric_path,
            verifier_model="openrouter/openai/gpt-4o-mini",
        ),
    )
