# Hexapla

<p align="center">
  <img src="assets/hexapla-logo.png" alt="Hexapla logo" width="360">
</p>

Early-stage evaluation harness for repeatable benchmark runs and result matrices.

The current code focuses on a repeatable benchmark runner:

- load a JSONL evaluation set
- run one or more systems under test against each item
- score outputs with a separate verifier
- capture cost, latency, traces, and per-item justifications
- optionally run simple perturbation checks
- write versioned JSON and CSV result matrices

The project is intentionally small and experimental for now. Public positioning and domain framing live at [hexapla.dev](https://hexapla.dev); this repo stays focused on the harness code and is not the place for manifesto or contribution language.

## Smoke test

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python main_benchmark.py \
  --eval-set examples/benchmark_example/eval_set.jsonl \
  --rubric examples/benchmark_example/rubric.md \
  --sut-contract examples/benchmark_example/sut_contract.json \
  --output benchmarks/results \
  --concordance benchmark_smoke \
  --matrix-version vsmoke \
  --no-contamination \
  --echo-scorer
```

The smoke test uses a deterministic local echo system and scorer. It does not call any network API.

To run an open-weights model on your own machine, start a local server such as Ollama, put your model's name in `configs/local.example.json`, and pass that file as `--sut-contract`. No API key is needed for the candidate. Add `"reasoning": false` to stop the model reasoning before it answers.

To give a model passages to look up before it answers, see `configs/retrieval.example.json`. The corpus is a JSONL file, and every passage needs an `id`, `text`, `source` and `licence`. The run stops if the corpus no longer matches the pinned `index_version`.

To test a conversation, give an item a `follow_ups` list. Each entry is sent as the next user turn, with the conversation so far, and the whole transcript is scored once. The script is fixed and does not react to the replies.

To compare candidates in a finished run as a short markdown table:

```bash
PYTHONPATH=src python main_benchmark.py report \
  --matrix benchmarks/results/evaluation_matrix_vsmoke.json
```

## Licence

Copyright 2026 the Hexapla contributors.

| What | Where | Licence |
|---|---|---|
| Code | `src/`, `tests/`, `configs/`, `main_benchmark.py` | [Apache-2.0](LICENSE) |
| Benchmark data: evaluation items, rubrics, reference answers and published results | `benchmarks/`, `examples/` | [CC BY-SA 4.0](LICENSES/CC-BY-SA-4.0.txt) |
| Documents | `docs/`, this README | [CC BY 4.0](LICENSES/CC-BY-4.0.txt) |

The logo in `assets/` is not covered by these licences.
