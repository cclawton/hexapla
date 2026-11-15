# Hexapla Inspect handoff

Date: 2026-07-20
Repo: `/Users/craiglawton/Hacking/hexapla`
Branch: `main`
Status: Item-level score and response parity holds on the 5-item OzRock smoke. An Inspect-log exporter exists. Inspect stays an optional runner, not a supported Gate backend. Logs and result matrices stay untracked.

## Decision so far

Keep native Hexapla as the source of truth for Gate artefacts.

Inspect is a viable optional execution backend for scoring and traces. It is not yet a replacement for the native matrix.

## What is done

- Custom Inspect scorer lives in `src/hexapla/inspect_scorer.py`.
- The scorer is a registered factory, not a plain function and not `model_graded_qa`.
- Generated tasks call `hexapla_scorer(rubric_path=..., verifier_model=...)`.
- Rubric paths in generated tasks are `__file__`-relative absolute paths.
- Verifier calls use `ChatMessageUser`, not raw role/content dicts.
- `export-inspect` no longer emits `make_hexapla_scorer` or `model_graded_qa`.
- Full test suite last run: `python -m pytest -q` → 55 passed.

## What failed, and the fix

1. `model_graded_qa` returned NaN because it could not parse Hexapla JSON scores.
2. Passing the scorer factory itself (`scorer=hexapla_scorer`) raised `Object does not have registry info`. Inspect needs the instantiated scorer (`scorer=hexapla_scorer(...)`).
3. `Task(metadata=...)` did not reach the scorer as config. Pass rubric path and verifier model as factory arguments.
4. A bare relative `rubric.md` failed when Inspect changed working directory.
5. Raw `{"role": "user", "content": ...}` dicts failed inside Inspect model `generate()`. Use `ChatMessageUser`.
6. Native CLI verifier model must be `openai/gpt-4o-mini`. `openrouter/openai/gpt-4o-mini` is rejected by the OpenRouter client. Inspect CLI still wants the `openrouter/` prefix.

## Verification

### Tests

```bash
python -m pytest tests/test_inspect_adapter.py tests/test_inspect_scorer.py tests/test_inspect_export_cli.py -q
# 12 passed

python -m pytest -q
# 55 passed
```

### 2-item Inspect smoke (2026-07-19)

```bash
PYTHONPATH=src inspect eval benchmarks/ozrock/inspect_task.py \
  --model openrouter/openai/gpt-4o-mini \
  --limit 2
```

Result: `hexapla_scorer` accuracy `0.625`, stderr `0.375`.
Log: `logs/2026-07-19T05-18-26-00-00_ozrock_kyWrN3WgJsTRN7jpQLT8Co.eval`

That aggregate matches the expected mean of native scores `0.25` and `1.0`. Item-level scores were not re-extracted from that binary log in this handoff.

### 5-item side-by-side (2026-07-20)

OzRock eval set is 5 items, not a larger set. The example SUT contract is echo-only. The real comparison used a temporary OpenRouter contract at `/tmp/ozrock-openrouter.json` (not in the repo).

Native:

```bash
PYTHONPATH=src python main_benchmark.py \
  --eval-set benchmarks/ozrock/eval_set.jsonl \
  --rubric benchmarks/ozrock/rubric.md \
  --sut-contract /tmp/ozrock-openrouter.json \
  --output benchmarks/results/ozrock-side-by-side \
  --concordance ozrock-side-by-side \
  --verifier-model openai/gpt-4o-mini \
  --max-items 5
```

Native scores (`gpt-4o-mini`):

- ozrock-001: 0.25, response `Fraternity`
- ozrock-002: 1.00, response `The Easybeats`
- ozrock-003: 1.00, response `APRA AMCOS`
- ozrock-004: 0.00, response `The Espy`
- ozrock-005: 1.00, response `Mushroom Records`
- mean: 0.65
- total cost: 0.000036 USD

Matrix: `benchmarks/results/ozrock-side-by-side/evaluation_matrix_v20260720-203826.json`

Inspect:

```bash
PYTHONPATH=src inspect eval benchmarks/ozrock/inspect_task.py \
  --model openrouter/openai/gpt-4o-mini \
  --limit 5 \
  --log-dir benchmarks/results/ozrock-side-by-side/inspect-logs
```

Result: accuracy `0.650`, stderr `0.218`, 3,204 tokens, about 5 seconds.
Log: `benchmarks/results/ozrock-side-by-side/inspect-logs/2026-07-20T10-39-39-00-00_ozrock_CDZZpE5Ys77YHPTnNoZj49.eval`

Aggregate parity holds. Item-level Inspect scores were not extracted. `inspect log dump` did not return parseable JSON in the quick check, so do not treat item-level parity as proven.

## Gate artefact gap

Native output already has the Gate fields: score, justification, cost, latency, trace id, contamination flag, raw response.

Inspect output is an `.eval` log. It has richer traces, but it does not write the Hexapla JSON/CSV matrix. There is no exporter from Inspect logs back into the Gate artefact.

## Uncommitted files

Modified:

- `benchmarks/ozrock/inspect_task.py`
- `docs/inspect-smoke-findings.md`
- `src/hexapla/inspect_adapter.py`
- `tests/test_inspect_adapter.py`
- `tests/test_inspect_export_cli.py`

New, should be reviewed for commit:

- `src/hexapla/inspect_scorer.py`
- `tests/test_inspect_scorer.py`
- `docs/inspect-handoff.md`

Local artefacts, do not commit:

- `logs/`
- `benchmarks/results/`

## Next actions

1. Extract item-level scores from the 5-item Inspect `.eval` log and compare them to the native matrix.
2. If item scores match, add an exporter from Inspect logs to the Hexapla matrix shape, or explicitly decide not to.
3. Only after that, decide whether Inspect stays an optional runner or becomes a supported backend.
4. Commit the scorer, tests, regenerated task, exporter, and docs. Leave logs and result matrices out.

## Follow-up 2026-11-15

Item-level scores were extracted from `benchmarks/results/ozrock-side-by-side/inspect-logs/2026-07-20T10-39-39-00-00_ozrock_CDZZpE5Ys77YHPTnNoZj49.eval` with stdlib `zipfile` (the log is zstd; `inspect log dump` is not required).

| item | score | response | match |
| --- | --- | --- | --- |
| ozrock-001 | 0.25 | Fraternity | yes |
| ozrock-002 | 1.00 | The Easybeats | yes |
| ozrock-003 | 1.00 | APRA AMCOS | yes |
| ozrock-004 | 0.00 | The Espy | yes |
| ozrock-005 | 1.00 | Mushroom Records | yes |

Mean 0.65 on both paths. Justifications differ because each path graded independently. Do not treat that as a score mismatch.

Inspect SUT cost summed to 0.000034 USD versus native 0.000036. Verifier cost in the Inspect log was 0.000557 and is kept out of `cost_usd`. Latency is the same order of magnitude but not identical; ozrock-002 was 2307 ms in Inspect versus 921 ms native. Those are separate calls, not a mapping error.

Candidate identity does not match. Native matrix candidate is `gpt-4o-mini`. The exporter keeps the Inspect model arg, `openrouter/openai/gpt-4o-mini`. Contamination is `available: false`, not a clean flag. ozrock-004 preserved scorer flag `wrong_country_context`.

### Exporter

```bash
PYTHONPATH=src python main_benchmark.py import-inspect \
  --log benchmarks/results/ozrock-side-by-side/inspect-logs/2026-07-20T10-39-39-00-00_ozrock_CDZZpE5Ys77YHPTnNoZj49.eval \
  --output benchmarks/results/ozrock-side-by-side \
  --concordance ozrock-side-by-side \
  --eval-set benchmarks/ozrock/eval_set.jsonl \
  --rubric benchmarks/ozrock/rubric.md \
  --matrix-version v20260720-inspect
```

`cost_usd` and `latency_ms` are the generate call only. `verifier_cost_usd` is separate. Missing contamination is written `unavailable` in CSV, never `False`.

### Decision

Inspect stays an optional runner. It is not a supported Gate backend.

Score and response parity on this 5-item smoke is real. It is not a standing contract. Gate still cannot treat an Inspect matrix as native evidence: there is no perturbation screen, the candidate slug is not the native SUT name, and cost/latency come from a different run.

Recorded in `docs/inspect-integration-decision.md`.

### Verification

```bash
python -m pytest -q
# 58 passed with inspect-ai installed
# 57 passed, 1 skipped without it (registry factory test)
```

## Do not

- Do not pass `scorer=hexapla_scorer` without calling it.
- Do not put scorer config only in `Task(metadata=...)`.
- Do not send raw chat dicts to Inspect `generate()`.
- Do not use `openrouter/openai/gpt-4o-mini` as the native `--verifier-model`.
- Do not report aggregate match as item-level parity.
