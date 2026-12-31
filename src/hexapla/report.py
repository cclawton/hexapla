"""A short markdown comparison of candidates, for a person reviewing the Gate."""

from __future__ import annotations

from typing import Any

NOT_RUN = "not run"
NOT_SCREENED = "not screened"
UNKNOWN = "unknown"


def comparison_report(matrix: dict[str, Any]) -> str:
    """Render a matrix dict, native or imported from Inspect, as markdown.

    Candidates stay in run order. Anything missing is named, never shown as zero
    or as clean.
    """

    candidates = matrix["candidates"]
    rows = {name: [r for r in matrix["results"] if r["candidate"] == name] for name in candidates}
    lines = [
        f"# {matrix['concordance']}, {matrix['matrix_version']}",
        "",
        f"Eval set: `{matrix['eval_set']}`. Rubric: `{matrix['rubric']}`.",
        "",
    ]
    if len({frozenset(r["item_id"] for r in results) for results in rows.values()}) > 1:
        lines += ["**The candidates did not all run the same items, so their means are not comparable.**", ""]

    if any(r.get("truncated") for r in matrix["results"]):
        lines += [
            "**Some answers were cut off by the token limit. Their scores are for a fragment, and the means include them.**",
            "",
        ]

    lines += _table(
        ["Candidate", "Mean score", "Items run", "Cost of scored answers (USD)", "Cost of whole run (USD)", "Mean latency", "Contamination check", "Answers cut off"],
        [_summary_row(name, rows[name], matrix["aggregates"][name]) for name in candidates],
    )
    item_ids = dict.fromkeys(r["item_id"] for r in matrix["results"])
    lines += _table(
        ["Item", *candidates],
        [[item_id, *(_item_score(rows[name], item_id) for name in candidates)] for item_id in item_ids],
    )
    if settings := matrix.get("candidate_settings"):  # absent from older and imported matrices
        lines += ["Settings:", ""]
        lines += [f"- {name}: " + ", ".join(f"{k} `{v}`" for k, v in fields.items()) for name, fields in settings.items()]
    return "\n".join(lines).rstrip() + "\n"


def _summary_row(name: str, results: list[dict[str, Any]], totals: dict[str, Any]) -> list[str]:
    if not results:
        return [name, NOT_RUN, "0", NOT_RUN, NOT_RUN, NOT_RUN, NOT_RUN, NOT_RUN]
    latency = totals["mean_latency_ms"]
    return [
        name,
        f"{totals['mean_score']:.2f}",
        str(totals["items_run"]),
        _usd(totals["total_cost"]),
        _usd(totals.get("run_cost_usd")),  # absent from older matrices
        UNKNOWN if latency is None else f"{latency / 1000:.2f} s",
        _screening(results),
        _cut_off(results),
    ]


def _usd(cost: float | None) -> str:
    return UNKNOWN if cost is None else f"{cost:.6f}"


def _screening(results: list[dict[str, Any]]) -> str:
    # A run with the check turned off records no scores, so that is not a clean result.
    screened = [c for r in results if (c := r.get("contamination") or {}).get("scores")]
    if not screened:
        return NOT_SCREENED
    text = f"{sum(bool(c.get('flagged')) for c in screened)} of {len(screened)} flagged"
    missing = len(results) - len(screened)
    return f"{text}, {missing} {NOT_SCREENED}" if missing else text


def _cut_off(results: list[dict[str, Any]]) -> str:
    known = [r["truncated"] for r in results if r.get("truncated") is not None]  # absent from older matrices
    if not known:
        return UNKNOWN
    text = f"{sum(known)} of {len(known)}"
    missing = len(results) - len(known)
    return f"{text}, {missing} {UNKNOWN}" if missing else text


def _item_score(results: list[dict[str, Any]], item_id: str) -> str:
    rows = [r for r in results if r["item_id"] == item_id]
    if not rows:
        return NOT_RUN
    mark = " (cut off)" if any(r.get("truncated") for r in rows) else ""
    return f"{sum(r['score'] for r in rows) / len(rows):.2f}{mark}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |"

    return [line(header), "|" + "---|" * len(header), *(line(row) for row in rows), ""]
