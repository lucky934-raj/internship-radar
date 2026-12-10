"""CI limits for the evaluations: which numbers must not get worse.

Limits live in eval/thresholds.json. A key ending in `_max` is an upper limit and
`_min` a lower limit; keys starting with `_` are notes. Limits are only applied to
fully human-reviewed labels: checking against unreviewed labels would make CI
enforce guesses.
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / "thresholds.json"


class ThresholdError(ValueError):
    pass


def load(path, section: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if section not in data:
        raise ThresholdError(f"{path} has no '{section}' section")
    limits = {k: v for k, v in data[section].items() if not k.startswith("_")}
    bad = [k for k in limits if not k.endswith(("_min", "_max"))]
    if bad:
        raise ThresholdError(f"limit names must end in _min or _max: {bad}")
    return limits


def extraction_values(report: dict) -> tuple[dict, int, int]:
    """Values the limits refer to, from eval_extraction's JSON report (all listings)."""
    g = report["groups"]["all"]
    cur = g["systems"]["current"]
    d = cur["decisions"]["all"]
    acc = d["accuracy"]
    values = {
        "false_exclusion": d["false_exclusion"]["k"],
        "false_inclusion": d["false_inclusion"]["k"],
        "field_hallucination": cur["fields_micro"]["hallucination"][0],
        "decision_accuracy": acc["k"] / acc["n"] if acc["n"] else 0.0,
    }
    return values, g["reviewed"], g["n"]


def matching_values(summary: dict, k: int = 5) -> dict:
    """Values the limits refer to, from eval_matching's per-system summary."""
    cur, rnd = summary["current"], summary["random"]

    def mean(s, m):
        return s[m]["mean"] if s[m]["mean"] is not None else 0.0

    return {
        f"recall@{k}": mean(cur, f"recall@{k}"),
        "mrr": mean(cur, "rr"),
        f"ndcg@{k}": mean(cur, f"ndcg@{k}"),
        "relevant_set_aside": cur["set_aside_relevant"]["k"],
        f"ndcg@{k}_margin_over_random": mean(cur, f"ndcg@{k}") - mean(rnd, f"ndcg@{k}"),
    }


def check(values: dict, limits: dict, reviewed: int, total: int) -> list[str]:
    """Return one message per broken limit (empty list = all passed)."""
    if reviewed < total:
        return [f"limits need fully reviewed labels: only {reviewed} of {total} are reviewed"]
    failures = []
    for key, limit in sorted(limits.items()):
        name, kind = key.rsplit("_", 1)
        if name not in values:
            failures.append(f"{key}: no such value (known: {sorted(values)})")
            continue
        v = values[name]
        if (kind == "max" and v > limit) or (kind == "min" and v < limit):
            failures.append(f"{name} = {_fmt(v)}, limit {'<=' if kind == 'max' else '>='} {_fmt(limit)}")
    return failures


def report(failures: list[str], limits: dict) -> None:
    """Print the outcome and exit non-zero if any limit is broken."""
    if failures:
        print("\nTHRESHOLDS FAILED:")
        for f in failures:
            print(f"  - {f}")
        raise SystemExit(1)
    print(f"\nThresholds: all {len(limits)} passed.")


def _fmt(x) -> str:
    return f"{x:.3f}" if isinstance(x, float) else str(x)
