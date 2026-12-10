"""Scoring functions for the evaluations (pure Python, unit-tested).

Conventions for gold labels
  - a field that is ABSENT from a gold record is unlabelled: it is left out of
    that field's denominator entirely;
  - a field whose gold value is None means "the listing does not state it".

Rates are returned as (k, n) counts, not bare percentages, so reports can show
sample sizes and confidence intervals.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable, Iterable, Optional, Sequence


def field_match(pred: Any, gold: Any, tol: float = 0.05) -> bool:
    """Numbers match within 5%; lists match as sets (case-insensitive); else exact.

    Booleans are compared as booleans (True does not match 1).
    """
    if pred is None or gold is None:
        return pred is None and gold is None
    if isinstance(gold, bool) or isinstance(pred, bool):
        return pred is gold
    if isinstance(gold, (int, float)) and isinstance(pred, (int, float)):
        if gold == 0:
            return pred == 0
        return abs(pred - gold) / abs(gold) <= tol
    if isinstance(gold, list) and isinstance(pred, list):
        return {str(x).strip().lower() for x in pred} == {str(x).strip().lower() for x in gold}
    if isinstance(gold, str) and isinstance(pred, str):
        return pred.strip().lower() == gold.strip().lower()
    return pred == gold


def field_accuracy(pairs: Iterable[tuple[dict, dict]], fields: Sequence[str]) -> dict[str, Optional[float]]:
    """pairs = (predicted, gold) per listing. Accuracy per field and 'overall'.

    Only listings whose gold record contains the field count towards it. A field
    with no labels at all gets None and is left out of 'overall'.
    """
    pairs = list(pairs)
    acc: dict[str, Optional[float]] = {}
    for f in fields:
        labelled = [(p, g) for p, g in pairs if f in g]
        acc[f] = (sum(field_match(p.get(f), g[f]) for p, g in labelled) / len(labelled)) if labelled else None
    scored = [v for v in acc.values() if v is not None]
    acc["overall"] = sum(scored) / len(scored) if scored else None
    return acc


# --- field-level outcomes: hallucination vs. coverage -------------------------

OUTCOMES = ("correct_value", "correct_null", "hallucinated", "wrong_value", "missed")


def field_outcome(pred: Any, gold: Any, match: Callable[[Any, Any], bool] = field_match) -> str:
    """Classify one prediction against one labelled gold value.

    correct_value  gold has a value, pred equals it
    correct_null   gold says not stated, pred is None
    hallucinated   gold says not stated, pred asserts a value
    wrong_value    gold has a value, pred asserts a different one
    missed         gold has a value, pred is None
    """
    if gold is None:
        return "correct_null" if pred is None else "hallucinated"
    if pred is None:
        return "missed"
    return "correct_value" if match(pred, gold) else "wrong_value"


def field_outcomes(pairs: Iterable[tuple[dict, dict]], field: str,
                   match: Callable[[Any, Any], bool] = field_match) -> Counter:
    """Counter of OUTCOMES for one field, over listings that label it."""
    c: Counter = Counter({o: 0 for o in OUTCOMES})
    for pred, gold in pairs:
        if field in gold:
            c[field_outcome(pred.get(field), gold[field], match)] += 1
    return c


def coverage(c: Counter) -> tuple[int, int]:
    """Stated gold values recovered exactly: correct_value / (gold has a value)."""
    return c["correct_value"], c["correct_value"] + c["wrong_value"] + c["missed"]


def hallucination(c: Counter) -> tuple[int, int]:
    """Asserted values that are unsupported or wrong: (hallucinated + wrong) / (pred has a value)."""
    bad = c["hallucinated"] + c["wrong_value"]
    return bad, bad + c["correct_value"]


def labelled_count(c: Counter) -> int:
    return sum(c[o] for o in OUTCOMES)


# --- decision-level outcomes ---------------------------------------------------

YES, NO, UNKNOWN = "yes", "no", "unknown"
DECISIONS = (YES, NO, UNKNOWN)


def decision_confusion(pairs: Iterable[tuple[str, str]]) -> Counter:
    """Counter keyed by (pred, gold) over yes/no/unknown decisions."""
    c: Counter = Counter()
    for pred, gold in pairs:
        if pred not in DECISIONS or gold not in DECISIONS:
            raise ValueError(f"decisions must be yes/no/unknown, got {pred!r}/{gold!r}")
        c[(pred, gold)] += 1
    return c


def decision_metrics(c: Counter) -> dict[str, tuple[int, int]]:
    """All rates as (k, n).

    accuracy           pred == gold
    false_exclusion    pred 'no' where gold is 'yes' or 'unknown'   (primary safety metric)
    false_inclusion    pred 'yes' where gold is 'no'
    decision_coverage  definite gold decisions (yes/no) predicted exactly
    unknown_rate       share of predictions that are 'unknown'
    """
    def gold_total(d: str) -> int:
        return sum(v for (_, g), v in c.items() if g == d)

    total = sum(c.values())
    return {
        "accuracy": (sum(c[(d, d)] for d in DECISIONS), total),
        "false_exclusion": (c[(NO, YES)] + c[(NO, UNKNOWN)], gold_total(YES) + gold_total(UNKNOWN)),
        "false_inclusion": (c[(YES, NO)], gold_total(NO)),
        "decision_coverage": (c[(YES, YES)] + c[(NO, NO)], gold_total(YES) + gold_total(NO)),
        "unknown_rate": (sum(c[(UNKNOWN, g)] for g in DECISIONS), total),
    }


# --- small-sample statistics ---------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> Optional[tuple[float, float]]:
    """Wilson score interval for k successes out of n (None when n == 0)."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def fmt_rate(k: int, n: int) -> str:
    """'3/41   7.3% [2.5%–19.4%]', or 'n/a (n=0)'."""
    if n == 0:
        return "n/a (n=0)"
    lo, hi = wilson(k, n)
    return f"{k}/{n} {k / n:6.1%} [{lo:.1%}–{hi:.1%}]"


# --- ranking metrics (matching eval) ------------------------------------------

def recall_at_k(ranked: Sequence[Any], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: Sequence[Any], relevant: set) -> float:
    for i, item in enumerate(ranked, 1):
        if item in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[Any], gains: dict, k: int) -> Optional[float]:
    """Normalised discounted cumulative gain for graded relevance (e.g. 0 / 1 / 2).

    The ideal ordering uses every labelled item, so a great fit that was filtered out
    or ranked low still lowers the score. None when nothing is relevant (undefined).
    """
    def dcg(gs):
        return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gs))

    ideal = dcg(sorted((g for g in gains.values() if g > 0), reverse=True)[:k])
    if ideal == 0:
        return None
    return dcg([gains.get(item, 0) for item in ranked[:k]]) / ideal


def bootstrap_ci(values: Sequence[float], reps: int = 2000, seed: int = 0,
                 level: float = 0.95) -> Optional[tuple[float, float]]:
    """Percentile bootstrap interval for a mean (seeded, so reports are reproducible)."""
    import random
    vals = list(values)
    if not vals:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(reps))
    lo = means[int((1 - level) / 2 * reps)]
    hi = means[min(reps - 1, int((1 + level) / 2 * reps))]
    return lo, hi
