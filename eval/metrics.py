"""Scoring functions for the two evaluations (pure Python, unit-tested)."""
from __future__ import annotations

from typing import Any, Iterable, Sequence


def field_match(pred: Any, gold: Any, tol: float = 0.05) -> bool:
    """Numbers match within 5%; lists match as sets (case-insensitive); else exact."""
    if pred is None or gold is None:
        return pred is None and gold is None
    if isinstance(gold, (int, float)) and isinstance(pred, (int, float)):
        if gold == 0:
            return pred == 0
        return abs(pred - gold) / abs(gold) <= tol
    if isinstance(gold, list) and isinstance(pred, list):
        return {str(x).strip().lower() for x in pred} == {str(x).strip().lower() for x in gold}
    if isinstance(gold, str) and isinstance(pred, str):
        return pred.strip().lower() == gold.strip().lower()
    return pred == gold


def field_accuracy(pairs: Iterable[tuple[dict, dict]], fields: Sequence[str]) -> dict[str, float]:
    """pairs = (predicted, gold) per listing. Returns accuracy per field and 'overall'."""
    pairs = list(pairs)
    if not pairs:
        return {f: 0.0 for f in fields} | {"overall": 0.0}
    acc = {f: sum(field_match(p.get(f), g.get(f)) for p, g in pairs) / len(pairs) for f in fields}
    acc["overall"] = sum(acc[f] for f in fields) / len(fields)
    return acc


def recall_at_k(ranked: Sequence[Any], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: Sequence[Any], relevant: set) -> float:
    for i, item in enumerate(ranked, 1):
        if item in relevant:
            return 1.0 / i
    return 0.0
