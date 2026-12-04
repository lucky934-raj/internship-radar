"""How good is matching? Recall@5 and MRR over hand-made test students.

eval/students.jsonl, one line per test student:
  {"profile": {...StudentProfile fields...}, "relevant_urls": ["url1", "url2"]}
`relevant_urls` = listings you, by hand, judge as good fits for that student.

    python -m eval.eval_matching eval/students.jsonl
"""
from __future__ import annotations

import json
import sys
from datetime import date

from app import db
from app.models import StudentProfile
from app.service import find_matches
from eval.metrics import recall_at_k, reciprocal_rank


def _profile(d: dict) -> StudentProfile:
    for k in ("window_start", "window_end"):
        if d.get(k):
            d[k] = date.fromisoformat(d[k])
    return StudentProfile(**d)


def main(path: str, k: int = 5) -> None:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    conn = db.connect()
    recalls, rrs = [], []
    for row in rows:
        ranked = [m.listing.source_url for m in find_matches(conn, _profile(row["profile"]), k=20)]
        relevant = set(row["relevant_urls"])
        recalls.append(recall_at_k(ranked, relevant, k))
        rrs.append(reciprocal_rank(ranked, relevant))
    n = len(rows) or 1
    print(f"Students: {len(rows)}  Recall@{k}: {sum(recalls) / n:.1%}  MRR: {sum(rrs) / n:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "eval/students.jsonl")
