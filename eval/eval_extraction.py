"""How accurately does the LLM extract pay, duration, remote and eligibility?

1. Label listings by hand in eval/labels.jsonl (copy labels.example.jsonl).
   Each line: {"source_url", "text", "gold": {...field values...}}
2. python -m eval.eval_extraction eval/labels.jsonl

Prints accuracy per field. This is the number that can go on your resume,
e.g. "92% field-level extraction accuracy on 50 hand-labelled listings".
"""
from __future__ import annotations

import json
import sys

from app.extract import extract
from app.llm import OllamaClient
from eval.metrics import field_accuracy, field_match

FIELDS = ["stipend_min", "stipend_max", "duration_min", "duration_max",
          "remote", "part_time", "eligible_branches"]


def main(path: str) -> None:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    llm = OllamaClient()
    pairs, misses = [], []
    for row in rows:
        pred = extract(row["text"], row["source_url"], llm).to_dict()
        gold = row["gold"]
        pairs.append((pred, gold))
        wrong = [f for f in FIELDS if f in gold and not field_match(pred.get(f), gold[f])]
        if wrong:
            misses.append((row["source_url"], {f: (pred.get(f), gold[f]) for f in wrong}))
    acc = field_accuracy(pairs, FIELDS)
    print(f"Listings: {len(rows)}  model: {llm.model}")
    for f, v in acc.items():
        print(f"  {f:18s} {v:6.1%}")
    print("\nMismatches (pred, gold) - read these to improve the prompt:")
    for url, diff in misses[:20]:
        print(" ", url, diff)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "eval/labels.jsonl")
