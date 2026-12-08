"""Before/after table from two eval_extraction --report JSON files.

    python -m eval.compare eval/reports/before_main_6fb10fd.json eval/reports/after_grounding.json

Both reports must score the same listings with the same recordings, or the
comparison is refused.
"""
from __future__ import annotations

import json
import sys

from eval.metrics import fmt_rate

DECISION_ROWS = ["false_exclusion", "false_inclusion", "accuracy", "decision_coverage", "unknown_rate"]
FIELDS = ["part_time", "is_open", "deadline", "branch_policy", "branch_scope", "remote",
          "duration_min", "stipend_min"]


def _check_comparable(a: dict, b: dict) -> None:
    # content hashes, not paths: the same files may be referenced differently
    for key in ("recordings_sha256", "labels_sha256", "today", "unrecorded", "model_digests"):
        if a["meta"].get(key) != b["meta"].get(key):
            raise SystemExit(f"Not comparable: '{key}' differs ({a['meta'].get(key)} vs {b['meta'].get(key)})")
    if a["meta"].get("probes") != b["meta"].get("probes"):
        raise SystemExit("Not comparable: different probe students")
    if {g: v["n"] for g, v in a["groups"].items()} != {g: v["n"] for g, v in b["groups"].items()}:
        raise SystemExit("Not comparable: different listings were scored")


def _rate(d: dict) -> str:
    return fmt_rate(d["k"], d["n"])


def main(before_path: str, after_path: str, system: str = "current") -> None:
    a, b = (json.load(open(p, encoding="utf-8")) for p in (before_path, after_path))
    _check_comparable(a, b)
    print(f"before: {a['meta']['git']['commit']}\nafter:  {b['meta']['git']['commit']}"
          f"{' (+uncommitted changes)' if b['meta']['git'].get('uncommitted_changes') else ''}")
    print(f"{a['note']} Same {a['meta']['model']} recordings for both.")
    if a["meta"].get("unrecorded"):
        print(f"Scored {a['groups']['all']['n']} of {a['meta']['labelled']} labelled listings; "
              f"{len(a['meta']['unrecorded'])} have no recorded LLM output.")
    for group in [g for g in ("real_summary", "synthetic_adversarial", "all") if g in a["groups"]]:
        sa, sb = a["groups"][group]["systems"][system], b["groups"][group]["systems"][system]
        print(f"\n== {group} ({a['groups'][group]['n']} listings, "
              f"{a['groups'][group]['reviewed']} human-reviewed) ==")
        print(f"  {'decisions':22s} {'before':32s} after")
        for r in DECISION_ROWS:
            print(f"  {r:22s} {_rate(sa['decisions']['all'][r]):32s} {_rate(sb['decisions']['all'][r])}")
        for label, key in (("field coverage", "coverage"), ("field hallucination", "hallucination")):
            k1, n1 = sa["fields_micro"][key]
            k2, n2 = sb["fields_micro"][key]
            print(f"  {label:22s} {fmt_rate(k1, n1):32s} {fmt_rate(k2, n2)}")
        print(f"  {'hallucination by field':22s}")
        for f in FIELDS:
            (h1, m1), (h2, m2) = sa["fields"][f]["hallucination"], sb["fields"][f]["hallucination"]
            (c1, d1), (c2, d2) = sa["fields"][f]["coverage"], sb["fields"][f]["coverage"]
            print(f"    {f:20s} hall {h1}/{m1} -> {h2}/{m2}   cov {c1}/{d1} -> {c2}/{d2}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
