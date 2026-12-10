"""Extraction evaluation: field-level hallucination/coverage and decision-level safety.

    python -m eval.eval_extraction LABELS.jsonl [MORE.jsonl ...]
        [--mode replay|record|live] [--recordings PATH] [--model NAME]
        [--today YYYY-MM-DD] [--report out.json] [--show N]

Replay is the default: it reads recorded model outputs and never calls the LLM,
so the same command gives the same numbers on any machine. Use --mode record
(with Ollama running) to create or refresh recordings.

Every run scores three systems on the SAME model outputs:
  all_unknown  says "not stated" / "unknown" for everything (a floor: it has zero
               false exclusions, so the safety metric alone can never look good)
  raw_llm      the model's JSON taken at face value, no grounding checks
  current      app.extract.to_listing as it is in this working tree

Label format: one JSON object per line
  {"id": "seed-01", "subset": "real_summary" | "synthetic_adversarial" | "real_private",
   "reviewed": true, "source_url": "...", "text": "...", "notes": "...",
   "gold": {"stipend_min": 50000, "stipend_max": 50000, "duration_min": 6, "duration_max": 6,
            "remote": true, "part_time": null, "deadline": "2027-01-31", "is_open": null,
            "branch": {"policy": "restricted", "categories": ["engineering"], "branches": [],
                       "related_ok": false, "preferred": []}},
   "expected_branch_decisions": {"civil": "yes"}}        # optional overrides
A gold field that is absent is unlabelled (not scored); null means "not stated".

These numbers describe performance on this evaluation set only, not production accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any, Optional

from app import eligibility
from app.extract import extract
from app.models import Listing, StudentProfile
from app.normalize import parse_duration_months, parse_stipend
from eval import reference as ref
from eval.metrics import (DECISIONS, UNKNOWN, coverage, decision_confusion, decision_metrics,
                          field_match, field_outcomes, fmt_rate, hallucination, labelled_count)
from eval.replay import MODES, LLMCallError, RecordingLLM, ReplayMiss

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TODAY = date(2026, 12, 4)
SUBSETS = ("real_summary", "synthetic_adversarial", "real_private")
HUMAN_SUBSETS = ("real_summary", "real_private")
SYSTEMS = ("all_unknown", "raw_llm", "current")

SCALAR_FIELDS = ["stipend_min", "stipend_max", "duration_min", "duration_max",
                 "remote", "part_time", "deadline", "is_open"]
FIELDS = SCALAR_FIELDS + ["branch_policy", "branch_scope"]
GOLD_KEYS = set(SCALAR_FIELDS) | {"branch"}

# Probe students. Each check varies only the dimension it depends on, so the
# number of decisions is not inflated by irrelevant combinations.
BRANCH_PROBES = ["civil", "computer science", "information technology", "electrical", "electronics",
                 "mechanical", "chemical", "mathematics", "design", "mathematics and computing"]
WINDOW_PROBES = [(date(2027, 5, 15), date(2027, 7, 16)),   # ~2-month summer break
                 (date(2027, 1, 1), date(2027, 6, 30))]    # ~6-month semester off
PAY_PROBES = [30_000, 60_000]
CHECKS = ("branch", "window", "pay", "remote", "open")


# --- labels -------------------------------------------------------------------

class LabelError(ValueError):
    pass


def load_labels(paths: list[str]) -> list[dict]:
    rows, seen = [], set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                where = f"{path}:{n}"
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    raise LabelError(f"{where}: invalid JSON ({e})") from None
                _validate(row, where)
                if row["id"] in seen:
                    raise LabelError(f"{where}: duplicate id {row['id']!r}")
                seen.add(row["id"])
                row.setdefault("source_url", row["id"])
                row.setdefault("reviewed", False)
                rows.append(row)
    return rows


def _validate(row: dict, where: str) -> None:
    for key in ("id", "subset", "text", "gold"):
        if key not in row:
            raise LabelError(f"{where}: missing {key!r}")
    if row["subset"] not in SUBSETS:
        raise LabelError(f"{where}: subset must be one of {SUBSETS}")
    gold = row["gold"]
    if "eligible_branches" in gold:
        raise LabelError(f"{where}: gold 'eligible_branches' is the old format; label 'branch' instead "
                         f"(see the docstring of eval/eval_extraction.py)")
    unknown = set(gold) - GOLD_KEYS
    if unknown:
        raise LabelError(f"{where}: unknown gold fields {sorted(unknown)}")
    if gold.get("deadline") is not None:
        try:
            date.fromisoformat(gold["deadline"])
        except (TypeError, ValueError):
            raise LabelError(f"{where}: gold deadline must be YYYY-MM-DD or null") from None
    for key in ("remote", "part_time", "is_open"):
        if key in gold and gold[key] is not None and not isinstance(gold[key], bool):
            raise LabelError(f"{where}: gold {key} must be true, false or null")
    if "branch" in gold:
        try:
            ref.gold_repr(gold["branch"])
        except (KeyError, ValueError) as e:
            raise LabelError(f"{where}: bad gold branch label: {e}") from None
    for probe, d in (row.get("expected_branch_decisions") or {}).items():
        if d not in DECISIONS:
            raise LabelError(f"{where}: expected_branch_decisions[{probe!r}] must be yes/no/unknown")


# --- predictions --------------------------------------------------------------

class _Capture:
    """Passes the recorded reply to app.extract and keeps a copy for raw_llm."""

    def __init__(self, llm: RecordingLLM):
        self.llm = llm
        self.content: Optional[str] = None

    def chat_json(self, messages, schema):
        self.content = self.llm.raw(messages, schema)
        return json.loads(self.content)


def _bool_or_none(v):
    return v if isinstance(v, bool) else None


def raw_llm_listing(data: dict, source_url: str, text: str) -> Listing:
    """The model's answer at face value: our number parsers, but no grounding checks."""
    pay = parse_stipend(data.get("stipend_text"))
    dur = parse_duration_months(data.get("duration_text"))
    deadline = None
    try:
        deadline = date.fromisoformat(str(data.get("deadline"))[:10]) if data.get("deadline") else None
    except ValueError:
        pass
    return Listing(
        company=str(data.get("company") or ""), title=str(data.get("title") or ""),
        source_url=source_url, description=text,
        stipend_min=pay["monthly_min"] if pay else None, stipend_max=pay["monthly_max"] if pay else None,
        duration_min=dur[0] if dur else None, duration_max=dur[1] if dur else None,
        remote=_bool_or_none(data.get("remote")), part_time=_bool_or_none(data.get("part_time")),
        eligible_branches=[str(b) for b in data.get("eligible_branches") or [] if b],
        deadline=deadline, is_open=_bool_or_none(data.get("is_open")))


def predict(row: dict, llm: RecordingLLM) -> dict:
    """Run the product's extract() once on the recorded output; build every system from it."""
    cap = _Capture(llm)
    out: dict[str, Any] = {"id": row["id"], "error": None, "listings": {s: None for s in SYSTEMS}}
    try:
        out["listings"]["current"] = extract(row["text"], row["source_url"], cap)
    except (ReplayMiss, LLMCallError):
        raise  # no model output at all: an infrastructure problem, not an extraction result
    except Exception as e:  # malformed JSON or a crash in to_listing: the listing would not be stored
        out["error"] = f"{type(e).__name__}: {e}"
    out["raw"] = cap.content
    if cap.content is not None:
        try:
            out["listings"]["raw_llm"] = raw_llm_listing(json.loads(cap.content), row["source_url"], row["text"])
        except Exception:
            pass
    return out


# --- field values -------------------------------------------------------------

def pred_fields(listing: Optional[Listing]) -> dict:
    if listing is None:
        return {f: None for f in FIELDS}
    d = {f: getattr(listing, f) for f in SCALAR_FIELDS}
    d["deadline"] = listing.deadline.isoformat() if listing.deadline else None
    r = ref.listing_repr(listing)
    d["branch_policy"], d["branch_scope"] = ref.policy_field(r), ref.scope_field(r)
    return d


def gold_fields(gold: dict) -> dict:
    d = {f: gold[f] for f in SCALAR_FIELDS if f in gold}
    if "branch" in gold:
        r = ref.gold_repr(gold["branch"])
        d["branch_policy"], d["branch_scope"] = ref.policy_field(r), ref.scope_field(r)
    return d


def _gold_listing(gold: dict) -> Listing:
    kw = {f: gold.get(f) for f in SCALAR_FIELDS}
    kw["deadline"] = date.fromisoformat(gold["deadline"]) if gold.get("deadline") else None
    return Listing(company="gold", title="gold", source_url="gold", **kw)


# --- decisions ----------------------------------------------------------------

def decisions(system: str, listing: Optional[Listing], row: dict, today: date) -> list[tuple]:
    """(check, probe, predicted, gold) for every check the gold label supports."""
    gold = row["gold"]
    g = _gold_listing(gold)
    base = StudentProfile(branch="civil", skills=[])
    out = []

    def pred(fn, profile):
        if system == "all_unknown" or listing is None:
            return UNKNOWN
        return fn(listing, profile)

    if "branch" in gold:
        r = ref.gold_repr(gold["branch"])
        overrides = row.get("expected_branch_decisions") or {}
        for b in BRANCH_PROBES:
            p = replace(base, branch=b)
            out.append(("branch", b, pred(eligibility.branch_check, p),
                        overrides.get(b) or ref.branch_decision(r, b)))
    if all(k in gold for k in ("duration_min", "remote", "part_time")):
        for ws, we in WINDOW_PROBES:
            p = replace(base, window_start=ws, window_end=we)
            out.append(("window", f"{ws}..{we}", pred(eligibility.window_check, p),
                        eligibility.window_check(g, p)))
    if all(k in gold for k in ("stipend_min", "stipend_max")):
        for floor in PAY_PROBES:
            p = replace(base, min_stipend=floor)
            out.append(("pay", floor, pred(eligibility.pay_check, p), eligibility.pay_check(g, p)))
    if "remote" in gold:
        p = replace(base, remote_only=True)
        out.append(("remote", "remote_only", pred(eligibility.remote_check, p), eligibility.remote_check(g, p)))
    if all(k in gold for k in ("is_open", "deadline")):
        out.append(("open", str(today), pred(lambda l, _p: eligibility.open_check(l, today), base),
                    eligibility.open_check(g, today)))
    return out


# --- scoring ------------------------------------------------------------------

def score(rows: list[dict], preds: list[dict], today: date) -> dict:
    """results[group][system] -> {"fields": {f: Counter}, "decisions": {check|'all': Counter}, ...}"""
    groups = defaultdict(list)
    for row, pr in zip(rows, preds):
        groups[row["subset"]].append((row, pr))
        groups["all"].append((row, pr))
    results: dict = {}
    for group, items in groups.items():
        results[group] = {"n": len(items), "reviewed": sum(1 for r, _ in items if r["reviewed"]), "systems": {}}
        for system in SYSTEMS:
            field_pairs = [(pred_fields(None if system == "all_unknown" else pr["listings"][system]),
                            gold_fields(row["gold"])) for row, pr in items]
            decs = [(row["id"], *d) for row, pr in items
                    for d in decisions(system, pr["listings"][system], row, today)]
            by_check = {c: decision_confusion((p, g) for _, cc, _, p, g in decs if cc == c) for c in CHECKS}
            by_check["all"] = decision_confusion((p, g) for *_, p, g in decs)
            fields = {f: field_outcomes(field_pairs, f) for f in FIELDS}
            micro = sum(fields.values(), Counter())
            results[group]["systems"][system] = {
                "fields": fields, "fields_micro": micro, "decisions": by_check,
                "failures": sum(1 for _, pr in items if system != "all_unknown" and pr["listings"][system] is None),
                "false_exclusions": [d for d in decs if d[3] == "no" and d[4] != "no"],
                "mismatches": [(row["id"], f, pf.get(f), gf[f]) for (row, _), (pf, gf) in zip(items, field_pairs)
                               for f in FIELDS if f in gf and not field_match(pf.get(f), gf[f])],
            }
    return results


# --- report -------------------------------------------------------------------

def _git_state() -> dict:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                                    text=True, check=True).stdout.strip())
        return {"commit": rev, "uncommitted_changes": dirty}
    except Exception:
        return {"commit": None, "uncommitted_changes": None}


def _header(rows: list[dict], meta: dict) -> list[str]:
    by = Counter(r["subset"] for r in rows)
    human = sum(by[s] for s in HUMAN_SUBSETS)
    unreviewed = sum(1 for r in rows if not r["reviewed"])
    lines = [
        f"Evaluation-set performance on {len(rows)} listings "
        f"({human} real, {by['synthetic_adversarial']} synthetic adversarial). Not production accuracy.",
        "  " + ", ".join(f"{s}={by[s]}" for s in SUBSETS if by[s]),
        f"  model={meta['model']} mode={meta['mode']} today={meta['today']} "
        f"code={meta['git']['commit']}{' (+uncommitted changes)' if meta['git']['uncommitted_changes'] else ''}",
    ]
    unrecorded = meta.get("unrecorded") or []
    if unrecorded:
        lines.append(f"  NOTE: only {len(rows)} of {meta['labelled']} labelled listings have recorded LLM outputs; "
                     f"{len(unrecorded)} are not scored here (covered by unit tests): {', '.join(unrecorded)}")
    digests = [d[:12] for d in meta.get("model_digests", [])]
    lines.append(f"  recorded model digest(s): {', '.join(digests) or 'none'}")
    if len(digests) > 1:
        lines.append("  WARNING: recordings come from more than one model build; re-record them together.")
    if unreviewed:
        lines.append(f"  WARNING: {unreviewed} of {len(rows)} listings are not marked human-reviewed; "
                     f"treat these numbers as provisional.")
    return lines


def print_report(rows: list[dict], results: dict, meta: dict, show: int = 15) -> None:
    for line in _header(rows, meta):
        print(line)
    order = [s for s in SUBSETS if s in results] + (["all"] if len(results) > 2 else [])
    for group in order:
        res = results[group]
        print(f"\n=== {group}: {res['n']} listings, {res['reviewed']} human-reviewed ===")
        print("Decisions (all checks; k/n, rate, Wilson 95% CI):")
        cols = ("false_exclusion", "false_inclusion", "accuracy", "decision_coverage", "unknown_rate")
        for system in SYSTEMS:
            s = res["systems"][system]
            m = decision_metrics(s["decisions"]["all"])
            fc, fh = coverage(s["fields_micro"]), hallucination(s["fields_micro"])
            print(f"  {system:12s}")
            for c in cols:
                print(f"      {c:18s} {fmt_rate(*m[c])}")
            print(f"      {'field_coverage':18s} {fmt_rate(*fc)}")
            print(f"      {'field_halluc.':18s} {fmt_rate(*fh)}")
            if system != "all_unknown":
                print(f"      {'extract_failures':18s} {s['failures']}/{res['n']}")
        print("Per field (coverage | hallucination), n = labelled listings:")
        for f in FIELDS:
            n = labelled_count(res["systems"]["current"]["fields"][f])
            cells = []
            for system in ("raw_llm", "current"):
                c = res["systems"][system]["fields"][f]
                cells.append(f"{system}: cov {_short(*coverage(c))} hall {_short(*hallucination(c))}")
            print(f"  {f:16s} n={n:<3d} " + " | ".join(cells))
        print("Per check, current system (false_exclusion | accuracy | decision_coverage):")
        for c in CHECKS:
            m = decision_metrics(res["systems"]["current"]["decisions"][c])
            print(f"  {c:8s} {_short(*m['false_exclusion'])} | {_short(*m['accuracy'])} | "
                  f"{_short(*m['decision_coverage'])}")
    cur = results["all"]["systems"]["current"]
    print(f"\nFalse exclusions by the current system ({len(cur['false_exclusions'])}):")
    for lid, check, probe, p, g in cur["false_exclusions"][:show]:
        print(f"  {lid}: {check} for {probe}: predicted {p}, gold {g}")
    print(f"\nField mismatches, current system (first {show} of {len(cur['mismatches'])}; pred -> gold):")
    for lid, f, p, g in cur["mismatches"][:show]:
        print(f"  {lid}: {f}: {p!r} -> {g!r}")


def _short(k: int, n: int) -> str:
    return f"{k}/{n}" + (f" ({k / n:.0%})" if n else "")


def to_json(rows: list[dict], results: dict, meta: dict) -> dict:
    def rates(c):
        return {k: {"k": v[0], "n": v[1]} for k, v in decision_metrics(c).items()}

    out = {"meta": meta | {"probes": {"branch": BRANCH_PROBES, "pay": PAY_PROBES,
                                      "window": [f"{a}..{b}" for a, b in WINDOW_PROBES]}},
           "note": "Evaluation-set performance only; not production accuracy.", "groups": {}}
    for group, res in results.items():
        g = out["groups"][group] = {"n": res["n"], "reviewed": res["reviewed"], "systems": {}}
        for system, s in res["systems"].items():
            g["systems"][system] = {
                "decisions": {c: rates(cnt) for c, cnt in s["decisions"].items()},
                "fields": {f: dict(c) | {"coverage": list(coverage(c)), "hallucination": list(hallucination(c))}
                           for f, c in s["fields"].items()},
                "fields_micro": {"coverage": list(coverage(s["fields_micro"])),
                                 "hallucination": list(hallucination(s["fields_micro"]))},
                "extract_failures": s["failures"],
                "false_exclusions": [list(map(str, d)) for d in s["false_exclusions"]],
                "mismatches": [[lid, f, p, g_] for lid, f, p, g_ in s["mismatches"]],
            }
    return out


# --- entry point --------------------------------------------------------------

def _file_sha(path: str) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _ollama_digest(inner, model: str) -> Optional[str]:
    """The local model's digest from Ollama's /api/tags, or None if unavailable."""
    base = getattr(inner, "base_url", None)
    if not base:
        return None
    try:
        import urllib.request
        with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as resp:
            tags = json.loads(resp.read())
        return next((m.get("digest") for m in tags.get("models", []) if m.get("name") == model), None)
    except Exception:
        return None


def default_recordings(model: str) -> str:
    return str(ROOT / "eval" / "recordings" / (re.sub(r"[^A-Za-z0-9._-]+", "_", model) + ".jsonl"))


def run(labels: list[str], mode: str = "replay", recordings: Optional[str] = None,
        model: Optional[str] = None, today: date = DEFAULT_TODAY, inner=None,
        refresh: bool = False, recorded_only: bool = False,
        expect_unrecorded: Optional[set] = None) -> tuple:
    rows = load_labels(labels)
    if model is None:
        from app.config import settings
        model = settings.ollama_model
    if mode != "replay" and inner is None:
        from app.llm import OllamaClient
        inner = OllamaClient(model=model)
    rec_path = recordings or default_recordings(model)
    digest = _ollama_digest(inner, model) if mode != "replay" else None
    llm = RecordingLLM(rec_path, mode, model, inner, model_digest=digest, refresh=refresh)
    if recorded_only and mode != "replay":
        raise SystemExit("--recorded-only only makes sense with --mode replay")
    labelled = len(rows)
    preds, missing, failed, scored = [], [], [], []
    for row in rows:
        try:
            preds.append(predict(row, llm))
            scored.append(row)
        except ReplayMiss:
            missing.append(row["id"])
        except LLMCallError as e:
            failed.append(f"{row['id']} ({e})")
            print(f"LLM call failed for {row['id']}: {e}", file=sys.stderr)
    if failed:
        raise SystemExit(f"{len(failed)} model call(s) failed, nothing was scored: {'; '.join(failed[:5])}\n"
                         f"Re-run the same command: already-recorded outputs are kept and reused.")
    if missing and not recorded_only:
        raise SystemExit(f"No recorded output for {len(missing)} listing(s) in {rec_path}: "
                         f"{', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}\n"
                         f"Record them with: python -m eval.eval_extraction {' '.join(labels)} --mode record")
    if expect_unrecorded is not None and set(missing) != expect_unrecorded:
        # Without this, a prompt/schema change would turn every recording into a miss
        # and --recorded-only would quietly score nothing.
        raise SystemExit(f"Unrecorded listings differ from the expected list.\n"
                         f"  missing but expected recorded: {sorted(set(missing) - expect_unrecorded)}\n"
                         f"  expected missing but recorded: {sorted(expect_unrecorded - set(missing))}\n"
                         f"If the prompt or schema changed, the recordings are stale and must be re-recorded.")
    meta = {"model": model, "mode": mode, "today": today.isoformat(), "recordings": rec_path,
            "recordings_sha256": _file_sha(rec_path), "labels_sha256": [_file_sha(p) for p in labels],
            "model_digests": llm.digests(), "labels": labels, "git": _git_state(),
            "labelled": labelled, "unrecorded": missing}
    return scored, score(scored, preds, today), meta


def main(argv: Optional[list[str]] = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--mode", choices=MODES, default="replay")
    ap.add_argument("--recordings", help="JSONL of recorded outputs (default: eval/recordings/<model>.jsonl)")
    ap.add_argument("--model", help="model name (default: OLLAMA_MODEL); part of the recording key")
    ap.add_argument("--today", type=date.fromisoformat, default=DEFAULT_TODAY,
                    help=f"date used by the open/deadline check (default {DEFAULT_TODAY})")
    ap.add_argument("--report", help="write the full results as JSON here")
    ap.add_argument("--show", type=int, default=15, help="how many mismatches to print")
    ap.add_argument("--refresh", action="store_true",
                    help="with --mode record: re-record everything instead of only missing outputs")
    ap.add_argument("--recorded-only", action="store_true",
                    help="with --mode replay: score only listings that have recordings and list the rest")
    ap.add_argument("--expect-unrecorded", metavar="FILE",
                    help="with --recorded-only: fail unless exactly the ids in FILE (one per line, "
                         "'#' comments) lack recordings")
    ap.add_argument("--thresholds", nargs="?", const=None, default=False, metavar="FILE",
                    help="fail (exit 1) if a result crosses a limit in FILE "
                         "(default eval/thresholds.json when given without FILE)")
    ap.add_argument("--code-label", help="name the code under test when it is not a git checkout "
                                         "(e.g. main@6fb10fd exported for a baseline run)")
    args = ap.parse_args(argv)
    expect = None
    if args.expect_unrecorded:
        lines = Path(args.expect_unrecorded).read_text(encoding="utf-8").splitlines()
        expect = {ln.split("#")[0].strip() for ln in lines} - {""}
    try:
        rows, results, meta = run(args.labels, args.mode, args.recordings, args.model, args.today,
                                  refresh=args.refresh, recorded_only=args.recorded_only,
                                  expect_unrecorded=expect)
    except LabelError as e:
        raise SystemExit(f"Label error: {e}")
    if args.code_label:
        meta["git"] = {"commit": args.code_label, "uncommitted_changes": False}
    print_report(rows, results, meta, args.show)
    report = to_json(rows, results, meta)
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"\nWrote {args.report}")
    if args.thresholds is not False:
        from eval import thresholds as th
        limits = th.load(args.thresholds or th.DEFAULT_PATH, "extraction")
        values, reviewed, total = th.extraction_values(report)
        th.report(th.check(values, limits, reviewed, total), limits)
    return report


if __name__ == "__main__":
    main(sys.argv[1:])
