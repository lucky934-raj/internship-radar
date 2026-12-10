"""How good is matching? Recall@5, MRR and NDCG@5 over hand-labelled test students.

Student file (JSONL), one line per test student:

    {"id": "civil-ml", "reviewed": false,
     "profile": {...StudentProfile fields...}, "query": "machine learning internship",
     "relevance": {"<listing source_url>": 2, ...}}

`relevance` is your own judgement per listing: 2 = great fit, 1 = okay fit, 0 or
missing = not a fit. The old format {"profile", "relevant_urls": [...]} is still
accepted (each url counts as 1). Rows with "example": true are format examples,
not measurements.

Modes (both use a fixed --today, so results do not change with the calendar):

  offline (default)  the 16 seed listings, extracted by replaying the recorded LLM
                     outputs, with embedding vectors read from
                     eval/recordings/embeddings_<model>.json and exact cosine search.
                     Needs no Ollama, Postgres or network.
                     --record-embeddings computes missing vectors with the local
                     embedding model (needed once after adding students).
  db                 the live database (Postgres with seeded listings) and the
                     embedding model, through the same nearest-then-rank steps.

    python -m eval.eval_matching eval/students.jsonl
    python -m eval.eval_matching eval/students.jsonl --record-embeddings
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from dataclasses import fields as dc_fields
from datetime import date
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from app.models import Listing, StudentProfile
from app.ranking import rank
from app.service import NEAREST, query_text
from eval.metrics import bootstrap_ci, fmt_rate, ndcg_at_k, recall_at_k, reciprocal_rank

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TODAY = date(2026, 12, 4)
SEED_LISTINGS = ROOT / "data" / "raw" / "seed_listings.json"
EXTRACTION_RECORDINGS = ROOT / "eval" / "recordings" / "llama3.2_3b.jsonl"
EXTRACTION_MODEL = "llama3.2:3b"
GRADES = (0, 1, 2)

# Reference orderings printed next to the real one. Same eligibility filter for all.
SYSTEMS = {
    "current": None,                                       # the app's weights
    "similarity_only": {"similarity": 1.0, "skills": 0.0, "pay": 0.0, "unknown_penalty": 0.0},
    "random": "random",                                    # seeded shuffle of the kept listings
}


class LabelError(ValueError):
    pass


class EmbeddingMiss(KeyError):
    pass


# --- labels -------------------------------------------------------------------

_PROFILE_FIELDS = {f.name for f in dc_fields(StudentProfile)}


def _profile(d: dict) -> StudentProfile:
    d = dict(d)
    unknown = set(d) - _PROFILE_FIELDS
    if unknown:
        raise LabelError(f"unknown profile field(s) {sorted(unknown)}")
    for k in ("window_start", "window_end"):
        if d.get(k):
            d[k] = date.fromisoformat(d[k])
    return StudentProfile(**d)


def load_students(path: str, known_urls: Optional[set] = None) -> list[dict]:
    rows = []
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        sid = r.get("id") or f"line-{n}"
        if "relevance" in r:
            rel = r["relevance"]
        elif "relevant_urls" in r:
            rel = {u: 1 for u in r["relevant_urls"]}
        else:
            raise LabelError(f"{sid}: needs 'relevance' (url -> 0/1/2) or 'relevant_urls'")
        bad = {u: g for u, g in rel.items() if g not in GRADES}
        if bad:
            raise LabelError(f"{sid}: grades must be 0, 1 or 2, got {bad}")
        if known_urls is not None:
            missing = set(rel) - known_urls
            if missing:
                raise LabelError(f"{sid}: relevance names listings that are not in the set: {sorted(missing)}")
        try:
            profile = _profile(r["profile"])
        except (TypeError, ValueError) as e:
            raise LabelError(f"{sid}: bad profile: {e}") from e
        rows.append({"id": sid, "profile": profile, "query": r.get("query", ""),
                     "relevance": rel, "reviewed": bool(r.get("reviewed")),
                     "example": bool(r.get("example"))})
    if not rows:
        raise LabelError(f"{path} has no students")
    return rows


# --- embeddings (offline mode) -----------------------------------------------

class EmbeddingCache:
    """Embedding vectors stored by sha256(model + text), like the LLM recordings.

    Vectors are always read back from the file (rounded to 6 decimals), so a run
    that records them and a later replay give exactly the same numbers.
    """

    def __init__(self, path: str, model: str, record: bool = False, embed: Optional[Callable] = None):
        self.path, self.model, self.record = Path(path), model, record
        self._embed = embed
        self.vectors = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.added = 0

    def key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\0{text}".encode("utf-8")).hexdigest()

    def get(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if self.key(t) not in self.vectors]
        if missing:
            if not self.record:
                raise EmbeddingMiss(
                    f"{len(missing)} text(s) have no stored embedding in {self.path} "
                    f"(e.g. {missing[0][:60]!r}). Add them with --record-embeddings.")
            embed = self._embed
            if embed is None:
                from app.embed import embed_texts as embed
            for t, v in zip(missing, embed(missing)):
                self.vectors[self.key(t)] = [round(float(x), 6) for x in v]
            self.added += len(missing)
            self._save()
        return np.array([self.vectors[self.key(t)] for t in texts], dtype=np.float64)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(dict(sorted(self.vectors.items())), f, separators=(",", ":"))
            f.write("\n")
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o644 & ~umask)
        os.replace(tmp, self.path)


def default_embeddings_path(model: str) -> Path:
    return ROOT / "eval" / "recordings" / f"embeddings_{model.split('/')[-1]}.json"


def seed_listings(recordings: Path = EXTRACTION_RECORDINGS) -> list[Listing]:
    """The seed listings as the app stores them, from the recorded extraction (no Ollama)."""
    from app.extract import extract
    from eval.replay import RecordingLLM
    llm = RecordingLLM(str(recordings), "replay", EXTRACTION_MODEL, None)
    return [extract(item["text"], item["source_url"], llm)
            for item in json.load(open(SEED_LISTINGS, encoding="utf-8"))]


def offline_search(listings: list[Listing], listing_vecs: np.ndarray, query_vec: np.ndarray,
                   limit: int = NEAREST) -> tuple[list[Listing], list[float]]:
    """What db.nearest() does, with exact cosine search over the given vectors."""
    sims = listing_vecs @ query_vec
    order = sorted(range(len(listings)), key=lambda i: (-sims[i], listings[i].source_url))
    keep = [i for i in order if listings[i].is_open is not False][:limit]
    return [listings[i] for i in keep], [float(sims[i]) for i in keep]


# --- scoring ------------------------------------------------------------------

def _order(system: str, listings, sims, profile, today, seed: str):
    rejected: list = []
    if SYSTEMS[system] == "random":
        kept = rank(listings, sims, profile, k=len(listings), today=today, rejected=rejected)
        urls = [m.listing.source_url for m in kept]
        random.Random(f"{seed}:{system}").shuffle(urls)
        return urls, rejected
    kept = rank(listings, sims, profile, k=len(listings), today=today, rejected=rejected,
                weights=SYSTEMS[system])
    return [m.listing.source_url for m in kept], rejected


def score_students(students: list[dict], search: Callable, today: date, k: int = 5) -> dict:
    """Per-system, per-student metrics. `search(student)` -> (listings, similarities)."""
    out = {name: [] for name in SYSTEMS}
    for s in students:
        listings, sims = search(s)
        relevant = {u for u, g in s["relevance"].items() if g >= 1}
        for name in SYSTEMS:
            ranked, rejected = _order(name, listings, sims, s["profile"], today, s["id"])
            set_aside = sorted(relevant & {l.source_url for l, _ in rejected})
            out[name].append({
                "id": s["id"], "ranked": ranked, "n_relevant": len(relevant),
                f"recall@{k}": recall_at_k(ranked, relevant, k) if relevant else None,
                "rr": reciprocal_rank(ranked, relevant) if relevant else None,
                f"ndcg@{k}": ndcg_at_k(ranked, s["relevance"], k),
                "set_aside_relevant": set_aside,
            })
    return out


def summarise(per_student: list[dict], k: int = 5) -> dict:
    res = {}
    for m in (f"recall@{k}", "rr", f"ndcg@{k}"):
        vals = [r[m] for r in per_student if r[m] is not None]
        res[m] = {"mean": sum(vals) / len(vals) if vals else None, "n": len(vals),
                  "ci95": bootstrap_ci(vals)}
    res["set_aside_relevant"] = {"k": sum(len(r["set_aside_relevant"]) for r in per_student),
                                 "n": sum(r["n_relevant"] for r in per_student)}
    return res


# --- report -------------------------------------------------------------------

def _fmt(d: dict) -> str:
    if d["mean"] is None:
        return "n/a"
    lo, hi = d["ci95"]
    return f"{d['mean']:.3f} [{lo:.3f}–{hi:.3f}] n={d['n']}"


def print_report(students: list[dict], results: dict, meta: dict, k: int = 5, show: int = 0) -> None:
    n = len(students)
    print(f"Matching evaluation ({meta['mode']}), today={meta['today']}, {meta['n_listings']} listings, "
          f"{n} students. Evaluation-set performance only; not production accuracy.")
    if all(s["example"] for s in students):
        print("  EXAMPLE DATA: these students are format examples, not human relevance judgements. "
              "The numbers below only show that the pipeline runs; they measure nothing.")
    unreviewed = sum(not s["reviewed"] for s in students)
    if unreviewed:
        print(f"  WARNING: {unreviewed} of {n} students are not marked human-reviewed; treat numbers as provisional.")
    skipped = [s["id"] for s in students if not any(g >= 1 for g in s["relevance"].values())]
    if skipped:
        print(f"  {len(skipped)} student(s) have no relevant listing and are left out of Recall/MRR/NDCG: "
              f"{', '.join(skipped)}")
    print(f"\n{'system':16s} {'Recall@' + str(k):30s} {'MRR':30s} {'NDCG@' + str(k):30s} relevant set aside")
    for name, per in results.items():
        s = summarise(per, k)
        sa = s["set_aside_relevant"]
        print(f"{name:16s} {_fmt(s[f'recall@{k}']):30s} {_fmt(s['rr']):30s} {_fmt(s[f'ndcg@{k}']):30s} "
              f"{fmt_rate(sa['k'], sa['n'])}")
    print("\n'relevant set aside' = listings marked as a fit that the eligibility checks removed "
          "(a filtering problem, not a ranking one). 95% intervals are bootstrap, seeded.")
    for r in results["current"][:show]:
        print(f"  {r['id']}: top {k} = {r['ranked'][:k]}"
              + (f"; set aside: {r['set_aside_relevant']}" if r["set_aside_relevant"] else ""))


def _sha(path) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def run(students_path: str, mode: str = "offline", today: date = DEFAULT_TODAY, k: int = 5,
        embeddings: Optional[str] = None, record_embeddings: bool = False,
        embed: Optional[Callable] = None, listings: Optional[list[Listing]] = None) -> tuple:
    from app.config import settings
    model = settings.embed_model
    meta = {"mode": mode, "today": today.isoformat(), "k": k, "embed_model": model,
            "students_sha256": _sha(students_path)}
    if mode == "offline":
        from app.embed import listing_text
        listings = listings if listings is not None else seed_listings()
        students = load_students(students_path, {l.source_url for l in listings})
        emb_path = embeddings or str(default_embeddings_path(model))
        cache = EmbeddingCache(emb_path, model, record=record_embeddings, embed=embed)
        listing_vecs = cache.get([listing_text(l) for l in listings])

        def search(s):
            q = cache.get([query_text(s["profile"], s["query"])])[0]
            return offline_search(listings, listing_vecs, q)

        results = score_students(students, search, today, k)
        meta |= {"n_listings": len(listings), "embeddings": emb_path, "embeddings_sha256": _sha(emb_path),
                 "embeddings_added": cache.added, "extraction_recordings_sha256": _sha(EXTRACTION_RECORDINGS)}
    elif mode == "db":
        from app import db
        from app.embed import embed_texts
        conn = db.connect()
        students = load_students(students_path)

        def search(s):
            cands = db.nearest(conn, embed_texts([query_text(s["profile"], s["query"])])[0], limit=NEAREST)
            return [c[0] for c in cands], [c[1] for c in cands]

        results = score_students(students, search, today, k)
        meta["n_listings"] = db.count(conn)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return students, results, meta


def main(argv: Optional[list[str]] = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("students", nargs="?", default="eval/students.jsonl")
    ap.add_argument("--mode", choices=("offline", "db"), default="offline")
    ap.add_argument("--today", type=date.fromisoformat, default=DEFAULT_TODAY,
                    help=f"date used by the deadline check (default {DEFAULT_TODAY})")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--embeddings", help="stored embedding vectors (offline mode)")
    ap.add_argument("--record-embeddings", action="store_true",
                    help="offline mode: compute and store missing vectors with the local embedding model")
    ap.add_argument("--report", help="write the full results as JSON here")
    ap.add_argument("--show", type=int, default=0, help="print the top results for this many students")
    ap.add_argument("--thresholds", nargs="?", const=None, default=False, metavar="FILE",
                    help="fail (exit 1) if a result crosses a limit in FILE "
                         "(default eval/thresholds.json when given without FILE)")
    args = ap.parse_args(argv)
    try:
        students, results, meta = run(args.students, args.mode, args.today, args.k,
                                      args.embeddings, args.record_embeddings)
    except LabelError as e:
        raise SystemExit(f"Label error: {e}")
    except EmbeddingMiss as e:
        raise SystemExit(str(e.args[0]))
    print_report(students, results, meta, args.k, args.show)
    report = {"note": "Evaluation-set performance only; not production accuracy.", "meta": meta,
              "summary": {name: summarise(per, args.k) for name, per in results.items()},
              "per_student": results}
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(f"\nWrote {args.report}")
    if args.thresholds is not False:
        from eval import thresholds as th
        limits = th.load(args.thresholds or th.DEFAULT_PATH, "matching")
        values = th.matching_values(report["summary"], args.k)
        th.report(th.check(values, limits, sum(s["reviewed"] for s in students), len(students)), limits)
    return report


if __name__ == "__main__":
    main(sys.argv[1:])
