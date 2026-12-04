"""Rank listings for one student and explain each match.

score = 0.65 * semantic similarity (resume vs listing embeddings)
      + 0.25 * skill overlap
      + 0.10 * pay bonus (how far above the student's floor)
minus a small penalty for each 'unknown' check.

Weights are a starting point: tune them with eval/eval_matching.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional, Sequence

from .eligibility import UNKNOWN, all_checks, passes
from .models import Listing, StudentProfile

W_SIM, W_SKILL, W_PAY, UNKNOWN_PENALTY = 0.65, 0.25, 0.10, 0.03


@dataclass
class Match:
    listing: Listing
    score: float
    similarity: float
    skill_overlap: list[str]
    checks: dict[str, str]
    reasons: list[str]


def _norm(s: str) -> str:
    return s.strip().lower()


def skill_overlap(listing: Listing, profile: StudentProfile) -> tuple[float, list[str]]:
    want = {_norm(s) for s in listing.skills if s.strip()}
    have = {_norm(s) for s in profile.skills if s.strip()}
    if not want:
        return 0.0, []
    common = sorted(want & have)
    return len(common) / len(want), common


def pay_bonus(listing: Listing, profile: StudentProfile) -> float:
    best = listing.stipend_max or listing.stipend_min
    if best is None or profile.min_stipend <= 0:
        return 0.0
    return max(0.0, min(1.0, (best - profile.min_stipend) / profile.min_stipend))


def explain(listing: Listing, checks: dict[str, str], common: list[str]) -> list[str]:
    reasons = []
    if common:
        reasons.append("You have " + ", ".join(common[:4]))
    if listing.stipend_min or listing.stipend_max:
        lo = listing.stipend_min or listing.stipend_max
        hi = listing.stipend_max or lo
        pay = f"₹{lo:,}" if lo == hi else f"₹{lo:,}–₹{hi:,}"
        reasons.append(f"Pays {pay}/month")
    if checks["window"] == "yes":
        reasons.append("Fits your dates")
    if listing.remote:
        reasons.append("Remote")
    unknown = [k for k, v in checks.items() if v == UNKNOWN]
    if unknown:
        reasons.append("Check: " + ", ".join(unknown))
    return reasons


def rank(
    listings: Sequence[Listing],
    similarities: Sequence[float],
    profile: StudentProfile,
    k: int = 10,
    today: Optional[date] = None,
    rejected: Optional[list] = None,
) -> list[Match]:
    """similarities[i] is cosine similarity between the resume and listings[i].

    If `rejected` is a list, (listing, checks) pairs that failed a check are added to it,
    so the UI can show why they were set aside.
    """
    if len(listings) != len(similarities):
        raise ValueError("listings and similarities must be the same length")
    matches = []
    for listing, sim in zip(listings, similarities):
        checks = all_checks(listing, profile, today)
        if not passes(checks):
            if rejected is not None:
                rejected.append((listing, checks))
            continue
        overlap, common = skill_overlap(listing, profile)
        n_unknown = sum(1 for v in checks.values() if v == UNKNOWN)
        score = (W_SIM * float(sim) + W_SKILL * overlap + W_PAY * pay_bonus(listing, profile)
                 - UNKNOWN_PENALTY * n_unknown)
        matches.append(Match(listing, round(score, 4), round(float(sim), 4), common, checks,
                             explain(listing, checks, common)))
    matches.sort(key=lambda m: m.score, reverse=True)
    return matches[:k]
