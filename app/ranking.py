"""Rank listings for one student and explain each match.

score = 0.65 * semantic similarity (resume vs listing embeddings)
      + 0.25 * skill overlap
      + 0.10 * pay bonus (how far above the student's floor)
minus a small penalty for each 'unknown' check.

Each part is kept on the Match (`components`), so the score can be explained
exactly: the parts add up to the score. `breakdown` says the same in plain words,
and the "Check:" reason says what each unknown check is missing.

Weights are a starting point: tune them with eval/eval_matching.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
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
    # similarity / skills / pay / unknown_penalty; they add up to `score`
    components: dict[str, float] = field(default_factory=dict)
    breakdown: list[str] = field(default_factory=list)   # the same, in plain words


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


def explain(listing: Listing, checks: dict[str, str], common: list[str],
            profile: Optional[StudentProfile] = None) -> list[str]:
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
    unknown = [why_unknown(k, listing, profile) for k, v in checks.items() if v == UNKNOWN]
    if unknown:
        reasons.append("Check: " + "; ".join(unknown))
    return reasons


def _is_vague(branches: list[str]) -> bool:
    return any("related" in b.lower() or "equivalent" in b.lower() for b in branches)


def why_unknown(check: str, listing: Listing, profile: Optional[StudentProfile] = None) -> str:
    """What is missing when a check is 'unknown', so the student knows what to verify."""
    if check == "branch":
        if not listing.eligible_branches:
            return "branch (the listing doesn't say who can apply)"
        if _is_vague(listing.eligible_branches):
            return "branch (accepts related fields; check if yours counts)"
        return "branch (couldn't tell if your branch is covered)"
    if check == "window":
        if profile is not None and (profile.window_start is None or profile.window_end is None):
            return "dates (you haven't set your available dates)"
        return "dates (duration not stated)"
    if check == "pay":
        return "pay (no stipend stated)"
    if check == "remote":
        return "remote (work arrangement not stated)"
    if check == "open":
        if listing.deadline is not None:
            return f"open (deadline {listing.deadline.isoformat()} not passed, but no application status stated)"
        return "open (no deadline or application status stated)"
    return check


def _points(components: dict[str, float], total: float) -> dict[str, int]:
    """Whole points (score x 100) per part that add up to the displayed total
    (largest-remainder rounding, so the shown parts never disagree with the score)."""
    # exactly the number the page shows: Math.round(score * 100) of the stored score
    target = math.floor(round(total, 4) * 100 + 0.5)
    exact = {k: v * 100 for k, v in components.items()}
    pts = {k: int(v // 1) for k, v in exact.items()}
    order = sorted(exact, key=lambda k: exact[k] - pts[k], reverse=True)
    for k in order[:max(0, target - sum(pts.values()))]:
        pts[k] += 1
    return pts


def describe_score(components: dict[str, float], total: float, listing: Listing,
                   profile: StudentProfile, common: list[str], n_unknown: int) -> list[str]:
    """The score's parts in plain words, e.g. 'Skills +25 (1 of 1 listed skills)'."""
    pts = _points(components, total)
    n_listed = len({_norm(s) for s in listing.skills if s.strip()})
    skills = (f"{len(common)} of {n_listed} listed skills" if n_listed
              else "the listing names no skills")
    best = listing.stipend_max or listing.stipend_min
    if profile.min_stipend <= 0:
        pay = "you set no minimum"
    elif best is None:
        pay = "pay not stated"
    else:
        pay = f"₹{best:,}/month vs your ₹{profile.min_stipend:,} minimum"
    return [f"Resume match {pts['similarity']:+d}",
            f"Skills {pts['skills']:+d} ({skills})",
            f"Pay {pts['pay']:+d} ({pay})",
            f"Not stated {pts['unknown_penalty']:+d} ({n_unknown} check{'s' if n_unknown != 1 else ''} unknown)"]


def rank(
    listings: Sequence[Listing],
    similarities: Sequence[float],
    profile: StudentProfile,
    k: int = 10,
    today: Optional[date] = None,
    rejected: Optional[list] = None,
    weights: Optional[dict] = None,
) -> list[Match]:
    """similarities[i] is cosine similarity between the resume and listings[i].

    `weights` overrides {"similarity", "skills", "pay", "unknown_penalty"} (the module
    defaults W_SIM, W_SKILL, W_PAY, UNKNOWN_PENALTY), for evaluation baselines and tuning.

    If `rejected` is a list, (listing, checks) pairs that failed a check are added to it,
    so the UI can show why they were set aside.
    """
    if len(listings) != len(similarities):
        raise ValueError("listings and similarities must be the same length")
    w = {"similarity": W_SIM, "skills": W_SKILL, "pay": W_PAY, "unknown_penalty": UNKNOWN_PENALTY}
    if weights:
        unknown = set(weights) - set(w)
        if unknown:
            raise ValueError(f"unknown weight(s): {sorted(unknown)}")
        w |= weights
    matches = []
    for listing, sim in zip(listings, similarities):
        checks = all_checks(listing, profile, today)
        if not passes(checks):
            if rejected is not None:
                rejected.append((listing, checks))
            continue
        overlap, common = skill_overlap(listing, profile)
        n_unknown = sum(1 for v in checks.values() if v == UNKNOWN)
        parts = {"similarity": w["similarity"] * float(sim), "skills": w["skills"] * overlap,
                 "pay": w["pay"] * pay_bonus(listing, profile),
                 "unknown_penalty": -w["unknown_penalty"] * n_unknown}
        score = sum(parts.values())
        matches.append(Match(listing, round(score, 4), round(float(sim), 4), common, checks,
                             explain(listing, checks, common, profile),
                             {k: round(v, 4) for k, v in parts.items()},
                             describe_score(parts, score, listing, profile, common, n_unknown)))
    matches.sort(key=lambda m: m.score, reverse=True)
    return matches[:k]
