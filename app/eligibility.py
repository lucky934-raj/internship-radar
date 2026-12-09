"""Hard checks a student cares about before reading a listing.

Every check answers "yes", "no" or "unknown". Unknown is kept separate
on purpose: many listings don't state pay or duration, and hiding them
would throw away good options.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Optional

from .models import Listing, StudentProfile

YES, NO, UNKNOWN = "yes", "no", "unknown"

# Canonical branch -> the ways listings and students write it
_SYNONYMS = {
    "computer science": ["cs", "cse", "computer science", "computer engineering", "software engineering",
                         "computer science and engineering"],
    "information technology": ["it", "information technology"],
    "electronics": ["ece", "electronics", "electronics and communication"],
    "electrical": ["ee", "eee", "electrical", "electrical and electronics"],
    "civil": ["ce", "civil"],
    "mechanical": ["me", "mech", "mechanical"],
    "chemical": ["che", "chemical"],
    "engineering physics": ["engineering physics"],     # so 'physics' alone does not match it
}
_ALIASES = {a: canon for canon, aliases in _SYNONYMS.items() for a in aliases}
_ALIASES_LONGEST_FIRST = sorted(_ALIASES, key=len, reverse=True)
# Words that say nothing about a branch on their own. Main's extractor could store
# them (e.g. "Engineering" from a job title); they now mean "unknown", never "no".
_GENERIC = {"engineering", "stem", "science", "technology", "any", "all"}
_CIRCUIT = {"computer science", "information technology", "electronics", "electrical"}
_ENGINEERING = set(_SYNONYMS) | {"aerospace", "biotechnology", "metallurgy", "production", "industrial",
                                 "instrumentation", "engineering physics"}
# Student branches we recognise as outside engineering. Anything else is
# unrecognised, and we never guess whether it falls inside a category.
_NON_ENGINEERING = {"mathematics", "physics", "chemistry", "biology", "statistics", "economics",
                    "design", "commerce", "management", "humanities"}


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower().replace("&", " and ")).split())


def _canon(branch: str) -> str:
    """'CSE' -> 'computer science', 'Civil Engineering' -> 'civil'."""
    b = _norm(branch)
    if b in _ALIASES:
        return _ALIASES[b]
    b = b.removesuffix(" engineering")
    return _ALIASES.get(b, b)


def _names(item: str, branch: str) -> bool:
    """Does a listing item ('Bachelors in Computer Science', 'B.Tech in CSE') name this branch?

    Whole words only ('chemical' is not named by 'Biochemical Engineering'), and the
    longest alias wins ('Electrical and Electronics' names electrical, not electronics).
    """
    rest = f" {_norm(item)} "
    named = set()
    for alias in _ALIASES_LONGEST_FIRST:
        if f" {alias} " in rest:
            named.add(_ALIASES[alias])
            rest = rest.replace(f" {alias} ", " | ")
    if branch in named:
        return True
    # branches outside the alias table ('statistics') still match as whole words
    return branch not in _SYNONYMS and f" {branch} " in rest


def _is_any_branch(b: str) -> bool:
    """'any branch', 'all disciplines': anyone can apply. 'any engineering branch' is not this."""
    return b in ("any", "all") or (b.startswith(("any ", "all ")) and "engineering" not in b)


def _is_any_engineering(b: str) -> bool:
    return re.match(r"(any|all) (engineering\b|\w+ of engineering\b)", b) is not None


def _is_circuit(b: str) -> bool:
    return re.search(r"\bcircuit(al)?\b", b) is not None


def _is_vague(b: str) -> bool:
    """'or related field' / 'or equivalent': maybe, so ask them."""
    return "related" in b or "equivalent" in b


def branch_check(listing: Listing, profile: StudentProfile) -> str:
    """yes / no / unknown for the student's branch. See app/extract.py for the list markers."""
    items = [_norm(b) for b in listing.eligible_branches if _norm(b) not in _GENERIC and b.strip()]
    if not items:
        return UNKNOWN
    if any(_is_any_branch(b) for b in items):
        return YES
    mine = _canon(profile.branch)
    if any(_names(b, mine) for b in items):
        return YES
    categories = [(_CIRCUIT, any(_is_circuit(b) for b in items)),
                  (_ENGINEERING, any(_is_any_engineering(b) for b in items))]
    if any(listed and mine in members for members, listed in categories):
        return YES
    if any(_is_vague(b) for b in items):
        return UNKNOWN
    if mine not in _ENGINEERING | _NON_ENGINEERING:
        # Unrecognised student branch (e.g. "Mathematics and Computing"): we cannot tell
        # whether a listing's names or categories cover it, so never a definite "no".
        return UNKNOWN
    return NO


def window_check(listing: Listing, profile: StudentProfile) -> str:
    """Does the shortest allowed duration fit inside the student's window?

    Remote part-time roles are treated as fitting, since they can run
    alongside classes.
    """
    if listing.remote and listing.part_time:
        return YES
    if profile.window_start is None or profile.window_end is None:
        return UNKNOWN
    if listing.duration_min is None:
        return UNKNOWN
    window_months = (profile.window_end - profile.window_start).days / 30.44
    return YES if listing.duration_min <= window_months + 0.25 else NO


def pay_check(listing: Listing, profile: StudentProfile) -> str:
    if profile.min_stipend <= 0:
        return YES
    best = listing.stipend_max if listing.stipend_max is not None else listing.stipend_min
    if best is None:
        return UNKNOWN
    return YES if best >= profile.min_stipend else NO


def remote_check(listing: Listing, profile: StudentProfile) -> str:
    if not profile.remote_only:
        return YES
    if listing.remote is None:
        return UNKNOWN
    return YES if listing.remote else NO


def open_check(listing: Listing, today: Optional[date] = None) -> str:
    today = today or date.today()
    if listing.is_open is False:
        return NO
    if listing.deadline is not None and listing.deadline < today:
        return NO
    if listing.is_open is True:
        return YES
    return UNKNOWN


def all_checks(listing: Listing, profile: StudentProfile, today: Optional[date] = None) -> dict[str, str]:
    return {
        "branch": branch_check(listing, profile),
        "window": window_check(listing, profile),
        "pay": pay_check(listing, profile),
        "remote": remote_check(listing, profile),
        "open": open_check(listing, today),
    }


def passes(checks: dict[str, str]) -> bool:
    """A listing is kept unless some check is a definite 'no'."""
    return NO not in checks.values()
