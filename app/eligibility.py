"""Hard checks a student cares about before reading a listing.

Every check answers "yes", "no" or "unknown". Unknown is kept separate
on purpose: many listings don't state pay or duration, and hiding them
would throw away good options.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

from .models import Listing, StudentProfile

YES, NO, UNKNOWN = "yes", "no", "unknown"

# Words that mean "any branch is fine"
_OPEN_WORDS = {"any", "all", "all branches", "any branch", "engineering", "any discipline", "stem"}

# Common ways listings name branches -> one canonical name
_ALIASES = {
    "cs": "computer science", "cse": "computer science", "computer engineering": "computer science",
    "software engineering": "computer science", "it": "information technology",
    "ece": "electronics", "eee": "electrical", "ee": "electrical",
    "circuit branches": "circuit", "civil engineering": "civil", "ce": "civil",
    "mech": "mechanical", "me": "mechanical",
}
_CIRCUIT = {"computer science", "information technology", "electronics", "electrical", "circuit"}


def _canon(branch: str) -> str:
    b = branch.strip().lower()
    return _ALIASES.get(b, b)


def _is_open(b: str) -> bool:
    """'Any engineering branch', 'all branches' mean anyone can apply."""
    return b in _OPEN_WORDS or b.startswith(("any ", "all "))


def _is_vague(b: str) -> bool:
    """'or related field' / 'or equivalent': maybe, so ask them."""
    return "related" in b or "equivalent" in b


def branch_check(listing: Listing, profile: StudentProfile) -> str:
    branches = [_canon(b) for b in listing.eligible_branches if b.strip()]
    if not branches:
        return UNKNOWN
    if any(_is_open(b) for b in branches):
        return YES
    mine = _canon(profile.branch)
    if any(mine == b or mine in b for b in branches):  # "bachelors in computer science"
        return YES
    if "circuit" in branches and mine in _CIRCUIT:
        return YES
    if any(_is_vague(b) for b in branches):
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
