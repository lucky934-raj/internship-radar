"""The one function the API and the agent both use: find matches for a student."""
from __future__ import annotations

from datetime import date
from typing import Optional

from .embed import embed_texts
from .models import StudentProfile
from .ranking import Match, rank
from . import db

NEAREST = 50   # how many listings the vector search returns before filtering and re-ranking


def query_text(profile: StudentProfile, query: str = "") -> str:
    """What is embedded for a student: the query, the resume and the skills."""
    return " ".join(p for p in (query, profile.resume_text, ", ".join(profile.skills)) if p)


def find_matches(conn, profile: StudentProfile, query: str = "", k: int = 10,
                 rejected: Optional[list] = None, today: Optional[date] = None) -> list[Match]:
    """Embed (query + skills, or the resume), pull the nearest listings, then filter and re-rank.

    `today` fixes the date used by the deadline check (default: the real date), so an
    evaluation gives the same answer on any day.
    """
    vec = embed_texts([query_text(profile, query)])[0]
    candidates = db.nearest(conn, vec, limit=NEAREST)
    listings = [c[0] for c in candidates]
    sims = [c[1] for c in candidates]
    return rank(listings, sims, profile, k=k, rejected=rejected, today=today)
