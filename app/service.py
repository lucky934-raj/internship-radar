"""The one function the API and the agent both use: find matches for a student."""
from __future__ import annotations

from typing import Optional

from .embed import embed_texts
from .models import StudentProfile
from .ranking import Match, rank
from . import db


def find_matches(conn, profile: StudentProfile, query: str = "", k: int = 10,
                 rejected: Optional[list] = None) -> list[Match]:
    """Embed (query + skills, or the resume), pull the 50 nearest listings, then filter and re-rank."""
    text = " ".join(p for p in (query, profile.resume_text, ", ".join(profile.skills)) if p)
    vec = embed_texts([text])[0]
    candidates = db.nearest(conn, vec, limit=50)
    listings = [c[0] for c in candidates]
    sims = [c[1] for c in candidates]
    return rank(listings, sims, profile, k=k, rejected=rejected)
