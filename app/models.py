"""Plain data models shared across the project.

Kept as dataclasses (no third-party imports) so the core logic and the
tests run without installing anything.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Optional


@dataclass
class Listing:
    """One internship listing after extraction and cleanup."""

    company: str
    title: str
    source_url: str
    description: str = ""
    # Pay, always converted to INR per month (None = not stated)
    stipend_min: Optional[int] = None
    stipend_max: Optional[int] = None
    # Duration in months (None = not stated)
    duration_min: Optional[float] = None
    duration_max: Optional[float] = None
    remote: Optional[bool] = None
    part_time: Optional[bool] = None
    location: Optional[str] = None
    # Branches the listing allows, e.g. ["computer science", "it"].
    # Empty list = the listing does not restrict branches.
    eligible_branches: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    deadline: Optional[date] = None
    posted_on: Optional[date] = None
    is_open: Optional[bool] = None
    id: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("deadline", "posted_on"):
            if d[k] is not None:
                d[k] = d[k].isoformat()
        return d


@dataclass
class StudentProfile:
    """What the student wants and who they are."""

    branch: str
    skills: list[str]
    min_stipend: int = 0                  # INR per month
    window_start: Optional[date] = None   # e.g. summer break start
    window_end: Optional[date] = None
    remote_only: bool = False
    resume_text: str = ""
