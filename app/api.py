"""HTTP API + web page.  Run:  uvicorn app.api:app --reload
Open http://localhost:8000 for the app, /docs for the API."""
from __future__ import annotations

from datetime import date
from typing import Optional

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import agent, db
from .eligibility import all_checks
from .models import StudentProfile
from .service import find_matches

app = FastAPI(title="Internship Radar", version="0.1.0")
_conn = None


def conn():
    global _conn
    if _conn is None or _conn.closed:
        _conn = db.connect()
    return _conn


class Profile(BaseModel):
    branch: str = Field(examples=["civil"])
    skills: list[str] = Field(default_factory=list, examples=[["python", "llm", "rag", "sql"]])
    min_stipend: int = Field(0, description="INR per month")
    window_start: Optional[date] = Field(None, examples=["2027-05-15"])
    window_end: Optional[date] = Field(None, examples=["2027-07-16"])
    remote_only: bool = False
    resume_text: str = ""

    def to_core(self) -> StudentProfile:
        return StudentProfile(**self.model_dump())


class MatchRequest(BaseModel):
    profile: Profile
    query: str = ""
    k: int = Field(10, ge=1, le=50)


class AgentRequest(BaseModel):
    profile: Profile
    question: str


_PAGE = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(_PAGE)


@app.get("/health")
def health():
    return {"ok": True, "listings": db.count(conn())}


def _public(listing) -> dict:
    return listing.to_dict() | {"description": listing.description[:500]}


@app.post("/match")
def match(req: MatchRequest):
    rejected: list = []
    results = find_matches(conn(), req.profile.to_core(), query=req.query, k=req.k, rejected=rejected)
    return {
        "matches": [{"listing": _public(m.listing), "score": m.score, "similarity": m.similarity,
                     "checks": m.checks, "reasons": m.reasons,
                     "components": m.components, "breakdown": m.breakdown} for m in results],
        "set_aside": [{"listing": _public(l), "failed": [k for k, v in c.items() if v == "no"]}
                      for l, c in rejected],
    }


@app.get("/listings/{listing_id}")
def get_listing(listing_id: int):
    listing = db.get(conn(), listing_id)
    if not listing:
        raise HTTPException(404, "listing not found")
    return listing.to_dict()


@app.post("/listings/{listing_id}/check")
def check(listing_id: int, profile: Profile):
    listing = db.get(conn(), listing_id)
    if not listing:
        raise HTTPException(404, "listing not found")
    return all_checks(listing, profile.to_core())


@app.post("/agent")
def ask_agent(req: AgentRequest):
    return agent.run(req.question, req.profile.to_core(), conn())
