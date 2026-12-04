"""A small tool-using agent: the student asks in plain English, the LLM
decides which tools to call, and answers only from what the tools return.
"""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Callable

from .eligibility import all_checks
from .llm import OllamaClient
from .models import StudentProfile
from .service import find_matches
from . import db

MAX_STEPS = 5

TOOLS = [
    {"type": "function", "function": {
        "name": "search_listings",
        "description": "Semantic search over open internships, filtered and ranked for this student.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for, e.g. 'remote ML internship'"},
            "remote_only": {"type": "boolean"},
            "min_stipend": {"type": "integer", "description": "INR per month"},
            "k": {"type": "integer", "description": "How many results (max 10)"},
        }, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_listing",
        "description": "Full details of one listing by id.",
        "parameters": {"type": "object", "properties": {"listing_id": {"type": "integer"}},
                       "required": ["listing_id"]}}},
    {"type": "function", "function": {
        "name": "check_eligibility",
        "description": "Check branch, dates, pay, remote and open status of one listing for this student.",
        "parameters": {"type": "object", "properties": {"listing_id": {"type": "integer"}},
                       "required": ["listing_id"]}}},
]

SYSTEM = (
    "You help a college student find internships. Use the tools to look things up; "
    "answer only from tool results and never invent listings, pay or deadlines. "
    "If the tools return nothing, say so; do not suggest companies from your own knowledge. "
    "For each suggestion give company, role, pay and duration exactly as the tool returned them (write 'not stated' when the tool says so), why it fits, and what is still unknown. "
    "Write plain text, no markdown."
)


def _to_int(v):
    try:
        return int(float(str(v).replace(",", "").strip())) if v not in (None, "") else None
    except ValueError:
        return None


def _to_bool(v):
    if isinstance(v, bool) or v is None:
        return v
    s = str(v).strip().lower()
    return True if s in ("true", "yes", "1") else False if s in ("false", "no", "0") else None


def grounded(answer: str, found: list[dict]) -> str:
    """Never show listings the tools didn't return.

    If no listing was found, or the answer names none of the companies the
    tools returned, replace it with a plain summary built from the results.
    """
    if not found:
        return ("I found no listings in the database that match this. "
                "Try lowering the stipend floor, switching mode, or adding more listings.")
    names = {f["company"].lower() for f in found if f.get("company")}
    if any(n in answer.lower() for n in names):
        return answer
    lines = ["Here is what the search returned:"]
    for f in found[:5]:
        lines.append(f"- {f['company']}: {f['title']} ({'; '.join(f.get('reasons') or [])})")
    return "\n".join(lines)


def _tools(conn, profile: StudentProfile) -> dict[str, Callable[..., Any]]:
    def search_listings(query: str = "", remote_only=None, min_stipend=None, k=5):
        # Small models often send numbers and booleans as strings ("50000", "true").
        remote_only = _to_bool(remote_only)
        min_stipend = _to_int(min_stipend)
        p = replace(profile,
                    remote_only=profile.remote_only if remote_only is None else remote_only,
                    min_stipend=profile.min_stipend if min_stipend is None else min_stipend)
        matches = find_matches(conn, p, query=str(query or ""), k=max(1, min(_to_int(k) or 5, 10)))
        out = []
        for m in matches:
            x = m.listing
            out.append({"id": x.id, "company": x.company, "title": x.title,
                        "pay_inr_per_month": [x.stipend_min, x.stipend_max] if x.stipend_min else "not stated",
                        "duration_months": [x.duration_min, x.duration_max] if x.duration_max else "not stated",
                        "remote": x.remote, "location": x.location,
                        "reasons": m.reasons, "url": x.source_url})
        return out

    def get_listing(listing_id):
        listing = db.get(conn, _to_int(listing_id) or 0)
        if not listing:
            return {"error": "not found"}
        d = listing.to_dict()
        d["description"] = d["description"][:1500]
        return d

    def check_eligibility(listing_id):
        listing = db.get(conn, _to_int(listing_id) or 0)
        return all_checks(listing, profile) if listing else {"error": "not found"}

    return {"search_listings": search_listings, "get_listing": get_listing,
            "check_eligibility": check_eligibility}


def run(question: str, profile: StudentProfile, conn, llm: OllamaClient | None = None) -> dict:
    """Returns {"answer": str, "trace": [tool calls made]}."""
    llm = llm or OllamaClient()
    tools = _tools(conn, profile)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"My profile: branch={profile.branch}, skills={profile.skills}, "
                                    f"min stipend={profile.min_stipend}/month.\n\n{question}"},
    ]
    trace = []
    found: list[dict] = []
    for _ in range(MAX_STEPS):
        msg = llm.chat(messages, tools=TOOLS)
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            return {"answer": grounded(msg.get("content", ""), found), "trace": trace}
        for call in calls:
            name = call["function"]["name"]
            args = call["function"].get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            try:
                result = tools[name](**args) if name in tools else {"error": f"unknown tool {name}"}
            except Exception as e:  # report tool errors back to the model instead of crashing
                result = {"error": str(e)}
            if name == "search_listings" and isinstance(result, list):
                found.extend(result)
            trace.append({"tool": name, "args": args, "ok": "error" not in str(result)[:20]})
            messages.append({"role": "tool", "content": json.dumps(result, default=str)})
    return {"answer": "Stopped after too many steps; try a narrower question.", "trace": trace}
