"""A small tool-using agent: the student asks in plain English, the LLM decides
which tools to call, and the answer states only facts the tools returned.

Safety model:
- Tool arguments are validated before a tool runs. The model can only tighten the
  student's own limits (pay floor, remote-only), never loosen them, and can only
  look up listings that a search in this conversation returned.
- Every listing a tool returns, and every eligibility result, is kept as evidence.
- The final answer is not free text from the model. The model picks listing ids and
  writes one sentence on why each fits; company, role, pay, duration, deadline and
  link are filled in from the evidence by code. If the model's choice is unusable,
  the answer is a summary built from the evidence alone.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional

from .eligibility import NO, UNKNOWN, all_checks
from .llm import OllamaClient
from .models import Listing, StudentProfile
from .ranking import why_unknown
from .service import find_matches
from . import db

MAX_STEPS = 5
MAX_SUGGESTIONS = 5
MAX_QUERY_CHARS = 300
MAX_STIPEND = 1_000_000          # INR per month; anything above is not a real floor
MAX_WHY_CHARS = 300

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
        "description": "Full details of one listing returned by search_listings, by its id.",
        "parameters": {"type": "object", "properties": {"listing_id": {"type": "integer"}},
                       "required": ["listing_id"]}}},
    {"type": "function", "function": {
        "name": "check_eligibility",
        "description": "Check branch, dates, pay, remote and open status of one listing returned by "
                       "search_listings, for this student.",
        "parameters": {"type": "object", "properties": {"listing_id": {"type": "integer"}},
                       "required": ["listing_id"]}}},
]

SYSTEM = (
    "You help a college student find internships. Use the tools to look things up; "
    "only use listing ids that search_listings returned. "
    "If the tools return nothing, say so; do not suggest companies from your own knowledge. "
    "When you have enough results, reply without calling a tool."
)

CHOOSE = (
    "Now pick up to 5 listings from the tool results above that best answer the student's "
    "question, best first. Reply only with JSON: "
    '{"suggestions": [{"listing_id": <an id from the tool results>, '
    '"why": "<one short sentence on why it fits this student; no numbers, no company names>"}]}. '
    'If none fit, reply {"suggestions": []}.'
)

CHOICE_SCHEMA = {
    "type": "object",
    "properties": {"suggestions": {"type": "array", "items": {
        "type": "object",
        "properties": {"listing_id": {"type": "integer"}, "why": {"type": "string"}},
        "required": ["listing_id"]}}},
    "required": ["suggestions"],
}


class ToolArgError(ValueError):
    """The model's arguments break an application rule; sent back to the model."""


def _to_int(v):
    if isinstance(v, bool):
        return None
    try:
        return int(float(str(v).replace(",", "").strip())) if v not in (None, "") else None
    except (ValueError, OverflowError):
        return None


def _to_bool(v):
    if isinstance(v, bool) or v is None:
        return v
    s = str(v).strip().lower()
    return True if s in ("true", "yes", "1") else False if s in ("false", "no", "0") else None


# --- evidence -------------------------------------------------------------------------

@dataclass
class Evidence:
    """Everything the tools returned in one conversation, by listing id."""
    listings: dict[int, Listing] = field(default_factory=dict)
    reasons: dict[int, list[str]] = field(default_factory=dict)    # from the ranker
    checks: dict[int, dict[str, str]] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)                 # first seen first
    searched: bool = False

    def add(self, listing: Listing, reasons: Optional[list[str]] = None) -> None:
        if listing.id is None:
            return
        if listing.id not in self.listings:
            self.order.append(listing.id)
        self.listings[listing.id] = listing
        if reasons is not None:
            self.reasons[listing.id] = reasons

    def checks_for(self, lid: int, profile: StudentProfile) -> dict[str, str]:
        """check_eligibility's result if the model asked for it, else the same checks run here."""
        return self.checks.get(lid) or all_checks(self.listings[lid], profile)

    def ruled_out(self, lid: int, profile: StudentProfile) -> bool:
        """A definite 'no' from the eligibility checks, or a closed listing."""
        return NO in self.checks_for(lid, profile).values() or self.listings[lid].is_open is False


# --- argument validation --------------------------------------------------------------

_ALLOWED = {"search_listings": {"query", "remote_only", "min_stipend", "k"},
            "get_listing": {"listing_id"}, "check_eligibility": {"listing_id"}}


def parse_args(raw: Any) -> dict:
    """Tool arguments arrive as a dict (Ollama) or a JSON string (OpenAI-style)."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ToolArgError(f"arguments were not valid JSON ({e.msg}); send a JSON object") from None
    if not isinstance(raw, dict):
        raise ToolArgError("arguments must be a JSON object")
    return raw


def validate(name: str, args: dict, profile: StudentProfile, ev: Evidence) -> tuple[dict, list[str]]:
    """Clean the arguments for one tool. Returns (kwargs, notes for the model)."""
    if name not in _ALLOWED:
        raise ToolArgError(f"unknown tool {name!r}; use one of {sorted(_ALLOWED)}")
    extra = set(args) - _ALLOWED[name]
    if extra:
        raise ToolArgError(f"unknown argument(s) {sorted(extra)} for {name}")
    notes: list[str] = []
    if name == "search_listings":
        q = args.get("query")
        if not isinstance(q, str) or not q.strip():
            raise ToolArgError("query must be a non-empty string")
        if len(q) > MAX_QUERY_CHARS:
            raise ToolArgError(f"query is longer than {MAX_QUERY_CHARS} characters")
        k = 5 if args.get("k") in (None, "") else _to_int(args["k"])
        if k is None:
            raise ToolArgError("k must be a whole number")
        if not 1 <= k <= 10:
            notes.append(f"k={k} is outside 1-10; used {min(max(k, 1), 10)}")
            k = min(max(k, 1), 10)
        floor = profile.min_stipend
        if args.get("min_stipend") not in (None, ""):
            asked = _to_int(args["min_stipend"])
            if asked is None or not 0 <= asked <= MAX_STIPEND:
                raise ToolArgError(f"min_stipend must be a whole number of rupees from 0 to {MAX_STIPEND}")
            if asked < floor:
                notes.append(f"min_stipend={asked} is below the student's own minimum; kept {floor}")
            floor = max(floor, asked)
        remote = profile.remote_only
        if args.get("remote_only") is not None:
            asked_r = _to_bool(args["remote_only"])
            if asked_r is None:
                raise ToolArgError("remote_only must be true or false")
            if profile.remote_only and not asked_r:
                notes.append("the student wants remote only; kept remote_only=true")
            remote = remote or asked_r
        return {"query": q.strip(), "k": k, "min_stipend": floor, "remote_only": remote}, notes
    lid = _to_int(args.get("listing_id"))
    if lid is None:
        raise ToolArgError("listing_id must be a whole number")
    if lid not in ev.listings:
        raise ToolArgError(f"listing {lid} was not returned by search_listings in this conversation; "
                           "use an id from the search results")
    return {"listing_id": lid}, notes


# --- tools ----------------------------------------------------------------------------

def _pay(l: Listing):
    return [l.stipend_min, l.stipend_max] if l.stipend_min else "not stated"


def _duration(l: Listing):
    return [l.duration_min, l.duration_max] if l.duration_max else "not stated"


def _tools(conn, profile: StudentProfile, ev: Evidence) -> dict[str, Callable[..., Any]]:
    def search_listings(query: str, k: int, min_stipend: int, remote_only: bool):
        ev.searched = True
        p = replace(profile, remote_only=remote_only, min_stipend=min_stipend)
        out = []
        for m in find_matches(conn, p, query=query, k=k):
            x = m.listing
            ev.add(x, m.reasons)
            out.append({"id": x.id, "company": x.company, "title": x.title,
                        "pay_inr_per_month": _pay(x), "duration_months": _duration(x),
                        "remote": x.remote, "location": x.location,
                        "deadline": x.deadline.isoformat() if x.deadline else None,
                        "reasons": m.reasons, "url": x.source_url})
        return out

    def get_listing(listing_id: int):
        listing = db.get(conn, listing_id)
        if not listing:
            return {"error": "not found"}
        ev.add(listing)
        d = listing.to_dict()
        d["description"] = d["description"][:1500]
        return d

    def check_eligibility(listing_id: int):
        listing = db.get(conn, listing_id)
        if not listing:
            return {"error": "not found"}
        ev.add(listing)
        ev.checks[listing_id] = all_checks(listing, profile)
        return ev.checks[listing_id]

    return {"search_listings": search_listings, "get_listing": get_listing,
            "check_eligibility": check_eligibility}


# --- the final answer -----------------------------------------------------------------

_DIGIT = re.compile(r"\d")


def safe_why(why: Any, lid: int, ev: Evidence) -> Optional[str]:
    """The model's one-line reason, unless it states facts we cannot check.

    Numbers (pay, durations, dates) and other listings' company names are facts;
    a sentence containing them is dropped and the ranker's own reason is used instead.
    """
    if not isinstance(why, str) or not why.strip() or len(why) > MAX_WHY_CHARS:
        return None
    w = " ".join(why.split())
    if _DIGIT.search(w):
        return None
    others = {ev.listings[o].company.lower() for o in ev.listings if o != lid and ev.listings[o].company}
    if any(re.search(rf"\b{re.escape(c)}\b", w.lower()) for c in others):
        return None
    return w


def _money(n) -> str:
    return f"Rs {n:,}"


def _fmt_pay(l: Listing) -> str:
    if not l.stipend_min:
        return "not stated"
    if l.stipend_max and l.stipend_max != l.stipend_min:
        return f"{_money(l.stipend_min)}-{l.stipend_max:,} a month"
    return f"{_money(l.stipend_min)} a month"


def _fmt_duration(l: Listing) -> str:
    if not l.duration_max:
        return "not stated"
    lo, hi = l.duration_min, l.duration_max
    if not lo:
        return f"up to {hi:g} months"
    return f"{lo:g} months" if lo == hi else f"{lo:g}-{hi:g} months"


def _fmt_mode(l: Listing) -> str:
    return {True: "remote", False: "on-site"}.get(l.remote, "work arrangement not stated")


def suggestion(lid: int, why: Optional[str], ev: Evidence, profile: StudentProfile) -> dict:
    l = ev.listings[lid]
    checks = ev.checks_for(lid, profile)
    unknown = [why_unknown(c, l, profile) for c, v in checks.items() if v == UNKNOWN]
    ranked = [r for r in ev.reasons.get(lid) or [] if not r.startswith("Check")]
    return {"listing_id": lid, "company": l.company, "title": l.title,
            "pay": _fmt_pay(l), "duration": _fmt_duration(l), "mode": _fmt_mode(l),
            "deadline": l.deadline.isoformat() if l.deadline else None, "url": l.source_url,
            "why": why or "; ".join(ranked) or None,
            "why_from": "model" if why else "ranking",
            "checks": checks, "still_unknown": unknown}


def render(suggestions: list[dict]) -> str:
    lines = []
    for i, s in enumerate(suggestions, 1):
        head = (f"{i}. {s['company']} - {s['title']}. Pay: {s['pay']}. "
                f"Duration: {s['duration']}. {s['mode'][0].upper()}{s['mode'][1:]}.")
        if s["deadline"]:
            head += f" Apply by {s['deadline']}."
        lines.append(head)
        if s["why"]:
            lines.append(f"   Why: {s['why']}")
        if s["still_unknown"]:
            lines.append(f"   Check: {'; '.join(s['still_unknown'])}")
        lines.append(f"   {s['url']}")
    return "\n".join(lines)


def fallback(ev: Evidence, profile: StudentProfile) -> list[dict]:
    """Top listings in the order the tools returned them, facts from the evidence only."""
    ids = [lid for lid in ev.order if not ev.ruled_out(lid, profile)][:MAX_SUGGESTIONS]
    return [suggestion(lid, None, ev, profile) for lid in ids]


def choose(llm, messages: list[dict], ev: Evidence, profile: StudentProfile) -> tuple[list[dict], str]:
    """Ask the model to pick listing ids; build the answer from evidence.

    Returns (suggestions, source) with source "model" or "fallback".
    """
    try:
        raw = llm.chat(messages + [{"role": "user", "content": CHOOSE}], format=CHOICE_SCHEMA)
        items = json.loads(raw.get("content") or "{}").get("suggestions") or []
    except Exception:              # model unavailable or reply not JSON: fall back below
        items = []
    picked: list[dict] = []
    seen: set[int] = set()
    for it in items if isinstance(items, list) else []:
        lid = _to_int(it.get("listing_id")) if isinstance(it, dict) else None
        if lid is None or lid in seen or lid not in ev.listings or ev.ruled_out(lid, profile):
            continue
        seen.add(lid)
        picked.append(suggestion(lid, safe_why(it.get("why"), lid, ev), ev, profile))
        if len(picked) == MAX_SUGGESTIONS:
            break
    if picked:
        return picked, "model"
    return fallback(ev, profile), "fallback"


def _no_results(ev: Evidence) -> str:
    if not ev.searched:
        return ("I could not search the listings for this question, so I have no suggestions. "
                "Try asking about internships directly, e.g. 'remote ML internships'.")
    return ("I found no listings in the database that match this. "
            "Try lowering the stipend floor, switching mode, or adding more listings.")


# --- the loop -------------------------------------------------------------------------

def run(question: str, profile: StudentProfile, conn, llm: OllamaClient | None = None) -> dict:
    """Returns {"answer", "suggestions", "answer_source", "trace"}.

    answer_source: "model" (the model chose the listings), "fallback" (built from the
    evidence because the model's choice was unusable or the model failed), "none"
    (no usable listings) or "error" (the language model failed before anything was found).
    """
    llm = llm or OllamaClient()
    ev = Evidence()
    tools = _tools(conn, profile, ev)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"My profile: branch={profile.branch}, skills={profile.skills}, "
                                    f"min stipend={profile.min_stipend}/month, "
                                    f"remote only={profile.remote_only}.\n\n{question}"},
    ]
    trace: list[dict] = []

    def finish(note: Optional[str] = None, model_ok: bool = True) -> dict:
        if not ev.listings:
            return {"answer": note or _no_results(ev), "suggestions": [],
                    "answer_source": "none" if model_ok else "error", "trace": trace}
        sugg, source = choose(llm, messages, ev, profile) if model_ok else (fallback(ev, profile), "fallback")
        if not sugg:
            return {"answer": "None of the listings found fit your settings.", "suggestions": [],
                    "answer_source": "none", "trace": trace}
        answer = render(sugg)
        return {"answer": f"{note}\n\n{answer}" if note else answer, "suggestions": sugg,
                "answer_source": source, "trace": trace}

    for _ in range(MAX_STEPS):
        try:
            msg = llm.chat(messages, tools=TOOLS)
        except Exception:
            return finish("The assistant could not reach the language model."
                          + (" Here is what the search had already found:" if ev.listings else ""),
                          model_ok=False)
        if not isinstance(msg, dict):
            msg = {"role": "assistant", "content": ""}
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            return finish()
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            name = fn.get("name") if isinstance(fn, dict) else None
            raw = fn.get("arguments") if isinstance(fn, dict) else None
            entry: dict = {"tool": name or "?", "args": raw, "ok": False, "error": None, "listing_ids": []}
            try:
                if not name:
                    raise ToolArgError("malformed tool call: no function name")
                kwargs, notes = validate(name, parse_args(raw), profile, ev)
                entry["args"] = kwargs
                result = tools[name](**kwargs)
                if isinstance(result, dict) and "error" in result:
                    raise ToolArgError(result["error"])
                entry["ok"] = True
                entry["listing_ids"] = ([r["id"] for r in result] if isinstance(result, list)
                                        else [kwargs["listing_id"]])
                if notes:
                    entry["notes"] = notes
                    result = {"notes": notes, "results": result}
            except ToolArgError as e:
                entry["error"] = str(e)
                result = {"error": str(e)}
            except Exception as e:   # a tool itself failed: tell the model instead of crashing
                entry["error"] = f"tool failed: {type(e).__name__}"
                result = {"error": entry["error"]}
            trace.append(entry)
            messages.append({"role": "tool", "content": json.dumps(result, default=str)})
    return finish("Stopped after too many steps."
                  + (" Here is what was found so far:" if ev.listings else ""))
