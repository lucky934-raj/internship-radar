"""LLM extraction: raw listing text -> validated Listing.

The LLM is forced to return JSON matching EXTRACTION_SCHEMA. It only
copies the pay and duration text; normalize.py turns that into numbers,
and copied text that is not actually in the listing is thrown away.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Optional, Protocol

from .models import Listing
from .normalize import parse_duration_months, parse_stipend

EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "company": {"type": "string"},
        "title": {"type": "string"},
        "stipend_text": {"type": ["string", "null"], "description": "Pay exactly as written, with its period"},
        "duration_text": {"type": ["string", "null"], "description": "Duration exactly as written"},
        "remote": {"type": ["boolean", "null"]},
        "part_time": {"type": ["boolean", "null"]},
        "location": {"type": ["string", "null"]},
        "eligible_branches": {"type": "array", "items": {"type": "string"},
                              "description": "Degrees/branches allowed; empty if not restricted"},
        "skills": {"type": "array", "items": {"type": "string"}},
        "deadline": {"type": ["string", "null"], "description": "YYYY-MM-DD or null"},
        "is_open": {"type": ["boolean", "null"], "description": "false only if the text says applications are closed"},
    },
    "required": ["company", "title", "stipend_text", "duration_text", "remote", "part_time",
                 "location", "eligible_branches", "skills", "deadline", "is_open"],
}

SYSTEM_PROMPT = (
    "You extract facts from internship listings. Copy pay and duration exactly as written. "
    "Use null when the listing does not say. Never guess a stipend, duration or deadline. "
    "company is the hiring company's name only (not a funding batch like 'YC W21'). "
    "eligible_branches lists only fields of study the listing requires (e.g. 'Computer Science'), "
    "copied as written; degree levels like B.Tech or PhD are not branches; leave it empty if no field "
    "is required. skills are short lowercase tool or topic names."
)


class ChatJSON(Protocol):
    def chat_json(self, messages: list[dict], schema: dict) -> dict: ...


def _squash(s: str) -> str:
    return " ".join(s.lower().split())


def _parse_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


_DEGREE_WORDS = re.compile(r"\b(b\.?\s?tech|b\.?\s?e|m\.?\s?tech|m\.?\s?e|ph\.?\s?d|bachelor'?s?|master'?s?|ms|m\.?s|"
                           r"mba|bca|mca|dual|degree|degrees|undergraduate|graduate|students?|program|in|of|or|and)\b",
                           re.I)


def _only_degree(b: str) -> bool:
    """True for 'B.E./B.Tech' or 'M.Tech or PhD', False for 'Bachelors in Computer Science'."""
    rest = re.sub(r"[^a-z ]", " ", _DEGREE_WORDS.sub(" ", b.lower()))
    return not rest.strip()


_OPEN_TEXT = re.compile(r"\b(any|all)\s+(engineering\s+)?(branch|branches|discipline|disciplines|stream|streams)\b", re.I)
_RELATED_TEXT = re.compile(r"\bor\s+(a\s+|any\s+)?related\s+(technical\s+)?(field|fields|discipline|branch)", re.I)
_REMOTE_TEXT = re.compile(r"\bremote\b|work from home|\bwfh\b", re.I)
_ONSITE_TEXT = re.compile(r"\bon-?site\b|\bin[- ]office\b|\bin office\b", re.I)
_CLOSED_TEXT = re.compile(r"no longer accepting|applications? (are|is) closed|position (has been )?filled|"
                          r"not accepting applications", re.I)


def _clean_branches(raw: list, text: str) -> list[str]:
    """Keep only branch requirements the listing really states.

    - degree names (B.Tech, M.Tech, PhD) are not branches, so they are dropped
    - an item that doesn't appear in the text was invented by the model, so it is dropped
    - "any branch" / "or a related field" in the text are added back if the model missed them
    """
    haystack = _squash(text)
    out = []
    for b in raw or []:
        b = (b or "").strip()
        if not b or _only_degree(b) or _squash(b) not in haystack:
            continue
        out.append(b)
    if _OPEN_TEXT.search(text):
        return ["any branch"]
    if out and _RELATED_TEXT.search(text) and not any("related" in b.lower() for b in out):
        out.append("related field")
    return out


def _check_remote(value, text: str):
    """The model's remote flag must agree with the text."""
    says_remote, says_onsite = bool(_REMOTE_TEXT.search(text)), bool(_ONSITE_TEXT.search(text))
    if says_remote:
        return True
    if says_onsite:
        return False
    return None if value is True else value


def _sentence_with(phrase: str, text: str) -> str:
    """The whole sentence around a copied phrase, so 'Minimum 2 months' also sees ', up to 6 months'."""
    for sent in re.split(r"(?<=[.;\n])\s+", text):
        if _squash(phrase) in _squash(sent):
            return sent
    return phrase


def to_listing(data: dict, source_url: str, text: str) -> Listing:
    """Validate the LLM's JSON and turn it into a Listing."""
    # The model copies pay/duration text; our own parsers turn it into numbers,
    # so the model never does arithmetic (a common source of errors).
    stipend_text = data.get("stipend_text")
    duration_text = data.get("duration_text")
    # Guard against hallucination: the copied text must really appear in the listing.
    haystack = _squash(text)
    if stipend_text and _squash(stipend_text) not in haystack:
        stipend_text = None
    if duration_text and _squash(duration_text) not in haystack:
        duration_text = None
    pay = parse_stipend(stipend_text)
    dur = parse_duration_months(_sentence_with(duration_text, text) if duration_text else None)
    company = (data.get("company") or "").strip()
    if not company or re.fullmatch(r"(yc\s*)?[wsfx]\d{2}", company, re.I):
        # The model picked the funding batch; fall back to the text before "(" or " - ".
        company = re.split(r"\s*\(|\s[-–]\s|,", text.strip(), maxsplit=1)[0].strip() or "Unknown"
    return Listing(
        company=company[:80],
        title=(data.get("title") or "").strip() or "Intern",
        source_url=source_url,
        description=text,
        stipend_min=pay["monthly_min"] if pay else None,
        stipend_max=pay["monthly_max"] if pay else None,
        duration_min=dur[0] if dur else None,
        duration_max=dur[1] if dur else None,
        remote=_check_remote(data.get("remote"), text),
        part_time=data.get("part_time"),
        location=data.get("location"),
        eligible_branches=_clean_branches(data.get("eligible_branches"), text),
        skills=sorted({s.strip().lower() for s in data.get("skills") or [] if s and s.strip()}),
        deadline=_parse_date(data.get("deadline")),
        # Only the text decides "closed": small models mark open listings closed too often.
        is_open=False if _CLOSED_TEXT.search(text) else (True if data.get("is_open") is True else None),
    )


def extract(text: str, source_url: str, llm: ChatJSON) -> Listing:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Listing:\n\"\"\"\n{text[:12000]}\n\"\"\""},
    ]
    data = llm.chat_json(messages, EXTRACTION_SCHEMA)
    return to_listing(data, source_url, text)
