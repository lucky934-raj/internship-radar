"""LLM extraction: raw listing text -> validated Listing.

The LLM is forced to return JSON matching EXTRACTION_SCHEMA. It only
copies the pay and duration text; normalize.py turns that into numbers,
and copied text that is not actually in the listing is thrown away (for pay, the
amount is checked by value, so a reworded amount still counts; see grounding.ground_pay).

Every other field is checked against the text too (grounding.py). A value that
cannot be grounded becomes "not stated", which eligibility treats as unknown,
so a validation failure can never exclude a listing.

eligible_branches markers:
  []                         branch eligibility not stated
  ["any branch"]             open to every branch
  ["any engineering branch"] engineering branches only (alongside any named ones)
  ["circuit branches"]       CS / IT / electronics / electrical (only when the text does not
                             list them, e.g. "circuit branches (ECE, EEE)" keeps just ECE, EEE)
  ["related field"]          'or a related field / or equivalent': a maybe
"""
from __future__ import annotations

import re
from typing import Any, Protocol

from . import grounding as g
from .models import Listing
from .normalize import parse_duration_months, parse_stipend

ANY_BRANCH, ANY_ENGINEERING, CIRCUIT, RELATED = ("any branch", "any engineering branch",
                                                 "circuit branches", "related field")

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


_squash = g.squash


_DEGREE_WORDS = re.compile(r"\b(b\.?\s?tech|b\.?\s?e|m\.?\s?tech|m\.?\s?e|ph\.?\s?d|bachelor'?s?|master'?s?|ms|m\.?s|"
                           r"mba|bca|mca|dual|degree|degrees|undergraduate|graduate|students?|program|in|of|or|and)\b",
                           re.I)


def _only_degree(b: str) -> bool:
    """True for 'B.E./B.Tech' or 'M.Tech or PhD', False for 'Bachelors in Computer Science'."""
    rest = re.sub(r"[^a-z ]", " ", _DEGREE_WORDS.sub(" ", b.lower()))
    return not rest.strip()


_BRANCH_WORDS = r"(?:branch|branches|discipline|disciplines|stream|streams)"
_ANY_TEXT = re.compile(r"\b(any|all)\s+" + _BRANCH_WORDS + r"\b", re.I)
_OF_ENGINEERING_AFTER = re.compile(r"\s+of\s+engineering\b", re.I)       # "any stream of engineering"
_EXCEPTION_AFTER = re.compile(r"^[^.;]{0,40}?\b(except|excluding|other than|apart from|but not)\b", re.I)
# Not folded into _ANY_TEXT: "any engineering branch" is a restriction, not "anyone".
_ANY_ENGINEERING_TEXT = re.compile(r"\b(any|all)\s+engineering\s+" + _BRANCH_WORDS + r"\b|"
                                   r"\b(any|all)\s+" + _BRANCH_WORDS + r"\s+of\s+engineering\b", re.I)
_CIRCUIT_TEXT = re.compile(r"\bcircuit(?:al)?\s+branch(es)?\b", re.I)
_PAREN_LIST = re.compile(r"^\s*\(([^()]{1,80})\)")
# Degrees that qualify "any branch" as engineering-only ("B.E./B.Tech students from any
# branch"). Bare "BE"/"ME" are left out: they are also the English words "be"/"me".
_ENG_DEGREE = re.compile(r"\b[BM]\.\s?E\.|(?i:\b[bm]\.?\s?tech\b)")
_OTHER_DEGREE = re.compile(r"\b(b\.?\s?sc|m\.?\s?sc|bca|mca|mba|b\.?\s?com|b\.?\s?des|m\.?\s?des|b\.?\s?arch|"
                           r"bachelor of (arts|science|design)|any degree)\b", re.I)
_RELATED_TEXT = re.compile(r"\bor\s+(a\s+|any\s+)?related\s+(technical\s+)?(field|fields|discipline|branch)"
                           r"|\bor\s+equivalent\b", re.I)
_REMOTE_TEXT = re.compile(r"\bremote\b|work from home|\bwfh\b", re.I)
_ONSITE_TEXT = re.compile(r"\bon-?site\b|\bin[- ]office\b|\bin office\b", re.I)
_REMOTE_CHOICE = re.compile(r"\b(on-?site|in[- ]office|hybrid)\s*(or|/)\s*(remote|work from home)\b|"
                            r"\b(remote|work from home)\s*(or|/)\s*(on-?site|in[- ]office|hybrid)\b", re.I)


def _as_list(value) -> list:
    """Small models sometimes return a string where the schema says array."""
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def _clean_branches(raw, text: str) -> list[str]:
    """Keep only branch requirements the listing really states.

    - "any/all branches" in the text -> ["any branch"]; named branches are then just preferences
    - degree names (B.Tech, M.Tech, PhD) and generic words ("Engineering") are not branches
    - a name the text never mentions, or mentions only incidentally ("build it with
      Python", a job title), means we cannot tell what the model read. It may have
      expanded an abbreviation ("ECE" -> "Electronics and Communication Engineering"),
      so dropping just that name could wrongly exclude a student. Nothing it said
      about branches is trusted then: the result is [] (not stated -> unknown).
    - "any/all branches ... except X" is not "anyone": [] (unknown)
    - scope markers come from the text itself: "any engineering branch" (also "any stream
      of engineering"), "circuit branches", "or a related field / or equivalent"
    """
    open_all = [m for m in _ANY_TEXT.finditer(text) if not _OF_ENGINEERING_AFTER.match(text[m.end():])]
    if open_all:
        if any(_EXCEPTION_AFTER.search(text[m.end():]) for m in open_all):
            return []
        if all(_engineering_degrees_only(text[g.clause_start(text, m.start()):m.start()]) for m in open_all):
            return [ANY_ENGINEERING]   # "B.E./B.Tech ... from any branch": any engineering branch
        return [ANY_BRANCH]
    shouting = g.is_shouting(text)
    out, untrusted = [], False
    for b in _as_list(raw):
        b = g.clean_str(b)
        if not b or _only_degree(b) or g.is_generic_branch(b):
            continue
        if g.ground_branch(b, text, shouting) == g.OK:
            out.append(b)
        else:
            untrusted = True
    if untrusted and out:
        return []
    if _ANY_ENGINEERING_TEXT.search(text):
        out.append(ANY_ENGINEERING)
    circuit = _CIRCUIT_TEXT.search(text)
    listed = _PAREN_LIST.match(text[circuit.end():]) if circuit else None
    if listed:
        # "circuit branches (ECE, EEE)": the listing defines the category; add exactly those
        out = [b for b in out if "circuit" not in b.lower()]
        have = {b.lower() for b in out}
        for name in re.split(r"\s*(?:,|/|\band\b|\bor\b)\s*", listed.group(1)):
            name = name.strip(" .")
            if name and name.lower() not in have:
                out.append(name)
                have.add(name.lower())
    elif circuit and not any("circuit" in b.lower() for b in out):
        out.append(CIRCUIT)
    if out and _RELATED_TEXT.search(text) and not any("related" in b.lower() for b in out):
        out.append(RELATED)
    return out


def _engineering_degrees_only(clause: str) -> bool:
    return bool(_ENG_DEGREE.search(clause)) and not _OTHER_DEGREE.search(clause)


def _check_remote(value, text: str):
    """The model's remote flag must agree with the text.

    Both remote and on-site mentioned: remote only if offered as a choice ("on-site or
    remote"); a sequence ("1 month onsite training, then remote") is mixed -> unknown.
    """
    says_remote, says_onsite = bool(_REMOTE_TEXT.search(text)), bool(_ONSITE_TEXT.search(text))
    if says_remote and says_onsite:
        return True if _REMOTE_CHOICE.search(text) else None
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
    stipend_text = g.clean_str(data.get("stipend_text"))
    duration_text = g.clean_str(data.get("duration_text"))
    # Guard against hallucination: the copied text must really appear in the listing,
    # as a whole unit ("5,000/month" is not found inside "50,000/month").
    # Pay is checked by value, so a reworded but correct amount is kept, a misquoted one
    # is replaced by the listing's own amount (if exactly one), and a bonus or CTC copied
    # as the stipend is not used. The stored text is always the listing's own wording.
    stipend_text = g.ground_pay(stipend_text, text, parse_stipend)
    if duration_text and not g.appears(duration_text, text):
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
        # The model answers full-time for most listings that never say so; only the text decides.
        part_time=g.part_time_from_text(text),
        location=g.clean_str(data.get("location")),
        eligible_branches=_clean_branches(data.get("eligible_branches"), text),
        # clean_str drops the "null"/"n/a" strings small models put in lists
        skills=sorted({g.clean_str(s).lower() for s in _as_list(data.get("skills"))
                       if isinstance(s, str) and g.clean_str(s)}),
        # Accept "15 March 2027" as well as ISO, but only a date the text gives after a
        # deadline cue; a missing year is never filled in.
        deadline=g.ground_deadline(data.get("deadline"), text),
        # Only the text decides open/closed: the model says "open" for most listings that never say so.
        is_open=g.open_status_from_text(text),
    )


def extract(text: str, source_url: str, llm: ChatJSON) -> Listing:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Listing:\n\"\"\"\n{text[:12000]}\n\"\"\""},
    ]
    data = llm.chat_json(messages, EXTRACTION_SCHEMA)
    return to_listing(data, source_url, text)
