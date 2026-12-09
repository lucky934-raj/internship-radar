"""Deterministic checks that an extracted value is supported by the listing text.

Every helper fails towards "not stated" (None or empty): a value that cannot be
grounded becomes "unknown" in eligibility, never a definite "no". Pure standard
library, so it is unit-tested without a model.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Optional

# --- small helpers ------------------------------------------------------------

_NULL_STRINGS = {"", "null", "none", "n/a", "na", "nil", "not stated", "not specified",
                 "not mentioned", "not disclosed", "unknown"}


def clean_str(value) -> Optional[str]:
    """None for missing values, including the string "null" small models sometimes emit."""
    if value is None:
        return None
    s = str(value).strip()
    return None if s.lower() in _NULL_STRINGS else s


def squash(s: str) -> str:
    return " ".join(s.lower().split())


def appears(phrase: str, text: str) -> bool:
    """Phrase occurs in text as a whole unit, ignoring case and spacing.

    Unlike a plain substring test, '50,000/month' is not found inside '1,50,000/month'
    (Indian digit grouping): a number may not continue across a ',' or '.' separator.
    """
    p = squash(phrase)
    if not p:
        return False
    rx = r"(?<![a-z0-9])(?<![0-9][,.])" + re.escape(p) + r"(?![a-z0-9])(?![,.][0-9])"
    return re.search(rx, squash(text)) is not None


# Split after . ; ! ? or a newline, but not inside degree abbreviations like "B.E." / "B.Tech."
_CLAUSE_END = re.compile(r"[.;!?](?=\s)|\n")
_ABBREV_END = re.compile(r"(?i)(?:\b[bm]\.?\s?(?:tech|e|sc|s|a|des|com)|\bph\.?\s?d|\be\.?g|\bi\.?e|\bvs|\betc)\.$")


def clause_start(text: str, pos: int) -> int:
    """Start index of the clause containing position `pos`."""
    start = 0
    for m in _CLAUSE_END.finditer(text):
        if m.end() > pos:
            break
        if text[m.start()] == "." and _ABBREV_END.search(text[start:m.end()]):
            continue
        if text[m.start()] == "\n" and text[start:m.start()].rstrip().endswith(":"):
            continue  # "Last date to apply:\n15 January 2027" is one clause
        start = m.end()
    while start < pos and text[start].isspace():
        start += 1
    return start


def is_shouting(text: str) -> bool:
    """Mostly upper-case text, where letter case says nothing about acronyms."""
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 20 and sum(c.isupper() for c in letters) / len(letters) > 0.6


# --- branches -----------------------------------------------------------------

# Words that are not a branch on their own ("Engineering" in a job title).
_GENERIC = {"engineering", "science", "sciences", "technology", "stem", "any", "all", "branch",
            "branches", "discipline", "disciplines", "stream", "streams", "field", "fields"}
# Branch codes that are also ordinary words or too short to trust without context.
_SHORT_CODES = {"cs", "it", "ee", "me", "ce", "cse", "ece", "eee", "ise", "ice", "che", "mech", "ai", "ds"}

# Cues that what follows (in the same clause) is an eligibility requirement. Common
# nouns only count in their requirement form ("students in/from", not "Students will").
_ELIGIBILITY_CUE = re.compile(
    r"(?i)\b(open\s+to|eligib\w*|(?:students?|candidates?|graduates?)\s+(?:in|from|of|studying|with)|"
    r"degrees?|bachelor'?s?|masters?|b\.?\s?tech|b\.?\s?e\b|m\.?\s?tech|m\.?\s?e\b|b\.?\s?sc|m\.?\s?sc|"
    r"ph\.?\s?d|background\s+in|major(?:ing)?\s+in|education|branch(?:es)?|streams?|disciplines?|"
    r"department\s+of|enrolled|qualifications?|requirements?)\b")
# "CS/IT branches", "CSE, ECE and EEE students", "Civil Engineering graduates".
# The word class excludes '&' (a separator), so the repetition cannot backtrack exponentially.
_BRANCH_WORD_AFTER = re.compile(
    r"(?i)^(?:\s*(?:/|,|&|\band\b|\bor\b)\s*[A-Za-z][\w.]*)*\s*[()]?\s*"
    r"(?:branch(?:es)?|students?|graduates?|majors?|streams?|disciplines?|engineering)\b")

OK, ABSENT, REJECTED = "ok", "absent", "rejected"


def _phrase_regex(tokens: list[str]) -> re.Pattern:
    sep = r"(?:\s*(?:&|\band\b|-|/)\s*|\s+)"
    return re.compile(r"(?<![A-Za-z0-9])" + sep.join(re.escape(t) for t in tokens) + r"(?![A-Za-z0-9])",
                      re.IGNORECASE)


def is_generic_branch(name: str) -> bool:
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", name) if t.lower() not in ("and", "or")]
    return not tokens or all(t in _GENERIC for t in tokens)


def ground_branch(name: str, text: str, shouting: Optional[bool] = None) -> str:
    """Is this branch name really stated as an eligibility requirement?

    ABSENT    the name does not occur in the text at all (invented by the model)
    REJECTED  it occurs, but only incidentally ('build it with Python', a job title)
    OK        it occurs as a whole word, in an eligibility context, and short codes
              (IT, CS, ECE ...) are upper-case unless the whole listing is upper-case
    """
    tokens = [t for t in re.findall(r"[A-Za-z0-9]+", name) if t.lower() != "and"]
    if not tokens:
        return ABSENT
    short = len(tokens) == 1 and (len(tokens[0]) <= 3 or tokens[0].lower() in _SHORT_CODES)
    shouting = is_shouting(text) if shouting is None else shouting
    matches = list(_phrase_regex(tokens).finditer(text))
    if not matches:
        return ABSENT
    for m in matches:
        if short and not shouting and not m.group(0).isupper():
            continue  # "it" / "Cs" in ordinary prose
        before = text[clause_start(text, m.start()):m.start()]
        if _ELIGIBILITY_CUE.search(before) or _BRANCH_WORD_AFTER.match(text[m.end():]):
            return OK
    return REJECTED


# --- deadline -----------------------------------------------------------------

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE_PATTERNS = [
    ("iso", re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")),   # also "2027-01-15T23:59"
    ("dmy", re.compile(r"(?i)\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON + r",?\s+(\d{4})\b")),
    ("mdy", re.compile(r"(?i)\b" + _MON + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b")),
    ("num", re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")),
]
_DEADLINE_CUE = re.compile(
    r"(?i)\b(apply\s+(?:by|before)|deadline|last\s+date|applications?\s+(?:close|closes|closing|due)|"
    r"closes?\s+on|due\s+(?:by|on)|submit\s+(?:by|before)|until)\b")


def _make_date(y: int, m: int, d: int) -> Optional[date]:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def find_dates(text: str) -> list[tuple[date, int, int]]:
    """Every full date (with an explicit 4-digit year) in the text, with its span.

    Dates without a year are never completed. Numeric dates are kept only when
    day and month cannot be swapped (13/01/2027 yes, 05/01/2027 no).
    """
    found = []
    for kind, rx in _DATE_PATTERNS:
        for m in rx.finditer(text):
            g = m.groups()
            if kind == "iso":
                d = _make_date(int(g[0]), int(g[1]), int(g[2]))
            elif kind == "dmy":
                d = _make_date(int(g[2]), _MONTHS[g[1][:3].lower()], int(g[0]))
            elif kind == "mdy":
                d = _make_date(int(g[2]), _MONTHS[g[0][:3].lower()], int(g[1]))
            else:
                a, b, y = int(g[0]), int(g[1]), int(g[2])
                if a == b:
                    d = _make_date(y, a, a)
                elif a > 12 >= b:
                    d = _make_date(y, b, a)        # day/month
                elif b > 12 >= a:
                    d = _make_date(y, a, b)        # month/day
                else:
                    d = None                       # ambiguous: do not guess
            if d:
                found.append((d, m.start(), m.end()))
    return found


def parse_date_value(value) -> Optional[date]:
    """The model's deadline value as a date: ISO or a written date with a year."""
    s = clean_str(value)
    if not s:
        return None
    dates = {d for d, _, _ in find_dates(s)}
    return dates.pop() if len(dates) == 1 else None


def ground_deadline(value, text: str) -> Optional[date]:
    """Keep the model's deadline only if that date is written in the text after a
    deadline cue ('Apply by', 'Applications close on', ...) in the same clause, and
    it is the only such date ('Last date: 15 Jan 2027 (extended from 30 Nov 2026)'
    has two, and picking the wrong one would close an open listing)."""
    d = parse_date_value(value)
    if d is None:
        return None
    cued = {found for found, start, _ in find_dates(text)
            if _DEADLINE_CUE.search(text[clause_start(text, start):start])}
    return d if cued == {d} else None


# --- part-time and open status -----------------------------------------------

_PART = re.compile(r"(?i)\bpart[\s-]?time\b")
_FULL = re.compile(r"(?i)\bfull[\s-]?time\b")
# "full-time M.Tech or MS program": describes the degree, not the internship
_DEGREE_AFTER = re.compile(
    r"(?i)^\s+(?:[A-Za-z.]+\s+){0,3}?(?:programs?|programmes?|degrees?|courses?|students?|"
    r"b\.?\s?tech|m\.?\s?tech|b\.?\s?e\b|m\.?\s?e\b|m\.?\s?s\b|mba|ph\.?\s?d|bachelor|master)")


_NEGATED = re.compile(r"(?i)\bnot\s+(?:an?\s+)?$")


def _mentions(rx: re.Pattern, text: str) -> bool:
    """A real statement of the work mode: not about a degree, not negated ('not a part-time role')."""
    return any(not _DEGREE_AFTER.match(text[m.end():]) and not _NEGATED.search(text[max(0, m.start() - 12):m.start()])
               for m in rx.finditer(text))


def part_time_from_text(text: str) -> Optional[bool]:
    """True for part-time, False for full-time, None if not stated or both offered."""
    part, full = _mentions(_PART, text), _mentions(_FULL, text)
    if part and not full:
        return True
    if full and not part:
        return False
    return None


CLOSED_TEXT = re.compile(r"(?i)no longer accepting|applications? (are|is) closed|position (has been )?filled|"
                         r"not accepting applications")
_OPEN_TEXT = re.compile(r"(?i)\bapplications?\s+(?:are\s+)?(?:now\s+)?open\b|\b(?:now|currently)\s+accepting\s+"
                        r"applications\b|\b(?:now|currently)\s+hiring\b|\bhiring\s+now\b")


def open_status_from_text(text: str) -> Optional[bool]:
    """False if the text says applications are closed, True if it says they are open, else None."""
    if CLOSED_TEXT.search(text):
        return False
    if _OPEN_TEXT.search(text):
        return True
    return None


# --- stipend fallback ---------------------------------------------------------
# Used only when the model's copied pay text is not in the listing: the amount is
# then looked up in the text itself. One unambiguous amount or nothing.

_AMOUNT = r"\d[\d,]{0,11}(?:\.\d{1,2})?\s*(?:lakhs?|lacs?|lpa|k|l)?\b"   # bounded: no float overflow
_MONEY = re.compile(
    r"(?:₹|\brs\b\.?|\binr\b)\s*" + _AMOUNT +
    r"(?:\s*(?:-|–|—|\bto\b)\s*(?:₹|\brs\b\.?|\binr\b)?\s*" + _AMOUNT + r")?"
    r"(?:\s*(?:/\s*(?:month|mo|year|yr|annum)\b|per\s+(?:month|year|annum)\b|a\s+month\b|monthly\b|p\.?a\b\.?))?",
    re.I)
_PAY_CUE = re.compile(r"(?i)\b(stipend|salary|pay|paid|compensation|remuneration)\b")
_NOT_STIPEND = re.compile(r"(?i)\b(bonus|ctc|ppo|pre-?placement|reimburse\w*|allowance|relocation|fees?|"
                          r"deposit|incentives?)\b")
# Sentence ends; "Rs." is an abbreviation, not the end of a sentence.
_SENTENCE_END = re.compile(r"(?<![Rr][Ss])(?<!RS)[.;!?](?=\s)|\n")


def _sentence_around(text: str, start: int, end: int) -> str:
    a = 0
    for m in _SENTENCE_END.finditer(text, 0, start):
        a = m.end()
    m = _SENTENCE_END.search(text, end)
    return text[a:m.start() if m else len(text)]


def stipend_from_text(text: str, parse) -> Optional[str]:
    """The listing's own pay text, if exactly one monthly-convertible amount is stated.

    `parse` is normalize.parse_stipend. Amounts in a sentence about a bonus, CTC/PPO,
    fees or allowances are ignored; amounts in a sentence that says stipend/salary/pay
    are preferred. Two different amounts, no period, or amounts in words -> None.
    """
    found = []
    for m in _MONEY.finditer(text):
        p = parse(m.group(0))
        if not p or p["monthly_min"] is None:
            continue
        sentence = _sentence_around(text, m.start(), m.end())
        if _NOT_STIPEND.search(sentence):
            continue
        found.append((m.group(0).strip(), (p["monthly_min"], p["monthly_max"]), bool(_PAY_CUE.search(sentence))))
    pool = [f for f in found if f[2]] or found
    return pool[0][0] if len({f[1] for f in pool}) == 1 else None
