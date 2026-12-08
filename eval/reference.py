"""Reference branch semantics used by the evaluation.

Gold labels describe branch eligibility in the approved representation:

    {"policy": "unrestricted" | "restricted" | "not_stated",
     "categories": ["engineering" | "circuit", ...],   # restricted only
     "branches": ["computer science", ...],            # restricted only, canonical names
     "related_ok": bool,                               # "or a related field"
     "preferred": [...]}                               # never affects eligibility

This module is deliberately independent of app/eligibility.py, so the gold
decisions do not share bugs with the code being measured. It also converts the
legacy representation (a flat `eligible_branches` list with "any branch" /
"related field" markers) so the current extractor can be scored on the same
scale.
"""
from __future__ import annotations

import re
from typing import Any, Optional

UNRESTRICTED, RESTRICTED, NOT_STATED = "unrestricted", "restricted", "not_stated"
POLICIES = (UNRESTRICTED, RESTRICTED, NOT_STATED)
CATEGORIES = ("engineering", "circuit")
YES, NO, UNKNOWN = "yes", "no", "unknown"

# Canonical branch names and the ways listings and students write them.
_SYNONYMS = {
    "computer science": ["cs", "cse", "computer science", "computer science and engineering",
                         "computer engineering", "computer science engineering", "software engineering"],
    "information technology": ["it", "information technology"],
    "electronics": ["ece", "electronics", "electronics and communication",
                    "electronics and communication engineering", "electronics engineering"],
    "electrical": ["ee", "eee", "electrical", "electrical engineering",
                   "electrical and electronics", "electrical and electronics engineering"],
    "mechanical": ["me", "mech", "mechanical", "mechanical engineering"],
    "civil": ["ce", "civil", "civil engineering"],
    "chemical": ["che", "chemical", "chemical engineering"],
}
_ALIAS = {alias: canon for canon, aliases in _SYNONYMS.items() for alias in aliases}

# Category membership. A student branch outside KNOWN is "unrecognised": we
# never claim it is inside or outside a category.
ENGINEERING = {"computer science", "information technology", "electronics", "electrical",
               "mechanical", "civil", "chemical"}
CIRCUIT = {"computer science", "information technology", "electronics", "electrical"}
NON_ENGINEERING = {"mathematics", "physics", "statistics", "economics", "design", "chemistry",
                   "biology", "commerce"}
KNOWN = ENGINEERING | NON_ENGINEERING
_CATEGORY_MEMBERS = {"engineering": ENGINEERING, "circuit": CIRCUIT}


_ALIASES_LONGEST_FIRST = sorted(_ALIAS, key=len, reverse=True)


def _norm(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", name.lower().replace("&", " and ")).split())


def canon(name: str) -> str:
    """Canonical branch name. 'Bachelors in Computer Science' -> 'computer science'.

    Exact alias first, then the longest alias that appears as whole words inside
    the phrase ('biochemical' does not contain the word 'chemical'). Anything
    else is returned normalised, unchanged in meaning.
    """
    n = _norm(name)
    if n in _ALIAS:
        return _ALIAS[n]
    padded = f" {n} "
    for alias in _ALIASES_LONGEST_FIRST:
        if f" {alias} " in padded:
            return _ALIAS[alias]
    return n


def split_items(items) -> list[str]:
    """'CS/IT' -> ['CS', 'IT']; blanks dropped."""
    out = []
    for item in items or []:
        out.extend(p.strip() for p in re.split(r"[/,;]", item or "") if p.strip())
    return out


def make_repr(policy: str, categories=(), branches=(), related_ok: bool = False, preferred=()) -> dict:
    if policy not in POLICIES:
        raise ValueError(f"branch policy must be one of {POLICIES}, got {policy!r}")
    bad = set(categories) - set(CATEGORIES)
    if bad:
        raise ValueError(f"unknown branch categories {sorted(bad)}")
    if policy != RESTRICTED and (categories or branches or related_ok):
        raise ValueError(f"policy {policy!r} cannot carry categories/branches/related_ok")
    if policy == RESTRICTED and not (categories or branches):
        raise ValueError("a restricted policy needs at least one category or branch")
    return {"policy": policy, "categories": sorted(set(categories)),
            "branches": sorted({canon(b) for b in branches}), "related_ok": bool(related_ok),
            "preferred": sorted({canon(b) for b in preferred})}


def gold_repr(gold_branch: dict) -> dict:
    """Validate a gold `branch` label and return its normalised form."""
    return make_repr(gold_branch["policy"], gold_branch.get("categories", []),
                     gold_branch.get("branches", []), gold_branch.get("related_ok", False),
                     gold_branch.get("preferred", []))


# --- legacy representation (what app/extract.py on main produces) -------------

_GENERIC = {"engineering", "stem", "science", "technology"}


def _is_engineering_marker(b: str) -> bool:
    return bool(re.match(r"(any|all)\s+(engineering\b|\w+\s+of\s+engineering\b)", b))


def _is_circuit(b: str) -> bool:
    return bool(re.search(r"\bcircuit(al)?\b", b))


def legacy_repr(eligible_branches: list[str]) -> dict:
    """Read the flat `eligible_branches` list stored in the database.

    Markers: 'any/all branch(es)/discipline(s)' -> unrestricted;
    'any engineering branch' -> engineering category; 'circuit(al) branch(es)' ->
    circuit category; 'related'/'equivalent' -> a maybe. Bare generic words
    ('Engineering', 'STEM') say nothing about a branch and are ignored.
    main never stores the engineering marker (it rewrites it to 'any branch'),
    so main's outputs are read as main means them, except that main also gave
    'engineering'/'stem' an open-to-all meaning, which is scored here as not stated.
    """
    items = [b.lower() for b in split_items(eligible_branches) if b.lower() not in _GENERIC]
    if not items:
        return make_repr(NOT_STATED)
    if any(b in ("any", "all") or (b.startswith(("any ", "all ")) and not _is_engineering_marker(b))
           for b in items):
        return make_repr(UNRESTRICTED)
    eng = any(_is_engineering_marker(b) for b in items)
    items = [b for b in items if not _is_engineering_marker(b)]
    related, rest = False, []
    for b in items:
        if "related" in b or "equivalent" in b:
            related = True
            # "computer science or related field" still names computer science
            b = re.split(r"\s*\b(?:or|and)?\s*(?:a |any )?(?:related|equivalent)\b", b)[0].strip()
        if b:
            rest.append(b)
    cats = (["circuit"] if any(_is_circuit(b) for b in rest) else []) + (["engineering"] if eng else [])
    branches = [b for b in rest if not _is_circuit(b)]
    if not (cats or branches):
        # only a "related field" marker survived: eligibility treats that as unknown
        return make_repr(NOT_STATED)
    return make_repr(RESTRICTED, cats, branches, related)


def listing_repr(listing: Any) -> dict:
    """Branch representation of a predicted Listing (from its eligible_branches list)."""
    return legacy_repr(listing.eligible_branches)


# --- field views used by the field-level metrics -----------------------------

def policy_field(r: dict) -> Optional[str]:
    """Field value for 'branch_policy': None when not stated."""
    return None if r["policy"] == NOT_STATED else r["policy"]


def scope_field(r: dict) -> Optional[str]:
    """Field value for 'branch_scope': the restriction itself, None if not restricted."""
    if r["policy"] != RESTRICTED:
        return None
    parts = [f"cat={','.join(r['categories'])}" if r["categories"] else "",
             f"br={','.join(r['branches'])}" if r["branches"] else "",
             "related" if r["related_ok"] else ""]
    return " ".join(p for p in parts if p)


# --- reference decision -------------------------------------------------------

def branch_decision(r: dict, student_branch: str) -> str:
    """Approved rules:
    unrestricted -> yes; not_stated -> unknown;
    restricted   -> yes if the student matches a named branch or a listed category;
                    else unknown if 'related field' is allowed;
                    else unknown if the student's branch is unrecognised (not in KNOWN);
                    else no.
    """
    if r["policy"] == UNRESTRICTED:
        return YES
    if r["policy"] == NOT_STATED:
        return UNKNOWN
    mine = canon(student_branch)
    if mine in r["branches"]:
        return YES
    if any(mine in _CATEGORY_MEMBERS[c] for c in r["categories"]):
        return YES
    if r["related_ok"]:
        return UNKNOWN
    if mine not in KNOWN:
        return UNKNOWN
    return NO
