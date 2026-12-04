"""Turn messy listing text into numbers.

Listings write pay and duration in many ways:
  "₹50,000/month", "₹25K - ₹75K INR / monthly", "₹4.8L – ₹6L per year",
  "3-6 months", "10–12 weeks", "up to 3 months".
These helpers are deterministic, so the LLM output can be checked
against them and they can be unit-tested.
"""
from __future__ import annotations

import re
from typing import Optional

_DASHES = "–—‒-"
_NUM = r"(\d+(?:[.,]\d+)*)\s*(k|l|lakh|lac|lpa|cr)?"


def _to_number(num: str, unit: Optional[str]) -> float:
    value = float(num.replace(",", ""))
    unit = (unit or "").lower()
    if unit == "k":
        value *= 1_000
    elif unit in ("l", "lakh", "lac", "lpa"):
        value *= 100_000
    elif unit == "cr":
        value *= 10_000_000
    return value


def _period(text: str) -> str:
    t = text.lower()
    if re.search(r"/\s*(yr|year|annum)|per\s*(year|annum)|\blpa\b|annual|p\.a\.", t):
        return "year"
    if re.search(r"/\s*(mo|month)|per\s*month|monthly|a month|/m\b|pm\b", t):
        return "month"
    if re.search(r"lump\s*sum|total|one[- ]time", t):
        return "total"
    return "unknown"


def parse_stipend(text: Optional[str]) -> Optional[dict]:
    """Return {"min": int, "max": int, "period": str, "monthly_min": int|None,
    "monthly_max": int|None} or None if no amount is found.

    monthly_* is None when the period is unknown or a lump sum.
    """
    if not text:
        return None
    t = re.sub(r"₹|\binr\b|\brs\.?", " ", text.lower())
    for d in _DASHES:
        t = t.replace(d, "-")
    nums = re.findall(_NUM, t)
    nums = [(n, u) for n, u in nums if n.replace(",", "").replace(".", "").isdigit()]
    if not nums:
        return None
    values = [_to_number(n, u) for n, u in nums[:2]]
    # "₹25K - 75K": second number inherits the first unit if it has none
    # ...and "25 - 40k": the first number inherits the second's unit.
    if len(nums) >= 2 and nums[0][1] and not nums[1][1]:
        values[1] = _to_number(nums[1][0], nums[0][1])
    elif len(nums) >= 2 and nums[1][1] and not nums[0][1] and values[0] < 1000:
        values[0] = _to_number(nums[0][0], nums[1][1])
    lo, hi = min(values), max(values)
    if hi < 500:  # a stray small number ("3 months") is not pay
        return None
    period = _period(text)
    if any(u in ("l", "lakh", "lac", "lpa") for _, u in nums) and period == "unknown" and hi >= 300_000:
        period = "year"  # ₹4.8L-6L with no period is almost always annual
    monthly_lo = monthly_hi = None
    if period == "month":
        monthly_lo, monthly_hi = lo, hi
    elif period == "year":
        monthly_lo, monthly_hi = lo / 12, hi / 12
    return {
        "min": int(lo),
        "max": int(hi),
        "period": period,
        "monthly_min": int(round(monthly_lo)) if monthly_lo is not None else None,
        "monthly_max": int(round(monthly_hi)) if monthly_hi is not None else None,
    }


_UPTO = re.compile(r"(up\s*-\s*|upto\s*|max(imum)?(\s*of)?\s*|at\s*most\s*)$")
_DUR = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-\s*(\d+(?:\.\d+)?))?\s*\+?\s*(months?|mos?|weeks?|wks?)\b")


def parse_duration_months(text: Optional[str]) -> Optional[tuple[float, float]]:
    """"3-6 months" -> (3, 6); "10–12 weeks" -> (2.3, 2.8); "6+ months" -> (6, 6);
    "up to 3 months" -> (0, 3); "minimum 2 months, up to 6 months" -> (2, 6)."""
    if not text:
        return None
    t = text.lower()
    for d in _DASHES:
        t = t.replace(d, "-")
    t = t.replace(" to ", "-")
    found = list(_DUR.finditer(t))
    if not found:
        return None

    def months(m, g):
        v = float(m.group(g))
        return v / 4.345 if m.group(3).startswith("w") else v

    m = found[0]
    lo = months(m, 1)
    hi = months(m, 2) if m.group(2) else lo
    if not m.group(2) and _UPTO.search(t[:m.start()]):
        lo = 0.0
    elif not m.group(2) and len(found) > 1 and _UPTO.search(t[:found[1].start()]):
        hi = months(found[1], 1)  # "2 months, up to 6 months"
    return (round(lo, 1), round(hi, 1))
