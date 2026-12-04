import pytest

from app.normalize import parse_duration_months, parse_stipend


@pytest.mark.parametrize("text, lo, hi, period", [
    ("₹50,000/month", 50000, 50000, "month"),
    ("₹25K - ₹75K INR / monthly", 25000, 75000, "month"),
    ("INR 25 - 40k per month", 25000, 40000, "month"),
    ("Rs. 15,000 per month", 15000, 15000, "month"),
    ("₹80,000 - 1,00,000 /month", 80000, 100000, "month"),
])
def test_monthly_pay(text, lo, hi, period):
    p = parse_stipend(text)
    assert (p["monthly_min"], p["monthly_max"], p["period"]) == (lo, hi, period)


def test_yearly_pay_converted_to_monthly():
    p = parse_stipend("₹4.8L – ₹6L per year")
    assert p["period"] == "year"
    assert (p["monthly_min"], p["monthly_max"]) == (40000, 50000)


def test_lakh_without_period_assumed_yearly():
    p = parse_stipend("₹6L")
    assert p["period"] == "year" and p["monthly_min"] == 50000


def test_unknown_period_gives_no_monthly_value():
    p = parse_stipend("$6,000 - $10,000")
    assert p["period"] == "unknown" and p["monthly_min"] is None


def test_lump_sum():
    p = parse_stipend("₹12,000 lump sum")
    assert p["period"] == "total" and p["monthly_min"] is None


@pytest.mark.parametrize("text", [None, "", "Not disclosed", "Competitive", "3 months"])
def test_no_pay(text):
    assert parse_stipend(text) is None


def test_words_containing_rs_do_not_break_parsing():
    assert parse_stipend("₹30,000 per month for hours worked")["monthly_min"] == 30000


@pytest.mark.parametrize("text, expected", [
    ("6 months", (6, 6)),
    ("3-6 months", (3, 6)),
    ("3–6 months, with extension", (3, 6)),
    ("4 to 6+ months", (4, 6)),
    ("6+ months", (6, 6)),
    ("10–12 weeks", (2.3, 2.8)),
    ("up to 3 months", (0, 3)),
    ("Maximum of 3 months", (0, 3)),
    ("Minimum 2 months, up to 6 months", (2, 6)),
    ("2 months (up to 6 months)", (2, 6)),
])
def test_duration(text, expected):
    assert parse_duration_months(text) == expected


@pytest.mark.parametrize("text", [None, "", "flexible", "full-time"])
def test_no_duration(text):
    assert parse_duration_months(text) is None
