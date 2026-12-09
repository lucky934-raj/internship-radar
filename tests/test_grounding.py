from datetime import date

import pytest

from app import grounding as g
from app.normalize import parse_stipend


@pytest.mark.parametrize("value, expected", [
    (None, None), ("null", None), (" NULL ", None), ("N/A", None), ("not stated", None), ("Rs 5k", "Rs 5k"),
])
def test_clean_str(value, expected):
    assert g.clean_str(value) == expected


def test_appears_is_whole_unit_not_substring():
    text = "Stipend: Rs. 1,50,000/month. 6 months. Rs. 2.5 lakh bonus."
    assert g.appears("Rs. 1,50,000/month", text) and g.appears("rs.  1,50,000/MONTH", text)
    assert not g.appears("50,000/month", text)         # a substring of 1,50,000/month
    assert not g.appears("5 lakh", text)               # a substring of 2.5 lakh
    assert g.appears("6 months", text) and g.appears("2.5 lakh", text)


def test_clause_start_does_not_split_degree_abbreviations():
    text = "Remote. Open to B.E. students in CS. Build it."
    assert text[g.clause_start(text, text.index("CS")):].startswith("Open to B.E. students")
    assert text[g.clause_start(text, text.index("Build")):].startswith("Build")


def test_is_shouting():
    assert g.is_shouting("OPEN TO ECE AND EEE STUDENTS ONLY. BUILD IT WITH C.")
    assert not g.is_shouting("Open to CS/IT branches only. Build it with Java.")


@pytest.mark.parametrize("name, text, expected", [
    # incidental short codes are rejected
    ("IT", "You will clean raw data and build it into dashboards.", g.REJECTED),
    ("IT", "Sapphire is an IT services company. Open to B.Tech students.", g.REJECTED),
    ("IT", "YOU WILL BUILD IT WITH C AND AN RTOS. OPEN TO ECE STUDENTS.", g.REJECTED),
    ("ME", "Contact me for details. Open to all students.", g.REJECTED),
    ("CS", "Strong CS fundamentals required.", g.REJECTED),
    ("Engineering", "Site Engineering Intern. Mumbai.", g.REJECTED),
    ("Machine Learning", "Machine Learning Intern. Build models.", g.REJECTED),
    # never mentioned at all
    ("CS", "Read the docs and ship features.", g.ABSENT),
    ("Computer Science", "Weekday - Software Engineer Intern. Remote.", g.ABSENT),
    # legitimate eligibility statements are kept
    ("CS", "Open to CS/IT branches only.", g.OK),
    ("IT", "Open to CS/IT branches only.", g.OK),
    ("CS/IT", "Open to CS/IT branches only.", g.OK),
    ("IT", "OPEN TO CS/IT STUDENTS ONLY. BUILD IT WITH C.", g.OK),
    ("ECE", "OPEN TO ECE AND EEE STUDENTS ONLY.", g.OK),
    ("CS", "Pre-final or final year B.Tech in CS or related fields.", g.OK),
    ("CSE", "CSE, ECE and EEE students are welcome.", g.OK),
    ("Computer Science and Engineering", "Open to Computer Science & Engineering students.", g.OK),
    ("Computer Science", "Education: Bachelors in Computer Science. Remote.", g.OK),
    ("ECE", "Open to B.E./B.Tech students in Computer Science or circuit branches (ECE, EEE).", g.OK),
])
def test_ground_branch(name, text, expected):
    assert g.ground_branch(name, text) == expected


def test_branch_regex_has_no_catastrophic_backtracking():
    # Review finding 5: '&' in both the separator and the word class took 36 s here
    import time
    t0 = time.perf_counter()
    g.ground_branch("CS", "We use CS" + "&a" * 40 + " x")
    g.ground_branch("CS", "Open to CS" + " & AI" * 200 + " folks")
    assert time.perf_counter() - t0 < 0.5


def test_generic_words_are_not_branches():
    assert g.is_generic_branch("Engineering") and g.is_generic_branch("Science and Technology")
    assert not g.is_generic_branch("Civil Engineering")


@pytest.mark.parametrize("text, expected", [
    ("Apply by 2027-01-31.", [date(2027, 1, 31)]),
    ("Apply by 31 Jan 2027.", [date(2027, 1, 31)]),
    ("Applications close on 15th March 2027.", [date(2027, 3, 15)]),
    ("Deadline: March 15, 2027", [date(2027, 3, 15)]),
    ("Last date 31/01/2027", [date(2027, 1, 31)]),          # day > 12: unambiguous
    ("Last date to apply: 05/01/2027.", []),                 # 5 Jan or 1 May: not guessed
    ("Apply by 31 January.", []),                            # no year: never completed
    ("Apply by 30 February 2027.", []),                      # not a real date
    ("Deadline 2027-01-15T23:59:00", [date(2027, 1, 15)]),   # review finding 9
])
def test_find_dates(text, expected):
    assert [d for d, _, _ in g.find_dates(text)] == expected


@pytest.mark.parametrize("value, text, expected", [
    ("2027-01-31", "Remote. Apply by 31 Jan 2027.", date(2027, 1, 31)),
    ("15 March 2027", "6 months, starting 1 June 2027. Applications close on 15 March 2027.", date(2027, 3, 15)),
    ("2027-06-01", "6 months, starting 1 June 2027. Applications close on 15 March 2027.", None),  # start date
    ("2026-11-02", "Posted on 2 November 2026. Stipend: Rs. 40,000 per month.", None),            # posting date
    ("2027-01-31", "Apply by 31 January.", None),            # the model guessed the year
    ("2027-05-01", "Last date to apply: 05/01/2027.", None),  # ambiguous in the text
    ("2027-01-15", "Last date to apply:\n15 January 2027", date(2027, 1, 15)),   # review finding 9
    ("null", "Apply by 2027-01-31.", None),
    ("next week", "Apply by 2027-01-31.", None),
])
def test_ground_deadline(value, text, expected):
    assert g.ground_deadline(value, text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Work from home, part-time. 3 months.", True),
    ("6 months, full-time. Remote.", False),
    ("3-6 months, full-time with timings flexible around classes.", False),
    ("Full-time or part-time options available.", None),
    ("Must be enrolled in a full-time M.Tech or MS program.", None),
    ("Enrolled in a full-time B.Tech or M.Tech program in Biotechnology.", None),
    ("Remote. 3 months.", None),
    ("This is not a part-time role. 6 months.", None),     # review finding 8: negated
    ("This is not a part-time role; it is full-time.", False),
])
def test_part_time_from_text(text, expected):
    assert g.part_time_from_text(text) is expected


@pytest.mark.parametrize("text, expected", [
    ("Stipend not disclosed. Applications open.", True),
    ("We are now accepting applications.", True),
    ("This position has been filled.", False),
    ("We are not accepting applications.", False),
    ("Remote. Apply now!", None),                        # boilerplate, not a status
    ("Open to CS students.", None),
])
def test_open_status_from_text(text, expected):
    assert g.open_status_from_text(text) is expected


@pytest.mark.parametrize("text, expected", [
    ("Stipend: Rs. 50,000/month. 3 months.", "Rs. 50,000/month"),
    ("Stipend: Rs. 50,000/month. Joining bonus Rs. 80,000/month for 2 months.", "Rs. 50,000/month"),
    ("Stipend Rs. 40,000 per month. PPO CTC Rs. 18 LPA.", "Rs. 40,000 per month"),
    ("Stipend: Rs. 1,50,000/month.", "Rs. 1,50,000/month"),
    ("Pay: INR 28-40k per month.", "INR 28-40k per month"),
    ("Rs. 4.8L - 6L per year. Remote.", "Rs. 4.8L - 6L per year"),
    ("RS. 25,000 PER MONTH. OPEN TO ECE.", "RS. 25,000 PER MONTH"),
    ("Rs. 30,000/month for UG, Rs. 50,000/month for PG.", None),      # two amounts: not guessed
    ("Stipend: Rs. 50,000.", None),                                   # no period
    ("Stipend of fifty thousand rupees per month.", None),            # words
    ("Stipend: 50,000/month.", "50,000/month"),                       # no currency sign, but said to be pay
    ("Our app has 50,000 users per month.", None),                    # bare number, not pay
    ("Stipend Rs. 50,000/month with a PPO opportunity.", "Rs. 50,000/month"),   # nearest cue is 'stipend'
    ("Remote. 3 months. Apply by 2027-01-31.", None),
])
def test_stipend_from_text(text, expected):
    assert g.stipend_from_text(text, parse_stipend) == expected


def test_stipend_fallback_prefers_the_pay_sentence():
    text = "Rs. 2,000 per month internet support. Stipend: Rs. 35,000 per month."
    assert g.stipend_from_text(text, parse_stipend) == "Rs. 35,000 per month"


def test_stipend_fallback_survives_absurd_input():
    import time
    t0 = time.perf_counter()
    text = "Rs. " + "1," * 5000 + "0 per month " * 200 + "Rs." * 3000
    g.stipend_from_text(text, parse_stipend)          # must not raise (float overflow) or hang
    assert time.perf_counter() - t0 < 0.5


@pytest.mark.parametrize("text, model, expected", [
    # reworded but correct: accepted by value, stored in the listing's own words
    ("Compensation ranges from 4.8 to 6 lakh per annum.", "₹4.8L–₹6L annually", "4.8 to 6 lakh per annum"),
    ("Stipend of 25k per month.", "₹25,000/month", "25k per month"),
    ("Stipend: 50,000/month.", "Rs 50000 per month", "50,000/month"),
    ("Stipend: 6 lakh per annum.", "₹50,000 per month", "6 lakh per annum"),     # same value, other unit
    # two stipends: the value picks the one the model meant
    ("Rs. 30,000/month for UG, Rs. 50,000/month for PG.", "₹50,000 per month", "Rs. 50,000/month"),
    # exact copies are kept as before
    ("Stipend: Rs. 50,000/month.", "Rs. 50,000/month", "Rs. 50,000/month"),
    ("Stipend not disclosed. Remote.", "Stipend not disclosed", "Stipend not disclosed"),
    # invented: the listing's one amount, or nothing
    ("Stipend: Rs. 50,000/month.", "₹80,000/month", "Rs. 50,000/month"),
    ("Rs. 30,000/month for UG, Rs. 50,000/month for PG.", "₹80,000 per month", None),
    ("Remote. 3 months.", "₹20,000/month", None),
    ("Our app has 50,000 users per month. Unpaid.", "₹50,000/month", None),
    # a CTC or bonus is never the stipend, even when copied exactly
    ("Stipend Rs. 40,000 per month. PPO CTC 18 LPA.", "18 LPA", "Rs. 40,000 per month"),
    ("Joining bonus Rs. 80,000. 3 months, remote.", "Rs. 80,000", None),
    ("Stipend: Rs. 50,000/month.", None, None),       # the model said not stated: unchanged
])
def test_ground_pay(text, model, expected):
    assert g.ground_pay(model, text, parse_stipend) == expected
