"""Extraction tests use a fake LLM, so they run without Ollama."""
from datetime import date

from app.extract import EXTRACTION_SCHEMA, extract, to_listing

TEXT = ("Example Labs - ML Intern. Remote (India). Stipend: ₹50,000/month. "
        "Duration: 3 months. Any engineering branch. Apply by 31 Jan 2027.")


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.seen = None

    def chat_json(self, messages, schema):
        self.seen = (messages, schema)
        return self.reply


def reply(**over):
    base = {"company": "Example Labs", "title": "ML Intern", "stipend_text": "₹50,000/month",
            "duration_text": "3 months", "remote": True, "part_time": False, "location": "India",
            "eligible_branches": ["Any engineering branch"], "skills": ["Python", " PyTorch "],
            "deadline": "2027-01-31", "is_open": None}
    return base | over


def test_extract_happy_path():
    llm = FakeLLM(reply())
    listing = extract(TEXT, "u1", llm)
    assert llm.seen[1] is EXTRACTION_SCHEMA
    assert (listing.stipend_min, listing.stipend_max) == (50000, 50000)
    assert (listing.duration_min, listing.duration_max) == (3, 3)
    assert listing.remote is True and listing.deadline == date(2027, 1, 31)
    assert listing.skills == ["python", "pytorch"]


def test_hallucinated_pay_is_dropped():
    # The model invents a stipend that is not in the text: it must be ignored.
    listing = to_listing(reply(stipend_text="₹80,000/month"), "u", TEXT)
    assert listing.stipend_min is None


def test_bad_date_and_blank_fields():
    listing = to_listing(reply(deadline="next week", company=" ", skills=["", "SQL"]), "u", TEXT)
    assert listing.deadline is None and listing.company == "Example Labs" and listing.skills == ["sql"]


# --- regressions seen on the first real run (llama3.2:3b) ---

IBM = ("IBM Research India - Research / Software Intern. Open to B.E./B.Tech, M.E./M.Tech or PhD "
       "students from any branch with at least 7.0 CGPA. Summer internship, up to 3 months.")


def test_degrees_are_not_branches_and_any_branch_wins():
    listing = to_listing(reply(eligible_branches=["B.E./B.Tech", "M.Tech", "PhD"], stipend_text=None,
                               duration_text="up to 3 months"), "u", IBM)
    assert listing.eligible_branches == ["any branch"]
    assert (listing.duration_min, listing.duration_max) == (0, 3)


def test_invented_branch_is_dropped():
    text = "Weekday (YC W21), hiring for a client - Software Engineer Intern. Remote. 2 months."
    listing = to_listing(reply(company="YC W21", eligible_branches=["Computer Science"],
                               stipend_text=None, duration_text="2 months"), "u", text)
    assert listing.eligible_branches == []
    assert listing.company == "Weekday"


def test_related_field_is_kept_as_a_maybe():
    text = "Degree in Statistics, Machine Learning, Data Science or a related field."
    listing = to_listing(reply(eligible_branches=["Statistics", "Machine Learning", "Data Science"],
                               stipend_text=None, duration_text=None), "u", text)
    assert "related field" in listing.eligible_branches


def test_model_cannot_close_an_open_listing():
    assert to_listing(reply(is_open=False), "u", TEXT).is_open is None
    closed = TEXT + " This job is no longer accepting applications."
    assert to_listing(reply(is_open=True), "u", closed).is_open is False


def test_degree_with_a_field_is_kept():
    text = "Education: Bachelors in Computer Science. Remote."
    listing = to_listing(reply(eligible_branches=["Bachelors in Computer Science"], stipend_text=None,
                               duration_text=None), "u", text)
    assert listing.eligible_branches == ["Bachelors in Computer Science"]


def test_remote_must_agree_with_text():
    onsite = "IBM Research India - Intern. Gurgaon or Bangalore, on-site. Up to 3 months."
    assert to_listing(reply(remote=True, stipend_text=None, duration_text=None), "u", onsite).remote is False
    both = "Elip AI - Intern. Gurgaon or Bengaluru; on-site or remote. 6 months."
    assert to_listing(reply(remote=False, stipend_text=None, duration_text=None), "u", both).remote is True
    silent = "Some Co - Intern. 3 months."
    assert to_listing(reply(remote=True, stipend_text=None, duration_text=None), "u", silent).remote is None


def test_duration_reads_the_whole_sentence():
    text = "Weekday - Software Engineer Intern. Remote. Minimum 2 months, up to 6 months. Immediate start."
    listing = to_listing(reply(stipend_text=None, duration_text="Minimum 2 months"), "u", text)
    assert (listing.duration_min, listing.duration_max) == (2, 6)
