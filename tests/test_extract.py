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


def test_invented_pay_is_replaced_by_the_amount_in_the_text():
    # The model invents a stipend that is not in the text: it is ignored, and the one
    # amount the listing states is used instead (it used to become "not stated").
    listing = to_listing(reply(stipend_text="₹80,000/month"), "u", TEXT)
    assert (listing.stipend_min, listing.stipend_max) == (50000, 50000)


def test_invented_pay_stays_unknown_when_the_text_is_ambiguous_or_silent():
    two = "Example - Intern. Rs. 30,000/month for UG, Rs. 50,000/month for PG. Remote."
    assert to_listing(reply(stipend_text="Rs. 80,000/month"), "u", two).stipend_min is None
    silent = "Example - Intern. Remote. 3 months."
    assert to_listing(reply(stipend_text="Rs. 80,000/month"), "u", silent).stipend_min is None
    bonus_only = "Example - Intern. Remote. Joining bonus Rs. 20,000/month for 3 months."
    assert to_listing(reply(stipend_text="Rs. 80,000/month"), "u", bonus_only).stipend_min is None


def test_bad_date_and_blank_fields():
    listing = to_listing(reply(deadline="next week", company=" ", skills=["", "SQL"]), "u", TEXT)
    assert listing.deadline is None and listing.company == "Example Labs" and listing.skills == ["sql"]


# --- regressions seen on the first real run (llama3.2:3b) ---

IBM = ("IBM Research India - Research / Software Intern. Open to B.E./B.Tech, M.E./M.Tech or PhD "
       "students from any branch with at least 7.0 CGPA. Summer internship, up to 3 months.")


def test_degrees_are_not_branches_and_engineering_degrees_scope_any_branch():
    # Owner decision (2026-12-05): "B.E./B.Tech, M.E./M.Tech or PhD students from any branch"
    # means any engineering branch, not every academic discipline.
    listing = to_listing(reply(eligible_branches=["B.E./B.Tech", "M.Tech", "PhD"], stipend_text=None,
                               duration_text="up to 3 months"), "u", IBM)
    assert listing.eligible_branches == ["any engineering branch"]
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
    # Owner decision (2026-12-05): a sequence of on-site then remote is mixed -> unknown
    mixed = "Incubyte - Intern. 1 month onsite training, then remote. 6 months."
    assert to_listing(reply(remote=True, stipend_text=None, duration_text=None), "u", mixed).remote is None
    assert to_listing(reply(remote=False, stipend_text=None, duration_text=None), "u", mixed).remote is None
    silent = "Some Co - Intern. 3 months."
    assert to_listing(reply(remote=True, stipend_text=None, duration_text=None), "u", silent).remote is None


def test_branch_scope_is_not_broadened():
    text = "Tessellate Infra - Site Engineering Intern. Students from any engineering branch can apply."
    # llama3.2:3b's recorded answer for this listing was ["Engineering"] (from the job title)
    listing = to_listing(reply(eligible_branches=["Engineering"], stipend_text=None, duration_text=None), "u", text)
    assert listing.eligible_branches == ["any engineering branch"]
    open_text = "Open to students from any branch; CS or Economics students preferred."
    listing = to_listing(reply(eligible_branches=["CS", "Economics"], stipend_text=None, duration_text=None),
                         "u", open_text)
    assert listing.eligible_branches == ["any branch"]           # preferences are not restrictions


SALESFORCE = ("Open to B.E./B.Tech students in Computer Science, Information Technology or circuit branches "
              "(ECE, EEE) graduating in 2028.")


def test_listed_circuit_branches_are_not_broadened():
    # Owner decision (2026-12-05): the parenthesis defines the circuit branches
    listing = to_listing(reply(eligible_branches=["Computer Science", "Information Technology", "ECE", "EEE"],
                               stipend_text=None, duration_text=None), "u", SALESFORCE)
    assert listing.eligible_branches == ["Computer Science", "Information Technology", "ECE", "EEE"]
    # the model keeps the category name instead: replaced by the listed branches, not dropped
    listing = to_listing(reply(eligible_branches=["Computer Science", "Information Technology", "circuit branches"],
                               stipend_text=None, duration_text=None), "u", SALESFORCE)
    assert listing.eligible_branches == ["Computer Science", "Information Technology", "ECE", "EEE"]


def test_unlisted_circuit_branches_keep_the_category():
    text = "Open to B.Tech students in Computer Science or circuit branches."
    listing = to_listing(reply(eligible_branches=["Computer Science"], stipend_text=None, duration_text=None),
                         "u", text)
    assert listing.eligible_branches == ["Computer Science", "circuit branches"]


def test_any_branch_is_engineering_only_when_qualified_by_engineering_degrees():
    assert _branches([], "Open to B.Tech students from any branch.") == ["any engineering branch"]
    assert _branches([], "Open to B.Tech or B.Sc students from any branch.") == ["any branch"]
    assert _branches([], "Open to students from any branch.") == ["any branch"]
    assert _branches([], "Students can be from any branch.") == ["any branch"]      # 'be' is not B.E.
    # a degree in another sentence does not qualify it
    assert _branches([], "B.Tech preferred. Open to students from any branch.") == ["any branch"]


# --- injected model mistakes (deterministic; no LLM) ---------------------------

def _branches(model_branches, text):
    return to_listing(reply(eligible_branches=model_branches, stipend_text=None, duration_text=None),
                      "u", text).eligible_branches


def test_incidental_short_codes_are_rejected():
    assert _branches(["IT"], "Data Intern. Remote. Build it into dashboards with Python.") == []
    assert _branches(["CS"], "Read the docs and ship features. Remote.") == []


def test_legitimate_short_codes_are_kept():
    assert _branches(["CS", "IT"], "Orbit - Backend Intern. Open to CS/IT branches only.") == ["CS", "IT"]
    assert _branches(["ECE", "EEE"], "KESTREL - INTERN. OPEN TO ECE AND EEE STUDENTS ONLY. BUILD IT WITH C.") \
        == ["ECE", "EEE"]


def test_a_misread_branch_list_becomes_unknown_not_narrower():
    # All-caps listing: 'IT' in the last sentence is a pronoun. Dropping only IT would
    # leave a restriction the model half-misread, so nothing is kept (-> unknown).
    assert _branches(["ECE", "EEE", "IT"],
                     "KESTREL - INTERN. OPEN TO ECE AND EEE STUDENTS ONLY. BUILD IT WITH C.") == []
    # lower-case 'cs, it' in ordinary text cannot be trusted either
    assert _branches(["CS", "IT", "ECE"], "Open to cs, it and ECE students.") == []


def test_an_unmatched_name_beside_kept_ones_means_unknown_not_narrower():
    # Review finding 1: the model expands an abbreviation; dropping only that name
    # used to exclude ECE students from a listing that names ECE.
    assert _branches(["CSE", "IT", "Electronics and Communication Engineering"],
                     "Eligibility: B.Tech students from CSE, IT and ECE.") == []
    assert _branches(["CSE", "Electronics and Communication"], "Open to B.Tech (CSE/ECE) students.") == []
    # an invented name with nothing else kept is simply dropped (as on main)
    assert _branches(["Computer Science"], "Weekday - Software Engineer Intern. Remote.") == []


def test_incidental_nouns_are_not_eligibility_cues():
    # Review finding 3: "Candidates will ...", "Students will ..." are not requirements
    assert _branches(["IT"], "Candidates will support our IT helpdesk team.") == []
    assert _branches(["Mechanical"], "Students will design mechanical parts for drones.") == []
    assert _branches(["Mechanical"], "Open to students from Mechanical Engineering.") == ["Mechanical"]


def test_any_branch_scope_qualifiers():
    # Review finding 7: "any stream of engineering" is engineering; "except X" is not "anyone"
    assert _branches([], "Open to students from any stream of engineering.") == ["any engineering branch"]
    assert _branches([], "Open to all branches except Civil.") == []
    assert _branches([], "Open to all branches. Civil students welcome.") == ["any branch"]
    # the model's wording is not in the text, but the text itself names the circuit category
    assert _branches(["circuit branch"], "Open to circuital branch students.") == ["circuit branches"]


def test_two_dates_after_a_deadline_cue_are_not_guessed():
    # Review finding 4: the old (past) date would close an open listing
    text = "Last date: 15 Jan 2027 (extended from 30 Nov 2026)."
    assert to_listing(reply(deadline="2026-11-30"), "u", text).deadline is None
    assert to_listing(reply(deadline="2027-01-15"), "u", text).deadline is None


def test_ungrounded_deadlines_are_dropped_and_written_dates_are_read():
    posted = "Vertex - ML Intern. Remote. Posted on 2 November 2026. Stipend: Rs. 40,000 per month."
    assert to_listing(reply(deadline="2026-11-02"), "u", posted).deadline is None
    no_year = "Quillmark - Intern. Remote. Apply by 31 January."
    assert to_listing(reply(deadline="2027-01-31"), "u", no_year).deadline is None
    written = "Arbor - Intern. 6 months, starting 1 June 2027. Applications close on 15 March 2027."
    # llama3.2:3b's recorded answer was "15 March 2027", which main's ISO-only parser dropped
    assert to_listing(reply(deadline="15 March 2027"), "u", written).deadline == date(2027, 3, 15)
    assert to_listing(reply(deadline="null"), "u", TEXT).deadline is None


def test_part_time_and_open_status_come_from_the_text():
    listing = to_listing(reply(part_time=True, is_open=True), "u", TEXT)   # TEXT says neither
    assert listing.part_time is None and listing.is_open is None
    full = "Example - Intern. Remote. 6 months, full-time."
    assert to_listing(reply(part_time=True), "u", full).part_time is False
    opened = "IBM - Intern. Stipend not disclosed. Applications open."
    assert to_listing(reply(is_open=None), "u", opened).is_open is True


def test_copied_pay_must_match_as_a_whole_number():
    # Indian grouping: "50,000/month" is a plain substring of "1,50,000/month" (main accepted it as 50k)
    text = "Example - Intern. Stipend: Rs. 1,50,000/month. 3 months."
    # the partial copy is rejected; the fallback reads the full amount from the text
    assert to_listing(reply(stipend_text="50,000/month"), "u", text).stipend_min == 150000
    assert to_listing(reply(stipend_text="Rs. 1,50,000/month"), "u", text).stipend_min == 150000


def test_null_strings_and_wrong_types_from_the_model():
    listing = to_listing(reply(stipend_text="null", location="null", eligible_branches="Computer Science",
                               skills="python"), "u", "Open to Computer Science students. Remote.")
    assert listing.stipend_min is None and listing.location is None
    assert listing.eligible_branches == ["Computer Science"] and listing.skills == ["python"]


def test_duration_reads_the_whole_sentence():
    text = "Weekday - Software Engineer Intern. Remote. Minimum 2 months, up to 6 months. Immediate start."
    listing = to_listing(reply(stipend_text=None, duration_text="Minimum 2 months"), "u", text)
    assert (listing.duration_min, listing.duration_max) == (2, 6)


def test_reworded_pay_is_kept_by_value():
    text = "Example - Intern. Compensation ranges from 4.8 to 6 lakh per annum. Remote."
    listing = to_listing(reply(stipend_text="₹4.8L–₹6L annually"), "u", text)
    assert (listing.stipend_min, listing.stipend_max) == (40000, 50000)      # main: unknown


def test_ctc_copied_as_the_stipend_is_not_used():
    text = "Example - Intern. Stipend Rs. 40,000 per month. PPO CTC 18 LPA."
    listing = to_listing(reply(stipend_text="18 LPA"), "u", text)
    assert (listing.stipend_min, listing.stipend_max) == (40000, 40000)      # main: 150000


def test_null_strings_are_not_skills():
    listing = to_listing(reply(skills=["null", "Python", "N/A", " none "]), "u", TEXT)
    assert listing.skills == ["python"]                                       # main: ['n/a', 'none', 'null', 'python']
