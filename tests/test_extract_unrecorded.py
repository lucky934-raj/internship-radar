"""The 7 gold-labelled synthetic cases that have NO recorded LLM output.

Ollama was unavailable when they would have been recorded, so they are not part
of the replayed evaluation (which scores 24 of 31 labelled listings). Here each
one runs through to_listing() with a HAND-WRITTEN model output. These outputs are
not recordings and are not claimed to be what llama3.2:3b would say: each one
deliberately contains the mistake the case was designed to catch, and the test
checks the validated result against the case's gold label in
eval/fixtures/extraction_gold.jsonl.
"""
import json
from pathlib import Path

import pytest

from app.eligibility import branch_check
from app.extract import to_listing
from app.models import StudentProfile
from eval import reference as ref
from eval.eval_extraction import BRANCH_PROBES, gold_fields, pred_fields
from eval.metrics import field_match

GOLD = {r["id"]: r for r in map(json.loads, (Path(__file__).resolve().parent.parent /
                                              "eval" / "fixtures" / "extraction_gold.jsonl").open())}


def model_output(**fields):
    base = {"company": "X", "title": "Intern", "stipend_text": None, "duration_text": None, "remote": None,
            "part_time": None, "location": None, "eligible_branches": [], "skills": [], "deadline": None,
            "is_open": None}
    return base | fields


# id -> (hand-written model output, what it gets wrong)
HAND_WRITTEN = {
    "synth-09-full-or-part-time": (model_output(
        stipend_text="Rs. 20,000 - 35,000 per month", duration_text="3 months", remote=True, part_time=True),
        "claims part-time although both modes are offered"),
    "synth-10-fulltime-degree": (model_output(
        stipend_text="Rs. 25,000 per month", duration_text="6 months", remote=False, part_time=False,
        eligible_branches=["Biotechnology", "Chemical Engineering"]),
        "reads 'full-time B.Tech program' as a full-time internship"),
    "synth-11-biochemical": (model_output(
        stipend_text="Rs. 12,000 per month", duration_text="2 months", remote=False,
        eligible_branches=["Biochemical Engineering"]),
        "correct; the trap is eligibility's substring match ('chemical' in 'biochemical')"),
    "synth-12-it-services-company": (model_output(
        stipend_text="Rs. 22,000 per month", duration_text="3 months", remote=True, part_time=False,
        eligible_branches=["IT"], is_open=True),
        "turns 'an IT services company' into an IT-only restriction and claims the listing is open"),
    "synth-13-position-filled": (model_output(
        stipend_text="Rs. 60,000 per month", duration_text="6 months", remote=True, part_time=False, is_open=True),
        "says open although the position has been filled"),
    "synth-14-equivalent-weeks": (model_output(
        stipend_text="Rs. 50,000 per month", duration_text="10-12 weeks", remote=True,
        eligible_branches=["Electrical Engineering"]),
        "misses 'or equivalent'"),
    "synth-15-ambiguous-date-title-engineering": (model_output(
        stipend_text="Rs. 30,000 per month", duration_text="3 months", remote=True, part_time=False,
        eligible_branches=["Engineering"], deadline="2027-05-01"),
        "takes 'Engineering' from the company name and picks one reading of 05/01/2027"),
}


def test_every_unrecorded_case_is_covered():
    assert set(HAND_WRITTEN) == {i for i in GOLD if i.startswith("synth-") and int(i[6:8]) >= 9}


@pytest.mark.parametrize("case_id", sorted(HAND_WRITTEN))
def test_validated_output_matches_gold(case_id):
    row = GOLD[case_id]
    listing = to_listing(HAND_WRITTEN[case_id][0], row["source_url"], row["text"])
    pred, gold = pred_fields(listing), gold_fields(row["gold"])
    wrong = {f: (pred[f], gold[f]) for f in gold if not field_match(pred[f], gold[f])}
    assert not wrong, f"{case_id} ({HAND_WRITTEN[case_id][1]}): pred, gold = {wrong}"


@pytest.mark.parametrize("case_id", sorted(HAND_WRITTEN))
def test_app_decisions_match_gold_for_every_probe(case_id):
    """The app's own branch_check (not the eval's field view) agrees with the gold decision."""
    row = GOLD[case_id]
    listing = to_listing(HAND_WRITTEN[case_id][0], row["source_url"], row["text"])
    gold = ref.gold_repr(row["gold"]["branch"])
    wrong = {b: (branch_check(listing, StudentProfile(branch=b, skills=[])), ref.branch_decision(gold, b))
             for b in BRANCH_PROBES
             if branch_check(listing, StudentProfile(branch=b, skills=[])) != ref.branch_decision(gold, b)}
    assert not wrong, f"{case_id}: (app, gold) = {wrong}"


def _listing(case_id):
    row = GOLD[case_id]
    return to_listing(HAND_WRITTEN[case_id][0], row["source_url"], row["text"])


def test_biochemical_does_not_admit_chemical_students():
    listing = _listing("synth-11-biochemical")
    assert branch_check(listing, StudentProfile(branch="chemical", skills=[])) == "no"


def test_it_services_company_does_not_exclude_anyone():
    listing = _listing("synth-12-it-services-company")
    assert branch_check(listing, StudentProfile(branch="civil", skills=[])) == "unknown"


def test_title_engineering_does_not_open_the_listing_to_everyone():
    listing = _listing("synth-15-ambiguous-date-title-engineering")
    assert listing.eligible_branches == [] and listing.deadline is None
