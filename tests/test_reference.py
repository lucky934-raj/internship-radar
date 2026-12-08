"""The evaluation's reference branch semantics (eval/reference.py)."""
import pytest

from app.models import Listing
from eval import reference as ref


def test_canonical_names_use_whole_words():
    assert ref.canon("CSE") == "computer science"
    assert ref.canon("Bachelors in Computer Science") == "computer science"
    assert ref.canon("Computer Science & Engineering") == "computer science"
    assert ref.canon("Biochemical Engineering") == "biochemical engineering"   # not 'chemical'
    assert ref.canon("B.Tech in IT") == "information technology"


def test_scope_is_preserved():
    anyb = ref.gold_repr({"policy": "unrestricted"})
    eng = ref.gold_repr({"policy": "restricted", "categories": ["engineering"]})
    cs_it = ref.gold_repr({"policy": "restricted", "branches": ["CS", "IT"]})
    related = ref.gold_repr({"policy": "restricted", "branches": ["statistics"], "related_ok": True})
    silent = ref.gold_repr({"policy": "not_stated"})
    pref = ref.gold_repr({"policy": "unrestricted", "preferred": ["CS"]})
    d = ref.branch_decision
    assert d(anyb, "design") == "yes"
    assert d(eng, "civil") == "yes" and d(eng, "design") == "no"
    assert d(eng, "mathematics and computing") == "unknown"     # unrecognised: never assumed
    assert d(cs_it, "information technology") == "yes" and d(cs_it, "civil") == "no"
    assert d(related, "civil") == "unknown"
    assert d(silent, "civil") == "unknown"
    assert d(pref, "civil") == "yes"                              # preference is not a restriction
    assert ref.scope_field(eng) != ref.scope_field(anyb)          # engineering != any branch


def test_invalid_gold_branch_labels_are_rejected():
    with pytest.raises(ValueError):
        ref.gold_repr({"policy": "open"})
    with pytest.raises(ValueError):
        ref.gold_repr({"policy": "restricted"})                   # restricted to nothing
    with pytest.raises(ValueError):
        ref.gold_repr({"policy": "unrestricted", "branches": ["cs"]})
    with pytest.raises(ValueError):
        ref.gold_repr({"policy": "restricted", "categories": ["science"]})


def test_stored_lists_are_read_with_their_markers():
    assert ref.legacy_repr([])["policy"] == "not_stated"
    assert ref.legacy_repr(["any branch"])["policy"] == "unrestricted"
    assert ref.legacy_repr(["all disciplines"])["policy"] == "unrestricted"
    eng = ref.legacy_repr(["Any engineering branch"])
    assert eng["policy"] == "restricted" and eng["categories"] == ["engineering"]
    assert ref.legacy_repr(["CS", "any engineering branch"])["categories"] == ["engineering"]
    assert ref.legacy_repr(["CS", "circuit branches"])["categories"] == ["circuit"]
    r = ref.legacy_repr(["CS", "related field"])
    assert r["branches"] == ["computer science"] and r["related_ok"]
    r = ref.legacy_repr(["Computer Science or related field"])
    assert r["branches"] == ["computer science"] and r["related_ok"]
    assert ref.legacy_repr(["CS/IT"])["branches"] == ["computer science", "information technology"]
    assert ref.legacy_repr(["Computer Science", "Information Technology", "ECE", "EEE"])["branches"] == \
        ["computer science", "electrical", "electronics", "information technology"]


def test_listing_repr_reads_the_stored_list():
    assert ref.listing_repr(Listing("c", "t", "u", eligible_branches=["any branch"]))["policy"] == "unrestricted"
    assert ref.listing_repr(Listing("c", "t", "u"))["policy"] == "not_stated"


def test_unrecognised_branch_is_unknown_against_a_named_list():
    named = ref.make_repr("restricted", branches=["computer science", "information technology", "ECE", "EEE"])
    assert ref.branch_decision(named, "mathematics and computing") == "unknown"
    assert ref.branch_decision(named, "civil") == "no"


def test_app_and_reference_agree_on_salesforce_for_every_probe():
    """The application and the evaluation reference must give the same decision."""
    import json
    from pathlib import Path
    from app.eligibility import branch_check
    from app.extract import to_listing
    from app.models import StudentProfile
    from eval.eval_extraction import BRANCH_PROBES
    row = next(r for r in map(json.loads, (Path(__file__).resolve().parent.parent /
                                           "eval/fixtures/extraction_gold.jsonl").open()) if r["id"] == "seed-15")
    model = {"company": "Salesforce", "title": "Intern", "eligible_branches": ["Computer Science",
             "Information Technology", "circuit branches"]}
    listing = to_listing(model, row["source_url"], row["text"])
    gold = ref.gold_repr(row["gold"]["branch"])
    for b in BRANCH_PROBES:
        assert branch_check(listing, StudentProfile(branch=b, skills=[])) == ref.branch_decision(gold, b), b
    assert ref.branch_decision(gold, "mathematics and computing") == "unknown"
