from datetime import date

import pytest

from app.models import Listing, StudentProfile
from app.ranking import rank, skill_overlap

TODAY = date(2026, 12, 4)
ME = StudentProfile(branch="civil", skills=["Python", "LLM", "RAG", "SQL"], min_stipend=50000)


def L(name, **kw):
    return Listing(company=name, title="Intern", source_url=name, **kw)


def test_skill_overlap():
    frac, common = skill_overlap(L("a", skills=["python", "sql", "docker", "go"]), ME)
    assert frac == 0.5 and common == ["python", "sql"]


def test_filters_then_orders_by_score():
    listings = [
        L("cs_only", eligible_branches=["CS"], skills=["python"]),           # dropped: branch
        L("low_pay", stipend_min=20000, stipend_max=30000),                    # dropped: pay
        L("good", stipend_min=75000, stipend_max=75000, skills=["python", "llm", "rag"], remote=True),
        L("ok", skills=["java"]),
    ]
    rejected = []
    out = rank(listings, [0.9, 0.9, 0.6, 0.7], ME, today=TODAY, rejected=rejected)
    assert [m.listing.company for m in out] == ["good", "ok"]
    assert [(l.company, c["branch"], c["pay"]) for l, c in rejected] == [
        ("cs_only", "no", "unknown"), ("low_pay", "unknown", "no")]
    best = out[0]
    assert "You have llm, python, rag" in best.reasons
    assert any(r.startswith("Pays") for r in best.reasons)


def test_unknowns_are_flagged_not_dropped():
    out = rank([L("vague")], [0.5], ME, today=TODAY)
    assert len(out) == 1
    assert any(r.startswith("Check:") for r in out[0].reasons)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        rank([L("a")], [0.1, 0.2], ME)
