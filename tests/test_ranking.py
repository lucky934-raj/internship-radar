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


# --- score explanation ---------------------------------------------------------

def _example():
    me = StudentProfile(branch="civil", skills=["python", "sql"], min_stipend=30000,
                        window_start=date(2027, 5, 15), window_end=date(2027, 7, 16))
    a = L("A", skills=["python", "sql", "docker", "pytorch"], stipend_min=60000, stipend_max=60000,
          duration_min=2, duration_max=2, remote=True, eligible_branches=["any branch"])
    b = L("B", skills=["python"])
    return {m.listing.company: m for m in rank([a, b], [0.45, 0.62], me, today=TODAY)}


def test_components_add_up_to_the_score():
    for m in _example().values():
        assert set(m.components) == {"similarity", "skills", "pay", "unknown_penalty"}
        assert abs(sum(m.components.values()) - m.score) < 1e-3


def test_breakdown_explains_why_a_vague_listing_ranks_first():
    out = _example()
    assert out["B"].score > out["A"].score
    assert out["B"].breakdown == ["Resume match +40", "Skills +25 (1 of 1 listed skills)",
                                  "Pay +0 (pay not stated)", "Not stated -12 (4 checks unknown)"]
    assert out["A"].breakdown[2] == "Pay +10 (₹60,000/month vs your ₹30,000 minimum)"


def test_breakdown_points_add_up_to_the_shown_score():
    import math
    import random
    rng = random.Random(0)
    for _ in range(2000):
        listing = L("x", skills=rng.sample(["python", "sql", "java", "go"], rng.randint(0, 4)),
                    stipend_min=rng.choice([None, 40000, 90000]))
        m = rank([listing], [rng.random()], ME, today=TODAY)
        if not m:
            continue
        pts = [int(part.split()[-1] if part.split()[-1].lstrip("+-").isdigit() else
                   next(w for w in part.split() if w.lstrip("+-").isdigit()))
               for part in m[0].breakdown]
        shown = math.floor(m[0].score * 100 + 0.5)          # the page's Math.round(score*100)
        assert sum(pts) == shown, m[0].breakdown


def test_check_reasons_say_what_is_missing():
    me = StudentProfile(branch="civil", skills=[], min_stipend=50000, remote_only=True)
    out = rank([L("vague")], [0.5], me, today=TODAY)[0]
    check = next(r for r in out.reasons if r.startswith("Check:"))
    assert "branch (the listing doesn't say who can apply)" in check
    assert "dates (you haven't set your available dates)" in check
    assert "pay (no stipend stated)" in check
    assert "remote (work arrangement not stated)" in check
    assert "open (no deadline or application status stated)" in check
    related = rank([L("rel", eligible_branches=["Statistics", "related field"])], [0.5], me, today=TODAY)[0]
    assert any("accepts related fields" in r for r in related.reasons)


def test_ranking_order_and_scores_are_unchanged():
    """The explanation must not change the ranking: same formula as before."""
    import random
    from app.eligibility import UNKNOWN
    from app.ranking import UNKNOWN_PENALTY, W_PAY, W_SIM, W_SKILL, pay_bonus
    rng = random.Random(1)
    listings = [L(f"l{i}", skills=rng.sample(["python", "llm", "sql", "go", "rust"], rng.randint(0, 5)),
                  stipend_min=rng.choice([None, 50000, 80000]), remote=rng.choice([None, True]))
                for i in range(60)]
    sims = [rng.random() for _ in listings]
    out = rank(listings, sims, ME, k=60, today=TODAY)
    for m in out:
        sim = sims[listings.index(m.listing)]
        n = sum(v == UNKNOWN for v in m.checks.values())
        old = (W_SIM * sim + W_SKILL * skill_overlap(m.listing, ME)[0] + W_PAY * pay_bonus(m.listing, ME)
               - UNKNOWN_PENALTY * n)
        assert m.score == round(old, 4)


def test_open_unknown_message_mentions_a_future_deadline():
    from datetime import date
    from app.ranking import why_unknown
    with_deadline = Listing(company="c", title="t", source_url="u", deadline=date(2027, 1, 31))
    assert why_unknown("open", with_deadline) == \
        "open (deadline 2027-01-31 not passed, but no application status stated)"
    assert why_unknown("open", Listing(company="c", title="t", source_url="u")) == \
        "open (no deadline or application status stated)"
