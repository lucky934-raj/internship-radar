"""Matching evaluation: offline, fixed-date and reproducible (no database or embedding model)."""
import json
from datetime import date

import numpy as np
import pytest

from app import service
from app.models import Listing, StudentProfile
from app.ranking import rank
from eval import eval_matching as em
from eval.metrics import bootstrap_ci, ndcg_at_k


def L(url, **kw):
    return Listing(company=url, title="Intern", source_url=url, **kw)


# --- metrics -------------------------------------------------------------------

def test_ndcg():
    gains = {"a": 2, "b": 1, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], gains, 5) == 1.0
    assert ndcg_at_k(["b", "a"], gains, 5) < 1.0
    assert ndcg_at_k(["c"], gains, 5) == 0.0               # relevant ones missing: filtered or not ranked
    assert ndcg_at_k(["a"], {"a": 0}, 5) is None           # nothing relevant: undefined, not 0


def test_bootstrap_ci_is_seeded():
    vals = [0.2, 0.5, 0.9, 1.0]
    assert bootstrap_ci(vals) == bootstrap_ci(vals)
    lo, hi = bootstrap_ci(vals)
    assert lo <= sum(vals) / 4 <= hi
    assert bootstrap_ci([]) is None


# --- fixed date through the real search path -------------------------------------

def test_find_matches_uses_the_given_date(monkeypatch):
    listing = L("u", deadline=date(2026, 12, 8))
    monkeypatch.setattr(service, "embed_texts", lambda texts: np.zeros((len(texts), 3)))
    monkeypatch.setattr(service.db, "nearest", lambda conn, vec, limit: [(listing, 0.5)])
    me = StudentProfile(branch="civil", skills=[])
    assert len(service.find_matches(None, me, today=date(2026, 12, 4))) == 1
    assert service.find_matches(None, me, today=date(2026, 12, 10)) == []      # deadline passed


def test_rank_weights_override_and_validation():
    me = StudentProfile(branch="civil", skills=["python"])
    ls = [L("a", skills=["python"]), L("b")]
    default = rank(ls, [0.5, 0.6], me)
    assert [m.score for m in rank(ls, [0.5, 0.6], me, weights={})] == [m.score for m in default]
    sim_only = rank(ls, [0.5, 0.6], me, weights={"similarity": 1, "skills": 0, "pay": 0, "unknown_penalty": 0})
    assert [m.listing.source_url for m in sim_only] == ["b", "a"]
    with pytest.raises(ValueError):
        rank(ls, [0.5, 0.6], me, weights={"sim": 1})


# --- offline evaluation end to end -------------------------------------------------

def T(url, **kw):
    return Listing(company=url, title=url, source_url=url, **kw)   # title = url: fake_embed tells them apart


LISTINGS = [T("ml", skills=["python", "pytorch"], remote=True),
            T("web", skills=["react"], remote=True),
            T("onsite", skills=["python"], remote=False),
            T("closed", is_open=False)]
VEC = {"ml": [1, 0, 0], "web": [0, 1, 0], "onsite": [0.8, 0, 0.6], "closed": [1, 0, 0]}


def fake_embed(texts):
    """listing_text starts with the title; every query gets one fixed vector."""
    return np.array([VEC.get((t.split() or [""])[0], [0.9, 0.1, 0.0]) for t in texts], dtype=float)


@pytest.fixture
def setup(tmp_path):
    students = tmp_path / "students.jsonl"
    rows = [{"id": "s1", "query": "ml", "profile": {"branch": "civil", "skills": ["python"], "remote_only": True},
             "relevance": {"ml": 2, "onsite": 1, "web": 0}},
            {"id": "s2", "profile": {"branch": "civil", "skills": []}, "relevance": {"web": 0}}]
    students.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return students, tmp_path / "emb.json"


def _run(students, emb, record=False, today=date(2026, 12, 4)):
    return em.run(str(students), "offline", today, 5, str(emb), record, embed=fake_embed, listings=LISTINGS)


def test_offline_run_is_reproducible_and_needs_no_model(setup):
    students, emb = setup
    with pytest.raises(em.EmbeddingMiss):
        _run(students, emb)                               # nothing stored yet: fails loudly
    _, first, meta = _run(students, emb, record=True)
    assert meta["embeddings_added"] > 0
    _, again, meta2 = _run(students, emb)                 # replay only
    assert first == again and meta2["embeddings_added"] == 0


def test_metrics_separate_filtering_from_ranking(setup):
    students, emb = setup
    _run(students, emb, record=True)
    _, res, _ = _run(students, emb)
    s1 = next(r for r in res["current"] if r["id"] == "s1")
    assert "closed" not in s1["ranked"]                   # closed listings are not searched
    assert s1["set_aside_relevant"] == ["onsite"]         # relevant but removed by remote_only
    assert s1["ranked"][0] == "ml" and s1["rr"] == 1.0
    s2 = next(r for r in res["current"] if r["id"] == "s2")
    assert s2["recall@5"] is None and s2["ndcg@5"] is None   # no relevant listing: left out
    summary = em.summarise(res["current"])
    assert summary["set_aside_relevant"] == {"k": 1, "n": 2} and summary["rr"]["n"] == 1


def test_labels_are_validated(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"profile": {"branch": "civil", "skills": []}, "relevance": {"x": 3}}) + "\n")
    with pytest.raises(em.LabelError, match="0, 1 or 2"):
        em.load_students(str(p))
    p.write_text(json.dumps({"profile": {"branch": "civil", "skills": []}, "relevance": {"nope": 1}}) + "\n")
    with pytest.raises(em.LabelError, match="not in the set"):
        em.load_students(str(p), {"ml"})
    p.write_text(json.dumps({"profile": {"branch": "civil", "skills": [], "gpa": 9}, "relevant_urls": ["ml"]}) + "\n")
    with pytest.raises(em.LabelError, match="unknown profile field"):
        em.load_students(str(p))
    p.write_text(json.dumps({"profile": {"branch": "civil", "skills": []}, "relevant_urls": ["ml"]}) + "\n")
    assert em.load_students(str(p))[0]["relevance"] == {"ml": 1}      # old format still accepted


def test_committed_example_runs_from_stored_embeddings_only():
    """What CI runs: the real seed listings and stored vectors, no embedding model."""
    def no_model(texts):
        raise AssertionError("the embedding model must not be needed")
    students, res, meta = em.run(str(em.ROOT / "eval/fixtures/students.example.jsonl"), embed=no_model)
    assert len(students) == 2 and all(s["example"] for s in students)
    assert meta["n_listings"] == 16 and meta["embeddings_added"] == 0
    assert set(res) == {"current", "similarity_only", "random"}


def test_draft_matching_labels_are_complete_and_honest():
    """Every student rates every seed listing, and the review is recorded."""
    path = em.ROOT / "eval/fixtures/matching_students.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    seed_urls = {s["source_url"] for s in json.loads((em.ROOT / "data/raw/seed_listings.json").read_text())}
    assert len(rows) >= 10 and len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert set(r["relevance"]) == seed_urls, r["id"]
        assert r["labelled_by"] == "assistant-draft"                     # who rated it stays visible
        assert r["reviewed"] is True and r["reviewed_by"] and r["reviewed_on"]
        assert r["split"] in ("dev", "test")
    assert {r["split"] for r in rows} == {"dev", "test"}

    def no_model(texts):
        raise AssertionError("stored embeddings must cover every student")
    students, res, meta = em.run(str(path), embed=no_model)
    assert meta["embeddings_added"] == 0 and len(res["current"]) == len(rows)
