"""Agent loop with a scripted fake model and a fake database (no Ollama, no Postgres)."""
import json
from datetime import date

import pytest

from app import agent, service
from app.models import Listing, StudentProfile


def test_string_arguments_are_converted():
    # llama3.2:3b sent {"k": "10", "min_stipend": "50000", "remote_only": "true"}
    assert agent._to_int("50000") == 50000 and agent._to_int("10") == 10 and agent._to_int(None) is None
    assert agent._to_int("abc") is None and agent._to_int("50,000") == 50000
    assert agent._to_int("inf") is None and agent._to_int(True) is None
    assert agent._to_bool("true") is True and agent._to_bool("false") is False and agent._to_bool(None) is None


# --- fakes ---------------------------------------------------------------------------

def listings():
    return {1: Listing(id=1, company="Harmony", title="ML Engineering Intern", source_url="https://h",
                       stipend_min=50000, stipend_max=50000, duration_min=6, duration_max=6, remote=True),
            2: Listing(id=2, company="Cheapco", title="ML Intern", source_url="https://c",
                       stipend_min=5000, stipend_max=5000, remote=False),
            3: Listing(id=3, company="Raven", title="AI Research Intern", source_url="https://r",
                       stipend_min=50000, stipend_max=80000, duration_min=3, duration_max=6, remote=True),
            4: Listing(id=4, company="Closedco", title="AI Intern", source_url="https://x",
                       stipend_min=90000, stipend_max=90000, is_open=False, remote=True)}


@pytest.fixture
def db(monkeypatch):
    L = listings()
    monkeypatch.setattr(service.db, "nearest", lambda conn, vec, limit: [(l, 0.5) for l in L.values()
                                                                        if l.is_open is not False])
    monkeypatch.setattr(service, "embed_texts", lambda texts: [[0.0]])
    monkeypatch.setattr(agent.db, "get", lambda conn, i: L.get(i))
    return L


class Fake:
    """Replays scripted replies; the last reply answers the 'choose listings' step."""
    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def chat(self, messages, tools=None, format=None, **kw):
        self.calls.append({"tools": tools is not None, "format": format is not None,
                           "last": messages[-1]})
        r = self.script.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def call(name, args):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


def say(text=""):
    return {"role": "assistant", "content": text}


def pick(*items):
    return say(json.dumps({"suggestions": [dict(listing_id=i, why=w) for i, w in items]}))


ME = StudentProfile(branch="computer science", skills=["python"], min_stipend=40000, remote_only=True)
ANY = StudentProfile(branch="computer science", skills=["python"])


def tool_results(fake):
    return [json.loads(c["last"]["content"]) for c in fake.calls if c["last"].get("role") == "tool"]


# --- 1. parsing inside the error handler ----------------------------------------------

def test_malformed_json_arguments_go_back_to_the_model(db):
    fake = Fake(call("search_listings", '{"query": "ml",}'),
                call("search_listings", '{"query": "ml"}'), say(), pick((1, "Remote ML work.")))
    r = agent.run("ml", ME, None, fake)
    assert r["trace"][0]["ok"] is False and "not valid JSON" in r["trace"][0]["error"]
    assert r["trace"][1]["ok"] is True and r["answer_source"] == "model"
    assert "not valid JSON" in tool_results(fake)[0]["error"]


@pytest.mark.parametrize("bad_call", [{"function": {}}, {"nope": 1}, "garbage",
                                      {"function": {"name": "search_listings", "arguments": "[1, 2]"}},
                                      {"function": {"name": "delete_everything", "arguments": {}}}])
def test_malformed_tool_calls_never_crash(db, bad_call):
    fake = Fake({"role": "assistant", "content": "", "tool_calls": [bad_call]}, say())
    r = agent.run("ml", ME, None, fake)
    assert r["trace"][0]["ok"] is False and r["trace"][0]["error"]
    assert r["answer_source"] == "none" and r["suggestions"] == []


def test_model_unreachable_returns_a_clean_answer(db):
    r = agent.run("ml", ME, None, Fake(ConnectionError("ollama down")))
    assert r["answer_source"] == "error" and "could not reach" in r["answer"]
    fake = Fake(call("search_listings", {"query": "ml"}), TimeoutError())
    r = agent.run("ml", ME, None, fake)
    assert r["answer_source"] == "fallback" and "Harmony" in r["answer"]      # what was found survives


def test_a_failing_tool_is_reported_not_raised(db, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("db gone")
    monkeypatch.setattr(service.db, "nearest", boom)
    r = agent.run("ml", ME, None, Fake(call("search_listings", {"query": "ml"}), say()))
    assert r["trace"][0] == {**r["trace"][0], "ok": False, "error": "tool failed: RuntimeError"}


# --- 2. application-level argument rules -----------------------------------------------

def test_model_cannot_loosen_the_students_limits(db):
    fake = Fake(call("search_listings", {"query": "ml", "min_stipend": 0, "remote_only": False}),
                say(), pick((2, "Cheap but fine."), (1, "Remote ML.")))
    r = agent.run("ml", ME, None, fake)
    assert r["trace"][0]["args"] == {"query": "ml", "k": 5, "min_stipend": 40000, "remote_only": True}
    assert len(r["trace"][0]["notes"]) == 2
    assert r["trace"][0]["listing_ids"] == [3, 1]                     # Cheapco (on-site, Rs 5,000) filtered
    assert "Cheapco" not in r["answer"] and [s["company"] for s in r["suggestions"]] == ["Harmony"]


def test_model_can_tighten_the_students_limits(db):
    r = agent.run("ml", ANY, None, Fake(call("search_listings", {"query": "ml", "min_stipend": "60000",
                                                                 "remote_only": "true"}), say(), pick()))
    assert r["trace"][0]["args"]["min_stipend"] == 60000 and r["trace"][0]["args"]["remote_only"] is True
    assert r["trace"][0]["listing_ids"] == [3]                        # only Raven reaches 60k


@pytest.mark.parametrize("args, msg", [({"query": ""}, "non-empty"), ({"query": "x" * 301}, "longer"),
                                        ({"query": "ml", "k": "lots"}, "whole number"),
                                        ({"query": "ml", "min_stipend": -5}, "0 to"),
                                        ({"query": "ml", "min_stipend": 10**9}, "0 to"),
                                        ({"query": "ml", "remote_only": "maybe"}, "true or false"),
                                        ({"query": "ml", "sql": "drop"}, "unknown argument")])
def test_bad_search_arguments_are_rejected(db, args, msg):
    r = agent.run("ml", ANY, None, Fake(call("search_listings", args), say()))
    assert msg in r["trace"][0]["error"]


def test_k_is_clamped_with_a_note(db):
    r = agent.run("ml", ANY, None, Fake(call("search_listings", {"query": "ml", "k": 50}), say(), pick()))
    assert r["trace"][0]["args"]["k"] == 10 and "outside 1-10" in r["trace"][0]["notes"][0]


def test_listing_ids_must_come_from_a_search(db):
    fake = Fake(call("get_listing", {"listing_id": 4}), say("Closedco pays 90000, apply now!"))
    r = agent.run("ml", ME, None, fake)
    assert "not returned by search_listings" in r["trace"][0]["error"]
    assert "Closedco" not in r["answer"] and r["answer_source"] == "none"


# --- 3. evidence from every tool --------------------------------------------------------

def test_get_listing_and_check_eligibility_are_kept_as_evidence(db, monkeypatch):
    real = agent.all_checks
    monkeypatch.setattr(agent, "all_checks",          # pretend the full check rules Raven out
                        lambda l, p: {**real(l, p), "branch": "no"} if l.id == 3 else real(l, p))
    fake = Fake(call("search_listings", {"query": "ml"}), call("get_listing", {"listing_id": 1}),
                call("check_eligibility", {"listing_id": 3}), say(), pick((1, "Remote ML work."), (3, "Research.")))
    r = agent.run("ml", ME, None, fake)
    assert [t["listing_ids"] for t in r["trace"]] == [[3, 1], [1], [3]]
    assert [s["company"] for s in r["suggestions"]] == ["Harmony"]       # Raven: the check said no
    assert r["suggestions"][0]["checks"]["remote"] == "yes"           # checks run even if not asked for


def test_unknown_checks_are_listed_for_the_student(db):
    fake = Fake(call("search_listings", {"query": "ml"}), call("check_eligibility", {"listing_id": 1}),
                say(), pick((1, "Remote ML work.")))
    s = agent.run("ml", ME, None, fake)["suggestions"][0]
    assert s["checks"]["branch"] == "unknown" and any("branch" in u for u in s["still_unknown"])
    assert "Check: branch" in agent.render([s])


# --- 4. facts come from the evidence, not the model ---------------------------------------

def test_invented_facts_never_reach_the_answer(db):
    fake = Fake(call("search_listings", {"query": "ml"}), say("Harmony pays Rs 2,00,000 for 2 months."),
                pick((1, "Pays Rs 2,00,000 for 2 months, better than Raven."), (99, "Google AI Intern")))
    r = agent.run("ml", ME, None, fake)
    assert r["answer_source"] == "model" and len(r["suggestions"]) == 1
    assert "2,00,000" not in r["answer"] and "Google" not in r["answer"]
    assert "Rs 50,000 a month" in r["answer"] and "6 months" in r["answer"] and "https://h" in r["answer"]
    assert r["suggestions"][0]["why_from"] == "ranking"           # the model's sentence had numbers
    assert "Check" not in r["suggestions"][0]["why"]                # unknowns are listed separately


def test_models_reason_is_kept_when_it_states_no_facts(db):
    r = agent.run("ml", ME, None, Fake(call("search_listings", {"query": "ml"}), say(),
                                       pick((3, "Hands-on model training with PyTorch."))))
    s = r["suggestions"][0]
    assert s["why"] == "Hands-on model training with PyTorch." and s["why_from"] == "model"
    assert s["pay"] == "Rs 50,000-80,000 a month" and s["duration"] == "3-6 months"


@pytest.mark.parametrize("final", [say("not json"), say('{"suggestions": "x"}'), pick((99, "ghost")),
                                   ConnectionError()])
def test_unusable_choice_falls_back_to_evidence(db, final):
    r = agent.run("ml", ME, None, Fake(call("search_listings", {"query": "ml"}), say(), final))
    assert r["answer_source"] == "fallback"
    assert [s["company"] for s in r["suggestions"]] == ["Raven", "Harmony"]     # search order


def test_company_names_match_whole_words_only(db):
    ev = agent.Evidence()
    for l in listings().values():
        ev.add(l)
    assert agent.safe_why("A craven choice", 1, ev) == "A craven choice"       # 'Raven' inside a word
    assert agent.safe_why("Better than Raven", 1, ev) is None


def test_no_search_and_no_results_are_different_messages(db):
    assert "could not search" in agent.run("hi", ME, None, Fake(say("Try Google!")))["answer"]
    r = agent.run("ml", StudentProfile(branch="cs", skills=[], min_stipend=999999), None,
                  Fake(call("search_listings", {"query": "ml"}), say("Try Google!")))
    assert "found no listings" in r["answer"] and "Google" not in r["answer"]


def test_step_limit_still_answers_from_evidence(db):
    fake = Fake(*[call("search_listings", {"query": "ml"})] * agent.MAX_STEPS, pick((1, "Remote ML.")))
    r = agent.run("ml", ME, None, fake)
    assert r["answer"].startswith("Stopped after too many steps") and "Harmony" in r["answer"]
