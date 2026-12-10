"""CI limits: they pass on today's results and fail when the code gets worse."""
import json

import pytest

from eval import eval_extraction, eval_matching
from eval import thresholds as th

GOLD = "eval/fixtures/extraction_gold.jsonl"
REPLAY = [GOLD, "--recorded-only", "--expect-unrecorded", "eval/recordings/unrecorded.txt"]
STUDENTS = "eval/fixtures/matching_students.jsonl"


def test_check_min_max_and_guards():
    limits = {"false_exclusion_max": 0, "decision_accuracy_min": 0.99}
    assert th.check({"false_exclusion": 0, "decision_accuracy": 0.995}, limits, 3, 3) == []
    fails = th.check({"false_exclusion": 1, "decision_accuracy": 0.98}, limits, 3, 3)
    assert len(fails) == 2 and "false_exclusion = 1" in " ".join(fails)
    assert "reviewed" in th.check({"false_exclusion": 0, "decision_accuracy": 1.0}, limits, 2, 3)[0]
    assert "no such value" in th.check({}, {"typo_max": 1}, 1, 1)[0]


def test_limit_names_are_validated(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"extraction": {"false_exclusion": 0}}))
    with pytest.raises(th.ThresholdError):
        th.load(p, "extraction")
    with pytest.raises(th.ThresholdError):
        th.load(p, "matching")


def test_committed_limits_pass_today(monkeypatch):
    monkeypatch.chdir(th.DEFAULT_PATH.parent.parent)
    eval_extraction.main(REPLAY + ["--thresholds", "--show", "0"])          # no SystemExit
    eval_matching.main([STUDENTS, "--thresholds"])


def test_extraction_limits_catch_a_regression(monkeypatch, capsys):
    """Trust every branch the model names (no grounding): 8 false exclusions, CI must fail.

    (Turning off pay grounding alone is not caught: none of the recorded model outputs
    invents a stipend, so on this data that safeguard never fires.)
    """
    monkeypatch.chdir(th.DEFAULT_PATH.parent.parent)
    import app.extract
    monkeypatch.setattr(app.extract.g, "ground_branch", lambda *a, **k: app.extract.g.OK)
    with pytest.raises(SystemExit) as e:
        eval_extraction.main(REPLAY + ["--thresholds", "--show", "0"])
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "THRESHOLDS FAILED" in out and "false_exclusion = 8" in out


def test_matching_limits_catch_a_regression(monkeypatch, capsys):
    """Rank by pay alone (ignoring the resume): CI must fail."""
    monkeypatch.chdir(th.DEFAULT_PATH.parent.parent)
    monkeypatch.setitem(eval_matching.SYSTEMS, "current",
                        {"similarity": 0.0, "skills": 0.0, "pay": 1.0, "unknown_penalty": 0.0})
    with pytest.raises(SystemExit) as e:
        eval_matching.main([STUDENTS, "--thresholds"])
    assert e.value.code == 1
    assert "THRESHOLDS FAILED" in capsys.readouterr().out


def test_unreviewed_labels_are_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(th.DEFAULT_PATH.parent.parent)
    rows = [json.loads(l) for l in open(STUDENTS)]
    rows[0]["reviewed"] = False
    p = tmp_path / "s.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit):
        eval_matching.main([str(p), "--thresholds"])
