"""End-to-end extraction eval with recorded fake model outputs (no Ollama needed)."""
import json
from pathlib import Path

import pytest

from eval import eval_extraction as ev
from eval.metrics import decision_metrics

ROOT = Path(__file__).resolve().parent.parent
TEXT_A = ("Alpha Labs - ML Intern. Remote. Stipend: Rs. 40,000 per month. 3 months, full-time. "
          "Open to B.Tech students in Computer Science or IT. Apply by 2027-01-31.")
TEXT_B = "Beta Co - Intern. Bengaluru office. 6 months. Build it with Python."

ROWS = [
    {"id": "a", "subset": "synthetic_adversarial", "reviewed": True, "text": TEXT_A,
     "gold": {"stipend_min": 40000, "stipend_max": 40000, "duration_min": 3, "duration_max": 3,
              "remote": True, "part_time": False, "deadline": "2027-01-31", "is_open": None,
              "branch": {"policy": "restricted", "branches": ["computer science", "information technology"]}}},
    {"id": "b", "subset": "real_summary", "reviewed": False, "text": TEXT_B,
     "gold": {"duration_min": 6, "duration_max": 6, "remote": None, "part_time": None,
              "branch": {"policy": "not_stated"}}},      # stipend/deadline/is_open deliberately unlabelled
]
REPLIES = {
    TEXT_A: {"company": "Alpha Labs", "title": "ML Intern", "stipend_text": "Rs. 40,000 per month",
             "duration_text": "3 months", "remote": True, "part_time": False, "location": None,
             "eligible_branches": ["Computer Science", "IT"], "skills": [], "deadline": "2027-01-31",
             "is_open": None},
    # the model invents an IT restriction from "Build it with Python" and calls it part-time
    TEXT_B: {"company": "Beta Co", "title": "Intern", "stipend_text": None, "duration_text": "6 months",
             "remote": None, "part_time": True, "location": None, "eligible_branches": ["IT"],
             "skills": [], "deadline": None, "is_open": None},
}


class FakeOllama:
    model = "fake:1b"

    def chat(self, messages, format=None):
        text = next(t for t in REPLIES if t in messages[-1]["content"])
        return {"role": "assistant", "content": json.dumps(REPLIES[text])}


@pytest.fixture
def labels(tmp_path):
    p = tmp_path / "labels.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    return str(p)


def _run(labels, tmp_path, mode, inner=None):
    return ev.run([labels], mode=mode, recordings=str(tmp_path / "rec.jsonl"), model="fake:1b",
                  inner=inner)


def test_record_then_replay_gives_identical_results(labels, tmp_path):
    rows, recorded, meta = _run(labels, tmp_path, "record", FakeOllama())
    _, replayed, _ = _run(labels, tmp_path, "replay")
    assert ev.to_json(rows, recorded, meta)["groups"] == ev.to_json(rows, replayed, meta)["groups"]


def test_replay_without_recordings_fails_loudly(labels, tmp_path):
    with pytest.raises(SystemExit) as e:
        _run(labels, tmp_path, "replay")
    assert "No recorded output for 2 listing(s)" in str(e.value)


class FlakyOllama(FakeOllama):
    """Times out on listing b, like the throttled machine during the first real recording."""

    def chat(self, messages, format=None):
        if TEXT_B in messages[-1]["content"]:
            raise TimeoutError("timed out")
        return super().chat(messages, format)


def test_timeouts_fail_the_run_and_rerun_fills_only_the_gap(labels, tmp_path):
    with pytest.raises(SystemExit) as e:
        _run(labels, tmp_path, "record", FlakyOllama())
    assert "1 model call(s) failed" in str(e.value)
    rec = tmp_path / "rec.jsonl"
    assert len(rec.read_text().splitlines()) == 1             # the good one was kept
    _run(labels, tmp_path, "record", FakeOllama())            # re-run fills the gap
    assert len(rec.read_text().splitlines()) == 2
    _run(labels, tmp_path, "replay")                          # and replay is now complete


def test_recorded_only_scores_the_recorded_subset_and_says_so(labels, tmp_path, capsys):
    with pytest.raises(SystemExit):
        _run(labels, tmp_path, "record", FlakyOllama())        # leaves only listing a recorded
    rows, res, meta = ev.run([labels], mode="replay", recordings=str(tmp_path / "rec.jsonl"),
                             model="fake:1b", recorded_only=True)
    assert [r["id"] for r in rows] == ["a"] and meta["unrecorded"] == ["b"] and res["all"]["n"] == 1
    ev.print_report(rows, res, meta)
    assert "only 1 of 2 labelled listings have recorded LLM outputs" in capsys.readouterr().out


def test_stale_recordings_cannot_pass_as_recorded_only(labels, tmp_path):
    """CI's guard: if a prompt/schema change makes recordings stale, every listing becomes
    'unrecorded'; --recorded-only alone would then score nothing and still succeed."""
    with pytest.raises(SystemExit):
        _run(labels, tmp_path, "record", FlakyOllama())        # only listing a recorded
    kw = dict(mode="replay", recordings=str(tmp_path / "rec.jsonl"), model="fake:1b", recorded_only=True)
    ev.run([labels], expect_unrecorded={"b"}, **kw)          # matches: fine
    with pytest.raises(SystemExit) as e:
        ev.run([labels], expect_unrecorded=set(), **kw)
    assert "missing but expected recorded: ['b']" in str(e.value)
    with pytest.raises(SystemExit) as e:                      # stale: a different model key misses everything
        ev.run([labels], **(kw | {"model": "fake:2b"}), expect_unrecorded={"b"})
    assert "missing but expected recorded: ['a']" in str(e.value)


def test_committed_unrecorded_list_matches_the_gold_file():
    root = Path(__file__).resolve().parent.parent
    listed = {ln.split("#")[0].strip() for ln in (root / "eval/recordings/unrecorded.txt").read_text().splitlines()}
    listed.discard("")
    gold = {json.loads(l)["id"] for l in (root / "eval/fixtures/extraction_gold.jsonl").open()}
    assert listed <= gold and len(listed) == 7


def test_all_unknown_floor_is_visible(labels, tmp_path):
    _, res, _ = _run(labels, tmp_path, "record", FakeOllama())
    floor = decision_metrics(res["all"]["systems"]["all_unknown"]["decisions"]["all"])
    assert floor["false_exclusion"][0] == 0                  # "safe"...
    assert floor["decision_coverage"][0] == 0                # ...but useless, and the report shows both
    assert floor["unknown_rate"][0] == floor["unknown_rate"][1]


def test_unlabelled_fields_are_not_scored(labels, tmp_path):
    _, res, _ = _run(labels, tmp_path, "record", FakeOllama())
    b_only = res["real_summary"]["systems"]["current"]["fields"]
    assert sum(b_only["stipend_min"].values()) == 0 and sum(b_only["deadline"].values()) == 0
    checks = {c for c, cnt in res["real_summary"]["systems"]["current"]["decisions"].items()
              if c != "all" and sum(cnt.values())}
    assert checks == {"branch", "window", "remote"}          # pay/open need labels b doesn't have


def test_raw_llm_and_current_are_scored_on_the_same_output(labels, tmp_path):
    _, res, _ = _run(labels, tmp_path, "record", FakeOllama())
    raw = res["real_summary"]["systems"]["raw_llm"]["fields"]
    # raw_llm keeps the invented IT restriction and part_time=True: both are hallucinations
    assert raw["branch_policy"]["hallucinated"] == 1 and raw["part_time"]["hallucinated"] == 1
    excl = res["real_summary"]["systems"]["raw_llm"]["false_exclusions"]
    assert any(check == "branch" and probe == "civil" for _, check, probe, _, _ in excl)


def test_subsets_are_reported_separately_with_review_counts(labels, tmp_path):
    _, res, _ = _run(labels, tmp_path, "record", FakeOllama())
    assert set(res) == {"synthetic_adversarial", "real_summary", "all"}
    assert (res["all"]["n"], res["all"]["reviewed"]) == (2, 1)


def test_report_header_and_json(labels, tmp_path, capsys):
    rows, res, meta = _run(labels, tmp_path, "record", FakeOllama())
    ev.print_report(rows, res, meta)
    out = capsys.readouterr().out
    assert "Not production accuracy" in out and "1 real, 1 synthetic adversarial" in out
    assert "WARNING: 1 of 2 listings are not marked human-reviewed" in out
    report = ev.to_json(rows, res, meta)
    json.dumps(report, default=str)                          # serialisable
    assert report["note"].startswith("Evaluation-set performance")


@pytest.mark.parametrize("bad, msg", [
    ({"gold": {"eligible_branches": ["CS"]}}, "old format"),
    ({"gold": {"stipend": 5}}, "unknown gold fields"),
    ({"gold": {"deadline": "31 Jan"}}, "YYYY-MM-DD"),
    ({"gold": {"remote": "yes"}}, "true, false or null"),
    ({"gold": {"branch": {"policy": "restricted"}}}, "bad gold branch"),
    ({"subset": "real"}, "subset must be"),
    ({"expected_branch_decisions": {"civil": "maybe"}}, "yes/no/unknown"),
])
def test_label_validation(tmp_path, bad, msg):
    row = {"id": "x", "subset": "synthetic_adversarial", "text": "t", "gold": {}} | bad
    p = tmp_path / "l.jsonl"
    p.write_text(json.dumps(row) + "\n")
    with pytest.raises(ev.LabelError, match=msg):
        ev.load_labels([str(p)])


def test_duplicate_ids_rejected(tmp_path):
    p = tmp_path / "l.jsonl"
    row = json.dumps({"id": "x", "subset": "real_summary", "text": "t", "gold": {}})
    p.write_text(row + "\n" + row + "\n")
    with pytest.raises(ev.LabelError, match="duplicate"):
        ev.load_labels([str(p)])


def test_compare_refuses_reports_on_different_labels(labels, tmp_path):
    from eval import compare
    rows, res, meta = _run(labels, tmp_path, "record", FakeOllama())
    a = ev.to_json(rows, res, meta)
    b = json.loads(json.dumps(a, default=str))
    compare._check_comparable(a, b)                           # same inputs: fine
    b["meta"]["labels_sha256"] = ["edited"]
    with pytest.raises(SystemExit, match="labels_sha256"):
        compare._check_comparable(a, b)


def test_shipped_example_labels_are_valid():
    rows = ev.load_labels([str(ROOT / "eval" / "labels.example.jsonl")])
    assert [r["gold"]["branch"]["policy"] for r in rows] == ["restricted", "restricted"]
