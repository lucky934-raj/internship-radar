import pytest

from eval.metrics import (OUTCOMES, coverage, decision_confusion, decision_metrics, field_accuracy,
                          field_match, field_outcomes, fmt_rate, hallucination, recall_at_k,
                          reciprocal_rank, wilson)


def test_field_match():
    assert field_match(50000, 51000)          # within 5%
    assert not field_match(50000, 60000)
    assert field_match(None, None) and not field_match(None, 5)
    assert field_match(["CS", "it"], ["it", "cs"])
    assert field_match(True, True) and not field_match(True, False)


def test_field_accuracy():
    pairs = [({"a": 1, "b": True}, {"a": 1, "b": True}), ({"a": 2, "b": False}, {"a": 1, "b": False})]
    acc = field_accuracy(pairs, ["a", "b"])
    assert acc == {"a": 0.5, "b": 1.0, "overall": 0.75}


def test_missing_gold_field_is_unlabelled_not_wrong():
    # Bug on main: a field absent from the gold record was scored as gold=None.
    acc = field_accuracy([({"a": 5, "b": 1}, {"b": 1}), ({"a": 5, "b": 2}, {"a": 5, "b": 2})], ["a", "b"])
    assert acc == {"a": 1.0, "b": 1.0, "overall": 1.0}
    assert field_accuracy([({"a": 5}, {})], ["a"]) == {"a": None, "overall": None}


def test_booleans_are_not_numbers():
    assert not field_match(True, 1) and not field_match(0, False)


def test_field_outcomes_separate_hallucination_from_misses():
    pairs = [({"f": 1}, {"f": 1}),        # correct_value
             ({"f": None}, {"f": None}),  # correct_null
             ({"f": 7}, {"f": None}),     # hallucinated
             ({"f": 2}, {"f": 1}),        # wrong_value
             ({"f": None}, {"f": 1}),     # missed
             ({"f": 9}, {})]              # unlabelled: ignored
    c = field_outcomes(pairs, "f")
    assert [c[o] for o in OUTCOMES] == [1, 1, 1, 1, 1]
    assert coverage(c) == (1, 3)          # 1 of 3 stated values recovered
    assert hallucination(c) == (2, 3)     # 2 of 3 asserted values unsupported or wrong


def test_all_none_predictions_cannot_look_good():
    pairs = [({"f": None}, {"f": 1}), ({"f": None}, {"f": None})]
    c = field_outcomes(pairs, "f")
    assert hallucination(c) == (0, 0) and coverage(c) == (0, 1)


def test_decision_metrics():
    c = decision_confusion([("no", "yes"), ("no", "unknown"), ("no", "no"), ("yes", "no"),
                            ("yes", "yes"), ("unknown", "yes"), ("unknown", "unknown")])
    m = decision_metrics(c)
    assert m["false_exclusion"] == (2, 5)   # 'no' where gold is yes/unknown
    assert m["false_inclusion"] == (1, 2)   # 'yes' where gold is no
    assert m["accuracy"] == (3, 7)
    assert m["decision_coverage"] == (2, 5)  # definite gold: yes x3, no x2; exact: (no,no), (yes,yes)
    assert m["unknown_rate"] == (2, 7)


def test_all_unknown_has_zero_false_exclusions_and_zero_coverage():
    m = decision_metrics(decision_confusion([("unknown", "yes"), ("unknown", "no"), ("unknown", "unknown")]))
    assert m["false_exclusion"] == (0, 2) and m["decision_coverage"] == (0, 2)


def test_bad_decision_value_raises():
    with pytest.raises(ValueError):
        decision_confusion([("maybe", "yes")])


def test_wilson_interval():
    assert wilson(0, 0) is None
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and 0.27 < hi < 0.29        # known value: 0.2775
    lo, hi = wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    assert fmt_rate(0, 0) == "n/a (n=0)" and fmt_rate(1, 4).startswith("1/4")


def test_ranking_metrics():
    ranked = ["x", "a", "y", "b"]
    assert recall_at_k(ranked, {"a", "b"}, 2) == 0.5
    assert reciprocal_rank(ranked, {"a", "b"}) == 0.5
    assert reciprocal_rank(ranked, {"z"}) == 0.0
