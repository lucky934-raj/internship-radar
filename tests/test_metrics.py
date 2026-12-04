from eval.metrics import field_accuracy, field_match, recall_at_k, reciprocal_rank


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


def test_ranking_metrics():
    ranked = ["x", "a", "y", "b"]
    assert recall_at_k(ranked, {"a", "b"}, 2) == 0.5
    assert reciprocal_rank(ranked, {"a", "b"}) == 0.5
    assert reciprocal_rank(ranked, {"z"}) == 0.0
