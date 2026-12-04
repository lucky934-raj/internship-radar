from app.agent import _to_bool, _to_int, grounded


def test_string_arguments_are_converted():
    # llama3.2:3b sent {"k": "10", "min_stipend": "50000", "remote_only": "true"}
    assert _to_int("50000") == 50000 and _to_int("10") == 10 and _to_int(None) is None
    assert _to_int("abc") is None and _to_int("50,000") == 50000
    assert _to_bool("true") is True and _to_bool("false") is False and _to_bool(None) is None


FOUND = [{"company": "Harmony", "title": "ML Engineering Intern", "reasons": ["Remote"]},
         {"company": "Raven", "title": "AI Research Intern", "reasons": []}]


def test_answer_with_no_results_is_replaced():
    out = grounded("1. Google Cloud AI Platform Intern ...", [])
    assert "no listings" in out and "Google" not in out


def test_invented_companies_are_replaced_with_real_results():
    out = grounded("Try Microsoft AI Research Intern and Amazon SageMaker Intern.", FOUND)
    assert "Microsoft" not in out and "Harmony" in out and "Raven" in out


def test_grounded_answer_is_kept():
    ans = "Harmony's ML Engineering Intern is remote and pays Rs 50,000."
    assert grounded(ans, FOUND) == ans
