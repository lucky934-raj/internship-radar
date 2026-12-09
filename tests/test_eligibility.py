from datetime import date

from app.eligibility import (NO, UNKNOWN, YES, all_checks, branch_check, open_check,
                             passes, pay_check, remote_check, window_check)
from app.models import Listing, StudentProfile


def L(**kw):
    return Listing(company="Co", title="Intern", source_url="u", **kw)


ME = StudentProfile(branch="Civil", skills=["python"], min_stipend=50000,
                    window_start=date(2027, 5, 15), window_end=date(2027, 7, 16))


def test_branch():
    assert branch_check(L(eligible_branches=[]), ME) == UNKNOWN
    assert branch_check(L(eligible_branches=["CS", "IT"]), ME) == NO
    assert branch_check(L(eligible_branches=["Any engineering branch"]), ME) == YES
    assert branch_check(L(eligible_branches=["Computer Science or related field"]), ME) == UNKNOWN
    assert branch_check(L(eligible_branches=["Computer Science", "related field"]), ME) == UNKNOWN
    assert branch_check(L(eligible_branches=["civil engineering"]), ME) == YES
    assert branch_check(L(eligible_branches=["all branches"]), ME) == YES
    cs = StudentProfile(branch="CSE", skills=[])
    assert branch_check(L(eligible_branches=["Circuit branches"]), cs) == YES
    assert branch_check(L(eligible_branches=["Circuit branches"]), ME) == NO


def test_window():
    assert window_check(L(duration_min=2), ME) == YES      # 2 months fits a 2-month break
    assert window_check(L(duration_min=6), ME) == NO
    assert window_check(L(), ME) == UNKNOWN
    assert window_check(L(duration_min=6, remote=True, part_time=True), ME) == YES


def test_pay():
    assert pay_check(L(stipend_min=40000, stipend_max=60000), ME) == YES
    assert pay_check(L(stipend_min=30000, stipend_max=40000), ME) == NO
    assert pay_check(L(), ME) == UNKNOWN


def test_remote():
    remote_me = StudentProfile(branch="civil", skills=[], remote_only=True)
    assert remote_check(L(remote=False), remote_me) == NO
    assert remote_check(L(remote=None), remote_me) == UNKNOWN
    assert remote_check(L(remote=False), ME) == YES


def test_open():
    today = date(2026, 12, 4)
    assert open_check(L(is_open=False), today) == NO
    assert open_check(L(deadline=date(2026, 12, 1)), today) == NO
    assert open_check(L(deadline=date(2027, 1, 31)), today) == UNKNOWN
    assert open_check(L(is_open=True), today) == YES


def test_passes_drops_only_definite_no():
    good = all_checks(L(eligible_branches=[], stipend_max=75000), ME, date(2026, 12, 4))
    assert passes(good)
    bad = all_checks(L(eligible_branches=["CS"]), ME, date(2026, 12, 4))
    assert not passes(bad)


def test_branch_named_inside_a_longer_phrase():
    cs = StudentProfile(branch="Computer Science", skills=[])
    assert branch_check(L(eligible_branches=["Bachelors in Computer Science"]), cs) == YES
    assert branch_check(L(eligible_branches=["Bachelors in Computer Science"]), ME) == NO
    assert branch_check(L(eligible_branches=["B.Tech in CSE"]), cs) == YES      # alias inside a phrase


def S(branch):
    return StudentProfile(branch=branch, skills=[])


def test_any_engineering_branch_is_a_scope_not_everyone():
    eng = L(eligible_branches=["any engineering branch"])
    assert branch_check(eng, S("civil")) == YES and branch_check(eng, S("Chemical Engineering")) == YES
    assert branch_check(eng, S("mathematics")) == NO and branch_check(eng, S("design")) == NO
    assert branch_check(eng, S("mathematics and computing")) == UNKNOWN   # unrecognised: not guessed
    assert branch_check(L(eligible_branches=["all disciplines"]), S("design")) == YES
    assert branch_check(L(eligible_branches=["any stream of engineering"]), S("design")) == NO


def test_generic_words_in_stored_rows_are_unknown_not_no():
    # Review finding 6: main stored these and read them as open-to-all; the first
    # version of this branch turned them into a definite "no".
    for item in (["engineering"], ["STEM"], ["Engineering", "STEM"]):
        for b in ("computer science", "design", "civil"):
            assert branch_check(L(eligible_branches=item), S(b)) == UNKNOWN


def test_circuit_category_spellings():
    # Review finding 2: singular / "circuital" gave a definite "no" for CS
    for item in ("circuit branch", "circuital branches", "Circuit Branches"):
        assert branch_check(L(eligible_branches=[item]), S("computer science")) == YES
        assert branch_check(L(eligible_branches=[item]), S("civil")) == NO


def test_longest_alias_wins():
    # Review finding 8: 'electronics' inside 'Electrical and Electronics Engineering'
    eee = L(eligible_branches=["Electrical and Electronics Engineering"])
    assert branch_check(eee, S("electrical")) == YES and branch_check(eee, S("electronics")) == NO
    ep = L(eligible_branches=["Engineering Physics"])
    assert branch_check(ep, S("physics")) == NO and branch_check(ep, S("Engineering Physics")) == YES
    assert branch_check(L(eligible_branches=["Statistics", "related field"]), S("statistics")) == YES


def test_whole_words_only():
    bio = L(eligible_branches=["Biochemical Engineering"])
    assert branch_check(bio, S("chemical")) == NO                         # main said yes
    assert branch_check(L(eligible_branches=["Electrical and Electronics Engineering"]), S("electrical")) == YES


def test_circuit_category_with_an_unrecognised_branch_is_unknown():
    circuit = L(eligible_branches=["Computer Science", "ECE", "circuit branches"])
    assert branch_check(circuit, S("information technology")) == YES
    assert branch_check(circuit, S("civil")) == NO
    assert branch_check(circuit, S("mathematics and computing")) == UNKNOWN


def test_unrecognised_branch_is_unknown_against_a_named_list_too():
    # Owner decision: "Mathematics and Computing" is unknown, not no, wherever its
    # coverage cannot be told -- also against a named list such as Salesforce's.
    named = L(eligible_branches=["Computer Science", "Information Technology", "ECE", "EEE"])
    assert branch_check(named, S("mathematics and computing")) == UNKNOWN
    assert branch_check(named, S("civil")) == NO              # recognised and not named: still no
    assert branch_check(named, S("mathematics")) == NO
    assert branch_check(named, S("information technology")) == YES
