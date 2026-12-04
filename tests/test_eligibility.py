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
