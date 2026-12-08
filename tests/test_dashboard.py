from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core import firebase, review_store
from core.auth import User
from core.dashboard import (ai_by_input, ai_summary, cls_summary, judge_counts, needs_attention,
                            reviewer_summary, status_counts)
from core.workflow import (
    ADMIN, REGISTRAR, REVIEWER,
    RECEIVED, ASSIGNED, IN_REVIEW, COMPLETED, RE_REVIEW,
)

PAGE = str(Path(__file__).parent.parent / "pages" / "5_dashboard.py")

ADMIN_USER = User(uid="admin1", email="a@test.com", name="관리자", role=ADMIN)
REVIEWER_USER = User(uid="rev1", email="r1@test.com", name="검토자1", role=REVIEWER)

USERS = [
    {"id": "admin1", "name": "관리자", "role": ADMIN},
    {"id": "rev1", "name": "검토자1", "role": REVIEWER},
    {"id": "rev2", "name": "", "email": "r2@test.com", "role": REVIEWER},
    {"id": "reg1", "name": "등록자", "role": REGISTRAR},
]


def case(case_id, status, assignee=None):
    return {"case_id": case_id, "status": status, "assignee": assignee}


CASES = [
    case("C1", RECEIVED),
    case("C2", ASSIGNED, "rev1"),
    case("C3", IN_REVIEW, "rev1"),
    case("C4", RE_REVIEW, "rev1"),
    case("C5", COMPLETED, "rev2"),
    case("C6", COMPLETED, "rev2"),
]


def test_status_counts():
    assert status_counts(CASES) == {RECEIVED: 1, ASSIGNED: 1, IN_REVIEW: 1,
                                    COMPLETED: 2, RE_REVIEW: 1}


def test_status_counts_empty_has_all_statuses():
    assert status_counts([]) == {RECEIVED: 0, ASSIGNED: 0, IN_REVIEW: 0,
                                 COMPLETED: 0, RE_REVIEW: 0}


def test_status_counts_skips_unknown_status():
    assert sum(status_counts([case("X", "weird")]).values()) == 0


def test_reviewer_summary():
    rows = reviewer_summary(CASES, USERS)
    assert rows == [
        {"검토 담당자": "검토자1", "배정": 1, "검토 중": 2, "완료": 0},
        {"검토 담당자": "r2@test.com", "배정": 0, "검토 중": 0, "완료": 2},
    ]


def test_reviewer_summary_only_reviewers():
    names = [r["검토 담당자"] for r in reviewer_summary(CASES, USERS)]
    assert "관리자" not in names and "등록자" not in names


def test_reviewer_with_no_cases_is_listed():
    rows = reviewer_summary([], USERS)
    assert {r["검토 담당자"] for r in rows} == {"검토자1", "r2@test.com"}
    assert all(r["배정"] == r["검토 중"] == r["완료"] == 0 for r in rows)


def test_needs_attention():
    cases = CASES + [
        case("BAD1", IN_REVIEW),
        case("BAD2", ASSIGNED, "reg1"),
        case("BAD3", "weird"),
    ]
    problems = dict(needs_attention(cases, USERS))
    assert set(problems) == {"BAD1", "BAD2", "BAD3"}
    assert "담당자가 없습니다" in problems["BAD1"]
    assert "검토 담당자 계정이 아닙니다" in problems["BAD2"]
    assert "알 수 없는 상태" in problems["BAD3"]


def test_needs_attention_ok_cases():
    assert needs_attention(CASES, USERS) == []


class FakeStore:
    def __init__(self, cases, logs, ai):
        self.cases = cases
        self.logs = logs
        self.ai = ai

    def list_cases(self):
        return [dict(c) for c in self.cases]

    def list_users(self):
        return [dict(u) for u in USERS]

    def list_recent_logs(self, limit=10):
        return sorted(self.logs, key=lambda log: log["at"], reverse=True)[:limit]

    def list_ai_histories(self, algorithm="ai_seg"):
        return [dict(h) for h in self.ai if h.get("algorithm") == algorithm]


LOGS = [
    {"case_id": "C2", "from_status": RECEIVED, "to_status": ASSIGNED, "actor": "admin1",
     "at": "2026-11-27T02:22:00+00:00", "reason": ""},
    {"case_id": "C4", "from_status": COMPLETED, "to_status": RE_REVIEW, "actor": "admin1",
     "at": "2026-11-27T02:31:00+00:00", "reason": "수치 재확인"},
]


@pytest.fixture
def fake(monkeypatch):
    def setup(cases=CASES, logs=LOGS, ai=()):
        s = FakeStore(cases, logs, ai)
        monkeypatch.setattr(review_store, "FirestoreReviewStore", lambda db: s)
        monkeypatch.setattr(firebase, "get_db", lambda: None)
        return s
    return setup


def open_page(user):
    at = AppTest.from_file(PAGE, default_timeout=10)
    if user is not None:
        at.session_state["user"] = user
    return at.run()


def all_text(at):
    return " ".join(str(e.value) for e in list(at.markdown) + list(at.info)
                    + list(at.warning) + list(at.subheader))


def test_page_needs_login(fake):
    fake()
    assert "로그인이 필요합니다" in all_text(open_page(None))


def test_page_admin_only(fake):
    fake()
    at = open_page(REVIEWER_USER)
    assert "관리자만 볼 수 있습니다" in all_text(at)
    assert len(at.metric) == 0


def test_page_shows_counts_and_tables(fake):
    fake()
    at = open_page(ADMIN_USER)
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics == {"접수": "1", "배정": "1", "검토 중": "1", "완료": "2", "재검토": "1"}
    assert "전체 6건" in all_text(at)

    reviewers = at.dataframe[0].value
    assert list(reviewers["검토 담당자"]) == ["검토자1", "r2@test.com"]

    logs = at.dataframe[1].value
    assert list(logs["시간"]) == ["2026-11-27 11:31", "2026-11-27 11:22"]
    assert list(logs["변경"]) == ["완료 → 재검토", "접수 → 배정"]
    assert list(logs["실행자"]) == ["관리자", "관리자"]
    assert list(logs["사유"]) == ["수치 재확인", "-"]


def test_page_warns_about_broken_case(fake):
    fake(cases=CASES + [case("MOCK-0002", IN_REVIEW)])
    at = open_page(ADMIN_USER)
    assert "확인이 필요한 케이스 (1)" in all_text(at)
    assert "MOCK-0002" in all_text(at)


def test_page_without_data(fake):
    fake(cases=[], logs=[])
    at = open_page(ADMIN_USER)
    assert not at.exception
    assert "전체 0건" in all_text(at)
    assert "기록이 없습니다" in all_text(at)
    assert "확인이 필요한" not in all_text(at)


def ai(case_id, mode, verdict, dice=None):
    features = {"verdict": verdict, "ai_area_mm2": 1000.0}
    if dice is not None:
        features["dice"] = dice
    return {"case_id": case_id, "algorithm": "ai_seg", "params": {"input": mode}, "features": features}


AI = [
    ai("C3", "CT+PET", "잘된 사례", 0.857),
    ai("C3", "CT+PET", "잘된 사례", 0.654),
    ai("C3", "CT", "안된 사례", 0.664),
    ai("C5", "CT+PET", "정답 없음"),
    ai("C5", "CT", "정답 없음"),
]


def test_ai_summary():
    assert ai_summary(AI) == {"실행": 5, "케이스": 2, "잘된 사례": 2, "안된 사례": 1,
                              "정답 없음": 2, "평균 Dice": 0.725}


def test_ai_summary_without_truth():
    summary = ai_summary([ai("C1", "CT", "정답 없음")])
    assert summary["정답 없음"] == 1 and summary["평균 Dice"] is None


def test_ai_summary_empty():
    assert ai_summary([]) == {"실행": 0, "케이스": 0, "잘된 사례": 0, "안된 사례": 0,
                              "정답 없음": 0, "평균 Dice": None}


def test_ai_by_input():
    assert ai_by_input(AI) == [
        {"입력": "CT+PET", "실행": 3, "정답 비교": 2, "잘된 사례": 2, "평균 Dice": 0.756},
        {"입력": "CT", "실행": 2, "정답 비교": 1, "잘된 사례": 0, "평균 Dice": 0.664},
    ]


def test_ai_by_input_missing_values():
    rows = ai_by_input([{"case_id": "C1", "algorithm": "ai_seg"}])
    assert rows == [{"입력": "-", "실행": 1, "정답 비교": 0, "잘된 사례": 0, "평균 Dice": None}]


def test_page_shows_ai_stats(fake):
    fake(ai=AI)
    at = open_page(ADMIN_USER)
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["실행"] == "5" and metrics["케이스"] == "2"
    assert metrics["잘된 사례"] == "2" and metrics["안된 사례"] == "1" and metrics["정답 없음"] == "2"
    assert metrics["평균 Dice"] == "0.725"
    table = at.dataframe[2].value
    assert list(table["입력"]) == ["CT+PET", "CT"]
    assert list(table["평균 Dice"]) == ["0.756", "0.664"]


def test_page_ai_without_truth_shows_dash(fake):
    fake(ai=[ai("C1", "PET", "정답 없음")])
    at = open_page(ADMIN_USER)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["평균 Dice"] == "-"
    assert list(at.dataframe[2].value["평균 Dice"]) == ["-"]


def test_page_without_ai(fake):
    fake()
    at = open_page(ADMIN_USER)
    assert "저장된 AI 분할 결과가 없습니다" in all_text(at)
    assert "실행" not in {m.label for m in at.metric}


def cls(case_id, hit=None, auc=None):
    features = {"top_slice": 31, "top_prob": 0.9, "n_slices": 91, "threshold": 0.4, "n_above": 10}
    if hit is not None:
        features.update({"hit": hit, "auc": auc})
    return {"case_id": case_id, "algorithm": "ai_cls", "features": features}


CLS = [cls("C3", True, 0.95), cls("C3", False, 0.81), cls("C5", True, 0.9), cls("C6"), cls("C6")]


def test_cls_summary():
    assert cls_summary(CLS) == {"실행": 5, "케이스": 3, "맞음": 2, "아님": 1, "정답 없음": 2, "평균 AUC": 0.887}


def test_cls_summary_empty():
    assert cls_summary([]) == {"실행": 0, "케이스": 0, "맞음": 0, "아님": 0, "정답 없음": 0, "평균 AUC": None}


def test_page_shows_cls_stats(fake):
    fake(ai=AI + CLS)
    at = open_page(ADMIN_USER)
    assert not at.exception
    assert "AI 종양 장 찾기" in all_text(at)
    labels = [m.label for m in at.metric]
    values = [m.value for m in at.metric]
    start = labels.index("맞음") - 2
    assert labels[start:] == ["실행", "케이스", "맞음", "아님", "정답 없음", "평균 AUC"]
    assert values[start:] == ["5", "3", "2", "1", "2", "0.887"]
    assert list(at.dataframe[2].value["입력"]) == ["CT+PET", "CT"]


def test_page_without_cls(fake):
    fake(ai=AI)
    at = open_page(ADMIN_USER)
    assert "저장된 AI 종양 장 찾기 결과가 없습니다" in all_text(at)
    assert "맞음" not in {m.label for m in at.metric}


def judged(case_id, judge):
    h = ai(case_id, "CT+PET", "정답 없음")
    h["features"]["ai_judge"] = judge
    return h


JUDGED = [judged("C3", "종양 의심"), judged("C3", "종양 의심"), judged("C5", "종양 없음"),
          judged("C5", "불확실"), ai("C6", "CT", "정답 없음")]


def test_judge_counts():
    assert judge_counts(JUDGED) == {"종양 의심": 2, "종양 없음": 1, "불확실": 1, "판정 없음": 1}


def test_judge_counts_empty():
    assert judge_counts([]) == {"종양 의심": 0, "종양 없음": 0, "불확실": 0, "판정 없음": 0}


def test_page_shows_judge_counts(fake):
    fake(ai=JUDGED)
    at = open_page(ADMIN_USER)
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["종양 의심"] == "2" and metrics["종양 없음"] == "1"
    assert metrics["불확실"] == "1" and metrics["판정 없음"] == "1"
    assert any("AI 판정은 정답 없이" in c.value for c in at.caption)


def test_page_hides_judge_without_judged_records(fake):
    fake(ai=AI)
    at = open_page(ADMIN_USER)
    assert "종양 의심" not in {m.label for m in at.metric}
    assert not any("AI 판정은 정답 없이" in c.value for c in at.caption)
