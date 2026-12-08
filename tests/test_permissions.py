"""권한 통합 테스트 (역할1) — docs/permissions.md 표와 1:1로 맞춘다.

확인하는 것
  1) 메뉴: 역할마다 보이는 화면이 표와 같은지
  2) 화면: 메뉴에 없는 역할이 화면 파일을 직접 열어도 막히는지 (영상처리·검토 업무·진행 현황)
  3) 기능: 케이스 등록, 영상 등록, 상태 변경 5가지, 메모·리포트, 처리 이력 저장을
     모든 역할(+ 로그인 안 함, 알 수 없는 역할)로 시도했을 때 표와 같이 허용/거절되는지
  4) 거절된 요청은 DB·저장 폴더에 아무것도 쓰지 않는지

Firestore·Firebase 없이 돌아간다 (가짜 저장소 사용).
"""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from core import memos
from core.auth import User
from core.cases import check_can_create, create_case
from core.history import check_can_save_history, save_history
from core.images import check_can_register, register_group
from core.menu import menu_for
from core.workflow import (ASSIGNED, COMPLETED, IN_REVIEW, RE_REVIEW, RECEIVED, change_status,
                           check_can_edit_memo, check_transition)

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------
# 시험에 쓰는 사용자 (배정된 검토 담당자는 u-rev)
# ---------------------------------------------------------------
USERS = {
    "registrar": User("u-reg", "reg@test.com", "등록자", "registrar"),
    "reviewer(배정됨)": User("u-rev", "rev@test.com", "검토자", "reviewer"),
    "reviewer(다른 사람)": User("u-rev2", "rev2@test.com", "검토자2", "reviewer"),
    "admin": User("u-adm", "adm@test.com", "관리자", "admin"),
    "로그인 안 함": None,
    "알 수 없는 역할": User("u-x", "x@test.com", "손님", "guest"),
}
ASSIGNEE = "u-rev"


def case(status):
    return {"case_id": "CASE-900", "status": status, "assignee": None if status == RECEIVED else ASSIGNEE}


def allowed_only(*who):
    """표의 한 줄: who에 있는 사용자만 True"""
    return {name: name in who for name in USERS}


# ---------------------------------------------------------------
# docs/permissions.md 2장 "기능별 권한" 표
# ---------------------------------------------------------------
EXPECTED = {
    "케이스 등록": allowed_only("registrar", "admin"),
    "영상 등록": allowed_only("registrar", "admin"),
    "검토자 배정 (접수→배정)": allowed_only("admin"),
    "검토 시작 (배정→검토 중)": allowed_only("reviewer(배정됨)"),
    "검토 완료 (검토 중→완료)": allowed_only("reviewer(배정됨)"),
    "재검토 요청 (완료→재검토)": allowed_only("admin"),
    "재검토 시작 (재검토→검토 중)": allowed_only("reviewer(배정됨)"),
    "메모·리포트 작성/수정": allowed_only("reviewer(배정됨)"),
    "처리 이력 저장": allowed_only("reviewer(배정됨)"),
}


def try_action(action, user):
    """각 기능의 권한 검사 함수를 실제로 호출한다. 권한 외 조건(영상 수, 리포트, 사유)은 모두 채워 둔다."""
    if action == "케이스 등록":
        return check_can_create(user)[0]
    if action == "영상 등록":
        return check_can_register(user)[0]
    if action == "검토자 배정 (접수→배정)":
        return check_transition(case(RECEIVED), ASSIGNED, user, assignee_uid=ASSIGNEE,
                                assignee_role="reviewer", image_count=1)[0]
    if action == "검토 시작 (배정→검토 중)":
        return check_transition(case(ASSIGNED), IN_REVIEW, user)[0]
    if action == "검토 완료 (검토 중→완료)":
        return check_transition(case(IN_REVIEW), COMPLETED, user, has_report=True)[0]
    if action == "재검토 요청 (완료→재검토)":
        return check_transition(case(COMPLETED), RE_REVIEW, user, reason="윤곽 재확인 필요")[0]
    if action == "재검토 시작 (재검토→검토 중)":
        return check_transition(case(RE_REVIEW), IN_REVIEW, user)[0]
    if action == "메모·리포트 작성/수정":
        return check_can_edit_memo(case(IN_REVIEW), user)[0]
    if action == "처리 이력 저장":
        return check_can_save_history(case(IN_REVIEW), user)[0]
    raise AssertionError(action)


@pytest.mark.parametrize("action", EXPECTED)
@pytest.mark.parametrize("who", USERS)
def test_기능별_권한표(action, who):
    assert try_action(action, USERS[who]) is EXPECTED[action][who], f"{who} → {action}"


@pytest.mark.parametrize("status", [RE_REVIEW])
def test_재검토_상태에서도_배정된_검토자만_메모와_이력(status):
    for who, user in USERS.items():
        expected = who == "reviewer(배정됨)"
        assert check_can_edit_memo(case(status), user)[0] is expected, who
        assert check_can_save_history(case(status), user)[0] is expected, who


@pytest.mark.parametrize("status", [RECEIVED, ASSIGNED, COMPLETED])
def test_검토_중이_아니면_배정된_검토자도_메모와_이력_불가(status):
    user = USERS["reviewer(배정됨)"]
    assert check_can_edit_memo(case(status), user)[0] is False
    assert check_can_save_history(case(status), user)[0] is False


def test_검토_담당자가_아닌_사람에게는_배정_불가():
    ok, msg = check_transition(case(RECEIVED), ASSIGNED, USERS["admin"], assignee_uid="u-reg",
                               assignee_role="registrar", image_count=1)
    assert not ok and "검토 담당자에게만" in msg


# ---------------------------------------------------------------
# 1) 메뉴 — docs/permissions.md 1장 "화면별 권한" 표
# ---------------------------------------------------------------
PAGES = {
    "워크리스트": ("reviewer", "admin"),          # UI 시험본 (로컬 시연용)
    "판독 뷰어": ("reviewer", "admin"),
    "케이스": ("registrar", "reviewer", "admin"),
    "뷰어 · PET/CT 융합": ("registrar", "reviewer", "admin"),
    "영상처리 · ROI": ("reviewer", "admin"),
    "검토 업무": ("reviewer", "admin"),
    "진행 현황": ("admin",),
}


@pytest.mark.parametrize("role", ["registrar", "reviewer", "admin", "guest"])
def test_메뉴_권한표(role):
    shown = {title for items in menu_for(role).values() for _, title, _ in items}
    assert shown == {title for title, roles in PAGES.items() if role in roles}


# ---------------------------------------------------------------
# 2) 화면 파일을 직접 열어도 막히는지 (메뉴 숨김과 별개의 두 번째 잠금)
# ---------------------------------------------------------------
GUARDED = [
    ("pages/6_reading.py", "registrar"),
    ("pages/7_worklist.py", "registrar"),
    ("pages/3_processing.py", "registrar"),
    ("pages/3_processing.py", "guest"),
    ("pages/4_review.py", "registrar"),
    ("pages/4_review.py", "guest"),
    ("pages/5_dashboard.py", "registrar"),
    ("pages/5_dashboard.py", "reviewer"),
    ("pages/5_dashboard.py", "guest"),
]


def open_page(page, user):
    at = AppTest.from_file(str(ROOT / page), default_timeout=30)
    at.secrets["storage_dir"] = "./data/storage"      # 실제 secrets.toml을 쓰지 않음
    if user is not None:
        at.session_state["user"] = user
    return at.run()


@pytest.mark.parametrize("page, role", GUARDED)
def test_권한_없는_역할은_화면_직접_접근_거절(page, role):
    at = open_page(page, User("u-x", "x@test.com", "x", role))
    assert not at.exception
    messages = [m.value for m in [*at.error, *at.info]]
    assert any("만 " in m for m in messages), messages       # "…만 사용할 수 있습니다/볼 수 있습니다"
    assert len(at.selectbox) == 0 and len(at.text_input) == 0 and len(at.button) == 0


@pytest.mark.parametrize("page", ["pages/1_cases.py", "pages/2_viewer.py", "pages/3_processing.py",
                                  "pages/4_review.py", "pages/5_dashboard.py"])
def test_로그인_안_하면_모든_화면_거절(page):
    at = open_page(page, None)
    assert not at.exception
    assert any("로그인" in w.value for w in at.warning)
    assert len(at.selectbox) == 0 and len(at.button) == 0


# ---------------------------------------------------------------
# 4) 거절된 요청은 아무것도 쓰지 않는다
# ---------------------------------------------------------------
class SpyStore:
    """읽기는 정해진 값을 돌려주고, 그 밖의 모든 호출(쓰기)은 writes에 기록한다."""

    def __init__(self, case_doc=None):
        self.case_doc = case_doc
        self.writes = []

    def get_case(self, case_id):
        return dict(self.case_doc) if self.case_doc else None

    def count_images(self, case_id):
        return 1

    def has_report(self, case_id):
        return True

    def get_user_role(self, uid):
        return "reviewer"

    def list_memos(self, case_id):
        return []

    def get_memo(self, memo_id):
        return {"case_id": "CASE-900", "content": "이전 내용", "edit_log": []}

    def series_exists(self, case_id, series_uid):
        return False

    def exists(self, doc_id):
        return False

    def __getattr__(self, name):
        def write(*args, **kwargs):
            self.writes.append(name)
            return True
        return write


DENIED = ["registrar", "reviewer(다른 사람)", "로그인 안 함", "알 수 없는 역할"]


@pytest.mark.parametrize("who", DENIED)
def test_거절된_상태변경은_DB에_안_씀(who):
    store = SpyStore(case(IN_REVIEW))
    ok, _ = change_status(store, "CASE-900", COMPLETED, USERS[who], expected_from=IN_REVIEW)
    assert ok is False and store.writes == []


@pytest.mark.parametrize("who", DENIED)
def test_거절된_메모는_DB에_안_씀(who):
    store = SpyStore(case(IN_REVIEW))
    assert memos.write_memo(store, "m1", "CASE-900", USERS[who], "메모")[0] is False
    assert memos.edit_memo(store, "m1", USERS[who], "새 내용")[0] is False
    assert store.writes == []


@pytest.mark.parametrize("who", ["reviewer(배정됨)", "로그인 안 함", "알 수 없는 역할"])
def test_거절된_케이스_등록과_영상_등록은_아무것도_안_씀(who, tmp_path):
    store = SpyStore()
    assert create_case(store, USERS[who], "CASE-900", "STS_001", "PET/CT", "2026-12-01")[0] is False
    assert register_group(store, tmp_path, USERS[who], {"case_id": "CASE-900"}, None)[0] is False
    assert store.writes == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("who", ["registrar", "admin", "reviewer(다른 사람)", "로그인 안 함"])
def test_거절된_처리이력은_DB와_파일에_안_씀(who, tmp_path):
    store = SpyStore()
    ok, _, history_id = save_history(
        store, tmp_path, USERS[who], case(IN_REVIEW), image_id="img1", slice_index=0,
        algorithm="otsu", params={}, window=None, roi=None, features={},
        result_image=np.zeros((4, 4), np.uint8), history_id="h1")
    assert ok is False and history_id is None
    assert store.writes == [] and list(tmp_path.iterdir()) == []
