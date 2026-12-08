"""계정 만들기 스크립트 테스트 (역할1) — Firebase 없이 입력 검사와 저장할 문서만 확인한다."""
from datetime import datetime, timezone

import pytest

from core.auth import ROLES as APP_ROLES
from scripts.create_user import ROLES, check_input, main, user_doc


def test_roles_match_app():
    assert set(ROLES) == set(APP_ROLES)


def test_good_input_has_no_problems():
    assert check_input("reviewer1@test.com", "검토자1", "reviewer", "abc123") == []


@pytest.mark.parametrize("email, name, role, password, word", [
    ("reviewer1", "검토자1", "reviewer", "abc123", "이메일"),
    ("r@test.com", "  ", "reviewer", "abc123", "이름"),
    ("r@test.com", "검토자1", "doctor", "abc123", "역할"),
    ("r@test.com", "검토자1", "reviewer", "12345", "비밀번호"),
])
def test_bad_input_is_explained(email, name, role, password, word):
    problems = check_input(email, name, role, password)
    assert len(problems) == 1 and word in problems[0]


def test_user_doc_matches_firestore_schema():
    doc = user_doc(" Admin1@Test.com ", " 관리자1 ", "admin", datetime(2026, 12, 8, 5, 0, tzinfo=timezone.utc))
    assert doc == {"email": "admin1@test.com", "name": "관리자1", "role": "admin",
                   "created_at": "2026-12-08T05:00:00+00:00"}


def test_bad_args_stop_before_firebase(capsys):
    assert main(["--email", "not-an-email", "--name", "x", "--role", "admin"]) == 1
    assert "이메일" in capsys.readouterr().out
