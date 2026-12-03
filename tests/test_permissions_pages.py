"""화면 잠금 자동 점검 (역할1) — core/menu.py의 MENU 전체를 그대로 돌면서 확인한다.

새 화면이 MENU에 추가되면 이 테스트가 자동으로 그 화면도 검사한다.
  1) 로그인하지 않고 화면 파일을 직접 열면 → "로그인이 필요합니다"에서 멈추는지 (모든 화면)
  2) MENU에서 그 화면을 볼 수 없는 역할(+ 알 수 없는 역할)로 직접 열면 → 안내만 나오고 멈추는지
     (모든 역할이 볼 수 있는 화면은 2)를 건너뜀)

docs/permissions.md 1장 "화면별 권한" 표, 3장 "② 화면" 잠금과 같은 내용이다.
"""
import pytest

from core.auth import User
from core.menu import ALL, MENU
from tests.test_permissions import open_page

ROLES = ("registrar", "reviewer", "admin", "guest")   # guest = 알 수 없는 역할

LOGIN_CASES = [path for path, *_ in MENU]
DENY_CASES = [(path, role) for path, _, _, roles, _ in MENU if tuple(roles) != ALL
              for role in ROLES if role not in roles]


def test_점검_대상이_있다():
    assert len(LOGIN_CASES) == len(MENU) and DENY_CASES


@pytest.mark.parametrize("page", LOGIN_CASES)
def test_로그인_안_하면_막힘(page):
    at = open_page(page, None)
    assert not at.exception
    assert any("로그인" in w.value for w in at.warning)
    assert len(at.selectbox) == 0 and len(at.button) == 0


@pytest.mark.parametrize("page, role", DENY_CASES)
def test_메뉴에_없는_역할은_직접_열어도_막힘(page, role):
    at = open_page(page, User("u-x", "x@test.com", "x", role))
    assert not at.exception
    messages = [m.value for m in [*at.error, *at.info]]
    assert any("만 " in m for m in messages), messages      # "…만 사용할 수 있습니다/볼 수 있습니다"
    assert len(at.selectbox) == 0 and len(at.text_input) == 0 and len(at.button) == 0
