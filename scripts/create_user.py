"""시연·테스트 계정 만들기 (역할1)
위치: scripts/create_user.py

Firebase Authentication에 계정을 만들고, Firestore users/{uid}에 이름·역할을 저장한다.
(docs/firestore.md 2-1: users 문서는 이 스크립트로만 쓴다. 화면에서는 역할을 바꿀 수 없다.)

사용법 (저장소 맨 위 폴더에서, 가상환경을 켠 뒤)
    python scripts/create_user.py --email reviewer1@test.com --name 검토자1 --role reviewer
    → 비밀번호를 물어보면 입력 (화면에 보이지 않음, 6자 이상)

    이미 있는 계정이면 비밀번호는 그대로 두고 이름·역할만 users 문서에 다시 저장한다.

- .streamlit/secrets.toml의 [firebase_service_account]로 접속한다 (앱과 같은 설정).
- 비밀번호는 명령어에 쓰지 않는다 (Git Bash 기록에 남지 않게 입력으로만 받음).
- 역할: registrar(등록 담당자) / reviewer(검토 담당자) / admin(관리자)
"""
from __future__ import annotations

import argparse
import getpass
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROLES = ("registrar", "reviewer", "admin")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD = 6            # Firebase Authentication 최소 길이


def check_input(email: str, name: str, role: str, password: str | None) -> list[str]:
    """잘못된 입력이면 고칠 점 목록을, 괜찮으면 빈 목록을 돌려준다. (password=None이면 비밀번호 검사 생략)"""
    problems = []
    if not EMAIL_RE.match(email or ""):
        problems.append("이메일 형식이 아닙니다. 예: reviewer1@test.com")
    if not (name or "").strip():
        problems.append("이름(--name)을 입력하세요. 화면 오른쪽 위에 표시됩니다.")
    if role not in ROLES:
        problems.append(f"역할은 {', '.join(ROLES)} 중 하나여야 합니다.")
    if password is not None and len(password) < MIN_PASSWORD:
        problems.append(f"비밀번호는 {MIN_PASSWORD}자 이상이어야 합니다.")
    return problems


def user_doc(email: str, name: str, role: str, now: datetime | None = None) -> dict:
    """users/{uid}에 저장할 문서 (docs/firestore.md 2-1과 같은 필드)."""
    now = now or datetime.now(timezone.utc)
    return {"email": email.strip().lower(), "name": name.strip(), "role": role,
            "created_at": now.isoformat(timespec="seconds")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="시연·테스트 계정 만들기 (Firebase Auth + Firestore users)")
    ap.add_argument("--email", required=True)
    ap.add_argument("--name", required=True, help="화면에 표시할 이름 (예: 검토자1)")
    ap.add_argument("--role", required=True, choices=ROLES)
    args = ap.parse_args(argv)

    problems = check_input(args.email, args.name, args.role, None)
    if problems:
        print("\n".join("✗ " + p for p in problems))
        return 1

    from firebase_admin import auth                      # noqa: E402  (secrets 확인 뒤 import)
    from core.firebase import get_app, get_db            # noqa: E402

    get_app()
    email = args.email.strip().lower()
    try:
        record = auth.get_user_by_email(email)
        print(f"이미 있는 계정입니다 → 비밀번호는 그대로 두고 이름·역할만 저장합니다. (uid {record.uid})")
    except auth.UserNotFoundError:
        password = getpass.getpass("새 비밀번호 (6자 이상, 화면에 안 보임): ")
        problems = check_input(email, args.name, args.role, password)
        if problems:
            print("\n".join("✗ " + p for p in problems))
            return 1
        record = auth.create_user(email=email, password=password, display_name=args.name.strip())
        print(f"계정을 만들었습니다. (uid {record.uid})")

    get_db().collection("users").document(record.uid).set(user_doc(email, args.name, args.role))
    print(f"✓ users/{record.uid} 저장: {args.name.strip()} · {args.role}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
