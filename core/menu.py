"""역할별 메뉴 구성 (역할1)

app.py가 이 목록으로 왼쪽 메뉴를 만든다. 새 화면을 추가하면 여기에 한 줄 추가한다.
메뉴에서 숨기는 것은 편의 기능이고, 실제 권한 검사는 각 화면과 core 모듈의 저장 함수에서 한다.
"""
from __future__ import annotations

ALL = ("registrar", "reviewer", "admin")

# (화면 파일, 메뉴 이름, 아이콘, 볼 수 있는 역할, 메뉴 묶음)
MENU = [
    ("pages/7_worklist.py", "워크리스트", "📋", ("reviewer", "admin"), "영상"),
    ("pages/6_reading.py", "판독 뷰어", "🖥️", ("reviewer", "admin"), "영상"),
    ("pages/1_cases.py", "케이스", "🗂️", ALL, "영상"),
    ("pages/2_viewer.py", "뷰어 · PET/CT 융합", "🩻", ALL, "영상"),
    ("pages/3_processing.py", "영상처리 · ROI", "🧪", ("reviewer", "admin"), "영상"),
    ("pages/4_review.py", "검토 업무", "📝", ("reviewer", "admin"), "업무"),
    ("pages/5_dashboard.py", "진행 현황", "📊", ("admin",), "업무"),
]


# 홈 화면 큰 아이콘 타일: (테두리 색, 한 줄 설명)
TILE_INFO = {
    "pages/7_worklist.py": ("#5C9DFF", "검사 목록에서 환자를 고르고 판독 상태와 판독문을 확인"),
    "pages/6_reading.py": ("#4FC3F7", "격자·MPR·PET/CT 보기, 마우스 ROI, AI 분할, 판독문 작성"),
    "pages/1_cases.py": ("#7CB342", "모의 케이스 등록, CT·PET·RTSTRUCT 영상 업로드와 검색"),
    "pages/2_viewer.py": ("#FFB300", "영상 보기, 창 조절, 확대, CT 위에 PET 겹쳐 보기"),
    "pages/3_processing.py": ("#AB47BC", "영상처리 알고리즘 3종, ROI 분석, AI 종양 분할, 처리 이력"),
    "pages/4_review.py": ("#E53935", "배정된 케이스 검토, 메모와 리포트, 상태 변경"),
    "pages/5_dashboard.py": ("#26A69A", "전체 케이스 진행 현황과 통계"),
}


def menu_for(role: str) -> dict[str, list[tuple[str, str, str]]]:
    """역할에 맞는 메뉴를 묶음별로 돌려준다. (테스트하기 쉽도록 화면 코드와 분리)"""
    groups: dict[str, list[tuple[str, str, str]]] = {}
    for path, title, icon, roles, group in MENU:
        if role in roles:
            groups.setdefault(group, []).append((path, title, icon))
    return groups
