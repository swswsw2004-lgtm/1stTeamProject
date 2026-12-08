"""PET/CT 융합 기반 교육용 웹 PACS — 진입점 (로그인 + 공통 메뉴)

실행: streamlit run app.py
담당: 역할1

이 파일이 하는 일
  1) 로그인 전: 로그인 화면만 보여 준다 (다른 화면 메뉴 자체가 없음)
  2) 로그인 후: 홈에 역할에 맞는 큰 아이콘만 보여 주고(왼쪽 메뉴 숨김), 다른 화면 위쪽에 홈으로·로그아웃 줄
  3) 메뉴 이름을 한글로 (파일 이름 1_cases.py 대신 '케이스')

주의: 메뉴에서 숨기는 것은 '편의'일 뿐 보안이 아니다.
      실제 권한 검사는 각 화면(require_login + 역할 검사)과 core 모듈의 저장 함수에서 한다.
"""
import streamlit as st

from core.auth import AuthError, current_user, login, logout
from core.memory import limit_heap_growth
from core.menu import TILE_INFO, menu_for

limit_heap_growth()   # 리눅스 서버에서 다 쓴 메모리를 바로 돌려주기 (core/memory.py)

st.set_page_config(page_title="교육용 웹 PACS", page_icon="🩻", layout="wide")

DATA_NOTICE = (
    "교육용 모의 케이스 · 데이터 출처: TCIA Soft-tissue-Sarcoma "
    "(DOI 10.7937/K9/TCIA.2015.7GO2GSKS, CC BY 3.0) · 분석 수치는 진단 결과가 아닙니다."
)


LOGIN_STYLE = """<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {
    display: none;
}
.block-container {padding-top: 6rem;}
.login-brand {text-align: center; color: #E2E8F0; font-size: 2.1rem; font-weight: 800; letter-spacing: 0.02em;}
.login-brand span {color: #9AD0EC;}
.login-sub {text-align: center; color: #9AA6B2; font-size: 0.9rem; margin: 0.4rem 0 2.2rem;}
.login-head {background: #2B3036; border: 1px solid #3A414A; border-bottom: none; border-radius: 6px 6px 0 0;
             padding: 0.65rem 1.1rem; color: #C5CED8; font-size: 0.9rem; font-weight: 600;}
.st-key-login_box [data-testid="stForm"] {border: 1px solid #3A414A; border-radius: 0 0 6px 6px;
             padding: 1.2rem 1.1rem 1.1rem;}
.st-key-login_box button p {color: #12161B; font-weight: 600;}
.login-foot {text-align: center; color: #7D8A99; font-size: 0.75rem; line-height: 1.6; margin-top: 3rem;}
</style>"""


def login_page():
    st.markdown(LOGIN_STYLE, unsafe_allow_html=True)
    st.markdown('<div class="login-brand">PET/CT <span>Web PACS</span></div>'
                '<div class="login-sub">교육용 PET/CT 융합 판독 시스템</div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([1.4, 1, 1.4])
    with mid:
        st.markdown('<div class="login-head">계정 로그인</div>', unsafe_allow_html=True)
        with st.container(key="login_box"):
            with st.form("login_form"):
                email = st.text_input("이메일", placeholder="name@example.com")
                password = st.text_input("비밀번호", type="password")
                submitted = st.form_submit_button("로그인", type="primary", width="stretch")
        if submitted:
            try:
                login(email, password)
                st.rerun()
            except AuthError as e:
                st.error(str(e))
    st.markdown(f'<div class="login-foot">{DATA_NOTICE}</div>', unsafe_allow_html=True)


def home_page():
    """로그인 후 첫 화면: 큰 아이콘을 눌러 각 화면으로 들어가는 런처 (실제 의료 AI 플랫폼 첫 화면 참고)."""
    user = current_user()
    items = [(path, title, icon) for group in menu_for(user.role).values() for path, title, icon in group]
    # 스타일은 <style> 하나에 모두 넣는다 (여러 개로 나누면 일부가 적용되지 않음)
    rules = ["""
.block-container {padding-top: 3.2rem; max-width: 1250px;}
.home-title {font-size: 2.6rem !important; font-weight: 800; color: #F1F5F9; margin: 0; line-height: 1.15;}
.home-line {border-top: 2px solid #9AA6B2; width: 75%; margin: 1.1rem 0;}
.home-sub {color: #9AA6B2; font-size: 0.95rem;} .home-sub b {color: #E2E8F0; font-size: 1.05rem;}
.home-box {border: 1px solid #3A414A; border-radius: 4px; padding: 0.9rem 1rem; color: #C5CED8;
           font-size: 0.85rem; line-height: 1.6; margin-top: 1.4rem;}
.tile-name {text-align: center; color: #E2E8F0; font-size: 0.95rem; font-weight: 600; margin-top: 0.5rem;}
.tile-desc {text-align: center; color: #7D8A99; font-size: 0.74rem; line-height: 1.35; min-height: 3em;
            padding: 0 0.6rem;}
/* 아이콘 칸을 열 너비로 넓혀 동그라미를 글씨와 같은 가운데에 (12/3: 칸이 132px로 줄어 왼쪽에 붙던 문제) */
div[class*="st-key-tile_"] {display: flex; justify-content: center; width: 100% !important;}
div[data-testid="stElementContainer"]:has(> div[class*="st-key-tile_"]),
div[class*="st-key-tile_"] div[data-testid="stButton"] {width: 100% !important; display: flex; justify-content: center;}
div[class*="st-key-tile_"] button {width: 132px !important; height: 132px !important; min-height: 132px;
    border-radius: 50% !important; background: #12161B !important; border-width: 5px !important;
    border-style: solid !important; padding: 0 !important; transition: transform .12s, box-shadow .12s;}
div[class*="st-key-tile_"] button p {font-size: 3.2rem !important; line-height: 1 !important; margin: 0;}
div[class*="st-key-tile_"] button:hover {transform: scale(1.06);}
"""]
    for i, (path, _, _) in enumerate(items):
        color = TILE_INFO.get(path, ("#9AA6B2", ""))[0]
        rules.append(f"div.st-key-tile_{i} button {{border-color: {color} !important;}}"
                     f"div.st-key-tile_{i} button:hover {{box-shadow: 0 0 20px {color}99;}}")
    st.markdown("<style>" + "\n".join(rules) + "</style>", unsafe_allow_html=True)

    left, right = st.columns([1, 2.6], gap="large")
    with left:
        st.markdown('<div class="home-title">PET/CT<br>Web PACS</div><div class="home-line"></div>'
                    '<div class="home-sub">Select a module on<br><b>교육용 PET/CT 판독 플랫폼</b></div>',
                    unsafe_allow_html=True)
        guide = {
            "registrar": "케이스를 등록하고 CT·PET·RTSTRUCT 영상을 올리세요.",
            "reviewer": "워크리스트에서 검사를 고르고, 판독 뷰어에서 영상과 AI 분할 결과를 확인한 뒤 판독문을 작성하세요.",
            "admin": "검토 업무에서 담당자를 배정하고, 진행 현황에서 전체 상황을 확인하세요.",
        }
        st.markdown(f'<div class="home-box"><b>{user.name or user.email}</b> · {user.role_label}<br><br>'
                    f'{guide.get(user.role, "")}<br><br>AI: 종양 장 찾기(MobileNetV3 분류) + 종양 분할(MobileSAM), 입력 CT+PET<br>'
                    f'<span style="color:#7D8A99">{DATA_NOTICE}</span></div>', unsafe_allow_html=True)
        st.write("")
        if st.button("로그아웃", key="logout"):
            logout()
            st.rerun()
    with right:
        per_row = 3
        for start in range(0, len(items), per_row):
            cols = st.columns(per_row)
            for col, (i, (path, title, icon)) in zip(cols, enumerate(items[start:start + per_row], start)):
                with col:
                    if st.button(icon, key=f"tile_{i}", help=title):
                        st.switch_page(path)
                    st.markdown(f'<div class="tile-name">{title}</div>'
                                f'<div class="tile-desc">{TILE_INFO.get(path, ("", ""))[1]}</div>',
                                unsafe_allow_html=True)
            st.write("")


user = current_user()

if user is None:
    # 로그인 전: 로그인 화면 하나만 (메뉴 없음)
    st.navigation([st.Page(login_page, title="로그인", icon="🔐")], position="hidden").run()
    st.stop()

# 로그인 후: 왼쪽 메뉴 대신 홈의 큰 아이콘으로 이동 (메뉴는 숨김)
pages = {"": [st.Page(home_page, title="홈", icon="🏠", default=True)]}
for group, items in menu_for(user.role).items():
    pages[group] = [st.Page(path, title=title, icon=icon) for path, title, icon in items]

pg = st.navigation(pages, position="hidden")

# 홈이 아닌 화면 위쪽 공통 줄: 홈으로 · 지금 화면 · 사용자 (로그아웃은 홈에서) (이 파일은 어떤 화면이든 먼저 실행됨)
if pg.title != "홈":
    # 스크롤해도 항상 보이게 Streamlit 맨 위 줄(Deploy 왼쪽)에 고정
    st.markdown("""<style>
.st-key-topbar {position: fixed; top: 0.6rem; left: 4.2rem; right: 4rem; width: auto !important; max-width: none !important; z-index: 999991;
                background: transparent;}
.st-key-topbar [data-testid="stHorizontalBlock"] {align-items: center; gap: 0.6rem;}
.st-key-topbar button, .st-key-topbar a {padding-top: 0.15rem !important; padding-bottom: 0.15rem !important;
                min-height: 2.1rem !important;}
.st-key-topbar p, .st-key-topbar div[data-testid="stMarkdownContainer"] {margin: 0 !important;}
header[data-testid="stHeader"] {background: #15191E; border-bottom: 1px solid #3A414A;}
.st-key-topbar a p {white-space: nowrap;}
.tb-row {display: flex; align-items: center; justify-content: space-between; gap: 1rem; min-width: 0;}
.tb-title {color: #9AA6B2; white-space: nowrap;}
.tb-title b {color: #E2E8F0;}
.tb-user {color: #9AA6B2; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0;}
@media (max-width: 900px) {.tb-user {display: none;}}
</style>""", unsafe_allow_html=True)
    # 홈으로 버튼(고정 폭) + 나머지(화면 이름 왼쪽, 사용자 오른쪽). 글자는 줄바꿈 없이, 좁으면 사용자 이름 먼저 숨김
    bar = st.container(key="topbar").columns([1, 7], vertical_alignment="center")
    bar[0].page_link(pages[""][0], label="홈으로", use_container_width=True)
    bar[1].markdown(
        f"<div class='tb-row'><span class='tb-title'>{pg.icon} <b>{pg.title}</b></span>"
        f"<span class='tb-user'>{user.name or user.email} · {user.role_label}</span></div>",
        unsafe_allow_html=True)

pg.run()
