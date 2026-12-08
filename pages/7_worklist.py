"""
워크리스트 (Worklist) — 실제 PACS 첫 화면처럼 등록된 케이스 목록에서 검사를 고르고 판독 뷰어로 연다
담당: 역할3
위치: pages/7_worklist.py

화면 구성 (ViewRex 같은 병원 PACS 워크리스트 참고: 밝은 창, 표, 아래 판독문 미리보기)
  ┌ 검색 줄: 케이스·환자 ID · 상태 · 모달리티 ───────────────────────┐
  │ 케이스 목록 표 (Firestore, 행을 누르면 선택)  │ 등록된 시리즈       │
  ├ 판독문 미리보기 (역할4 요약 리포트)           │ 상태 변경 기록      │
  └──────────────────────────────────────────────────────────────────┘
"""
import html
from datetime import datetime, timedelta, timezone

import streamlit as st

from core.auth import require_role
from core import workflow as wf
from core.pacs_data import (STATUS_BADGE, case_report, get_image_store, get_review_store, image_summary,
                            parse_report, sort_images, worklist_cases)

st.set_page_config(page_title="워크리스트", page_icon="📋", layout="wide", initial_sidebar_state="collapsed")
user = require_role("reviewer", "admin")   # 메뉴와 같은 권한 (docs/permissions.md)

GRID = "44px 92px 104px 96px 104px minmax(120px,1fr) 104px 70px 110px 70px"
HEAD = ["No", "상태", "케이스 ID", "환자 ID", "검사일", "검사", "모달리티", "영상 수", "판독의", "판독문"]
KST = timezone(timedelta(hours=9))

# 밝은 윈도 프로그램 느낌 (이 화면에만 적용)
st.markdown(f"""<style>
.stApp {{background: #DCE4EE;}}
.block-container {{padding-top: 3.4rem; max-width: 100%;}}
.st-key-wl_table {{padding-bottom: 0.9rem !important; gap: 0 !important;}}
.st-key-wl_table > div, .st-key-wl_table [data-testid="stVerticalBlock"] {{gap: 0 !important;}}
.st-key-wl_table [data-testid="stMarkdownContainer"] {{margin: 0 !important;}}
.st-key-wl_table [data-testid="stMarkdownContainer"] > div, .st-key-wl_table p {{margin: 0 !important;}}
.st-key-wl_table .stElementContainer {{margin: 0 !important;}}
.stApp label, .stApp label p, .stApp [data-testid="stCaptionContainer"] {{color: #2B3A4E !important;}}
.stApp [data-baseweb="select"] > div, .stApp input {{background: #FFFFFF !important; color: #1B2533 !important;
    border-color: #9FB2C8 !important;}}
.stApp [data-baseweb="select"] svg {{fill: #1B2533;}}
.wl-cap {{background: linear-gradient(#4E86C9, #2F67AD); color: #fff; font-weight: 700; font-size: 0.88rem;
    padding: 0.32rem 0.7rem; border: 1px solid #23548F; border-radius: 3px 3px 0 0;}}
.wl-cap span {{font-weight: 400; opacity: 0.85; margin-left: 0.6rem;}}
.st-key-wl_search, .st-key-wl_table, .st-key-wl_side, .st-key-wl_report {{background: #F7F9FC;
    border: 1px solid #9FB2C8; border-top: none; padding: 0.5rem 0.7rem; border-radius: 0 0 3px 3px;}}
.wl-row {{display: grid; grid-template-columns: {GRID}; font-size: 0.84rem; color: #1B2533;
    border-bottom: 1px solid #E1E7EF; align-items: center; min-height: 1.95rem;}}
.wl-row > div {{padding: 0 0.45rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}}
.wl-head {{background: linear-gradient(#FDFEFF, #DDE6F1); font-weight: 700; color: #2B3A4E;
    border: 1px solid #B8C7D9; font-size: 0.8rem;}}
.wl-head > div {{border-right: 1px solid #C5D2E1;}}
div[class*="st-key-wlrow_"] {{position: relative !important; gap: 0 !important; min-height: 1.95rem;}}
div[class*="st-key-wlrow_"] [data-testid="stMarkdownContainer"] p {{margin: 0;}}
div[class*="st-key-wlpick_"] {{position: absolute !important; top: 0; left: 0; right: 0; bottom: 0;
    width: auto !important; height: auto !important; z-index: 2; margin: 0 !important;}}
div[class*="st-key-wlpick_"] .stButton, div[class*="st-key-wlpick_"] button {{width: 100% !important;
    height: 100% !important; min-height: 0 !important; opacity: 0; cursor: pointer; padding: 0 !important;}}
.wl-row.odd {{background: #EEF3F9;}}
div[class*="st-key-wlrow_"]:hover .wl-row:not(.wl-sel) {{background: #D6E6FA !important;}}
.wl-sel {{background: #3875D7 !important; color: #FFFFFF !important;}}
.badge {{display: inline-block; padding: 0 0.45rem; border-radius: 2px; font-size: 0.74rem; font-weight: 700;}}
.b0 {{background: #E3E7EC; color: #3A4654;}} .b1 {{background: #FFE7A3; color: #6B4E00;}}
.b2 {{background: #CFE3FF; color: #0D3F86;}} .b3 {{background: #FFD6CF; color: #8A1F0E;}}
.b4 {{background: #C9F0D2; color: #0E5A24;}}
.wl-sel .badge {{box-shadow: 0 0 0 1px #fff;}}
.ser {{font-size: 0.82rem; color: #1B2533; border-bottom: 1px solid #E1E7EF; padding: 0.3rem 0.2rem;}}
.ser b {{color: #2F67AD; display: inline-block; width: 5.6rem;}}
.rep {{background: #FFFFFF; border: 1px solid #B8C7D9; min-height: 7.5rem; padding: 0.55rem 0.7rem;
    font-size: 0.86rem; color: #1B2533; white-space: pre-wrap; line-height: 1.55;}}
.rep .t {{color: #2F67AD; font-weight: 700;}}
.stApp .stButton button[kind="primary"] {{background: linear-gradient(#4E86C9, #2F67AD); border: 1px solid #23548F;
    color: #fff;}}
.stApp .stButton button[kind="secondary"] {{background: linear-gradient(#FFFFFF, #E3EAF3); color: #1B2533;
    border: 1px solid #9FB2C8;}}
</style>""", unsafe_allow_html=True)

try:
    store = get_review_store()
    all_cases = store.list_cases()
    names = {u["id"]: u.get("name") or u.get("email") or u["id"] for u in store.list_users()}
    img_store = get_image_store()
except Exception as e:   # Firebase 설정이 없거나 네트워크 오류
    st.error(f"Firestore에 연결하지 못했습니다 ({type(e).__name__}). 관리자에게 문의해 주세요.")
    st.stop()

cases = worklist_cases(all_cases, user)
if not cases:
    st.info("워크리스트에 보일 케이스가 없습니다. " + ("배정된 케이스가 없어요. 관리자가 검토 업무 화면에서 배정하면 나타납니다."
                                                if user["role"] == wf.REVIEWER else "케이스 화면에서 케이스를 먼저 등록해 주세요."))
    st.stop()


@st.cache_data(ttl=10, show_spinner=False)
def images_of(case_id):
    return img_store.list_images(case_id)


@st.cache_data(ttl=10, show_spinner=False)
def has_report(case_id):
    return bool(store.has_report(case_id))


def pick(cid):
    st.session_state["vw_case"] = cid


def kst(text):
    try:
        return datetime.fromisoformat(text).astimezone(KST).strftime("%m-%d %H:%M")
    except (TypeError, ValueError):
        return "-"


# --- 검색 줄
st.markdown('<div class="wl-cap">🔎 검색 조건 <span>Search</span></div>', unsafe_allow_html=True)
with st.container(key="wl_search"):
    s1, s2, s3, s4 = st.columns([2, 1.4, 1.4, 3])
    q = s1.text_input("케이스·환자 ID", placeholder="예: STS_001", key="wl_q")
    status_f = s2.selectbox("상태", ["전체"] + list(wf.STATUS_NAMES), key="wl_status",
                            format_func=lambda k: wf.STATUS_NAMES.get(k, k))
    mod_f = s3.selectbox("모달리티", ("전체", "CT", "PT", "RT"), key="wl_mod")
    s4.caption(f"{'내게 배정된' if user['role'] == wf.REVIEWER else '전체'} 케이스 {len(cases)}건 · "
               "데이터: TCIA Soft-tissue-Sarcoma (CC BY 3.0) · 교육용")

rows = []
for c in cases:
    imgs = images_of(c["case_id"])
    mods, n_img = image_summary(imgs)
    text = f"{c['case_id']} {c.get('patient_id') or ''}".upper()
    if q and q.strip().upper() not in text:
        continue
    if status_f != "전체" and c.get("status") != status_f:
        continue
    if mod_f != "전체" and mod_f not in mods.split(" / "):
        continue
    rows.append((c, mods, n_img))

ids = [c["case_id"] for c in cases]
if st.session_state.get("vw_case") not in ids:
    st.session_state["vw_case"] = rows[0][0]["case_id"] if rows else ids[0]
sel = st.session_state["vw_case"]
case = next(c for c in cases if c["case_id"] == sel)

left, right = st.columns([3.3, 1], gap="small")
with left:
    st.markdown(f'<div class="wl-cap">📋 검사 목록 <span>Worklist · {len(rows)}건 · 행을 누르면 선택</span></div>',
                unsafe_allow_html=True)
    with st.container(key="wl_table"):
        st.markdown('<div class="wl-row wl-head">' + "".join(f"<div>{h}</div>" for h in HEAD) + "</div>",
                    unsafe_allow_html=True)
        if not rows:
            st.caption("조건에 맞는 케이스가 없습니다.")
        for i, (c, mods, n_img) in enumerate(rows):
            stt = c.get("status")
            badge = f'<span class="badge b{STATUS_BADGE.get(stt, 0)}">{wf.STATUS_NAMES.get(stt, stt)}</span>'
            cells = [i + 1, badge, f"<b>{html.escape(c['case_id'])}</b>", html.escape(c.get("patient_id") or "-"),
                     html.escape(c.get("exam_date") or "-"), html.escape(c.get("exam_type") or "-"), mods, n_img,
                     html.escape(names.get(c.get("assignee"), "-")), "작성됨" if has_report(c["case_id"]) else "-"]
            with st.container(key=f"wlrow_{i}"):
                st.button(f"{c['case_id']} 선택", key=f"wlpick_{i}", on_click=pick, args=(c["case_id"],))
                cls = "wl-row wl-sel" if c["case_id"] == sel else ("wl-row odd" if i % 2 else "wl-row")
                st.markdown(f'<div class="{cls}">' + "".join(f"<div>{x}</div>" for x in cells) + "</div>",
                            unsafe_allow_html=True)

imgs = sort_images(images_of(sel))      # CT → PT → RT 순
with right:
    st.markdown(f'<div class="wl-cap">🗂️ 시리즈 <span>{html.escape(sel)}</span></div>', unsafe_allow_html=True)
    with st.container(key="wl_side"):
        if not imgs:
            st.caption("등록된 영상이 없습니다.")
        st.markdown("".join(f'<div class="ser"><b>{i + 1}. {d.get("modality")}</b>'
                            f'{html.escape((d.get("series_description") or "")[:24])}'
                            f' <span style="color:#6B7C90">({d.get("num_files", "-")})</span></div>'
                            for i, d in enumerate(imgs)), unsafe_allow_html=True)
        st.write("")
        has_ct = any(d.get("modality") == "CT" for d in imgs)
        if st.button("🖥️ 판독 뷰어로 열기", type="primary", use_container_width=True, key="wl_open", disabled=not has_ct):
            st.session_state["vw_case"] = sel
            st.switch_page("pages/6_reading.py")
        st.caption("판독 뷰어에서 영상과 AI 결과를 확인한 뒤 판독문을 씁니다." if has_ct else "CT가 등록되어야 열 수 있습니다.")

report, _ = case_report(store, sel, user)
parts = parse_report(report.get("content") if report else "")
st.markdown(f'<div class="wl-cap">📝 판독문 미리보기 <span>{html.escape(sel)} · '
            f'{wf.STATUS_NAMES.get(case.get("status"), case.get("status"))}'
            f'{" · 마지막 수정 " + kst(report.get("updated_at")) if report else ""}</span></div>',
            unsafe_allow_html=True)
with st.container(key="wl_report"):
    c1, c2 = st.columns([3.3, 1])
    body = (f'<span class="t">[판독의]</span> {html.escape(names.get(case.get("assignee"), "-"))}   '
            f'<span class="t">[AI 판정]</span> {html.escape(parts["ai"] or "-")}\n'
            f'<span class="t">[소견 FINDINGS]</span>\n{html.escape(parts["findings"]) or "(아직 없음)"}\n'
            f'<span class="t">[결론 CONCLUSION]</span>\n{html.escape(parts["conclusion"]) or "(아직 없음)"}')
    c1.markdown(f'<div class="rep">{body}</div>', unsafe_allow_html=True)
    logs = store.list_status_logs(sel)[-6:]
    log_text = "\n".join(f"{kst(g.get('at'))} {wf.STATUS_NAMES.get(g.get('to_status'), g.get('to_status'))} "
                         f"({names.get(g.get('actor'), '-')})" for g in logs)
    c2.markdown('<div class="rep" style="min-height:7.5rem"><span class="t">[상태 변경 기록]</span>\n'
                + (html.escape(log_text) or "기록 없음") + "</div>", unsafe_allow_html=True)
    st.caption("판독문은 검토 업무 화면의 '요약 리포트'와 같은 기록입니다 (어느 화면에서 고쳐도 같이 바뀜).")
