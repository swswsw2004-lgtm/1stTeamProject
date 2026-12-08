"""
판독 뷰어 (Viewer) — 실제 병원 PACS 뷰어처럼 시리즈 스트립(썸네일 가로 나열), 도구 줄, 가운데 영상 격자
담당: 역할3
위치: pages/6_reading.py

화면 구성 (ViewRex 같은 병원 PACS 뷰어 참고: 검은 화면, 아이콘 도구 줄, 여러 장 격자, 선택 칸 하늘색 테두리)
  ┌ 환자 줄: ◀ 워크리스트 · 케이스 ID · 환자 · 검사일(등록값, 촬영일) · 상태 · 판독의 ─────────────┐
  ├ 시리즈 스트립: [검사 탭(주황)] [CT 썸네일] [PET MIP] [RTSTRUCT] … (누르면 그 시리즈, 노란 테두리) ┤
  ├ 도구 줄: [1×1 2×2 3×3 MPR PET/CT] [연부 좁게 폐 뼈] [＋ － 1:1] [ROI PET 정답 종양장 AI] [판독] ┤
  │ 영상 격자 (지금 장은 하늘색 테두리)                        │ ROI 측정 · AI 설정   │
  │ IM 슬라이더 · 상태 줄                                     │                      │
  ├ 판독 칸: ① AI 검증 결과(자동)  ② 소견  ③ 결론(직접 작성)  + 버튼 ──────────────┘

데이터: 워크리스트에서 고른 케이스(Firestore)의 등록 영상을 storage_dir에서 읽는다 (뷰어 화면과 같은 방식)
AI ①: '🎯 종양장' = 분류 AI(core.ai_cls)로 종양 확률이 가장 높은 장으로 이동
AI ②: ⬚ ROI로 축면에 박스 → '🤖 AI' = MobileSAM 분할. '💾 AI 결과 이력 저장' = 처리 이력(ai_seg)
AI ③: 분할 결과 + PET 섭취·면적·CT HU·분류 확률 → 종양 의심/없음/불확실 판정과 판독 소견 초안 (core.ai_judge)
판독문: 역할4의 요약 리포트 메모(core.memos)에 [소견]/[결론]/[AI 판정]으로 저장, 판독 완료 = 상태 '완료'(core.workflow)
       권한도 역할4 규칙 그대로 (배정된 검토 담당자, 검토 중일 때만 쓰기)
"""
import uuid
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import streamlit as st

from core.ai_seg import INPUT_MODES, MODEL_NAME, MODEL_SOURCE, AiSegError, SamOnnx, make_input, pet_to_uint8
from core.auth import require_role
from core.firebase import get_db
from core.cache import load_rtstruct_cached, load_volume_cached
from core.fusion import FusionError, blend, colorize, pet_on_ct_slice
from core.mpr import CYAN, YELLOW, crosshair, fit_square, planes
from core import workflow as wf
from core.ai_cls import AiClsError, ClsOnnx, cls_volume
from core.ai_judge import (UNSURE, VERDICT_ICON, AiJudgeError, finding_text, judge, judge_features,
                           judge_history_fields, judge_summary, load_rule)
from core.history import (AI_ALGORITHM, FirestoreHistoryStore, check_can_save_history, new_request_id,
                          save_history)
from core.pacs_data import (case_report, case_series, compose_report, get_image_store, get_review_store,
                            parse_report, pick_reference_rt, save_report, storage_root)
from core.pacs_ui import annotate, box_select_figure, study_date, wl_text
from core.processing import window_to_uint8
from core.roi import roi_from_box, roi_stats
from core.tumor import TumorError, mask_on_slice, overlap

st.set_page_config(page_title="판독 뷰어", page_icon="🖥️", layout="wide", initial_sidebar_state="collapsed")
user = require_role("reviewer", "admin")   # 메뉴와 같은 권한 (docs/permissions.md)

KST = timezone(timedelta(hours=9))
PRESETS = {"연부": (40, 400), "좁게": (40, 150), "폐": (-600, 1500), "뼈": (400, 2000)}
LAYOUTS = {"1×1": 1, "2×2": 4, "3×3": 9, "MPR": 0, "PET/CT": 0}
CELL = {"1×1": 600, "2×2": 400, "3×3": 300, "MPR": 470, "PET/CT": 470}
ZOOMS = (1.0, 1.5, 2.0, 3.0, 4.0)
GREEN = (90, 230, 120)
SKY = (135, 206, 250)        # AI 분할 결과 윤곽선 (하늘색): PET 컬러(빨강~노랑)와 겹치지 않게

# ---------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------
try:
    store = get_review_store()
    img_store = get_image_store()
    names = {u["id"]: u.get("name") or u.get("email") or u["id"] for u in store.list_users()}
except Exception as e:   # Firebase 설정이 없거나 네트워크 오류
    st.error(f"Firestore에 연결하지 못했습니다 ({type(e).__name__}).")
    st.stop()

case_id = st.session_state.get("vw_case")
case = store.get_case(case_id) if case_id else None
if case is None:
    st.info("워크리스트에서 케이스를 먼저 골라 주세요.")
    try:
        st.page_link("pages/7_worklist.py", label="워크리스트로 가기", icon="📋")
    except Exception:
        pass
    st.stop()
case = case | {"case_id": case_id}
series_list = [s for s in case_series(img_store.list_images(case_id), storage_root()) if not s["missing"]]
if not any(s["modality"] == "CT" for s in series_list):
    st.warning(f"{case_id}에 열 수 있는 CT가 없습니다. 영상이 등록되어 있는지, 이 서버(PC)에 원본 폴더가 있는지 확인해 주세요.")
    st.stop()


@st.cache_resource(show_spinner="분류 AI 모델을 불러오는 중입니다...")
def get_cls():
    return ClsOnnx()


@st.cache_data(max_entries=4, show_spinner="AI가 CT 전체 장을 훑는 중입니다 (처음 한 번 수 초)...")
def cls_scan(ct_uid, pt_uid, _ct, _pt):
    """분류 AI: 장마다 종양일 확률 (영상처리 화면 7번과 같은 모델·전처리)."""
    return get_cls().predict(cls_volume(_ct, _pt))


@st.cache_resource(max_entries=1, show_spinner="PET을 CT 격자로 맞추는 중입니다 (처음 한 번)...")
def pet_on_ct_volume(ct_uid, pt_uid, _ct, _pt):
    """PET 전체를 CT 격자로 맞춰 8비트로 저장 (격자·3면 모두에 PET을 겹치려고).
    메모리 절약: 밝기 상한(99.5%)을 PET 원본 볼륨에서 먼저 구해 uint8 배열에 장마다 바로 쓴다.
    (예전엔 float32 볼륨과 복사본을 여러 개 만들어 한 명에 약 1.2GB → 지금 약 0.1GB)"""
    v = _pt.volume
    top = float(np.percentile(v[v > 0], 99.5)) if (v > 0).any() else 1.0
    out = np.empty(_ct.volume.shape, np.uint8)
    for k in range(len(out)):
        raw = np.nan_to_num(pet_on_ct_slice(_ct, _pt, k)[0], nan=0.0)
        out[k] = np.clip(raw * (255.0 / max(top, 1e-6)), 0, 255)
    return out


@st.cache_data(max_entries=16, show_spinner=False)
def thumb(uid, modality, _files):
    """위쪽 시리즈 스트립 썸네일 바탕 (160×160). 글자(장 번호, 시리즈 이름)는 strip_tile에서 얹는다."""
    if modality == "RTSTRUCT":
        t = np.full((160, 160, 3), 18, np.uint8)
        cv2.rectangle(t, (40, 40), (120, 110), GREEN, 2)
        return t
    s = load_volume_cached(_files)
    if modality == "PT":                       # PET은 실제 PACS처럼 정면 MIP(흰 바탕에 검은 섭취)
        mip = np.flipud(s.volume.max(axis=1))
        top = float(np.percentile(mip, 99.5)) or 1.0
        img = 255 - np.clip(mip / top * 255, 0, 255).astype(np.uint8)
    else:
        img = window_to_uint8(s.volume[s.volume.shape[0] // 2], level=40, width=400)
    return fit_square(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), 160)


@st.cache_resource(show_spinner="AI 모델을 불러오는 중입니다...")
def get_sam():
    return SamOnnx()


@st.cache_resource(max_entries=4, show_spinner="AI가 영상 특징을 계산하는 중입니다...")
def ai_embedding(uid, k, mode, level, width, _image):
    return get_sam().embed(_image)


# ---------------------------------------------------------------
# 상태 (도구 줄 버튼은 콜백으로 값만 바꾼다)
# ---------------------------------------------------------------
ss = st.session_state
patient = case.get("patient_id") or case_id          # 화면 글자용. 저장·구분은 case_id
ct_doc = next(s for s in series_list if s["modality"] == "CT")
pt_doc = next((s for s in series_list if s["modality"] == "PT"), None)
rt_doc = pick_reference_rt(series_list)

ct = load_volume_cached(ct_doc["files"])
n, rows, cols = ct.volume.shape

for key, val in (("vw_layout", "2×2"), ("vw_wl", "연부"), ("vw_zoom", 1.0), ("vw_roi", True), ("vw_pet", False),
                 ("vw_truth", False), ("vw_ai", False), ("vw_report", True)):
    ss.setdefault(key, val)

if ss.get("vw_loaded") != case_id:          # 케이스가 바뀌면 지금 장과 박스를 처음 값으로
    ss["vw_loaded"] = case_id
    ss["rd_k"] = min(29, n) if n >= 29 else max(1, (n + 1) // 2)
    bw0, bh0 = int(ss.get("roi_w", min(100, cols // 3))), int(ss.get("roi_h", min(100, rows // 3)))
    ss["rd_box_pending"] = (int(ss.get("roi_x", (cols - bw0) // 2)), int(ss.get("roi_y", (rows - bh0) // 2)), bw0, bh0)
    ss.pop("rd_ai_result", None)

# 마우스로 그린 박스는 다음 실행 맨 앞에서 숫자 칸에 넣는다 (위젯이 만들어진 뒤에는 값을 바꿀 수 없어서)
if "rd_box_pending" in ss:
    x0, y0, w0, h0 = ss.pop("rd_box_pending")
    x0, y0 = min(max(int(x0), 0), cols - 2), min(max(int(y0), 0), rows - 2)
    ss["rd_bx"], ss["rd_by"] = x0, y0
    ss["rd_bw"], ss["rd_bh"] = max(2, min(int(w0), cols - x0)), max(2, min(int(h0), rows - y0))


# 도구 줄 '🎯 종양장': 분류 AI로 종양 확률이 가장 높은 장을 찾아 지금 장(rd_k)을 옮긴다 (슬라이더가 만들어지기 전에)
if ss.pop("vw_cls_go", False) and pt_doc is not None:
    try:
        _probs = cls_scan(ct.series_uid, pt_doc["series_uid"], ct, load_volume_cached(pt_doc["files"]))
        _best = int(np.argmax(_probs))
        ss["vw_cls_probs"] = (ct.series_uid, np.asarray(_probs, np.float32))     # AI 판정에서 이 장의 분류 확률로 씀
        ss["rd_k"] = _best + 1
        ss["vw_cls_msg"] = f"AI 종양 장 찾기: {_best + 1}번 장 (확률 {_probs[_best]:.3f})"
    except (AiClsError, FusionError) as e:
        ss["vw_cls_msg"] = f"AI 종양 장 찾기를 쓸 수 없습니다: {e}"


def set_state(key, value):
    ss[key] = value


def toggle(key):
    ss[key] = not ss[key]


def zoom(step):
    i = ZOOMS.index(ss["vw_zoom"]) if ss["vw_zoom"] in ZOOMS else 0
    ss["vw_zoom"] = 1.0 if step == 0 else ZOOMS[min(max(i + step, 0), len(ZOOMS) - 1)]


TOOLS = (  # (키, 글자, 설명, 콜백, 인자, 켜져 있는지) / None = 구분선
    [(f"tb_l{i}", name, f"배치: {name}", set_state, ("vw_layout", name), ss["vw_layout"] == name)
     for i, name in enumerate(LAYOUTS)]
    + [None]
    + [(f"tb_w{i}", name, f"창 {wl_text(*reversed(PRESETS[name]))}", set_state, ("vw_wl", name), ss["vw_wl"] == name)
       for i, name in enumerate(PRESETS)]
    + [None]
    + [("tb_zi", "＋", "확대", zoom, (1,), False), ("tb_zo", "－", "축소", zoom, (-1,), False),
       ("tb_z1", "1:1", "원래 크기", zoom, (0,), ss["vw_zoom"] == 1.0)]
    + [None]
    + [("tb_roi", "⬚ ROI", "마우스로 박스 그리기 (1×1, MPR 축면)", toggle, ("vw_roi",), ss["vw_roi"]),
       ("tb_pet", "🔥 PET", "CT 위에 PET 겹치기", toggle, ("vw_pet",), ss["vw_pet"]),
       ("tb_gt", "✏️ 정답", "정답 종양 윤곽(RTstruct_CT) 보기", toggle, ("vw_truth",), ss["vw_truth"]),
       ("tb_cls", "🎯 종양장", "AI 종양 장 찾기(분류): 종양 확률이 가장 높은 장으로 이동", set_state, ("vw_cls_go", True),
        False),
       ("tb_ai", "🤖 AI", f"AI 종양 분할 ({MODEL_NAME})", toggle, ("vw_ai",), ss["vw_ai"])]
    + [None]
    + [("tb_rep", "📝 판독", "아래 판독 칸 보이기/숨기기", toggle, ("vw_report",), ss["vw_report"])]
)

# ---------------------------------------------------------------
# 스타일 (검은 뷰어, 작은 도구 단추, 켜진 단추는 하늘색) — <style> 하나에 모두
# ---------------------------------------------------------------
css = ["""
.stApp {background: #0B0D10;}
.block-container {padding-top: 3.4rem; padding-bottom: 0.5rem; max-width: 100%;}
.pt-bar {display:flex; gap:1.4rem; align-items:center; background:#1A1F26; border:1px solid #2F3741;
         padding:0.3rem 0.8rem; font-size:0.84rem; color:#AEB8C4; border-radius:2px; white-space:nowrap; overflow:hidden;}
.pt-bar b {color:#E8EEF5;} .pt-bar .id {color:#7FD3F7; font-weight:700; font-size:0.95rem;}
.pt-bar .r {margin-left:auto;}
.st-key-toolbar {background: linear-gradient(#2A3038, #1B2026); border:1px solid #333C47; padding:0.25rem 0.4rem;
                 border-radius:2px; margin-top:0.3rem;}
.st-key-toolbar [data-testid="stHorizontalBlock"] {gap: 0.25rem !important; align-items: center;}
div[class*="st-key-tb_"] button {min-height: 2rem !important; height: 2rem; padding: 0 0.3rem !important;
    background: linear-gradient(#3B444F, #262C34) !important; border: 1px solid #4A5562 !important;
    border-radius: 3px !important; color: #D8E0EA !important;}
div[class*="st-key-tb_"] button p {font-size: 0.8rem !important; white-space: nowrap;}
div[class*="st-key-tb_"] button:hover {border-color: #7FD3F7 !important;}
.tb-sep {border-left: 1px solid #4A5562; height: 1.6rem; margin: 0 auto; width: 1px;}
[data-testid="stImage"] img {background:#000;}
.st-key-grid {background:#000; border:1px solid #2F3741; padding:3px;}
.st-key-grid [data-testid="stHorizontalBlock"] {gap: 3px !important;}
.st-key-grid [data-testid="stVerticalBlock"] {gap: 3px !important;}
.st-key-measure {background:#14181D; border:1px solid #2F3741; padding:0.4rem; border-radius:2px;}
.st-key-strip {background:#000; border:1px solid #2F3741; padding:4px 6px; margin-top:0.3rem; border-radius:2px;}
.st-key-strip [data-testid="stHorizontalBlock"] {gap: 6px !important; align-items: stretch;}
.study-tab {background: linear-gradient(#F4A259, #E07B2E); color:#1B1206; font-weight:700; font-size:0.78rem;
            line-height:1.35; padding:0.35rem 0.55rem; border:1px solid #B85E1B; border-radius:2px; height:100%;
            white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.study-tab span {font-weight:500;}
div[class*="st-key-serbox_"] {position: relative !important; border: 2px solid #2F3741; background:#000;
    gap: 0 !important; cursor: pointer;}
div[class*="st-key-serbox_"]:hover {border-color: #7FD3F7;}
div[class*="st-key-serbox_"] [data-testid="stImage"] {display:flex; justify-content:center;}
div[class*="st-key-serbox_"] [data-testid="stImage"] img {max-height: 96px; width: auto !important;}
div[class*="st-key-ser_"] {position: absolute !important; inset: 0; width: auto !important; z-index: 3; margin: 0 !important;}
div[class*="st-key-ser_"] div, div[class*="st-key-ser_"] button {width: 100% !important; height: 100% !important;
    min-height: 0 !important; padding: 0 !important;}
div[class*="st-key-ser_"] button {opacity: 0; cursor: pointer;}
.st-key-measure {padding-bottom: 0.7rem !important;}
.side-cap {font-size:0.72rem; color:#7D8A99; letter-spacing:0.06em; margin-bottom:0.1rem;}
.status {display:flex; justify-content:space-between; background:#1A1F26; border:1px solid #2F3741;
         padding:0.2rem 0.8rem; font-size:0.76rem; color:#9AA6B2; border-radius:2px;}
.meas {font-family: ui-monospace, Menlo, monospace; font-size:0.76rem; color:#D6DEE8; line-height:1.6;}
.meas .k {color:#7D8A99; display:inline-block; width:4.6rem;}
.rp-cap {background:#1A1F26; border:1px solid #2F3741; padding:0.2rem 0.7rem; font-size:0.78rem; color:#AEB8C4;
         margin-top:0.5rem; border-radius:2px;}
"""]
per_ = {"2×2": 2, "3×3": 3}.get(ss["vw_layout"])
if per_:   # 격자는 화면 높이에 맞춰 칸 크기를 줄인다 (스크롤 없이 한눈에)
    css.append(f".st-key-grid [data-testid='stImage'] img {{max-height: calc((100vh - 400px) / {per_});"
               f" width: auto !important; margin: 0 auto; display: block;}}")
for t in TOOLS:
    if t and t[5]:
        css.append(f"div.st-key-{t[0]} button {{background: linear-gradient(#1F5A78, #163F55) !important;"
                   f" border-color: #7FD3F7 !important; color: #FFFFFF !important;}}")
st.markdown("<style>" + "\n".join(css) + "</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------
# 환자 줄 + 도구 줄
# ---------------------------------------------------------------
status = case.get("status")
# 날짜 두 가지를 구분한다 (예전엔 DICOM 날짜를 '검사일'로 보여 줘서 워크리스트·검토 업무 화면과 달랐음)
#   검사일 = 케이스에 등록된 검사일(Firestore exam_date) → 워크리스트·검토 업무·리포트와 같은 값
#   촬영일 = 영상 파일 안의 DICOM StudyDate → 영상 위 글자(오버레이)에만 씀 (공개 데이터라 실제 날짜가 아닐 수 있음)
exam_date = case.get("exam_date") or study_date(ct.header) or "-"
shot_date = study_date(ct.header) or "-"
date = shot_date if shot_date != "-" else exam_date          # 영상 오버레이용
hdr = st.columns([1.1, 9], vertical_alignment="center")
try:
    hdr[0].page_link("pages/7_worklist.py", label="워크리스트", icon="📋", use_container_width=True)
except Exception:          # 화면 하나만 따로 실행할 때(테스트)는 이동할 메뉴가 없음
    hdr[0].caption("📋 워크리스트")
hdr[1].markdown(f'<div class="pt-bar"><span class="id">{case_id}</span><span>환자 <b>{patient}</b></span>'
                f'<span>검사일 <b>{exam_date}</b> · {case.get("exam_type") or "-"}'
                + (f' <small title="영상 파일(DICOM)에 적힌 촬영 날짜">(촬영 {shot_date})</small>'
                   if shot_date not in ("-", exam_date) else "") + '</span>'
                f'<span>{ct_doc["description"]} · <b>{n}</b> IM</span>'
                f'<span>상태 <b>{wf.STATUS_NAMES.get(status, status)}</b></span>'
                f'<span>판독의 <b>{names.get(case.get("assignee"), "-")}</b></span>'
                f'<span class="r">{datetime.now():%Y-%m-%d %H:%M}</span></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------
# 시리즈 스트립: 검사 탭(주황) + 시리즈 썸네일 가로 나열. 썸네일을 누르면 그 시리즈로 보기
#   CT = CT만 보기 · PT = CT 위에 PET 겹치기 · RT = 정답 종양 윤곽 켜고 끄기. 지금 보는 시리즈는 노란 테두리
# ---------------------------------------------------------------
def pick_series(modality):
    if modality == "CT":
        ss["vw_pet"] = False
    elif modality == "PT":
        ss["vw_pet"] = True
    else:
        ss["vw_truth"] = not ss["vw_truth"]


def strip_tile(s):
    t = thumb(s["series_uid"], s["modality"], s["files"]).copy()
    if s["modality"] == "CT":
        top = f"{ss.get('rd_k', 1)} / {n}"
    elif s["modality"] == "PT":
        top = f"MIP / {s['n_files']}"
    else:
        top = "RT"
    cv2.putText(t, top, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    label = (s["description"] or s["modality"]).upper()[:16]
    (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.putText(t, label, (max(2, (160 - tw) // 2), 152), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 230, 90), 1,
                cv2.LINE_AA)
    return t


def is_active(s):
    return {"CT": not ss["vw_pet"], "PT": ss["vw_pet"]}.get(s["modality"], ss["vw_truth"])


active_css = "".join(f"div.st-key-serbox_{i} {{border-color: #F2D649 !important;}}"
                     for i, s in enumerate(series_list) if is_active(s))
st.markdown(f"<style>{active_css}</style>", unsafe_allow_html=True)
m = len(series_list)
with st.container(key="strip"):
    cells = st.columns([1.7] + [0.85] * m + [max(0.4, 9 - 0.85 * m)])
    cells[0].markdown(f'<div class="study-tab">{case_id}, {patient}<br>'
                      f'<span>{exam_date.replace("-", "")}, {",".join(sorted({x["modality"][:2] for x in series_list}))}'
                      f' · 시리즈 {m}</span></div>', unsafe_allow_html=True)
    for i, (cell, s) in enumerate(zip(cells[1:], series_list)):
        with cell.container(key=f"serbox_{i}"):
            st.button(f"{s['modality']} 시리즈 보기", key=f"ser_{i}", on_click=pick_series, args=(s["modality"],))
            st.image(strip_tile(s), width="stretch")

with st.container(key="toolbar"):
    widths = [0.15 if t is None else (1.2 if len(t[1]) > 3 else 0.8) for t in TOOLS]
    for col, t in zip(st.columns(widths), TOOLS):
        if t is None:
            col.markdown('<div class="tb-sep"></div>', unsafe_allow_html=True)
            continue
        key, label, help_, fn, args, _ = t
        disabled = (key in ("tb_pet", "tb_l4", "tb_cls") and pt_doc is None) or (key == "tb_gt" and rt_doc is None)
        col.button(label, key=key, help=help_, on_click=fn, args=args, use_container_width=True, disabled=disabled)

layout = ss["vw_layout"]
level, width = PRESETS[ss["vw_wl"]]
main, side = st.columns([8.4, 1.6], gap="small")

# ---------------------------------------------------------------
# 오른쪽: ROI 측정 · 설정 (값이 정해져야 가운데 영상을 그릴 수 있어 먼저 만든다)
# ---------------------------------------------------------------
with side:
    measure_area = st.container(key="measure")
    with st.expander("⚙️ AI · ROI 설정", expanded=False):
        mode = st.radio("AI 입력", INPUT_MODES if pt_doc else ("CT",), key="rd_ai_mode")
        alpha = st.slider("PET 투명도", 0.1, 0.9, 0.45, 0.05, key="rd_alpha")
        bx = st.number_input("박스 x", 0, cols - 2, key="rd_bx")
        by = st.number_input("박스 y", 0, rows - 2, key="rd_by")
        bw = st.number_input("너비", 2, cols, key="rd_bw")
        bh = st.number_input("높이", 2, rows, key="rd_bh")
bw, bh = max(2, min(bw, cols - bx)), max(2, min(bh, rows - by))
r_c, c_c = int(by + bh // 2), int(bx + bw // 2)         # 박스 가운데 = 십자선·확대 중심

with main:
    grid_area = st.container(key="grid")
    k = st.slider("IM (슬라이스)", 1, n, key="rd_k") - 1
    status_area = st.empty()

# ---------------------------------------------------------------
# 영상 재료: PET(CT 격자), 정답 윤곽, AI
# ---------------------------------------------------------------
pet_series, pet_vol = None, None
need_pet = pt_doc is not None and (ss["vw_pet"] or layout == "PET/CT" or ss["vw_ai"])   # AI 판정은 CT 입력이어도 PET 섭취를 봄
if need_pet:
    try:
        pet_series = load_volume_cached(pt_doc["files"])
        if ss["vw_pet"] or layout == "PET/CT":
            pet_vol = pet_on_ct_volume(ct.series_uid, pt_doc["series_uid"], ct, pet_series)
    except FusionError as e:
        st.warning(str(e))

rtstruct = None
if rt_doc is not None and (ss["vw_truth"] or ss["vw_ai"]):
    try:
        rtstruct = load_rtstruct_cached(rt_doc["files"][0])
    except Exception:
        rtstruct = None


def truth_mask(kk):
    if rtstruct is None:
        return None
    try:
        m = mask_on_slice(rtstruct, "GTV_Mass", ct, kk)
    except TumorError:
        return None
    return m if m is not None and m.any() else None


ai_mask, ai_note = None, ""
if ss["vw_ai"]:
    try:
        ct_ax = window_to_uint8(ct.volume[k], level=level, width=width)
        pet_ax = (pet_to_uint8(pet_on_ct_slice(ct, pet_series, k)[0], ct.volume[k] > -300)
                  if (mode != "CT" and pet_series is not None) else None)
        inp = make_input(mode, ct_ax, pet_ax)
        emb, s_, shape = ai_embedding(ct.series_uid, k, mode, level, width, inp)
        ai_mask, score = get_sam().segment_embedded(emb, s_, shape, (bx, by, bw, bh))
        px_mm2 = ct.pixel_spacing[0] * ct.pixel_spacing[1]
        ai_note = f"AI {mode} {ai_mask.sum() * px_mm2:.0f} mm2"
        res = {"model": MODEL_NAME, "mode": mode, "slice": k + 1, "n": n, "box": (int(bx), int(by), int(bw), int(bh)),
               "area_mm2": float(ai_mask.sum() * px_mm2), "score": float(score), "patient": case_id,
               "time": datetime.now().strftime("%H:%M:%S")}
        truth = truth_mask(k)
        if truth is not None:
            box_m = np.zeros_like(truth)
            box_m[by:by + bh, bx:bx + bw] = True
            o, b = overlap(ai_mask, truth), overlap(box_m, truth)
            res.update({"dice": o["dice"], "sens": o["sensitivity"], "prec": o["precision"],
                        "base_dice": b["dice"], "gain": round(o["dice"] - b["dice"], 3),
                        "truth_mm2": float(truth.sum() * px_mm2)})
        crop = cv2.cvtColor(ct_ax, cv2.COLOR_GRAY2RGB)
        over = crop.copy()
        over[ai_mask] = (255, 50, 50)
        crop = cv2.addWeighted(crop, 0.6, over, 0.4, 0)
        res["thumb"] = crop[max(by - 30, 0):by + bh + 30, max(bx - 30, 0):bx + bw + 30]
        full = crop.copy()                                   # 처리 이력(ai_seg) 결과 그림: 빨강 AI, 초록 정답, 노랑 박스
        if truth is not None:
            cs_t, _ = cv2.findContours(truth.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(full, cs_t, -1, (0, 255, 0), 1)
        cv2.rectangle(full, (int(bx), int(by)), (int(bx + bw - 1), int(by + bh - 1)), (255, 255, 0), 1)
        res["full_bgr"] = cv2.cvtColor(full, cv2.COLOR_RGB2BGR)
        res["mask_px"] = int(ai_mask.sum())
        # AI 판정: 잘라 낸 영역의 PET 섭취·면적·CT HU·분류 확률로 종양 의심/없음/불확실 (입력 방식과 상관없이 PET이 있으면 씀)
        try:
            pet_raw = pet_on_ct_slice(ct, pet_series, k)[0] if pet_series is not None else None
            cp = ss.get("vw_cls_probs")
            cls_p = float(cp[1][k]) if cp and cp[0] == ct.series_uid and k < len(cp[1]) else None
            jf = judge_features(ai_mask, score, (bx, by, bw, bh), ct.volume[k], pet_raw, ct.pixel_spacing,
                                cls_prob=cls_p, orientation=ct.orientation)
            jv, jwhy = judge(jf, load_rule())
            res.update({"judge": jv, "judge_why": jwhy, "judge_f": jf,
                        "judge_text": finding_text(jv, jf, k + 1)})
            ai_note += f" · {jv}"
        except (AiJudgeError, FusionError) as e:
            res.update({"judge": UNSURE, "judge_why": [f"판정 계산 실패: {e}"], "judge_f": {}, "judge_text": ("", "")})
        last = ss.get("rd_ai_result")
        if not last or {kk: last.get(kk) for kk in ("mode", "slice", "box", "patient")} != \
                {kk: res[kk] for kk in ("mode", "slice", "box", "patient")}:
            ss["rd_ai_result"] = res
            ss.setdefault("rd_ai_history", []).insert(0, {kk: v for kk, v in res.items() if kk != "thumb"})
    except (AiSegError, FusionError) as e:
        ai_note = ""
        st.toast(f"AI 사용 불가: {e}")

# ---------------------------------------------------------------
# 축면 한 칸 그리기: 정사각형으로 맞추고(여백), 확대하면 박스 가운데를 중심으로 자른다
# ---------------------------------------------------------------
S = max(rows, cols)
PADX, PADY = (S - cols) // 2, (S - rows) // 2


def view_tf(size, zoom_):
    L = max(8, int(round(S / zoom_)))
    X0 = int(np.clip(c_c + PADX - L / 2, 0, S - L))
    Y0 = int(np.clip(r_c + PADY - L / 2, 0, S - L))
    return {"L": L, "X0": X0, "Y0": Y0, "s": size / L, "size": size}


def to_disp(tf, x, y):
    return (x + PADX - tf["X0"]) * tf["s"], (y + PADY - tf["Y0"]) * tf["s"]


def warp(arr, tf, nearest=False):
    pad = np.zeros((S, S) + arr.shape[2:], arr.dtype)
    pad[PADY:PADY + rows, PADX:PADX + cols] = arr
    cut = pad[tf["Y0"]:tf["Y0"] + tf["L"], tf["X0"]:tf["X0"] + tf["L"]]
    return cv2.resize(cut, (tf["size"], tf["size"]), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)


def with_pet(gray_u8, pet_u8):
    if pet_u8 is None:
        return cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)
    return blend(gray_u8, colorize(pet_u8.astype(np.float32), 255.0), alpha, pet_values=pet_u8, threshold=25)


def outline(img, mask, tf, color):
    if mask is None:
        return
    m = warp(mask.astype(np.uint8), tf, nearest=True)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, color, 2 if tf["size"] >= 400 else 1, cv2.LINE_AA)


def axial(kk, size, zoom_, *, pet=None, draw_box=True, selected=False, title="AXIAL", cross=False):
    """kk번째 축면 RGB 한 칸과 변환 정보(마우스 좌표 계산용)를 돌려준다."""
    tf = view_tf(size, zoom_)
    gray = warp(window_to_uint8(ct.volume[kk], level=level, width=width), tf)
    pet_u8 = pet if pet is not None else (pet_vol[kk] if (ss["vw_pet"] and pet_vol is not None) else None)
    img = with_pet(gray, warp(pet_u8, tf) if pet_u8 is not None else None)
    if ai_mask is not None and kk == k:
        outline(img, ai_mask, tf, SKY)       # 빨간 채우기 대신 하늘색 윤곽선 (PET을 켜도 구분되게)
    if ss["vw_truth"]:
        outline(img, truth_mask(kk), tf, GREEN)
    if draw_box and kk == k:
        (x0, y0), (x1, y1) = to_disp(tf, bx, by), to_disp(tf, bx + bw, by + bh)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), YELLOW, 1, cv2.LINE_AA)
    if cross:
        cx, cy = to_disp(tf, c_c + 0.5, r_c + 0.5)
        img = crosshair(img, int(cy), int(cx))
    big = size >= 400
    zmm = float(ct.z_positions[kk])
    bl = [wl_text(level, width)] + ([f"ZOOM x{zoom_:g}"] if zoom_ != 1 else []) + ([ai_note] if kk == k and ai_note else [])
    img = annotate(img, tl=[patient, title, date] if big else [patient],
                   tr=[f"IM {kk + 1}/{n}", ct_doc["description"][:20]] if big else [f"IM {kk + 1}/{n}"],
                   bl=bl if big else [], br=[f"Z {zmm:.1f} mm"] + ([f"{ct.pixel_spacing[0]:.2f} mm/px"] if big else []))
    if selected:
        cv2.rectangle(img, (1, 1), (size - 2, size - 2), CYAN, 3)
    return img, tf


def mouse_view(img, tf, key):
    """plotly로 그린 축면에서 드래그한 박스를 원본 좌표로 바꿔 다음 실행에 넣는다."""
    sb = to_disp(tf, bx, by)
    event = st.plotly_chart(box_select_figure(img, (sb[0], sb[1], bw * tf["s"], bh * tf["s"]), height=tf["size"]),
                            key=key, on_select="rerun", selection_mode=("box",),
                            config={"displaylogo": False, "scrollZoom": False})
    boxes = event.selection.box if event and event.selection else []
    if boxes:
        sig = repr(boxes[-1])
        d = roi_from_box(boxes[-1], (tf["size"], tf["size"]))
        if d and ss.get("rd_box_sig") != sig:
            ss["rd_box_sig"] = sig
            x0 = d[0] / tf["s"] + tf["X0"] - PADX
            y0 = d[1] / tf["s"] + tf["Y0"] - PADY
            ss["rd_box_pending"] = (round(x0), round(y0), round(d[2] / tf["s"]), round(d[3] / tf["s"]))
            st.rerun()


def vp_title(col, text):
    col.markdown(f'<div style="font-size:0.72rem;color:#7D8A99;padding:0 0.2rem">{text}</div>', unsafe_allow_html=True)


z = ss["vw_zoom"]
with grid_area:
    if layout == "1×1":
        img, tf = axial(k, CELL[layout], z, draw_box=not ss["vw_roi"])
        with st.columns([1, 2.6, 1])[1]:
            if ss["vw_roi"]:
                mouse_view(img, tf, "rd_plot_1")
            else:
                st.image(img, width="stretch")
    elif layout in ("2×2", "3×3"):
        cells = LAYOUTS[layout]
        per = int(np.sqrt(cells))
        start = int(np.clip(k - cells // 2, 0, max(0, n - cells)))
        for rr in range(per):
            for col, kk in zip(st.columns(per), range(start + rr * per, start + rr * per + per)):
                if kk < n:
                    col.image(axial(kk, CELL[layout], z, selected=(kk == k))[0], width="stretch")
    elif layout == "MPR":
        c1, c2, c3 = st.columns(3)
        img, tf = axial(k, CELL["MPR"], 1.0, draw_box=not ss["vw_roi"], cross=True)
        with c1:
            if ss["vw_roi"]:
                mouse_view(img, tf, "rd_plot_mpr")
            else:
                st.image(img, width="stretch")
        pl = planes(ct, k, r_c, c_c, out=CELL["MPR"])

        class _P:  # planes()에 PET 볼륨을 넘기기 위한 가벼운 대역
            volume = pet_vol if (ss["vw_pet"] and pet_vol is not None) else None   # uint8 그대로 (float 복사본 X)
            pixel_spacing, slice_spacing = ct.pixel_spacing, ct.slice_spacing
        ppl = planes(_P, k, r_c, c_c, out=CELL["MPR"]) if _P.volume is not None else {}
        for col, name in ((c2, "coronal"), (c3, "sagittal")):
            im, y, x = pl[name]
            rgb = with_pet(window_to_uint8(im, level=level, width=width),
                           np.clip(ppl[name][0], 0, 255).astype(np.uint8) if name in ppl else None)
            rgb = fit_square(crosshair(rgb, y, x), CELL["MPR"])
            col.image(annotate(rgb, tl=[patient, name.upper(), date], tr=[f"IM {k + 1}/{n}"],
                               bl=[wl_text(level, width)], br=[f"{ct.slice_spacing:.1f} mm"]), width="stretch")
    else:  # PET/CT: CT · PET · 융합
        if pet_vol is None:
            st.warning("이 검사에는 PET이 없습니다.")
        else:
            c1, c2, c3 = st.columns(3)
            tf = view_tf(CELL["PET/CT"], z)
            g = warp(window_to_uint8(ct.volume[k], level=level, width=width), tf)
            pv = warp(pet_vol[k], tf)
            c1.image(annotate(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB), tl=[patient, "CT", date], tr=[f"IM {k + 1}/{n}"],
                              bl=[wl_text(level, width)]), width="stretch")
            c2.image(annotate(colorize(pv.astype(np.float32), 255.0), tl=[patient, "PT", date], tr=[f"IM {k + 1}/{n}"]),
                     width="stretch")
            c3.image(axial(k, CELL["PET/CT"], z, pet=pet_vol[k], title="PET/CT")[0], width="stretch")

status_area.markdown(f'<div class="status"><span>{ss.get("vw_cls_msg") or "Ready"} · {case_id} · {layout} · {ss["vw_wl"]} '
                     f'{wl_text(level, width)} · ZOOM x{z:g} · IM {k + 1}/{n}</span>'
                     f'<span>ROI {"켜짐 (1×1 · MPR 축면에서 드래그)" if ss["vw_roi"] else "꺼짐"} · '
                     f'AI: {MODEL_NAME} · 교육용, 진단에 쓰지 않음</span></div>', unsafe_allow_html=True)

# --- 오른쪽 측정 칸: ROI 통계 (박스 안 CT HU, PET)
with measure_area:
    st.markdown('<div class="side-cap">ROI MEASURE</div>', unsafe_allow_html=True)
    stt = roi_stats(ct.volume[k], (bx, by, bw, bh), ct.pixel_spacing)
    lines = [("mean", f"{stt['mean']:.1f} HU"), ("sd", f"{stt['std']:.1f}"),
             ("min/max", f"{stt['min']:.0f}/{stt['max']:.0f}"), ("area", f"{stt['area_mm2']:.0f} mm²"),
             ("box", f"{bx},{by} {bw}×{bh}")]
    if pet_series is not None:
        try:
            pv_raw = pet_on_ct_slice(ct, pet_series, k)[0][by:by + bh, bx:bx + bw]
            lines.append(("PET mean", f"{np.nanmean(pv_raw):.0f}"))
        except FusionError:
            pass
    st.markdown('<div class="meas">' + "<br>".join(f'<span class="k">{a}</span>{b}' for a, b in lines) + "</div>",
                unsafe_allow_html=True)

# ---------------------------------------------------------------
# 판독 칸: ① AI 검증 결과 (자동)  ② 소견  ③ 결론 (직접 작성)  + 버튼
# ---------------------------------------------------------------
if not ss["vw_report"]:
    st.stop()

st.markdown('<div class="rp-cap">판독 (REPORT) · 검토 업무 화면의 요약 리포트와 같은 기록으로 저장됩니다 (Firestore)</div>',
            unsafe_allow_html=True)
flash = ss.pop("rd_flash", None)
if flash:
    (st.success if flash[0] else st.error)(flash[1])

ai = ss.get("rd_ai_result")
ai = ai if ai and ai.get("patient") == case_id else None
report, memo_list = case_report(store, case_id, user)
saved = parse_report(report.get("content") if report else "")
can_edit, why = wf.check_can_edit_memo(case, user)
fk, ck, dk = f"rd_f_{case_id}", f"rd_c_{case_id}", f"rd_decision_{case_id}"
if ss.get("rd_loaded_report") != (case_id, report.get("updated_at") if report else None):
    ss["rd_loaded_report"] = (case_id, report.get("updated_at") if report else None)   # DB 값이 바뀌면 칸을 다시 채움
    ss[fk], ss[ck] = saved["findings"], saved["conclusion"]


def ai_summary(r) -> str:
    """판독문 [AI 판정] 줄의 요약. 판정이 있으면 판정 요약, 없으면(예전 결과) 면적만."""
    if r.get("judge") and r.get("judge_f"):
        return judge_summary(r["judge"], r["judge_f"]) + f", 슬라이스 {r['slice']}"
    return f"AI({r['model']}, 입력 {r['mode']}) 슬라이스 {r['slice']}, 종양 추정 면적 약 {r['area_mm2']:.0f} mm²"


def take_ai():
    """AI 판정을 판독문 말투의 소견·결론 초안으로 붙여 넣는다. 불확실이면 넣지 않고 박스를 다시 그리게 안내."""
    if not ai:
        return
    find, conc = ai.get("judge_text") or ("", "")
    if not find:
        ss["rd_flash"] = (False, "AI 판정이 '불확실'이라 소견 초안을 만들지 않았습니다. "
                                 "종양을 감싸도록 박스를 다시 그리고 AI를 다시 돌려 주세요.")
        return
    cur_f, cur_c = ss.get(fk, "").strip(), ss.get(ck, "").strip()
    ss[fk] = (cur_f + "\n" if cur_f else "") + "[AI 초안] " + find
    ss[ck] = (cur_c + "\n" if cur_c else "") + "[AI 초안] " + conc


def memo_request_id():
    if "rd_memo_req" not in ss:
        ss["rd_memo_req"] = uuid.uuid4().hex
    return ss["rd_memo_req"]


def kst(text):
    try:
        return datetime.fromisoformat(text).astimezone(KST).strftime("%m-%d %H:%M")
    except (TypeError, ValueError):
        return "-"


w_left, w_mid, w_right = st.columns([2.0, 5.2, 1.4])
with w_left.container(border=True):
    h1, h2 = st.tabs(["AI 이력", "판독 이력"])
    with h1:
        hist = [h for h in ss.get("rd_ai_history", []) if h["patient"] == case_id]
        if hist:
            st.dataframe([{"시각": h["time"], "입력": h["mode"], "IM": h["slice"], "판정": h.get("judge", "-"),
                           "Dice": h.get("dice", "-"), "대비": h.get("gain", "-")} for h in hist],
                         hide_index=True, height=230)
        else:
            st.caption("도구 줄의 '🤖 AI'를 켜면 여기에 쌓입니다 (이 화면에서만). 처리 이력 저장은 오른쪽 버튼.")
    with h2:
        logs = store.list_status_logs(case_id)
        lines = [f"{kst(g.get('at'))} · {wf.STATUS_NAMES.get(g.get('to_status'), g.get('to_status'))} · "
                 f"{names.get(g.get('actor'), '-')}" + (f" · {g['reason']}" if g.get("reason") else "") for g in logs]
        if report:
            lines += [f"{kst(e.get('at'))} · 판독문 수정 · {names.get(e.get('by_uid'), '-')}"
                      for e in report.get("edit_log", [])]
        st.caption("\n\n".join(sorted(lines)) if lines else "아직 기록이 없습니다.")

with w_mid.container(border=True):
    st.markdown("**① AI 검증 결과** <span style='color:#7D8A99;font-size:0.8rem'>(자동 · 수정 불가)</span>",
                unsafe_allow_html=True)
    decision = None
    if ai is None:
        st.info("아직 AI 결과가 없습니다. 🎯 종양장으로 종양 장을 찾고, ⬚ ROI로 박스를 그린 뒤 '🤖 AI'를 켜 주세요.")
        if saved["ai"]:
            st.caption(f"저장된 판독문의 AI 판정: {saved['ai']}")
    else:
        c_img, c_txt = st.columns([1, 2.4])
        c_img.image(ai["thumb"], width="stretch")
        good = ai.get("gain") is not None and ai["gain"] >= 0.05
        verdict = ("✅ 박스 전체보다 잘 맞음" if good else "⚠️ 박스 전체와 비슷함 (경계를 못 잡았을 가능성)") \
            if "gain" in ai else "정답 윤곽이 없어 정확도 계산 안 함"
        jv = ai.get("judge")
        if jv:
            c_txt.markdown(f"#### {VERDICT_ICON[jv]} AI 판정: {jv}")
            c_txt.caption("\n".join(f"- {w}" for w in ai.get("judge_why", [])))
            if jv == UNSURE:
                c_txt.warning("판정 보류: 종양(고섭취 부위)을 감싸도록 ⬚ ROI 박스를 다시 그린 뒤 AI를 다시 돌려 주세요.")
        jf = ai.get("judge_f") or {}
        items = [("모델", f"{ai['model']} · 입력 {ai['mode']}"), ("슬라이스", f"{ai['slice']} / {ai['n']}"),
                 ("AI 종양 면적", f"{ai['area_mm2']:.0f} mm²" + (f" (약 {jf['long_cm']:.1f} × {jf['short_cm']:.1f} cm)"
                                                              if jf.get("long_cm") else "")),
                 ("모델 점수", f"{ai['score']:.3f} (경계가 깔끔한 정도, 참고용)")]
        if "dice" in ai:
            items += [("정답 대비 Dice", f"{ai['dice']:.3f} (민감도 {ai['sens']:.3f}, 정밀도 {ai['prec']:.3f})"),
                      ("박스 전체 대비", f"{ai['gain']:+.3f} (박스 전체 Dice {ai['base_dice']:.3f})"),
                      ("정답 대비 검증", verdict)]
        c_txt.markdown("\n".join(f"- **{a}**: {b}" for a, b in items))
        decision = st.radio("판독의 AI 판정", ["보류", "채택", "기각"], horizontal=True, key=dk,
                            help="AI 결과를 판독에 반영할지 판독의가 결정합니다.")
    st.markdown("**② 판독의 소견 (FINDINGS)**")
    st.text_area("소견", key=fk, height=110, label_visibility="collapsed", disabled=not can_edit,
                 placeholder="예: 좌측 대퇴부 근육 내 약 9 cm 크기의 종괴. PET에서 섭취 증가...")
    st.markdown("**③ 결론 (CONCLUSION)**")
    st.text_area("결론", key=ck, height=70, label_visibility="collapsed", disabled=not can_edit,
                 placeholder="예: 연부조직 육종 의심, 조직검사 권고")
    if not can_edit:
        st.caption(f"판독문을 쓸 수 없는 이유: {why}")

with w_right.container(border=True):
    st.caption(f"상태: **{wf.STATUS_NAMES.get(status, status)}** · 판독문 {'작성됨' if report else '없음'}")
    # 배정됨·재검토 → 검토 시작 (역할4 상태 흐름 그대로)
    if status in (wf.ASSIGNED, wf.RE_REVIEW) and case.get("assignee") == user["uid"]:
        if st.button("검토 시작" if status == wf.ASSIGNED else "다시 검토 시작", type="primary", use_container_width=True):
            ss["rd_flash"] = wf.change_status(store, case_id, wf.IN_REVIEW, user, expected_from=status)
            st.rerun()
    st.button("AI 소견 가져오기", on_click=take_ai, disabled=ai is None or not can_edit, use_container_width=True,
              help="① AI 판정을 판독문 말투의 소견·결론 초안으로 붙여 넣습니다. 그다음 판독의가 고쳐 쓰면 됩니다.")

    def report_text():
        return compose_report(ss.get(fk, ""), ss.get(ck, ""),
                              decision if ai else (saved["ai"].split(" · ")[0] if saved["ai"] else None),
                              ai_summary(ai) if ai else (saved["ai"].split(" · ", 1)[1] if " · " in saved["ai"] else None))

    if st.button("임시저장 (Suspend)", use_container_width=True, disabled=not can_edit):
        if not (ss.get(fk, "").strip() or ss.get(ck, "").strip()):
            st.warning("소견이나 결론을 먼저 적어 주세요.")
        else:
            res = save_report(store, case_id, user, report_text(), memo_request_id())
            ss.pop("rd_memo_req", None)
            ss["rd_flash"] = res
            st.rerun()
    if st.button("판독 완료 (Confirm)", type="primary", use_container_width=True,
                 disabled=not can_edit or status != wf.IN_REVIEW):
        if not ss.get(fk, "").strip() or not ss.get(ck, "").strip():
            st.warning("소견과 결론을 모두 적어 주세요.")
        elif ai is not None and decision == "보류":
            st.warning("AI 판정(채택 또는 기각)을 골라 주세요.")
        else:
            ok, msg = save_report(store, case_id, user, report_text(), memo_request_id())
            ss.pop("rd_memo_req", None)
            if ok:
                ok, msg = wf.change_status(store, case_id, wf.COMPLETED, user, expected_from=status)
            ss["rd_flash"] = (ok, "판독 완료: " + msg if ok else msg)
            st.rerun()

    # AI 분할 결과를 처리 이력(ai_seg)으로 저장 → 검토 업무 화면·대시보드(역할4)에 나옴
    if ai is not None and "full_bgr" in ai:
        can_hist, why_hist = check_can_save_history(case, user)
        if st.button("💾 AI 결과 이력 저장", use_container_width=True, disabled=not can_hist,
                     help=why_hist if not can_hist else "영상처리 화면 10번과 같은 처리 이력(ai_seg)으로 저장"):
            feats = {"ai_area_mm2": round(ai["area_mm2"], 1), "ai_px": ai["mask_px"], "model_score": round(ai["score"], 3)}
            if "dice" in ai:
                feats.update({"dice": ai["dice"], "sensitivity": ai["sens"], "precision": ai["prec"],
                              "box_dice": ai["base_dice"], "dice_gain": ai["gain"],
                              "truth_area_mm2": round(ai["truth_mm2"], 1),
                              "verdict": "잘된 사례" if ai["gain"] >= 0.05 else "안된 사례"})
            else:
                feats["verdict"] = "정답 없음"
            if ai.get("judge"):
                feats.update(judge_history_fields(ai["judge"], ai.get("judge_f") or {}))
            key = repr((case_id, ai["slice"], ai["mode"], ai["box"]))
            if ss.get("rd_hist_key") != key:
                ss["rd_hist_key"], ss["rd_hist_req"] = key, new_request_id()
            ok, msg, _ = save_history(
                FirestoreHistoryStore(get_db()), storage_root(), user, case, image_id=ct_doc["image_id"],
                slice_index=ai["slice"] - 1, algorithm=AI_ALGORITHM,
                params={"model": MODEL_NAME, "input": ai["mode"], "prompt": "box", "source": MODEL_SOURCE},
                window={"level": int(level), "width": int(width)}, roi=ai["box"], features=feats,
                result_image=ai["full_bgr"], history_id=ss["rd_hist_req"], roi_applied=True)
            (st.success if ok else st.warning)(msg)

    final = "\n".join([
        f"[케이스] {case_id}   [환자] {patient}   [검사] {case.get('exam_type') or 'CT'} 검사일 {exam_date} (CT {ct_doc['description']}, 촬영 {shot_date})",
        f"[판독의] {names.get(case.get('assignee'), user.name or user.email)}   [상태] {wf.STATUS_NAMES.get(status, status)}",
        "", report_text(), "", "※ 교육용 모의 판독이며 진단에 쓰지 않습니다."])
    st.download_button("판독문 내려받기", final, file_name=f"report_{case_id}.txt", use_container_width=True)
    if status == wf.COMPLETED:
        st.success("판독 완료된 케이스입니다. 고치려면 관리자가 재검토로 보내야 합니다.")
