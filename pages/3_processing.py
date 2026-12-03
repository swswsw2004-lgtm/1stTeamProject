"""
영상처리 화면 — 알고리즘 선택, 파라미터 조절, 원본/결과 비교
담당: 역할3
위치: pages/3_processing.py

흐름: 로그인 확인 → 데이터 폴더에서 CT 시리즈 고르기 → 슬라이스·창(window) 고르기
      → 알고리즘·파라미터 고르기 (Otsu는 ROI도) → 원본/결과 나란히 보기
      → AI 종양 장 찾기(분류: 장마다 종양 확률 → 최고 확률 장으로 이동)
      → AI 종양 분할(박스 → MobileSAM, 입력 CT / PET / CT+PET)
      → 정답(RTSTRUCT) 종양 면적·부피 — AI 분할 결과를 평가하는 기준
      → 케이스를 골라 처리 이력 저장 → 이력 목록 · 저장된 설정으로 다시 실행(재현 확인)

사용하는 모듈
- 역할1 core.auth.require_login       : 로그인 안 했으면 화면 멈춤
- 역할2 core.dicom_io                 : 시리즈 찾기(find_series)
- 역할3 core.cache                    : CT 볼륨 공유 캐시 load_volume_cached (뷰어와 같이 씀, 최대 2개)
- 역할3 core.processing               : window_to_uint8, run_algorithm, ALGORITHMS(파라미터 범위)
- 역할3 core.roi                      : ROI 통계(평균·표준편차·분산·면적 mm²)와 히스토그램
- 역할3 core.ai_cls                   : AI 종양 장 찾기 (MobileNetV3-Small 분류 ONNX, 전처리 공통)
- 역할3 core.ai_seg                   : AI 종양 분할 (MobileSAM ONNX, 박스 프롬프트)
- 역할3 core.tumor                    : 종양 마스크·면적·부피, PET 평균 (AI 결과 평가 기준)
- 역할3 core.history                  : 처리 이력 저장(권한·중복 확인)·조회·재현
- 역할1·2 core.cases / core.images     : 환자 ID로 케이스 찾기, 시리즈 UID로 image_id 찾기
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.auth import require_role
from core.ai_seg import (INPUT_MODES, MODEL_NAME, MODEL_SOURCE, AiSegError, SamOnnx, ai_features, make_input,
                         pet_to_uint8)
from core.ai_cls import (CLS_MODEL_NAME, CLS_MODEL_SOURCE, CLS_MODEL_VERSION, CLS_ONNX, CLS_WINDOW, AiClsError, ClsOnnx,
                         auc_score, cls_curve_image, cls_features, cls_input, confusion, pet_volume_u8,
                         slice_labels, tumor_roi_name)
from core.cache import load_rtstruct_cached, load_volume_cached
from core.dicom_io import DicomLoadError, find_series
from core.processing import ALGO_VERSION, ALGORITHMS, ProcessingError, run_algorithm, window_to_uint8
from core.cases import FirestoreCaseStore, list_cases
from core.firebase import get_db
from core.fusion import FusionError, draw_contours, pet_on_ct_slice, roi_names
from core.history import (AI_ALGORITHM, AI_CLS_ALGORITHM, RECORD_VERSIONS, TUMOR_ALGORITHM, FirestoreHistoryStore, HistoryError, check_can_save_history, is_ai, is_record_only,
                          list_histories, load_result_image, new_request_id, rerun_history, same_ai_result,
                          same_result, save_history)
from core.images import FirestoreImageStore, list_images
from core.roi import clamp_roi_size, roi_from_box, roi_histogram, roi_stats
from core.tumor import TumorError, mask_on_slice, overlap, tumor_features, tumor_metrics
from core.workflow import STATUS_NAMES

st.set_page_config(page_title="영상처리", page_icon="🧪", layout="wide")
user = require_role("reviewer", "admin")   # 메뉴와 같은 권한 (docs/permissions.md)

try:  # 결과 PNG: STORAGE/results/<케이스ID>/<이력ID>.png (secrets.toml이 없으면 기본 위치)
    STORAGE = st.secrets.get("storage_dir", "./data/storage")
except Exception:
    STORAGE = "./data/storage"

st.title("🧪 영상처리")
st.caption("교육용 모의 케이스 · 데이터 출처: TCIA Soft-tissue-Sarcoma (CC BY 3.0) · 분석 수치는 진단 결과가 아닙니다.")

WINDOW_PRESETS = {
    "연부조직 (L40 / W400)": (40, 400),
    "좁은 연부조직 (L40 / W150)": (40, 150),
    "뼈 (L400 / W1500)": (400, 1500),
    "직접 입력": None,
}


# ---------------------------------------------------------------
# 데이터 불러오기 (캐시: 폴더 훑기·CT 읽기를 매번 다시 하지 않도록)
# ---------------------------------------------------------------
@st.cache_data(show_spinner="DICOM 폴더를 훑는 중입니다 (처음 한 번만 오래 걸려요)...")
def scan_ct_series(root):
    """데이터 폴더 안의 CT 시리즈 목록 (픽셀은 안 읽음)."""
    return [
        {
            "patient_id": s.patient_id,
            "description": s.description,
            "series_uid": s.series_uid,
            "n_files": s.n_files,
            "files": tuple(str(f) for f in s.files),
        }
        for s in find_series(root)
        if s.modality == "CT"
    ]


@st.cache_data(show_spinner=False)
def scan_tumor_series(root, patient_id):
    """같은 환자의 PET·RTSTRUCT 시리즈 목록 (정답 종양 면적·부피 계산용)."""
    return [
        {"modality": s.modality, "description": s.description, "series_uid": s.series_uid,
         "files": tuple(str(f) for f in s.files)}
        for s in find_series(root)
        if s.patient_id == patient_id and s.modality in ("PT", "RTSTRUCT")
    ]


@st.cache_resource(show_spinner="AI 모델을 불러오는 중입니다...")
def get_sam():
    """AI 모델(ONNX)은 앱 전체에서 한 번만 불러온다."""
    return SamOnnx()


@st.cache_resource(max_entries=4, show_spinner="AI가 영상 특징을 계산하는 중입니다 (한 장에 약 1초)...")
def ai_embedding(series_uid, index, mode, level, width, _image):
    """같은 장·같은 입력이면 무거운 인코더를 다시 돌리지 않는다. 박스만 바꾸면 빠르게 다시 분할된다."""
    return get_sam().embed(_image)


@st.cache_resource(show_spinner="분류 AI 모델을 불러오는 중입니다...")
def _load_cls(path, mtime):
    """분류 모델(ONNX)은 앱 전체에서 한 번만 불러온다. 파일 위치·수정 시각이 바뀌면 다시 불러온다."""
    return ClsOnnx(path)


def get_cls():
    path = os.path.abspath(CLS_ONNX)
    return _load_cls(path, os.path.getmtime(path) if os.path.exists(path) else None)


def load_cls_info() -> dict:
    """학습 때 저장한 정보(검증 지표, 기준값, 학습 환자). 없으면 빈 dict (기준값 0.5)."""
    try:
        return json.loads(Path("weights/cls_mobilenetv3.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@st.cache_data(max_entries=4, show_spinner="AI가 CT 전체 장을 훑는 중입니다 (처음 한 번 수 초)...")
def cls_scan(ct_uid, pt_uid, _ct, _pt):
    """환자 한 명의 모든 장에 대해 '종양이 있을 확률'. 같은 CT·PET 조합이면 다시 계산하지 않는다."""
    pet8 = pet_volume_u8(_ct, _pt)
    batch = np.stack([cls_input(_ct.volume[k], pet8[k]) for k in range(_ct.volume.shape[0])])
    return get_cls().predict(batch)


@st.cache_data(max_entries=4, show_spinner=False)
def cls_truth(ct_uid, rt_file, _ct, _rt):
    """정답 종양 장 (그래프 회색 막대, AUC 계산용). 종양 윤곽이 없으면 None."""
    roi = tumor_roi_name(roi_names(_rt))
    return slice_labels(_rt, _ct, roi) if roi else None


@st.cache_data(show_spinner="종양 면적·부피를 계산하는 중입니다 (슬라이스 전체를 훑어요)...")
def compute_tumor(rt_file, roi_name, ct_files, pet_files, _rt, _ct, _pt):
    """같은 RTSTRUCT·윤곽·CT·PET 조합이면 다시 계산하지 않는다 (밑줄 인자는 캐시 키에서 제외)."""
    return tumor_metrics(_rt, roi_name, _ct, pt=_pt)




def param_widget(name, spec, key):
    """ALGORITHMS에 적힌 범위대로 슬라이더·체크박스를 만든다."""
    if spec.get("type") == "bool":
        return st.checkbox(name, value=spec["default"], key=key)
    if isinstance(spec["default"], int) and isinstance(spec["step"], int):
        return st.slider(name, spec["min"], spec["max"], spec["default"], spec["step"], key=key)
    return st.slider(name, float(spec["min"]), float(spec["max"]), float(spec["default"]),
                     float(spec["step"]), key=key)


def int_slider(container, label, lo, hi, key=None, value=None):
    """정수 슬라이더. 고를 수 있는 값이 하나뿐이면(lo == hi) Streamlit 슬라이더가 에러를 내므로
    슬라이더 대신 값을 글로 보여 주고 그 값을 돌려준다 (예: 1장짜리 시리즈, 오른쪽 끝에 붙은 ROI)."""
    if hi <= lo:
        if key is not None:
            st.session_state[key] = lo
        container.caption(f"{label}: {lo} (고를 수 있는 값이 하나뿐)")
        return lo
    if key is not None:
        return container.slider(label, lo, hi, key=key)
    return container.slider(label, lo, hi, value if value is not None else lo)


def draw_roi(img, roi):
    """원본 위에 ROI를 빨간 사각형으로 그린다 (화면 표시용, 원본 배열은 안 바꿈)."""
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if roi:
        x, y, w, h = roi
        cv2.rectangle(rgb, (x, y), (x + w - 1, y + h - 1), (255, 0, 0), 2)
    return rgb



def roi_figure(img, roi):
    """마우스로 ROI를 그리는 그림 (plotly). 영상은 PNG로 보내 가볍게, 박스 선택이 되도록 투명한 점을 깐다."""
    import base64
    H, W = img.shape
    ok, buf = cv2.imencode(".png", img)
    fig = go.Figure(go.Image(source="data:image/png;base64," + base64.b64encode(buf.tobytes()).decode(), hoverinfo="skip"))
    step = max(H, W) // 64 or 1
    gy, gx = [a.ravel() for a in np.mgrid[0:H:step, 0:W:step]]
    fig.add_trace(go.Scatter(x=gx, y=gy, mode="markers", marker={"opacity": 0, "size": 4},
                             hoverinfo="skip", showlegend=False))
    if roi is not None:
        x, y, w, h = roi
        fig.add_shape(type="rect", x0=x - 0.5, y0=y - 0.5, x1=x + w - 0.5, y1=y + h - 0.5,
                      line={"color": "red", "width": 2})
    fig.update_xaxes(visible=False, range=[-0.5, W - 0.5])
    fig.update_yaxes(visible=False, range=[H - 0.5, -0.5], scaleanchor="x")
    fig.update_layout(dragmode="select", height=480, margin={"l": 0, "r": 0, "t": 0, "b": 0},
                      uirevision="roi", newselection={"line": {"color": "yellow"}})
    return fig

# ---------------------------------------------------------------
# 1. 영상 고르기 (사이드바)
# ---------------------------------------------------------------
with st.sidebar:
    st.header("1. 영상 선택")
    root = st.text_input("데이터 폴더", value="data/sts",
                         help="data/README.md 방법으로 받은 DICOM 폴더 (Git에는 올라가지 않음)")
    try:
        series_list = scan_ct_series(root)
    except DicomLoadError as e:
        st.error(str(e))
        st.stop()
    if not series_list:
        st.warning("이 폴더에서 CT 시리즈를 찾지 못했습니다. 데이터 폴더 경로를 확인해 주세요.")
        st.stop()

    patients = sorted({s["patient_id"] for s in series_list})
    patient = st.selectbox("환자", patients)
    candidates = [s for s in series_list if s["patient_id"] == patient]
    series = st.selectbox(
        "CT 시리즈", candidates,
        format_func=lambda s: f"{s['description'] or '(설명 없음)'} · {s['n_files']}장",
    )

try:
    ct = load_volume_cached(series["files"])   # 뷰어와 같은 캐시 (앱 전체 CT 최대 2개)
except DicomLoadError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    n_slices = ct.volume.shape[0]
    # 7번 '최고 확률 장으로 이동'이 슬라이스를 바꿀 수 있게 key로 관리 (시리즈가 바뀌면 가운데 장부터)
    if st.session_state.get("slice_series") != series["series_uid"]:
        st.session_state["slice_series"] = series["series_uid"]
        st.session_state["slice_idx"] = n_slices // 2 + 1
    if "slice_jump" in st.session_state:
        st.session_state["slice_idx"] = st.session_state.pop("slice_jump")
    st.session_state["slice_idx"] = min(max(int(st.session_state.get("slice_idx", 1)), 1), n_slices)
    idx = int_slider(st, "슬라이스", 1, n_slices, key="slice_idx") - 1
    z = float(ct.z_positions[idx])
    st.caption(f"z = {z:.1f} mm · 픽셀 {ct.pixel_spacing[0]:.2f} × {ct.pixel_spacing[1]:.2f} mm")

    preset = st.selectbox("창 (window)", list(WINDOW_PRESETS))
    if WINDOW_PRESETS[preset] is None:
        level = st.number_input("창 중심 (level)", -2000, 4000, 40)
        width = st.number_input("창 너비 (width)", 1, 6000, 400)
    else:
        level, width = WINDOW_PRESETS[preset]

hu = ct.volume[idx]
try:
    img = window_to_uint8(hu, level=level, width=width)
except ProcessingError as e:
    st.error(str(e))
    st.stop()

# ---------------------------------------------------------------
# 2. ROI(관심 영역) 지정
# ---------------------------------------------------------------
st.subheader("2. ROI 지정")
H, W = img.shape
use_roi = st.checkbox("ROI 사용", value=True, key="use_roi",
                      help="종양처럼 보고 싶은 부분을 사각형으로 지정하면 통계와 히스토그램을 계산해요.")
roi = None
if use_roi:
    # 슬라이더를 만들기 전에 값이 영상 밖으로 나가지 않게 너비·높이를 줄여 둔다
    for k, v in (("roi_x", W // 4), ("roi_y", H // 4), ("roi_w", W // 4), ("roi_h", H // 4)):
        st.session_state.setdefault(k, v)
    if st.toggle("마우스로 ROI 그리기", value=True, key="roi_mouse",
                 help="영상 위에서 드래그하면 그 사각형이 ROI가 되고, 아래 슬라이더로 픽셀 단위로 다듬을 수 있어요."):
        current = (st.session_state.roi_x, st.session_state.roi_y, st.session_state.roi_w, st.session_state.roi_h)
        event = st.plotly_chart(roi_figure(img, current), key="roi_plot", on_select="rerun",
                                selection_mode=("box",), config={"displaylogo": False, "scrollZoom": False})
        boxes = event.selection.box if event and event.selection else []
        if boxes:
            new_roi = roi_from_box(boxes[-1], (H, W))
            signature = repr(boxes[-1])
            # 같은 박스를 매번 다시 적용하면 슬라이더로 다듬은 값이 덮어써지므로, 새로 그린 박스만 반영
            if new_roi and st.session_state.get("roi_box_applied") != signature:
                st.session_state["roi_box_applied"] = signature
                st.session_state.roi_x, st.session_state.roi_y, st.session_state.roi_w, st.session_state.roi_h = new_roi
                st.rerun()
        st.caption("빨간 사각형 = 지금 ROI · 영상 위를 드래그해서 새로 그리기 · 슬라이더로 미세 조정")
    st.session_state.roi_x, st.session_state.roi_y, st.session_state.roi_w, st.session_state.roi_h = clamp_roi_size(
        st.session_state.roi_x, st.session_state.roi_y, st.session_state.roi_w, st.session_state.roi_h, (H, W))
    c1, c2, c3, c4 = st.columns(4)
    x = int_slider(c1, "ROI x", 0, W - 1, key="roi_x")
    y = int_slider(c2, "ROI y", 0, H - 1, key="roi_y")
    w = int_slider(c3, "ROI 너비", 1, W - x, key="roi_w")
    h = int_slider(c4, "ROI 높이", 1, H - y, key="roi_h")
    roi = (x, y, w, h)
    st.caption(f"영상 크기 {W}×{H} · 너비는 최대 {W - x}, 높이는 최대 {H - y}까지 (영상 밖으로 나가지 않게 자동 조절)")

# ---------------------------------------------------------------
# 3. 알고리즘·파라미터 고르기
# ---------------------------------------------------------------
st.subheader("3. 알고리즘 선택")
name = st.selectbox("알고리즘", list(ALGORITHMS), format_func=lambda k: ALGORITHMS[k]["label"])

params = {}
specs = ALGORITHMS[name]["params"]
if specs:
    cols = st.columns(len(specs))
    for col, (pname, spec) in zip(cols, specs.items()):
        with col:
            params[pname] = param_widget(pname, spec, key=f"{name}_{pname}")

otsu_roi = None
if name == "otsu":
    if roi is None:
        st.info("Otsu는 ROI 없이 슬라이스 전체에 적용합니다. 근육·지방·침대까지 같이 나뉘어서 종양만 따로 안 잡힐 수 있어요.")
    else:
        apply_in_roi = st.checkbox("ROI 안에서만 계산하기", value=True,
                                   help="슬라이스 전체에 걸면 근육·지방·침대까지 같이 나뉘어서 종양만 따로 안 잡혀요.")
        otsu_roi = roi if apply_in_roi else None

# ---------------------------------------------------------------
# 4. 실행 + 원본/결과 비교
# ---------------------------------------------------------------
st.subheader("4. 원본 / 결과 비교")
try:
    result, features = run_algorithm(name, img, params, roi=otsu_roi)
except ProcessingError as e:
    st.error(f"처리할 수 없습니다: {e}")
    st.stop()

left, right = st.columns(2)
with left:
    st.image(draw_roi(img, roi), caption=f"원본 · 슬라이스 {idx + 1}/{n_slices} · {preset}",
             width="stretch")
with right:
    st.image(result, caption=f"결과 · {ALGORITHMS[name]['label']}", clamp=True,
             width="stretch")

st.subheader("5. 특징값")
area_mm2 = None
if "area_px" in features:
    area_mm2 = features["area_px"] * ct.pixel_spacing[0] * ct.pixel_spacing[1]
metric_cols = st.columns(4)
metric_cols[0].metric("평균 밝기", f"{features['mean']:.1f}")
metric_cols[1].metric("표준편차", f"{features['std']:.1f}")
if "threshold" in features:
    metric_cols[2].metric("Otsu 임계값", f"{features['threshold']:.0f}")
    metric_cols[3].metric("흰색 면적", f"{features['area_px']} px", f"{area_mm2:.0f} mm²", delta_color="off")

# ---------------------------------------------------------------
# 6. ROI 분석 (통계 + 히스토그램)
# ---------------------------------------------------------------
roi_record = None
if roi is not None:
    st.subheader("6. ROI 분석")
    try:
        hu_stats = roi_stats(hu, roi, pixel_spacing=ct.pixel_spacing)
        before = roi_stats(img, roi)
        after = roi_stats(result, roi)
        counts, edges = roi_histogram(hu, roi, bins=60, value_range=(level - width / 2, level + width / 2))
    except ProcessingError as e:
        st.error(f"ROI를 계산할 수 없습니다: {e}")
    else:
        m = st.columns(4)
        m[0].metric("ROI 평균 (HU)", f"{hu_stats['mean']:.1f}")
        m[1].metric("ROI 표준편차 (HU)", f"{hu_stats['std']:.1f}")
        m[2].metric("ROI 면적", f"{hu_stats['area_mm2']:.0f} mm²", f"{hu_stats['n_px']} px", delta_color="off")
        m[3].metric("HU 범위", f"{hu_stats['min']:.0f} ~ {hu_stats['max']:.0f}")

        st.caption("처리 전/후 ROI 비교 (8비트 밝기 기준) — 표준편차가 줄면 잡음이 줄었다는 뜻")
        st.dataframe(pd.DataFrame(
            {"평균": [before["mean"], after["mean"]], "표준편차": [before["std"], after["std"]],
             "분산": [before["var"], after["var"]]},
            index=["처리 전", f"처리 후 ({name})"],
        ).round(2))

        st.caption(f"ROI 안 HU 히스토그램 (창 범위 {level - width / 2:.0f} ~ {level + width / 2:.0f} HU)")
        centers = (edges[:-1] + edges[1:]) / 2
        st.bar_chart(pd.DataFrame({"픽셀 수": counts}, index=pd.Index(centers.round(0), name="HU")))
        roi_record = {k: hu_stats[k] for k in ("x", "y", "w", "h", "area_mm2")}
        roi_record["hu_mean"] = round(hu_stats["mean"], 2)
        roi_record["hu_std"] = round(hu_stats["std"], 2)

# ---------------------------------------------------------------
# 7. AI 종양 장 찾기 (core/ai_cls.py, MobileNetV3-Small 분류) — AI task ①
# ---------------------------------------------------------------
others = scan_tumor_series(root, patient)
pt_list = [d for d in others if d["modality"] == "PT"]
rt_list = [d for d in others if d["modality"] == "RTSTRUCT"]
ref_rt_doc = next((d for d in rt_list if d["description"] == "RTstruct_CT"), rt_list[0] if rt_list else None)

cls_record = None      # 10번에서 처리 이력(ai_cls)으로 저장할 분류 결과
tumor_record = None    # 10번에서 처리 이력(tumor_volume)으로 저장할 종양 부피
st.subheader("7. AI 종양 장 찾기 (분류)")
cls_info = load_cls_info()
cls_val = cls_info.get("val_metrics") or {}
st.caption(f"모델: {CLS_MODEL_NAME} — ImageNet 사전학습 모델을 STS 환자 {len(cls_info.get('train_patients', [])) or '?'}명으로 "
           f"전이학습. 입력 [CT, PET, CT]. 검증 AUC {cls_val.get('auc', '-')}. "
           "CT 전체 장을 훑어 장마다 '종양이 있을 확률'을 매깁니다. 확률이 높은 장에서 아래 8번 분할 AI로 경계를 그립니다.")
cls_on = st.toggle("AI 종양 장 찾기 켜기", value=False, key="cls_on",
                   help="처음 한 번은 PET을 CT에 맞추느라 수 초 걸립니다. 같은 환자는 다시 계산하지 않습니다.")
if cls_on:
    if not pt_list:
        st.info("이 환자는 PET이 없어 분류 AI를 쓸 수 없습니다 (입력이 CT+PET).")
    else:
        try:
            probs = cls_scan(series["series_uid"], pt_list[0]["series_uid"], ct,
                             load_volume_cached(pt_list[0]["files"]))
        except (AiClsError, FusionError) as e:
            st.info(str(e))
        else:
            thr = float(cls_info.get("threshold", 0.5))
            truth_y = None
            if ref_rt_doc is not None:
                try:
                    truth_y = cls_truth(series["series_uid"], ref_rt_doc["files"][0], ct,
                                        load_rtstruct_cached(ref_rt_doc["files"][0]))
                except Exception:
                    truth_y = None
            best = int(np.argmax(probs))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("지금 장 종양 확률", f"{probs[idx]:.3f}", "종양 있음" if probs[idx] >= thr else "없음",
                      delta_color="off")
            c2.metric("최고 확률 장", f"{best + 1}번", f"확률 {probs[best]:.3f}", delta_color="off")
            c3.metric("기준값 넘는 장", f"{int((probs >= thr).sum())}장", f"기준값 {thr:.3f}", delta_color="off",
                      help="검증 환자에서 민감도+특이도가 가장 큰 값으로 정한 기준값")
            if truth_y is not None and truth_y.any():
                cm = confusion(truth_y, probs, thr)
                c4.metric("정답과 비교 (AUC)", f"{auc_score(truth_y, probs):.3f}",
                          f"민감도 {cm['sensitivity']} · 특이도 {cm['specificity']}", delta_color="off")
            if st.button("🎯 최고 확률 장으로 이동", key="cls_jump"):
                st.session_state["slice_jump"] = best + 1
                st.rerun()

            fig = go.Figure()
            xs = np.arange(1, len(probs) + 1)
            if truth_y is not None and truth_y.any():
                fig.add_trace(go.Bar(x=xs, y=truth_y.astype(float), marker_color="rgba(150,150,150,0.35)",
                                     name="정답 종양 장 (RTstruct_CT)", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=xs, y=probs, mode="lines", name="AI 종양 확률", line=dict(width=2)))
            fig.add_hline(y=thr, line_dash="dash", line_color="red", annotation_text=f"기준값 {thr:.3f}")
            fig.add_vline(x=idx + 1, line_color="orange", annotation_text="지금 장")
            fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), bargap=0,
                              xaxis_title="슬라이스 번호", yaxis=dict(title="확률", range=[0, 1.02]),
                              legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig, width="stretch", key="cls_chart")
            feats_cls = cls_features(probs, thr, truth_y)
            cls_record = {"slice": best,
                          "params": {"model": CLS_MODEL_NAME, "version": CLS_MODEL_VERSION, "source": CLS_MODEL_SOURCE,
                                     "input": "CT+PET", "rtstruct": ref_rt_doc["description"] if ref_rt_doc else None},
                          "features": feats_cls, "image": cls_curve_image(probs, thr, truth_y, idx)}
            if truth_y is not None and truth_y.any():
                hit = bool(truth_y[best])
                (st.success if hit else st.warning)(
                    f"최고 확률 장({best + 1}번)은 정답 종양 장{'입니다 (적중)' if hit else '이 아닙니다 (빗나감)'}. "
                    "회색 막대 = 정답 종양 장, 파란 선 = AI 확률")

# ---------------------------------------------------------------
# 8. AI 종양 분할 (core/ai_seg.py, MobileSAM ONNX) — AI task ②
# ---------------------------------------------------------------
st.subheader("8. AI 종양 분할")
st.caption(f"모델: {MODEL_NAME} — 박스 안의 대상을 분할하는 사전학습 모델 "
           "(github.com/ChaoningZhang/MobileSAM). 위 2번 ROI가 AI에게 주는 박스입니다. 교육용 결과이며 진단에 쓰지 않습니다.")


def truth_on(index):
    """평가 기준: 재현 실험과 같은 RTstruct_CT의 GTV_Mass (없으면 None)."""
    if ref_rt_doc is None:
        return None
    try:
        ref_rt = load_rtstruct_cached(ref_rt_doc["files"][0])
        if "GTV_Mass" in roi_names(ref_rt):
            return mask_on_slice(ref_rt, "GTV_Mass", ct, index)
    except TumorError:
        return None
    return None


def run_ai(index, mode, box, lv, wd):
    """index번째 장을 창(lv, wd)으로 바꾸고 입력(mode)·박스로 AI 분할. (AI 입력 영상, 마스크, 점수)
    8번 화면과 10번 재현 확인이 같은 함수를 쓴다."""
    ct8 = window_to_uint8(ct.volume[index], level=lv, width=wd)
    pet8 = None
    if mode != "CT":
        pet_vol = load_volume_cached(pt_list[0]["files"])
        pet_raw, _ = pet_on_ct_slice(ct, pet_vol, index)
        pet8 = pet_to_uint8(pet_raw, ct.volume[index] > -300)
    ai_in = make_input(mode, ct8, pet8)
    emb, scale, shape = ai_embedding(series["series_uid"], index, mode, int(lv), int(wd), ai_in)
    mask, score = get_sam().segment_embedded(emb, scale, shape, box)
    return ai_in, mask, score


px_mm2 = ct.pixel_spacing[0] * ct.pixel_spacing[1]
ai_record = None   # 10번에서 처리 이력으로 저장할 AI 결과 (켜져 있고 성공했을 때만)
ai_on = st.toggle("AI 분할 켜기", value=False, key="ai_on",
                  help="켜면 지금 슬라이스와 ROI 박스로 AI가 종양 마스크를 추론합니다. 슬라이스를 바꾸면 처음 한 번 약 1초 걸려요.")
if ai_on:
    if roi is None:
        st.info("AI에게 줄 박스가 필요합니다. 위 2번에서 'ROI 사용'을 켜고 종양 주위에 박스를 그려 주세요.")
    else:
        modes = INPUT_MODES if pt_list else ("CT",)
        mode = st.radio("AI 입력 영상", modes, horizontal=True, key="ai_mode",
                        help="CT+PET: 컬러 3채널에 [CT, PET, CT]. 이 종양은 CT에서 근육과 밝기가 같아 PET을 같이 줄 때 잘 잡힙니다.")
        try:
            ai_input, ai_mask, ai_score = run_ai(idx, mode, roi, level, width)
        except (AiSegError, FusionError) as e:
            st.info(str(e))
        else:
            truth = truth_on(idx)
            feats = ai_features(ai_mask, ai_score, px_mm2, roi, truth)
            a1, a2 = st.columns(2)
            with a1:
                shown = cv2.cvtColor(ai_input, cv2.COLOR_GRAY2RGB) if ai_input.ndim == 2 else ai_input.copy()
                over = shown.copy()
                over[ai_mask] = (255, 40, 40)
                shown = cv2.addWeighted(shown, 0.55, over, 0.45, 0)
                if truth is not None and truth.any():
                    cs, _ = cv2.findContours(truth.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(shown, cs, -1, (0, 255, 0), 1)
                x, y, w, h = roi
                cv2.rectangle(shown, (x, y), (x + w - 1, y + h - 1), (255, 255, 0), 1)
                st.image(shown, caption=f"AI 입력: {mode} · 빨강 = AI 결과 · 초록 = 정답 윤곽 · 노랑 = 박스",
                         width="stretch")
            with a2:
                m1, m2 = st.columns(2)
                m1.metric("AI 종양 면적", f"{feats['ai_area_mm2']:.0f} mm²", f"{feats['ai_px']} px", delta_color="off")
                m2.metric("모델 점수", f"{ai_score:.3f}", help="모델이 스스로 매긴 예상 정확도(IoU). 높다고 정답과 맞는 건 아님")
                if "dice" in feats:
                    rows = [{"방법": f"AI ({mode})", "dice": feats["dice"], "sensitivity": feats["sensitivity"],
                             "precision": feats["precision"]},
                            {"방법": "기준값: 박스 전체", "dice": feats["box_dice"]}]
                    df = pd.DataFrame(rows).rename(columns={"dice": "Dice", "sensitivity": "민감도", "precision": "정밀도"})
                    st.caption(f"정답({ref_rt_doc['description']} GTV_Mass, 이 장 {feats['truth_area_mm2']:.0f} mm²)과 비교")
                    st.dataframe(df, hide_index=True)
                    gain = feats["dice_gain"]
                    if feats["verdict"] == "안된 사례":
                        st.warning(f"AI Dice가 박스를 통째로 칠한 것과 비슷합니다(차이 {gain:+.3f}). "
                                   "종양 경계를 못 잡았을 가능성이 높아요. 입력을 CT+PET으로 바꾸거나 박스를 다시 그려 보세요.")
                    else:
                        st.success(f"AI가 박스를 통째로 칠한 것보다 Dice {gain:+.3f} 더 잘 맞췄습니다.")
                else:
                    st.caption("이 장에는 정답 윤곽이 없어 정확도는 계산하지 않습니다.")
                st.caption(f"판정: **{feats['verdict']}** · 아래 10번에서 '저장할 결과'를 AI로 고르면 처리 이력에 남습니다.")
            ai_record = {"params": {"model": MODEL_NAME, "input": mode, "prompt": "box", "source": MODEL_SOURCE},
                         "features": feats, "image": cv2.cvtColor(shown, cv2.COLOR_RGB2BGR)}  # PNG 저장은 BGR 순서

# ---------------------------------------------------------------
# 9. 정답(RTSTRUCT) 종양 면적·부피 — AI 평가 기준 (core/tumor.py)
# ---------------------------------------------------------------
st.subheader("9. 정답 종양 면적·부피 (RTSTRUCT 기준)")
st.caption("데이터에 들어 있는 정답 종양 윤곽(RTSTRUCT)으로 면적과 부피를 계산합니다. "
           "이 값은 AI 분할 결과가 얼마나 맞았는지 비교하는 기준이며, AI 결과가 아닙니다. "
           "교육용 계산값이며 진단에 쓰지 않습니다.")
if not rt_list:   # others, rt_list, pt_list는 7번에서 이미 읽음
    st.info("이 환자의 RTSTRUCT(종양 윤곽)가 데이터 폴더에 없습니다.")
else:
    # 재현 실험과 같은 RTstruct_CT를 기본으로 (MRI 기준 T1·T2FS 윤곽은 CT와 좌표계가 달라 맞지 않음)
    default_rt = next((i for i, d in enumerate(rt_list) if d["description"] == "RTstruct_CT"), 0)
    t1, t2, t3 = st.columns([2, 1, 1])
    rt_doc = t1.selectbox("종양 윤곽 (RTSTRUCT)", rt_list, index=default_rt,
                          format_func=lambda d: d["description"] or d["series_uid"][-8:])
    rtstruct = load_rtstruct_cached(rt_doc["files"][0])
    names = roi_names(rtstruct)
    roi_name = t2.selectbox("윤곽 이름", names, index=names.index("GTV_Mass") if "GTV_Mass" in names else 0)
    use_pet = t3.checkbox("PET 평균도 계산", value=bool(pt_list), disabled=not pt_list,
                          help="종양 안쪽 PET 값 평균 (CT 격자로 맞춘 PET, 단위는 PET Units 태그)")
    pet = load_volume_cached(pt_list[0]["files"]) if (use_pet and pt_list) else None
    try:
        tm = compute_tumor(rt_doc["files"][0], roi_name, series["files"], pt_list[0]["files"] if pet else None,
                           rtstruct, ct, pet)
        here = mask_on_slice(rtstruct, roi_name, ct, idx)
    except TumorError as e:
        st.warning(str(e))
    else:
        k = st.columns(4)
        k[0].metric("종양 부피", f"{tm['volume_ml']:.1f} mL")
        k[1].metric("윤곽 있는 슬라이스", f"{tm['num_slices']}장", f"간격 {tm['slice_spacing_mm']:.2f} mm", delta_color="off")
        k[2].metric("가장 큰 단면", f"{tm['max_area_mm2']:.0f} mm²", f"슬라이스 {tm['max_index'] + 1}", delta_color="off")
        if tm["mean_value"] is not None:
            k[3].metric("종양 안 PET 평균", f"{tm['mean_value']:.0f}", tm["value_unit"] or "", delta_color="off")

        # 10번에서 처리 이력(tumor_volume)으로 저장: 가장 큰 단면 장에 윤곽을 그린 그림 (BGR)
        mx = tm["max_index"]
        big = cv2.cvtColor(window_to_uint8(ct.volume[mx], level=level, width=width), cv2.COLOR_GRAY2BGR)
        cs_big, _ = cv2.findContours(mask_on_slice(rtstruct, roi_name, ct, mx).astype("uint8"), cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(big, cs_big, -1, (0, 255, 0), 1)
        tumor_record = {"slice": mx, "image": big, "features": tumor_features(tm),
                        "params": {"roi_name": roi_name, "rtstruct": rt_doc["description"],
                                   "method": "RTSTRUCT 정답 윤곽 마스크 면적 × 슬라이스 간격"}}

        here_mm2 = here.sum() * ct.pixel_spacing[0] * ct.pixel_spacing[1]
        a, b = st.columns(2)
        with a:
            polys = [c for c in cv2.findContours(here.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]]
            st.image(draw_contours(img, [p.reshape(-1, 2) for p in polys]),
                     caption=f"슬라이스 {idx + 1} · 초록 = RTSTRUCT 종양 윤곽 · 이 장 면적 {here_mm2:.0f} mm²",
                     width="stretch")
        with b:
            st.caption("슬라이스별 종양 단면적 (mm²)")
            st.line_chart(pd.DataFrame({"단면적(mm²)": [s["area_mm2"] for s in tm["per_slice"]]},
                                       index=pd.Index([s["index"] + 1 for s in tm["per_slice"]], name="슬라이스")))
            if here.any() and name == "otsu":
                o = overlap(result > 0, here)
                st.caption("지금 Otsu 결과와 RTSTRUCT 정답 비교 (이 슬라이스)")
                st.dataframe(pd.DataFrame([{"Dice": o["dice"], "민감도": o["sensitivity"], "정밀도": o["precision"]}]),
                             hide_index=True)
            elif not here.any():
                st.caption(f"이 슬라이스에는 종양 윤곽이 없습니다. 슬라이스 {tm['max_index'] + 1}에서 단면이 가장 큽니다.")

# ---------------------------------------------------------------
# 10. 처리 이력 저장 · 조회 (core/history.py)
# ---------------------------------------------------------------
st.subheader("10. 처리 이력")
features_rec = {**features, **({"area_mm2": round(area_mm2, 1)} if area_mm2 is not None else {})}
if roi_record:
    features_rec.update({"roi_hu_mean": roi_record["hu_mean"], "roi_hu_std": roi_record["hu_std"],
                         "roi_area_mm2": round(roi_record["area_mm2"], 1)})
window_rec = {"level": int(level), "width": int(width)}

# 무엇을 저장할지: 영상처리 결과(4번) / AI 분할(8번) / AI 분류(7번) / 종양 부피(9번) 중 지금 화면에 있는 것
targets = {"algo": f"영상처리 결과 ({ALGORITHMS[name]['label']})"}
if ai_record is not None:
    targets["ai"] = f"AI 분할 ({ai_record['params']['input']} · {ai_record['features']['verdict']})"
if cls_record is not None:
    targets["cls"] = f"AI 종양 장 찾기 (최고 확률 {cls_record['features']['top_slice']}번)"
if tumor_record is not None:
    targets["tumor"] = f"종양 부피 ({tumor_record['features']['volume_ml']:.1f} mL)"
target = "algo"
if len(targets) > 1:
    target = st.radio("저장할 결과", list(targets), horizontal=True, key="hist_target", format_func=targets.get)
save_slice, save_window, save_roi = idx, window_rec, roi
if target == "ai":
    save_alg, save_params, save_feats = AI_ALGORITHM, ai_record["params"], ai_record["features"]
    save_img, save_roi_applied = ai_record["image"], True
elif target == "cls":   # 장 번호 = 최고 확률 장, 창 = 분류 입력에 쓰는 고정 창
    save_alg, save_params, save_feats = AI_CLS_ALGORITHM, cls_record["params"], cls_record["features"]
    save_img, save_roi_applied, save_roi = cls_record["image"], False, None
    save_slice, save_window = cls_record["slice"], {"level": CLS_WINDOW[0], "width": CLS_WINDOW[1]}
elif target == "tumor":  # 장 번호 = 가장 큰 단면 장
    save_alg, save_params, save_feats = TUMOR_ALGORITHM, tumor_record["params"], tumor_record["features"]
    save_img, save_roi_applied, save_roi, save_slice = tumor_record["image"], False, None, tumor_record["slice"]
else:
    save_alg, save_params, save_feats = name, params, features_rec
    save_img, save_roi_applied = result, otsu_roi is not None

# 같은 결과(설정이 같으면)는 같은 요청 ID → 연속 클릭해도 한 번만 저장
setting_key = repr((series["series_uid"], save_slice, save_alg, sorted(save_params.items()), save_window, save_roi,
                    save_roi_applied, sorted((save_feats or {}).items())))
if st.session_state.get("hist_setting") != setting_key:
    st.session_state["hist_setting"] = setting_key
    st.session_state["hist_request_id"] = new_request_id()
request_id = st.session_state["hist_request_id"]

try:
    db = get_db()
    cases = [c for c in list_cases(FirestoreCaseStore(db)) if c.get("patient_id") == patient]
except Exception as e:  # Firebase 설정이 없거나 네트워크 오류
    st.warning(f"Firestore에 연결하지 못해 처리 이력 저장은 쓸 수 없습니다 ({type(e).__name__}).")
    st.stop()

if not cases:
    st.info(f"환자 {patient}로 등록된 케이스가 없습니다. cases 화면에서 케이스를 먼저 등록하면 처리 이력을 남길 수 있어요.")
    st.stop()

case = st.selectbox("저장할 케이스", cases,
                    format_func=lambda c: f"{c['case_id']} · {STATUS_NAMES.get(c.get('status'), c.get('status'))}")
images = list_images(FirestoreImageStore(db), case["case_id"])
image = next((d for d in images if d.get("series_uid") == series["series_uid"]), None)
if image is None:
    st.caption("이 CT 시리즈는 케이스 영상으로 등록되어 있지 않아 image_id 없이 저장됩니다.")

can_save, reason = check_can_save_history(case, user)
if st.button("💾 처리 이력 저장", disabled=not can_save, type="primary"):
    ok, msg, hid = save_history(
        FirestoreHistoryStore(db), STORAGE, user, case,
        image_id=image["id"] if image else None, slice_index=save_slice, algorithm=save_alg, params=save_params,
        window=save_window, roi=save_roi, features=save_feats, result_image=save_img,
        history_id=request_id, roi_applied=save_roi_applied,
    )
    (st.success if ok else st.warning)(msg)
if not can_save:
    st.caption(f"저장 버튼이 꺼진 이유: {reason}")

with st.expander("저장될 값 미리보기"):
    st.json({"history_id": request_id, "case_id": case["case_id"], "image_id": image["id"] if image else None,
             "slice_index": save_slice, "algorithm": save_alg,
             "algorithm_version": RECORD_VERSIONS.get(save_alg, ALGO_VERSION), "params": save_params,
             "window": save_window, "roi": dict(zip(("x", "y", "w", "h"), save_roi)) if save_roi else None,
             "roi_applied": save_roi_applied, "features": save_feats})

def result_text(h) -> str:
    f = h.get("features") or {}
    if is_ai(h):
        return f"{f.get('verdict', '-')} · Dice {f.get('dice', '-')}"
    if h.get("algorithm") == AI_CLS_ALGORITHM:
        hit = {True: " · 적중", False: " · 빗나감"}.get(f.get("hit"), "")
        return f"최고 확률 {f.get('top_slice')}번 p={f.get('top_prob')}{hit}"
    if h.get("algorithm") == TUMOR_ALGORITHM:
        return f"{f.get('volume_ml')} mL · {f.get('num_slices')}장"
    return "-"


histories = list_histories(FirestoreHistoryStore(db), case["case_id"])
st.caption(f"{case['case_id']}의 처리 이력 {len(histories)}건 (최근 순)")
if histories:
    st.dataframe(pd.DataFrame([{
        "시각": h.get("executed_at", "")[:16], "알고리즘": h.get("algorithm"), "버전": h.get("algorithm_version"),
        "슬라이스": None if h.get("slice_index") is None else h["slice_index"] + 1,
        "파라미터": (f"{h['params'].get('input')} 입력" if is_ai(h) or h.get("algorithm") == AI_CLS_ALGORITHM
                     else str(h.get("params") or {})),
        "결과": result_text(h),
        "ROI": str(h.get("roi") or "-"), "이력 ID": h["id"],
    } for h in histories]), hide_index=True)

    pick = st.selectbox("다시 실행해 볼 이력", histories, format_func=lambda h: f"{h['executed_at'][:16]} · {h['algorithm']} · {h['id']}")
    if st.button("🔁 저장된 설정으로 다시 실행 (재현 확인)"):
        same_series = image is not None and pick.get("image_id") == image["id"]
        if pick.get("slice_index") is None or not same_series:
            st.warning("지금 열린 CT 시리즈와 다른 영상의 이력입니다. 같은 시리즈를 열고 다시 시도해 주세요.")
        else:
            if is_record_only(pick):   # 분류·종양 부피: 7번·9번에서 지금 다시 계산한 값과 비교
                now_rec = cls_record if pick["algorithm"] == AI_CLS_ALGORITHM else tumor_record
                keys = ("top_slice", "top_prob") if pick["algorithm"] == AI_CLS_ALGORITHM else ("volume_ml", "num_slices")
                if now_rec is None:
                    st.info("7번(분류) 또는 9번(종양 부피) 칸을 켜서 지금 값을 계산한 뒤 다시 눌러 주세요.")
                else:
                    saved_f, now_f = pick.get("features") or {}, now_rec["features"]
                    same = all(saved_f.get(k) == now_f.get(k) for k in keys)
                    (st.success if same else st.error)(
                        ("저장된 값과 같습니다 (재현 성공): " if same else "저장된 값과 다릅니다: ")
                        + ", ".join(f"{k} {saved_f.get(k)} → {now_f.get(k)}" for k in keys))
            elif is_ai(pick):   # AI: 저장된 장·창·입력·박스로 다시 추론해서 픽셀 수와 Dice 비교
                r_, w_ = pick.get("roi") or {}, pick.get("window") or {"level": 40, "width": 400}
                box = tuple(r_[k] for k in ("x", "y", "w", "h"))
                try:
                    _, m_, sc_ = run_ai(pick["slice_index"], pick["params"]["input"], box, w_["level"], w_["width"])
                except (AiSegError, FusionError, KeyError) as e:
                    st.warning(f"AI를 다시 실행할 수 없습니다: {e}")
                else:
                    again_f = ai_features(m_, sc_, px_mm2, box, truth_on(pick["slice_index"]))
                    saved_f = pick.get("features") or {}
                    if same_ai_result(saved_f, again_f):
                        st.success(f"저장된 AI 결과와 같습니다: {again_f['ai_px']} px, Dice {again_f.get('dice', '-')} (재현 성공)")
                    else:
                        st.error(f"저장 {saved_f.get('ai_px')} px / Dice {saved_f.get('dice')} → 다시 실행 "
                                 f"{again_f['ai_px']} px / Dice {again_f.get('dice')}. 모델 파일이나 입력이 바뀌었는지 확인해 주세요.")
            else:
                try:
                    again, _ = rerun_history(pick, ct.volume[pick["slice_index"]])
                    saved = load_result_image(STORAGE, pick["result_path"])
                except HistoryError as e:
                    st.warning(str(e))
                else:
                    if same_result(again, saved):
                        st.success("저장된 결과와 픽셀 하나까지 같습니다. (재현 성공)")
                    else:
                        st.error("저장된 결과와 다릅니다. 알고리즘 버전이나 원본 영상이 바뀌었는지 확인해 주세요.")
                    a, b = st.columns(2)
                    a.image(saved, caption="저장된 결과", clamp=True, width="stretch")
                    b.image(again, caption="다시 실행한 결과", clamp=True, width="stretch")

# --- 보고서용: 저장한 AI 결과를 잘된 사례 / 안된 사례로 나눠 모아 보기
ai_hist = [h for h in histories if is_ai(h)]
with st.expander(f"🤖 AI 사례 모아 보기 (보고서용) · {len(ai_hist)}건", expanded=False):
    if not ai_hist:
        st.caption("8번에서 AI를 켜고, 10번 '저장할 결과'를 AI로 골라 저장하면 여기에 모입니다.")
    for label in ("잘된 사례", "안된 사례", "정답 없음"):
        group = [h for h in ai_hist if (h.get("features") or {}).get("verdict") == label]
        if not group:
            continue
        st.markdown(f"**{label}** ({len(group)}건)")
        cols = st.columns(3)
        for i, h in enumerate(group):
            f = h.get("features") or {}
            try:
                pic = load_result_image(STORAGE, h["result_path"])
            except HistoryError:
                pic = None
            with cols[i % 3]:
                if pic is not None:
                    st.image(pic[..., ::-1] if pic.ndim == 3 else pic, width="stretch")
                st.caption(f"IM {h['slice_index'] + 1} · 입력 {h['params'].get('input')} · Dice {f.get('dice', '-')}"
                           f" (박스 전체 {f.get('box_dice', '-')}) · {h['id']}")
