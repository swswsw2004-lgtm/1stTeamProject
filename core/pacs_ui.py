"""
PACS 스타일 화면 요소 (실제 병원 판독 화면처럼 보이게)
담당: 역할3 (공통으로 써도 됨)
위치: core/pacs_ui.py

- annotate      : 영상 네 모서리에 DICOM 정보 글자 넣기 (환자 ID, 슬라이스, 창 W/L, 위치, 배율 등)
                  실제 PACS처럼 영어 약어로 표시 (OpenCV는 한글 글꼴을 못 그림)
- patient_bar   : 화면 위쪽 환자/검사 정보 줄
- inject_css    : 어두운 테마에 맞게 여백·영상 테두리 다듬기

사용 예:
    from core.pacs_ui import annotate, patient_bar, inject_css
    inject_css()
    patient_bar("STS_001", "CT", "2000-09-07", "CT IMAGES - RESEARCH")
    st.image(annotate(img, tl=["STS_001", "CT"], tr=["IM 29/267"], bl=["W:400 L:40"], br=["Z:-789.8mm"]))
"""
from __future__ import annotations

import html

import cv2
import numpy as np
import streamlit as st

FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT = (235, 235, 210)      # 살짝 노란 흰색 (PACS 오버레이 느낌)
ACCENT = (120, 200, 255)    # 하늘색 (RGB)


def annotate(img: np.ndarray, tl=(), tr=(), bl=(), br=(), scale: float | None = None) -> np.ndarray:
    """영상 네 모서리에 글자를 넣은 RGB 영상을 돌려준다. 원본은 바꾸지 않는다.
    tl/tr/bl/br: 왼쪽 위·오른쪽 위·왼쪽 아래·오른쪽 아래에 넣을 줄 목록(ASCII)."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)
    h, w = out.shape[:2]
    s = scale or max(0.35, min(w, h) / 1100)
    th = max(1, int(round(s * 2)))
    line_h = int(26 * s / 0.5)
    pad = int(8 * s / 0.5)

    def put(text, x, y, align_right=False):
        (tw, _), _ = cv2.getTextSize(text, FONT, s, th)
        if align_right:
            x = w - pad - tw
        cv2.putText(out, text, (x, y), FONT, s, (0, 0, 0), th + 2, cv2.LINE_AA)   # 그림자
        cv2.putText(out, text, (x, y), FONT, s, TEXT, th, cv2.LINE_AA)

    for i, t in enumerate(tl):
        put(str(t), pad, pad + line_h * (i + 1) - line_h // 4)
    for i, t in enumerate(tr):
        put(str(t), 0, pad + line_h * (i + 1) - line_h // 4, align_right=True)
    for i, t in enumerate(reversed(list(bl))):
        put(str(t), pad, h - pad - line_h * i)
    for i, t in enumerate(reversed(list(br))):
        put(str(t), 0, h - pad - line_h * i, align_right=True)
    return out


def wl_text(level, width) -> str:
    return f"W:{int(width)} L:{int(level)}"


def inject_css():
    """어두운 판독 화면에 맞는 작은 스타일 조정 (여백 줄이기, 영상 테두리)."""
    st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 1rem;}
[data-testid="stImage"] img {border: 1px solid #2A313B; border-radius: 2px; background: #000;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
.pacs-bar {display:flex; flex-wrap:wrap; gap:0; margin:0 0 0.8rem 0; border:1px solid #2A313B;
           background:#11161D; border-radius:4px; overflow:hidden; font-size:0.86rem;}
.pacs-bar > div {padding:0.45rem 0.9rem; border-right:1px solid #2A313B;}
.pacs-bar > div:last-child {border-right:none;}
.pacs-bar .k {color:#7D8A99; font-size:0.72rem; display:block; letter-spacing:0.03em;}
.pacs-bar .v {color:#E6EDF5; font-weight:600;}
.pacs-bar .ai {color:#4FC3F7;}
</style>""", unsafe_allow_html=True)


def patient_bar(patient_id, modality=None, study_date=None, series=None, extra: dict | None = None):
    """화면 위쪽 환자·검사 정보 줄 (실제 PACS 상단 헤더처럼)."""
    items = [("PATIENT", patient_id), ("MODALITY", modality), ("STUDY DATE", study_date), ("SERIES", series)]
    items += list((extra or {}).items())
    cells = "".join(
        f'<div><span class="k">{html.escape(str(k))}</span><span class="v">{html.escape(str(v))}</span></div>'
        for k, v in items if v not in (None, ""))
    st.markdown(f'<div class="pacs-bar">{cells}</div>', unsafe_allow_html=True)


def study_date(header) -> str | None:
    """DICOM StudyDate(YYYYMMDD) → YYYY-MM-DD"""
    d = str(getattr(header, "StudyDate", "") or "")
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else None


def box_select_figure(rgb: np.ndarray, box=None, height: int = 480):
    """마우스로 사각형을 그릴 수 있는 영상 그림 (plotly 박스 선택).
    rgb: 화면에 보여 줄 영상, box: (x, y, 너비, 높이) 화면 픽셀 좌표로 지금 박스(노란 사각형)."""
    import base64

    import plotly.graph_objects as go

    img = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB) if rgb.ndim == 2 else rgb
    h, w = img.shape[:2]
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    fig = go.Figure(go.Image(source="data:image/png;base64," + base64.b64encode(buf.tobytes()).decode(),
                             hoverinfo="skip"))
    step = max(h, w) // 64 or 1                       # 박스 선택이 되도록 투명한 점을 촘촘히 깐다
    gy, gx = [a.ravel() for a in np.mgrid[0:h:step, 0:w:step]]
    fig.add_trace(go.Scatter(x=gx, y=gy, mode="markers", marker={"opacity": 0, "size": 4},
                             hoverinfo="skip", showlegend=False))
    if box is not None:
        x, y, bw, bh = box
        fig.add_shape(type="rect", x0=x - 0.5, y0=y - 0.5, x1=x + bw - 0.5, y1=y + bh - 0.5,
                      line={"color": "#FFE066", "width": 2})
    fig.update_xaxes(visible=False, range=[-0.5, w - 0.5])
    fig.update_yaxes(visible=False, range=[h - 0.5, -0.5], scaleanchor="x")
    fig.update_layout(dragmode="select", height=height, margin={"l": 0, "r": 0, "t": 0, "b": 0},
                      paper_bgcolor="#000", plot_bgcolor="#000", uirevision="box",
                      newselection={"line": {"color": "#FFE066"}})
    return fig
