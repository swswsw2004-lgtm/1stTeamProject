"""
MPR(다평면 재구성): CT 볼륨에서 축면·관상면·시상면을 잘라 실제 PACS처럼 3면을 같이 보여 준다
담당: 역할3
위치: core/mpr.py

좌표 약속 (core.dicom_io.Series 기준)
  volume[k, r, c] : k = 슬라이스(z가 작은 쪽, 즉 발 쪽부터), r = 행(앞→뒤), c = 열(오른쪽→왼쪽)
  축면  axial    = volume[k]          → (행, 열)
  관상면 coronal  = volume[:, r, :]    → (z, 열)   위쪽이 머리 쪽이 되도록 위아래를 뒤집음
  시상면 sagittal = volume[:, :, c]    → (z, 행)   위쪽이 머리 쪽

관상면·시상면은 슬라이스 간격(mm)과 픽셀 간격(mm)이 달라서, 세로를 늘려 실제 비율(mm)로 맞춘다.
화면 세 칸 크기를 맞추려고, 관상면·시상면은 지금 슬라이스 위아래로 '축면 너비(mm)만큼'만 잘라 보여 준다.
"""
from __future__ import annotations

import cv2
import numpy as np

YELLOW = (230, 210, 60)
CYAN = (80, 200, 230)


def z_window(series, k: int) -> tuple[int, int]:
    """관상면·시상면에 보여 줄 슬라이스 범위 [k0, k1): 축면 너비(mm)와 같은 높이(mm)."""
    n, _, cols = series.volume.shape
    width_mm = cols * float(series.pixel_spacing[1])
    half = max(1, int(round(width_mm / float(series.slice_spacing) / 2)))
    k0 = min(max(0, k - half), max(0, n - 2 * half))
    return k0, min(n, k0 + 2 * half)


def _stretch(plane: np.ndarray, series, out_w: int) -> np.ndarray:
    """(z, 가로) 평면을 mm 비율에 맞게 늘리고, 머리 쪽이 위로 오게 뒤집는다."""
    zs, w = plane.shape
    h_mm = zs * float(series.slice_spacing)
    w_mm = w * float(series.pixel_spacing[1])
    out_h = max(1, int(round(out_w * h_mm / w_mm)))
    return cv2.resize(np.flipud(plane), (out_w, out_h), interpolation=cv2.INTER_LINEAR)


def planes(series, k: int, r: int, c: int, out: int = 512):
    """세 평면(HU 값)과 십자선 위치를 돌려준다.
    반환: {"axial": (영상, 가로선 y, 세로선 x), "coronal": (...), "sagittal": (...)}"""
    vol = series.volume
    n, rows, cols = vol.shape
    k, r, c = int(np.clip(k, 0, n - 1)), int(np.clip(r, 0, rows - 1)), int(np.clip(c, 0, cols - 1))
    k0, k1 = z_window(series, k)

    ax = cv2.resize(vol[k], (out, int(round(out * rows / cols))), interpolation=cv2.INTER_LINEAR)
    sy, sx = ax.shape[0] / rows, out / cols

    cor = _stretch(vol[k0:k1, r, :], series, out)
    sag = _stretch(vol[k0:k1, :, c], series, out)
    zy = lambda img: int(round((k1 - 1 - k + 0.5) / (k1 - k0) * img.shape[0]))   # 뒤집었으니 위가 k1
    return {
        "axial": (ax, int(round((r + 0.5) * sy)), int(round((c + 0.5) * sx))),
        "coronal": (cor, zy(cor), int(round((c + 0.5) * sx))),
        "sagittal": (sag, zy(sag), int(round((r + 0.5) * out / rows))),
    }


def crosshair(img_u8: np.ndarray, y: int, x: int, color=YELLOW, gap: int = 12) -> np.ndarray:
    """다른 두 평면의 위치를 보여 주는 십자선 (가운데는 비워서 영상이 가려지지 않게)."""
    out = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB) if img_u8.ndim == 2 else img_u8.copy()
    h, w = out.shape[:2]
    for p1, p2 in (((0, y), (x - gap, y)), ((x + gap, y), (w - 1, y)),
                   ((x, 0), (x, y - gap)), ((x, y + gap), (x, h - 1))):
        cv2.line(out, p1, p2, color, 1, cv2.LINE_AA)
    return out


def fit_square(img: np.ndarray, size: int = 512) -> np.ndarray:
    """세 칸 크기를 맞추려고 검은 여백을 붙여 정사각형으로 (비율은 유지)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    img = cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    canvas = np.zeros((size, size) + img.shape[2:], img.dtype)
    y0, x0 = (size - h) // 2, (size - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = img
    return canvas
