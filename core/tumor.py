"""
종양 마스크 · 면적 · 부피 (정답 RTSTRUCT 기준, AI 분할 결과를 평가할 때 비교 기준으로 씀)
담당: 역할3
위치: core/tumor.py

계산 방법 (교육용)
  1) RTSTRUCT 종양 윤곽(mm 좌표)을 슬라이스마다 CT 픽셀 좌표로 바꾼다
     (역할2 core.fusion.contours_on_slice 재사용 — 뷰어에 그리는 윤곽과 같은 위치)
  2) 윤곽 안쪽을 칠해 마스크를 만들고, 면적 = 픽셀 수 × 픽셀 넓이(mm²)
  3) 부피 = Σ(슬라이스별 면적 mm²) × 슬라이스 간격(mm) ÷ 1000  → mL
  4) PET이 있으면 마스크 안 PET 평균값 (CT 격자로 맞춘 PET, 단위는 PET Units 태그 그대로)

주의: 진단용이 아닌 교육용 계산값. 슬라이스 사이를 보간하지 않는 단순 합산이라 실제 부피와 차이가 날 수 있다.

사용 예:
    from core.tumor import tumor_metrics
    m = tumor_metrics(rtstruct, "GTV_Mass", ct, pt=pet)
    m["volume_ml"], m["num_slices"], m["per_slice"]
"""
from __future__ import annotations

import cv2
import numpy as np

from core.fusion import FusionError, contours_on_slice, pet_on_ct_slice


class TumorError(ValueError):
    """화면에 그대로 보여 줄 한국어 메시지를 담는 오류."""


def mask_on_slice(rtstruct, roi_name: str, series, index: int) -> np.ndarray:
    """슬라이스 index에서 roi_name 윤곽 안쪽 = True 인 (행, 열) 마스크."""
    _, rows, cols = series.volume.shape
    try:
        polys = contours_on_slice(rtstruct, roi_name, series, index)
    except FusionError as e:
        raise TumorError(str(e)) from e
    mask = np.zeros((rows, cols), np.uint8)
    pts = [np.round(p).astype(np.int32).reshape(-1, 1, 2) for p in polys if len(p) >= 3]
    if pts:
        cv2.fillPoly(mask, pts, 1)
    return mask.astype(bool)


def tumor_metrics(rtstruct, roi_name: str, series, pt=None) -> dict:
    """시리즈 전체를 훑어 종양 면적·부피를 계산한다.

    반환:
      per_slice      : [{index, z_mm, area_px, area_mm2}] 윤곽이 있는 슬라이스만
      num_slices     : 윤곽이 있는 슬라이스 수
      slice_spacing_mm, volume_ml
      max_index, max_area_mm2 : 단면이 가장 큰 슬라이스
      mean_value, value_unit  : PET이 있을 때 종양 안 평균 PET 값 (없으면 None)
    """
    spacing = float(series.slice_spacing or 0)
    if spacing <= 0:
        raise TumorError("슬라이스 간격을 알 수 없어 부피를 계산할 수 없습니다.")
    px_mm2 = float(series.pixel_spacing[0]) * float(series.pixel_spacing[1])
    zs = series.z_positions

    per_slice, pet_sum, pet_n = [], 0.0, 0
    for i in range(series.volume.shape[0]):
        mask = mask_on_slice(rtstruct, roi_name, series, i)
        n = int(mask.sum())
        if n == 0:
            continue
        per_slice.append({"index": i, "z_mm": round(float(zs[i]), 2),
                          "area_px": n, "area_mm2": round(n * px_mm2, 1)})
        if pt is not None:
            pet, _ = pet_on_ct_slice(series, pt, i)
            vals = pet[mask]
            vals = vals[np.isfinite(vals)]
            pet_sum += float(vals.sum())
            pet_n += int(vals.size)

    if not per_slice:
        raise TumorError(f"'{roi_name}' 윤곽이 이 CT 시리즈의 어느 슬라이스에도 걸리지 않습니다. "
                         "좌표계가 다른 RTSTRUCT(예: MRI 기준)인지 확인해 주세요.")

    total_mm2 = sum(s["area_mm2"] for s in per_slice)
    biggest = max(per_slice, key=lambda s: s["area_px"])
    unit = None
    if pt is not None:
        unit = str(getattr(pt.header, "Units", "") or "") or None
    return {
        "roi_name": roi_name,
        "per_slice": per_slice,
        "num_slices": len(per_slice),
        "slice_spacing_mm": round(spacing, 3),
        "volume_ml": round(total_mm2 * spacing / 1000.0, 2),
        "max_index": biggest["index"],
        "max_area_mm2": biggest["area_mm2"],
        "z_range_mm": (per_slice[0]["z_mm"], per_slice[-1]["z_mm"]),
        "mean_value": round(pet_sum / pet_n, 2) if pet_n else None,
        "value_unit": unit if pet_n else None,
    }


def overlap(pred: np.ndarray, truth: np.ndarray) -> dict:
    """알고리즘 결과(pred)와 RTSTRUCT 정답(truth) 비교: Dice, 민감도, 정밀도."""
    pred, truth = pred.astype(bool), truth.astype(bool)
    tp = int((pred & truth).sum())
    s = int(pred.sum() + truth.sum())
    return {
        "dice": round(2 * tp / s, 3) if s else 0.0,
        "sensitivity": round(tp / truth.sum(), 3) if truth.sum() else 0.0,
        "precision": round(tp / pred.sum(), 3) if pred.sum() else 0.0,
    }


TUMOR_VERSION = "1.0.0"   # 부피 계산 방법이 바뀌면 올린다 (처리 이력 tumor_volume에 저장)


def tumor_features(tm: dict) -> dict:
    """tumor_metrics 결과 중 처리 이력(tumor_volume)에 남길 값. 장 번호는 화면과 같은 1부터."""
    return {"volume_ml": round(float(tm["volume_ml"]), 2), "num_slices": int(tm["num_slices"]),
            "max_area_mm2": round(float(tm["max_area_mm2"]), 1), "max_slice": int(tm["max_index"]) + 1,
            "slice_spacing_mm": round(float(tm["slice_spacing_mm"]), 3),
            "mean_pet": None if tm.get("mean_value") is None else round(float(tm["mean_value"]), 1),
            "pet_unit": tm.get("value_unit") or None}
