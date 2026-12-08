"""core/tumor.py 테스트 — 가짜 CT·PET 시리즈와 원형 종양 윤곽 RTSTRUCT로 면적·부피·PET 평균 확인."""
import numpy as np
import pytest
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

from core.dicom_io import Series
from core.tumor import TumorError, mask_on_slice, overlap, tumor_metrics

N, SIZE, DZ, PX = 5, 64, 3.0, 0.5          # 5장, 64×64, 슬라이스 간격 3 mm, 픽셀 0.5 mm
RADII = [0, 6, 8, 6, 0]                    # 슬라이스별 종양 반지름(mm), 0이면 윤곽 없음
CENTER = (16.0, 16.0)                      # 환자 좌표(mm). 픽셀로는 (32, 32)


def make_series(modality="CT", values=None, units=""):
    vol = np.zeros((N, SIZE, SIZE), np.float32) if values is None else values
    header = Dataset()
    header.Units = units
    return Series(
        patient_id="P1", series_uid=f"1.2.{modality}", modality=modality, description=modality,
        volume=vol, positions=np.array([[0.0, 0.0, k * DZ] for k in range(N)]),
        orientation=np.array([1, 0, 0, 0, 1, 0], float), pixel_spacing=(PX, PX), slice_spacing=DZ,
        photometric="MONOCHROME2", frame_of_reference_uid="1.2.3", files=[], header=header,
    )


def make_rtstruct(radii=RADII, name="GTV_Mass", z_offset=0.0):
    rt = Dataset()
    roi = Dataset()
    roi.ROINumber, roi.ROIName = 1, name
    rt.StructureSetROISequence = Sequence([roi])
    rc = Dataset()
    rc.ReferencedROINumber = 1
    contours = []
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    for k, r in enumerate(radii):
        if r == 0:
            continue
        pts = np.stack([CENTER[0] + r * np.cos(t), CENTER[1] + r * np.sin(t), np.full(t.size, k * DZ + z_offset)], 1)
        c = Dataset()
        c.ContourData = [float(v) for v in pts.ravel()]
        contours.append(c)
    rc.ContourSequence = Sequence(contours)
    rt.ROIContourSequence = Sequence([rc])
    return rt


def test_마스크는_윤곽_안쪽만():
    ct, rt = make_series(), make_rtstruct()
    m = mask_on_slice(rt, "GTV_Mass", ct, 2)
    assert m[32, 32] and not m[0, 0]
    area_mm2 = m.sum() * PX * PX
    assert area_mm2 == pytest.approx(np.pi * 8 ** 2, rel=0.08)     # 원 넓이 πr²
    assert not mask_on_slice(rt, "GTV_Mass", ct, 0).any()           # 윤곽 없는 장


def test_부피는_면적합_곱하기_간격():
    ct, rt = make_series(), make_rtstruct()
    m = tumor_metrics(rt, "GTV_Mass", ct)
    assert m["num_slices"] == 3 and m["max_index"] == 2
    total = sum(s["area_mm2"] for s in m["per_slice"])
    assert m["volume_ml"] == pytest.approx(total * DZ / 1000, abs=0.01)
    expected = sum(np.pi * r ** 2 for r in RADII) * DZ / 1000
    assert m["volume_ml"] == pytest.approx(expected, rel=0.1)
    assert m["mean_value"] is None and m["value_unit"] is None


def test_PET_평균은_종양_안쪽만():
    ct, rt = make_series(), make_rtstruct()
    pet_vol = np.full((N, SIZE, SIZE), 10.0, np.float32)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    pet_vol[:, (yy - 32) ** 2 + (xx - 32) ** 2 <= 20 ** 2] = 500.0  # 종양(반지름 16px)보다 넓게 밝음
    pt = make_series("PT", pet_vol, units="BQML")
    m = tumor_metrics(rt, "GTV_Mass", ct, pt=pt)
    assert m["mean_value"] == pytest.approx(500.0, rel=0.01)
    assert m["value_unit"] == "BQML"


def test_없는_윤곽_이름():
    with pytest.raises(TumorError, match="윤곽이 없습니다"):
        tumor_metrics(make_rtstruct(), "없는이름", make_series())


def test_좌표계가_다른_윤곽은_안내():
    rt = make_rtstruct(z_offset=500.0)       # CT 범위 밖 높이 (MRI 기준 윤곽 흉내)
    with pytest.raises(TumorError, match="좌표계"):
        tumor_metrics(rt, "GTV_Mass", make_series())


def test_간격_0이면_거절():
    ct = make_series()
    ct.slice_spacing = 0
    with pytest.raises(TumorError, match="간격"):
        tumor_metrics(make_rtstruct(), "GTV_Mass", ct)


def test_겹침_지표():
    a = np.zeros((10, 10), bool)
    a[2:6, 2:6] = True                        # 정답 16 px
    b = np.zeros((10, 10), bool)
    b[2:6, 2:4] = True                        # 그중 절반 8 px만 잡음
    o = overlap(b, a)
    assert o == {"dice": round(2 * 8 / 24, 3), "sensitivity": 0.5, "precision": 1.0}
    assert overlap(np.zeros_like(a), np.zeros_like(a))["dice"] == 0.0

