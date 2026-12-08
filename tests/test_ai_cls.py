"""core/ai_cls.py 테스트 — 분류 AI 전처리·환자 나누기·평가 지표 (PyTorch 없이)."""
import numpy as np
import pytest

from core.ai_cls import (CLS_SIZE, AiClsError, ClsOnnx, auc_score, best_threshold, cls_input, cls_volume, confusion,
                         ct_to_uint8, normalize, split_patients, to_square, top1_hit, tumor_roi_name)


def test_ct_window():
    hu = np.array([[-1000, -160, 40, 240, 3000]])
    assert ct_to_uint8(hu).tolist() == [[0, 0, 127, 255, 255]]


def test_to_square_keeps_ratio_with_padding():
    img = np.full((100, 200), 255, np.uint8)
    sq = to_square(img, 50)
    assert sq.shape == (50, 50)
    assert sq[0, 25] == 0 and sq[25, 25] == 255          # 위쪽은 검은 여백, 가운데는 영상


def test_cls_input_channels():
    hu = np.full((64, 64), 40.0)
    pet = np.full((64, 64), 200, np.uint8)
    x = cls_input(hu, pet)
    assert x.shape == (CLS_SIZE, CLS_SIZE, 3) and x.dtype == np.uint8
    c = x[CLS_SIZE // 2, CLS_SIZE // 2]
    assert c[0] == c[2] == 127 and c[1] == 200               # [CT, PET, CT]


def test_cls_volume_shrinks_before_stacking(monkeypatch):
    from types import SimpleNamespace
    import core.fusion
    vol = np.full((4, 64, 48), -1000, np.float32)
    vol[:, 16:48, 12:36] = 40                                  # 몸 안쪽
    monkeypatch.setattr(core.fusion, "pet_on_ct_slice",
                        lambda ct, pt, k: (np.full((64, 48), float(k), np.float32), k))
    x = cls_volume(SimpleNamespace(volume=vol), None)
    assert x.shape == (4, CLS_SIZE, CLS_SIZE, 3) and x.dtype == np.uint8
    assert np.array_equal(x[..., 0], x[..., 2])                # [CT, PET, CT]
    assert x[0, ..., 1].max() == 0 and x[3, ..., 1].max() == 255   # 환자 하나 기준: 가장 밝은 장만 255


def test_cls_input_size_mismatch():
    with pytest.raises(AiClsError):
        cls_input(np.zeros((64, 64)), np.zeros((32, 32), np.uint8))


def test_normalize_shape_and_values():
    x = normalize(np.zeros((2, 8, 8, 3), np.uint8))
    assert x.shape == (2, 3, 8, 8) and x.dtype == np.float32
    assert np.isclose(x[0, 0, 0, 0], -0.485 / 0.229)


def test_split_is_patient_level_and_repeatable():
    ids = [f"STS_{i:03d}" for i in range(1, 51)]
    a, b = split_patients(ids, seed=0), split_patients(list(reversed(ids)), seed=0)
    assert a == b                                             # 같은 seed면 같은 나눔 (순서와 상관없이)
    assert set(a["train"]) | set(a["val"]) | set(a["test"]) == set(ids)
    assert not (set(a["train"]) & set(a["test"])) and not (set(a["val"]) & set(a["test"]))
    assert (len(a["train"]), len(a["val"]), len(a["test"])) == (34, 8, 8)
    assert split_patients(ids, seed=1) != a


def test_split_needs_three():
    with pytest.raises(AiClsError):
        split_patients(["A", "B"])


def test_tumor_roi_name():
    assert tumor_roi_name(["Body", "GTV_Mass"]) == "GTV_Mass"
    assert tumor_roi_name(["Body", "gtv_primary"]) == "gtv_primary"
    assert tumor_roi_name(["Body"]) is None


def test_auc():
    assert auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auc_score([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5   # 같은 점수 = 찍기 수준
    assert np.isnan(auc_score([1, 1], [0.2, 0.3]))


def test_confusion_and_threshold():
    y, p = np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.6, 0.7, 0.9])
    c = confusion(y, p, 0.5)
    assert (c["tp"], c["fp"], c["tn"], c["fn"]) == (2, 1, 2, 0)
    assert c["sensitivity"] == 1.0 and c["specificity"] == round(2 / 3, 3)
    t = best_threshold(y, p)
    assert confusion(y, p, t)["specificity"] == 1.0 and confusion(y, p, t)["sensitivity"] == 1.0


def test_top1_hit():
    assert top1_hit([0, 1, 1, 0], [0.1, 0.3, 0.9, 0.2])
    assert not top1_hit([0, 1, 1, 0], [0.95, 0.3, 0.9, 0.2])


def test_onnx_missing_model(tmp_path):
    with pytest.raises(AiClsError, match="분류 모델 파일이 없습니다"):
        ClsOnnx(tmp_path / "none.onnx")
