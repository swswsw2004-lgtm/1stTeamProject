"""AI 3단계: AI 분할 결과를 처리 이력(processing_history)에 남기기 — core 함수 테스트."""
import numpy as np
import pytest

from core.ai_seg import GOOD_GAIN, MODEL_VERSION, ai_features
from core.history import (AI_ALGORITHM, HistoryError, build_history_doc, is_ai, rerun_history, same_ai_result,
                          save_history)
from tests.test_history import CASE, REVIEWER, FakeStore


def circle(shape=(64, 64), c=(32, 32), r=10):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (yy - c[0]) ** 2 + (xx - c[1]) ** 2 < r ** 2


def test_features_without_truth():
    f = ai_features(circle(), 0.91234, 0.5, (20, 20, 24, 24))
    assert f["ai_px"] == int(circle().sum()) and f["model_score"] == 0.912
    assert f["ai_area_mm2"] == round(circle().sum() * 0.5, 1)
    assert f["verdict"] == "정답 없음" and "dice" not in f


def test_good_case_beats_box():
    truth = circle()
    f = ai_features(truth, 0.9, 1.0, (20, 20, 25, 25), truth)
    assert f["dice"] == 1.0 and f["box_dice"] < 1.0
    assert f["dice_gain"] >= GOOD_GAIN and f["verdict"] == "잘된 사례"


def test_bad_case_when_ai_fills_box():
    truth = circle()
    box_fill = np.zeros_like(truth)
    box_fill[20:45, 20:45] = True                 # AI가 박스를 통째로 칠한 경우
    f = ai_features(box_fill, 0.9, 1.0, (20, 20, 25, 25), truth)
    assert f["dice_gain"] == 0 and f["verdict"] == "안된 사례"


def test_history_doc_for_ai():
    doc = build_history_doc("C", None, 3, AI_ALGORITHM, {"model": "MobileSAM (ONNX)", "input": "CT+PET"},
                            {"level": 40, "width": 400}, (1, 2, 30, 40), {"dice": 0.85}, "r.png", "u1",
                            roi_applied=True)
    assert doc["algorithm_version"] == MODEL_VERSION and doc["roi"] == {"x": 1, "y": 2, "w": 30, "h": 40}
    assert doc["roi_applied"] is True and is_ai(doc)


def test_ai_doc_needs_box():
    with pytest.raises(HistoryError, match="박스"):
        build_history_doc("C", None, 3, AI_ALGORITHM, {}, None, None, None, "r.png", "u1")


def test_save_ai_history(tmp_path):
    store = FakeStore()
    img = np.zeros((64, 64, 3), np.uint8)
    ok, msg, hid = save_history(store, tmp_path, REVIEWER, CASE, image_id=None, slice_index=2,
                                algorithm=AI_ALGORITHM, params={"input": "CT"}, window={"level": 40, "width": 400},
                                roi=(0, 0, 10, 10), features={"ai_px": 5}, result_image=img, history_id="ai-1",
                                roi_applied=True)
    assert ok and store.docs["ai-1"]["algorithm"] == AI_ALGORITHM
    assert (tmp_path / store.docs["ai-1"]["result_path"]).exists()


def test_rerun_history_refuses_ai():
    with pytest.raises(HistoryError, match="AI"):
        rerun_history({"algorithm": AI_ALGORITHM}, np.zeros((8, 8)))


@pytest.mark.parametrize("saved, again, same", [
    ({"ai_px": 10, "dice": 0.8}, {"ai_px": 10, "dice": 0.8}, True),
    ({"ai_px": 10, "dice": 0.8}, {"ai_px": 11, "dice": 0.8}, False),
    ({"ai_px": 10}, {"ai_px": 10, "dice": 0.5}, True),      # 정답 없는 장: 픽셀 수만 비교
    ({}, {"ai_px": 10}, False),
])
def test_same_ai_result(saved, again, same):
    assert same_ai_result(saved, again) is same
