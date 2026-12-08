from datetime import datetime, timezone

import pytest

from core import memos as mm
from core.memos import MEMO, REPORT
from core.workflow import (
    ADMIN, REGISTRAR, REVIEWER,
    RECEIVED, ASSIGNED, IN_REVIEW, COMPLETED, RE_REVIEW,
)


class FakeStore:
    def __init__(self):
        self.cases = {}
        self.memos = {}
        self.race = False

    def get_case(self, case_id):
        case = self.cases.get(case_id)
        return dict(case) if case else None

    def get_memo(self, memo_id):
        memo = self.memos.get(memo_id)
        return dict(memo) if memo else None

    def list_memos(self, case_id):
        return [dict(m) for m in self.memos.values() if m["case_id"] == case_id]

    def add_memo(self, memo_id, memo):
        if memo_id in self.memos:
            return False
        self.memos[memo_id] = memo
        return True

    def update_memo(self, memo_id, expected_content, changes):
        memo = self.memos[memo_id]
        if self.race:
            memo["content"] = "다른 사람이 먼저 고친 내용"
        if memo["content"] != expected_content:
            return False
        memo.update(changes)
        return True


ADMIN_USER = {"uid": "admin1", "role": ADMIN}
REGISTRAR_USER = {"uid": "reg1", "role": REGISTRAR}
REVIEWER_USER = {"uid": "rev1", "role": REVIEWER}
OTHER_REVIEWER = {"uid": "rev2", "role": REVIEWER}


@pytest.fixture
def store():
    s = FakeStore()
    s.cases["C1"] = {"case_id": "C1", "patient_id": "STS_001", "exam_type": "PET/CT",
                     "exam_date": "2026-11-23", "status": IN_REVIEW, "assignee": "rev1"}
    return s


def set_status(store, status):
    store.cases["C1"]["status"] = status


def assert_rejected(result, keyword):
    ok, message = result
    assert not ok
    assert keyword in message


def test_write_memo(store):
    ok, _ = mm.write_memo(store, "m1", "C1", REVIEWER_USER, "  병변 경계 확인 필요  ",
                          image_id="img1", history_id="h1")
    assert ok
    memo = store.memos["m1"]
    assert memo["content"] == "병변 경계 확인 필요"
    assert memo["kind"] == MEMO
    assert memo["author_uid"] == "rev1"
    assert memo["image_id"] == "img1" and memo["history_id"] == "h1"
    assert memo["edit_log"] == []
    assert memo["created_at"] == memo["updated_at"]


def test_write_report_makes_has_report_true(store):
    assert not mm.has_report(store.list_memos("C1"))
    assert mm.write_memo(store, "r1", "C1", REVIEWER_USER, "소견 없음", kind=REPORT)[0]
    assert mm.has_report(store.list_memos("C1"))


def test_memo_is_not_report(store):
    mm.write_memo(store, "m1", "C1", REVIEWER_USER, "메모")
    assert not mm.has_report(store.list_memos("C1"))


def test_only_one_report_per_case(store):
    mm.write_memo(store, "r1", "C1", REVIEWER_USER, "첫 리포트", kind=REPORT)
    result = mm.write_memo(store, "r2", "C1", REVIEWER_USER, "두 번째", kind=REPORT)
    assert_rejected(result, "하나만")
    assert "r2" not in store.memos


def test_same_request_saved_once(store):
    first = mm.write_memo(store, "m1", "C1", REVIEWER_USER, "메모")
    second = mm.write_memo(store, "m1", "C1", REVIEWER_USER, "메모")
    assert first[0]
    assert_rejected(second, "이미 저장된")
    assert len(store.memos) == 1


@pytest.mark.parametrize("content", ["", "   ", None])
def test_empty_content_rejected(store, content):
    assert_rejected(mm.write_memo(store, "m1", "C1", REVIEWER_USER, content), "내용을 입력")
    assert store.memos == {}


def test_too_long_content_rejected(store):
    result = mm.write_memo(store, "m1", "C1", REVIEWER_USER, "가" * (mm.MAX_LENGTH + 1))
    assert_rejected(result, "자 이하")
    assert mm.write_memo(store, "m2", "C1", REVIEWER_USER, "가" * mm.MAX_LENGTH)[0]


def test_unknown_kind_rejected(store):
    assert_rejected(mm.write_memo(store, "m1", "C1", REVIEWER_USER, "x", kind="note"), "알 수 없는")


def test_missing_request_id_rejected(store):
    assert_rejected(mm.write_memo(store, "", "C1", REVIEWER_USER, "x"), "요청 번호")


@pytest.mark.parametrize("user,keyword", [
    (None, "로그인"),
    (ADMIN_USER, "검토 담당자만"),
    (REGISTRAR_USER, "검토 담당자만"),
    (OTHER_REVIEWER, "배정된 담당자"),
])
def test_write_permission(store, user, keyword):
    assert_rejected(mm.write_memo(store, "m1", "C1", user, "메모"), keyword)
    assert store.memos == {}


def test_write_on_missing_case(store):
    assert_rejected(mm.write_memo(store, "m1", "NOPE", REVIEWER_USER, "메모"), "찾을 수 없습니다")


@pytest.mark.parametrize("status,keyword", [
    (RECEIVED, "이 상태에서는"),
    (ASSIGNED, "이 상태에서는"),
    (COMPLETED, "완료된 케이스"),
])
def test_write_blocked_by_status(store, status, keyword):
    set_status(store, status)
    assert_rejected(mm.write_memo(store, "m1", "C1", REVIEWER_USER, "메모"), keyword)


def test_write_allowed_in_re_review(store):
    set_status(store, RE_REVIEW)
    assert mm.write_memo(store, "m1", "C1", REVIEWER_USER, "재검토 메모")[0]


def test_edit_keeps_history(store):
    mm.write_memo(store, "m1", "C1", REVIEWER_USER, "처음")
    assert mm.edit_memo(store, "m1", REVIEWER_USER, "두 번째")[0]
    assert mm.edit_memo(store, "m1", REVIEWER_USER, "세 번째")[0]

    memo = store.memos["m1"]
    assert memo["content"] == "세 번째"
    assert [e["prev"] for e in memo["edit_log"]] == ["처음", "두 번째"]
    assert all(e["by_uid"] == "rev1" for e in memo["edit_log"])
    assert memo["updated_at"] == memo["edit_log"][-1]["at"]


def test_edit_same_content_rejected(store):
    mm.write_memo(store, "m1", "C1", REVIEWER_USER, "처음")
    assert_rejected(mm.edit_memo(store, "m1", REVIEWER_USER, "  처음 "), "바뀐 내용이 없습니다")
    assert store.memos["m1"]["edit_log"] == []


def test_double_click_edit_logs_once(store):
    mm.write_memo(store, "m1", "C1", REVIEWER_USER, "처음")
    first = mm.edit_memo(store, "m1", REVIEWER_USER, "수정")
    second = mm.edit_memo(store, "m1", REVIEWER_USER, "수정")
    assert first[0] and not second[0]
    assert len(store.memos["m1"]["edit_log"]) == 1


def test_edit_race(store):
    mm.write_memo(store, "m1", "C1", REVIEWER_USER, "처음")
    store.race = True
    assert_rejected(mm.edit_memo(store, "m1", REVIEWER_USER, "내 수정"), "먼저 저장")
    assert store.memos["m1"]["content"] == "다른 사람이 먼저 고친 내용"


def test_completed_case_cannot_be_edited_until_re_review(store):
    mm.write_memo(store, "r1", "C1", REVIEWER_USER, "리포트", kind=REPORT)
    set_status(store, COMPLETED)
    assert_rejected(mm.edit_memo(store, "r1", REVIEWER_USER, "고침"), "완료된 케이스")
    assert store.memos["r1"]["content"] == "리포트"

    set_status(store, RE_REVIEW)
    assert mm.edit_memo(store, "r1", REVIEWER_USER, "재검토 후 고침")[0]
    assert store.memos["r1"]["edit_log"][0]["prev"] == "리포트"


def test_edit_permission(store):
    mm.write_memo(store, "m1", "C1", REVIEWER_USER, "처음")
    assert_rejected(mm.edit_memo(store, "m1", OTHER_REVIEWER, "x"), "배정된 담당자")
    assert_rejected(mm.edit_memo(store, "m1", ADMIN_USER, "x"), "검토 담당자만")
    assert_rejected(mm.edit_memo(store, "m1", None, "x"), "로그인")
    assert_rejected(mm.edit_memo(store, "nope", REVIEWER_USER, "x"), "찾을 수 없습니다")


def test_edit_empty_rejected(store):
    mm.write_memo(store, "m1", "C1", REVIEWER_USER, "처음")
    assert_rejected(mm.edit_memo(store, "m1", REVIEWER_USER, " "), "내용을 입력")


def test_list_case_memos_sorted(store):
    mm.write_memo(store, "m1", "C1", REVIEWER_USER, "첫째")
    mm.write_memo(store, "m2", "C1", REVIEWER_USER, "둘째")
    store.memos["m1"]["created_at"] = "2026-11-24T10:00:00+00:00"
    store.memos["m2"]["created_at"] = "2026-11-24T09:00:00+00:00"
    ok, memos = mm.list_case_memos(store, "C1", ADMIN_USER)
    assert ok
    assert [m["content"] for m in memos] == ["둘째", "첫째"]


def test_list_case_memos_needs_login(store):
    assert_rejected(mm.list_case_memos(store, "C1", None), "로그인")
    assert_rejected(mm.list_case_memos(store, "NOPE", ADMIN_USER), "찾을 수 없습니다")


def test_build_report_draft(store):
    case = store.get_case("C1")
    histories = [
        {"executed_at": "2026-11-24T10:05:00+00:00", "algorithm": "otsu", "params": {},
         "features": None},
        {"executed_at": "2026-11-24T10:00:00+00:00", "algorithm": "clahe",
         "params": {"clip_limit": 2.0}, "features": {"mean": 41.2, "std": 10.9}},
    ]
    logs = [
        {"at": "2026-11-24T09:00:00+00:00", "from_status": RECEIVED, "to_status": ASSIGNED,
         "reason": ""},
        {"at": "2026-11-24T11:00:00+00:00", "from_status": COMPLETED, "to_status": RE_REVIEW,
         "reason": "수치 재확인"},
    ]
    text = mm.build_report_draft(case, histories, logs)
    assert "케이스: C1 (환자 STS_001)" in text
    assert "현재 상태: 검토 중" in text
    assert text.index("clahe") < text.index("otsu")
    assert "mean" not in text and "std" not in text
    assert "clip_limit 2.0" in text
    assert "접수 → 배정" in text
    assert "완료 → 재검토 (사유: 수치 재확인)" in text
    assert text.rstrip().endswith("[소견]")


def test_build_report_draft_empty():
    case = {"case_id": "C9", "status": RECEIVED}
    text = mm.build_report_draft(case, [], [])
    assert text.count("- 없음") == 5
    assert "환자 -" in text


def test_report_draft_uses_korean_time():
    case = {"case_id": "C1", "status": IN_REVIEW}
    logs = [{"at": "2026-11-27T02:22:00+00:00", "from_status": RECEIVED,
             "to_status": ASSIGNED, "reason": ""}]
    histories = [{"executed_at": "2026-11-27T02:30:00+00:00", "algorithm": "clahe",
                  "params": {}, "features": None}]
    text = mm.build_report_draft(case, histories, logs)
    assert "- 2026-11-27 11:22 접수 → 배정" in text
    assert "- 2026-11-27 11:30 clahe" in text
    assert "T02:" not in text


def test_report_draft_accepts_datetime_from_firestore():
    case = {"case_id": "C1", "status": IN_REVIEW}
    histories = [
        {"executed_at": datetime(2026, 11, 27, 3, 0, tzinfo=timezone.utc), "algorithm": "otsu",
         "params": {}, "features": None},
        {"executed_at": "2026-11-27T02:00:00+00:00", "algorithm": "clahe",
         "params": {}, "features": None},
        {"executed_at": datetime(2026, 11, 27, 1, 0), "algorithm": "bilateral",
         "params": {}, "features": None},
    ]
    text = mm.build_report_draft(case, histories, [])
    assert text.index("bilateral") < text.index("clahe") < text.index("otsu")
    assert "2026-11-27 12:00 otsu" in text
    assert "2026-11-27 10:00 bilateral" in text


def test_report_draft_missing_values():
    case = {"case_id": "C9", "status": RECEIVED, "patient_id": None, "exam_type": None}
    histories = [{"algorithm": "otsu", "params": {}, "features": None}]
    text = mm.build_report_draft(case, histories, [])
    assert "None" not in text
    assert "환자 -" in text and "검사: - / -" in text
    assert "- - otsu" in text


AI_HISTORY = {
    "algorithm": "ai_seg", "algorithm_version": "mobilesam-onnx-1.0", "slice_index": 28,
    "executed_at": "2026-12-03T03:05:00+00:00",
    "params": {"model": "MobileSAM (ONNX)", "input": "CT+PET", "prompt": "box",
               "source": "https://github.com/ChaoningZhang/MobileSAM"},
    "roi": {"x": 200, "y": 180, "w": 60, "h": 60},
    "features": {"ai_area_mm2": 1234.5, "ai_px": 1290, "model_score": 0.91, "dice": 0.8231,
                 "sensitivity": 0.9, "precision": 0.76, "box_dice": 0.612, "dice_gain": 0.211,
                 "truth_area_mm2": 1100.0, "verdict": "잘된 사례"},
}


def test_report_draft_ai_section():
    case = {"case_id": "C1", "status": IN_REVIEW}
    otsu = {"algorithm": "otsu", "slice_index": 28, "executed_at": "2026-12-03T03:00:00+00:00",
            "params": {"invert": True},
            "features": {"threshold": 82.0, "area_px": 1300, "mean": 41.2, "std": 10.9, "area_mm2": 1240.4},
            "roi": {"x": 200, "y": 180, "w": 60, "h": 60, "hu_mean": 41.234}}
    text = mm.build_report_draft(case, [AI_HISTORY, otsu], [])
    process = text.split("[처리 이력]")[1].split("[AI 분할 결과]")[0]
    ai = text.split("[AI 분할 결과]")[1].split("[상태 변경]")[0]

    assert "otsu · 슬라이스 29 · invert True · 임계값 82 · 면적 1,240 mm² · ROI 평균 41.2 HU" in process
    assert "ai_seg" not in process
    assert "모델: MobileSAM (ONNX) (mobilesam-onnx-1.0) · 출처 https://github.com/ChaoningZhang/MobileSAM" in ai
    assert ("- 2026-12-03 12:05 · 슬라이스 29 · 입력 CT+PET · AI 면적 1,234 mm² · "
            "Dice 0.823 (박스 전체 0.612) · 잘된 사례") in ai
    assert "정답(RTSTRUCT)" in ai


def test_report_draft_ai_without_truth():
    case = {"case_id": "C1", "status": IN_REVIEW}
    h = dict(AI_HISTORY, features={"ai_area_mm2": 50.0, "ai_px": 52, "model_score": 0.4,
                                   "verdict": "정답 없음"})
    text = mm.build_report_draft(case, [h], [])
    assert "AI 면적 50 mm² · 정답 없음" in text
    assert "Dice 0" not in text


def test_report_draft_model_listed_once():
    case = {"case_id": "C1", "status": IN_REVIEW}
    second = dict(AI_HISTORY, executed_at="2026-12-03T04:00:00+00:00",
                  params=dict(AI_HISTORY["params"], input="PET"))
    text = mm.build_report_draft(case, [AI_HISTORY, second], [])
    assert text.count("모델: MobileSAM (ONNX)") == 1
    assert text.index("입력 CT+PET") < text.index("입력 PET ·")


TUMOR_HISTORY = {
    "algorithm": "tumor_volume", "algorithm_version": "1.0.0", "slice_index": 29,
    "executed_at": "2026-12-03T07:40:00+00:00",
    "params": {"roi_name": "GTV_Mass", "rtstruct": "RTstruct_CT", "method": "slice sum"},
    "features": {"volume_ml": 123.456, "num_slices": 12, "max_area_mm2": 1534.2, "max_slice": 30,
                 "slice_spacing_mm": 3.27, "mean_pet": 5678.25, "pet_unit": "BQML"},
}

CLS_HISTORY = {
    "algorithm": "ai_cls", "algorithm_version": "mobilenetv3s-cls-1.0", "slice_index": 30,
    "executed_at": "2026-12-03T07:30:00+00:00",
    "params": {"model": "MobileNetV3-Small (전이학습, ONNX)", "version": "mobilenetv3s-cls-1.0",
               "source": "torchvision MobileNetV3-Small", "input": "CT+PET", "rtstruct": "RTstruct_CT"},
    "features": {"top_slice": 31, "top_prob": 0.9823, "n_slices": 91, "threshold": 0.4123, "n_above": 14,
                 "truth_slices": 12, "hit": True, "auc": 0.9512, "sensitivity": 0.917, "specificity": 0.911},
}


def test_report_draft_tumor_section():
    case = {"case_id": "C1", "status": IN_REVIEW}
    text = mm.build_report_draft(case, [TUMOR_HISTORY], [])
    tumor = text.split("[종양 부피]")[1].split("[AI 종양 장 찾기]")[0]
    assert ("- 2026-12-03 16:40 · 부피 123.5 mL · 윤곽 있는 슬라이스 12장 · "
            "가장 큰 단면 1,534 mm² (슬라이스 30) · PET 평균 5,678.2 BQML") in tumor
    assert "정답(RTSTRUCT)" in tumor


def test_report_draft_tumor_latest_only():
    case = {"case_id": "C1", "status": IN_REVIEW}
    old = dict(TUMOR_HISTORY, executed_at="2026-12-03T05:00:00+00:00",
               features=dict(TUMOR_HISTORY["features"], volume_ml=99.0))
    text = mm.build_report_draft(case, [TUMOR_HISTORY, old], [])
    assert "부피 123.5 mL" in text
    assert "부피 99.0 mL" not in text


def test_report_draft_tumor_without_pet():
    case = {"case_id": "C1", "status": IN_REVIEW}
    h = dict(TUMOR_HISTORY, features=dict(TUMOR_HISTORY["features"], mean_pet=None, pet_unit=None))
    text = mm.build_report_draft(case, [h], [])
    assert "PET 평균" not in text
    assert "None" not in text


def test_report_draft_cls_section():
    case = {"case_id": "C1", "status": IN_REVIEW}
    text = mm.build_report_draft(case, [CLS_HISTORY], [])
    cls = text.split("[AI 종양 장 찾기]")[1].split("[AI 분할 결과]")[0]
    assert "모델: MobileNetV3-Small (전이학습, ONNX) (mobilenetv3s-cls-1.0) · 출처 torchvision MobileNetV3-Small" in cls
    assert ("- 2026-12-03 16:30 · 최고 확률 슬라이스 31 (확률 0.982) · 기준값 0.41 이상 14장 / 전체 91장 · "
            "정답 종양 장 맞음 · AUC 0.951") in cls


def test_report_draft_cls_miss_and_no_truth():
    case = {"case_id": "C1", "status": IN_REVIEW}
    miss = dict(CLS_HISTORY, features=dict(CLS_HISTORY["features"], hit=False))
    no_truth = dict(CLS_HISTORY, executed_at="2026-12-03T08:00:00+00:00",
                    features={"top_slice": 5, "top_prob": 0.5, "n_slices": 91, "threshold": 0.41, "n_above": 3})
    text = mm.build_report_draft(case, [miss, no_truth], [])
    assert "정답 종양 장 아님 · AUC 0.951" in text
    assert "최고 확률 슬라이스 5 (확률 0.500) · 기준값 0.41 이상 3장 / 전체 91장 · 정답 없음" in text


def test_report_draft_cls_and_tumor_not_in_process():
    case = {"case_id": "C1", "status": IN_REVIEW}
    text = mm.build_report_draft(case, [CLS_HISTORY, TUMOR_HISTORY, AI_HISTORY], [])
    process = text.split("[처리 이력]")[1].split("[종양 부피]")[0]
    assert "- 없음" in process
    assert "ai_cls" not in text and "tumor_volume" not in text
    assert (text.index("[처리 이력]") < text.index("[종양 부피]") < text.index("[AI 종양 장 찾기]")
            < text.index("[AI 분할 결과]") < text.index("[상태 변경]"))


def judged(judge, ratio=2.345):
    f = dict(AI_HISTORY["features"], ai_judge=judge, judge_version="rule-1.1", long_cm=4.2, short_cm=3.1)
    if ratio is not None:
        f["pet_hot_ratio"] = ratio
    return dict(AI_HISTORY, features=f)


def test_ai_line_with_judge():
    line = mm.ai_line(judged("종양 의심"))
    assert line.endswith("Dice 0.823 (박스 전체 0.612) · 잘된 사례 · AI 판정 종양 의심 (PET 주변 대비 2.3배)")


def test_ai_line_judge_without_ratio():
    assert mm.ai_line(judged("불확실", ratio=None)).endswith("잘된 사례 · AI 판정 불확실")


def test_ai_line_without_judge():
    assert "AI 판정" not in mm.ai_line(AI_HISTORY)


def test_report_draft_judge_note():
    case = {"case_id": "C1", "status": IN_REVIEW}
    with_judge = mm.build_report_draft(case, [judged("종양 없음", 0.8)], [])
    assert "AI 판정 종양 없음 (PET 주변 대비 0.8배)" in with_judge
    assert "(AI 판정: 정답 없이 AI 결과와 PET 섭취로 내린 교육용 판단)" in with_judge
    assert "AI 판정" not in mm.build_report_draft(case, [AI_HISTORY], [])


def test_report_draft_has_no_blank_lines():
    case = {"case_id": "C1", "status": IN_REVIEW}
    text = mm.build_report_draft(case, [CLS_HISTORY, TUMOR_HISTORY, judged("종양 의심")], [])
    assert "\n\n" not in text
    assert all(line.strip() for line in text.splitlines())
    assert text.endswith("[소견]")
