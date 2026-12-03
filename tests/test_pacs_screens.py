"""워크리스트·판독 뷰어 화면 테스트 (역할3)
Firestore 대신 가짜 저장소(케이스 2건, 영상, 메모, 상태 기록)를 끼우고,
가짜 CT·PET을 storage_dir 아래에 두어 화면 흐름(목록 → 뷰어 → 판독문 저장 → 판독 완료)을 확인한다.
"""
import copy
from pathlib import Path

import pydicom
import pytest
from pydicom.data import get_testdata_file
from pydicom.uid import generate_uid
from streamlit.testing.v1 import AppTest

from core import workflow as wf
from core.auth import User
from core.pacs_data import compose_report, parse_report, worklist_cases

ROOT = Path(__file__).resolve().parents[1]
WORKLIST = str(ROOT / "pages" / "7_worklist.py")
VIEWER = str(ROOT / "pages" / "6_reading.py")
REVIEWER = User("u-rev", "r@test.com", "검토자1", "reviewer")


class FakeReviewStore:
    """core.review_store.FirestoreReviewStore와 같은 함수 이름 (화면이 쓰는 것만)."""

    def __init__(self, cases):
        self.cases = {c["case_id"]: dict(c) for c in cases}
        self.memos, self.logs = {}, []

    def list_cases(self):
        return [dict(c) for c in self.cases.values()]

    def get_case(self, case_id):
        c = self.cases.get(case_id)
        return dict(c) if c else None

    def list_users(self):
        return [{"id": "u-rev", "name": "검토자1", "role": "reviewer"}, {"id": "u-adm", "name": "관리자1", "role": "admin"}]

    def get_user_role(self, uid):
        return {"u-rev": "reviewer", "u-adm": "admin"}.get(uid)

    def count_images(self, case_id):
        return 2

    def list_status_logs(self, case_id):
        return [g for g in self.logs if g["case_id"] == case_id]

    def list_memos(self, case_id):
        return [m | {"id": k} for k, m in self.memos.items() if m["case_id"] == case_id]

    def get_memo(self, memo_id):
        return self.memos.get(memo_id)

    def has_report(self, case_id):
        return any(m["kind"] == "report" for m in self.list_memos(case_id))

    def add_memo(self, memo_id, memo):
        if memo_id in self.memos:
            return False
        self.memos[memo_id] = memo
        return True

    def update_memo(self, memo_id, expected, changes):
        if self.memos[memo_id]["content"] != expected:
            return False
        self.memos[memo_id].update(changes)
        return True

    def apply_transition(self, case_id, expected_from, to_status, assignee_uid, log):
        if self.cases[case_id]["status"] != expected_from:
            return False
        self.cases[case_id]["status"] = to_status
        self.logs.append(log)
        return True


class FakeImageStore:
    def __init__(self, images):
        self.images = images

    def list_images(self, case_id):
        return [d for d in self.images if d["case_id"] == case_id]


@pytest.fixture
def env(tmp_path, monkeypatch):
    """storage/<케이스>/<CT|PT>/ 에 가짜 DICOM 5장씩 + 가짜 Firestore."""
    import core.pacs_data as pd_

    base = pydicom.dcmread(get_testdata_file("CT_small.dcm"))
    storage = tmp_path / "storage"
    images = []
    for cid, pid in (("CASE-001", "STS_001"), ("CASE-002", "STS_002")):
        for mod in ("CT", "PT"):
            rel = f"images/{cid}/{mod}"
            d = storage / rel
            d.mkdir(parents=True)
            suid = generate_uid()
            for i in range(5):
                ds = copy.deepcopy(base)
                ds.PatientID, ds.Modality, ds.SeriesInstanceUID = pid, mod, suid
                ds.SOPInstanceUID = generate_uid()
                ds.ImagePositionPatient = [0.0, 0.0, float(i * 3)]
                ds.save_as(d / f"{i}.dcm")
            images.append({"id": f"img-{cid}-{mod}", "case_id": cid, "modality": mod, "format": "DICOM",
                           "series_uid": suid, "series_description": "CT IMAGES" if mod == "CT" else "PET AC",
                           "file_path": rel, "num_files": 5})
    store = FakeReviewStore([
        {"case_id": "CASE-001", "patient_id": "STS_001", "status": wf.IN_REVIEW, "assignee": "u-rev",
         "exam_type": "PET/CT", "exam_date": "2004-01-19", "registered_at": "2026-12-01"},
        {"case_id": "CASE-002", "patient_id": "STS_002", "status": wf.ASSIGNED, "assignee": "u-rev",
         "exam_type": "PET/CT", "exam_date": "2005-03-22", "registered_at": "2026-12-02"},
    ])
    monkeypatch.setattr(pd_, "get_review_store", lambda: store)
    monkeypatch.setattr(pd_, "get_image_store", lambda: FakeImageStore(images))
    return {"store": store, "storage": str(storage)}


def open_page(page, env, **state):
    at = AppTest.from_file(page, default_timeout=60)
    at.secrets["storage_dir"] = env["storage"]
    at.session_state["user"] = REVIEWER
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


# ---------- 순수 함수 ----------
def test_report_compose_and_parse():
    text = compose_report("종괴 9 cm", "육종 의심", "채택", "AI Dice 0.85")
    assert parse_report(text) == {"findings": "종괴 9 cm", "conclusion": "육종 의심", "ai": "채택 · AI Dice 0.85"}
    assert parse_report("검토 업무 화면에서 쓴 리포트")["findings"] == "검토 업무 화면에서 쓴 리포트"


def test_worklist_cases_reviewer_sees_only_assigned():
    cases = [{"case_id": "A", "assignee": "u-rev", "status": wf.COMPLETED},
             {"case_id": "B", "assignee": "x", "status": wf.IN_REVIEW},
             {"case_id": "C", "assignee": "u-rev", "status": wf.IN_REVIEW}]
    assert [c["case_id"] for c in worklist_cases(cases, REVIEWER)] == ["C", "A"]      # 진행 중이 먼저
    admin = User("u-adm", "a@t", "관리자", "admin")
    assert len(worklist_cases(cases, admin)) == 3


# ---------- 화면 ----------
def test_worklist_lists_cases_and_selects(env):
    at = open_page(WORKLIST, env)
    assert not at.exception
    picks = [b for b in at.button if b.key and b.key.startswith("wlpick_")]
    assert len(picks) == 2
    picks[1].click().run()
    assert at.session_state["vw_case"] in ("CASE-001", "CASE-002")


def test_worklist_filter(env):
    at = open_page(WORKLIST, env)
    at.text_input(key="wl_q").input("STS_002").run()
    assert len([b for b in at.button if b.key and b.key.startswith("wlpick_")]) == 1


@pytest.mark.parametrize("layout", ["tb_l0", "tb_l1", "tb_l2", "tb_l3", "tb_l4"])
def test_viewer_layouts(env, layout):
    at = open_page(VIEWER, env, vw_case="CASE-001", vw_roi=False)
    assert not at.exception
    at.button(key=layout).click().run()
    assert not at.exception


def test_viewer_without_case(env):
    at = open_page(VIEWER, env)
    assert any("워크리스트에서 케이스를 먼저" in i.value for i in at.info)


def test_series_strip_switches_view(env):
    at = open_page(VIEWER, env, vw_case="CASE-001", vw_roi=False)
    pt = next(b for b in at.button if b.key and b.key.startswith("ser_") and b.label.startswith("PT"))
    pt.click().run()
    assert at.session_state["vw_pet"] is True and not at.exception
    ct = next(b for b in at.button if b.key and b.key.startswith("ser_") and b.label.startswith("CT"))
    ct.click().run()
    assert at.session_state["vw_pet"] is False


def test_report_saved_to_memo_then_completed(env):
    store = env["store"]
    at = open_page(VIEWER, env, vw_case="CASE-001", vw_roi=False)
    at.text_area(key="rd_f_CASE-001").input("좌측 대퇴부 종괴").run()
    at.text_area(key="rd_c_CASE-001").input("육종 의심").run()
    next(b for b in at.button if b.label == "임시저장 (Suspend)").click().run()
    memo = next(iter(store.memos.values()))
    assert memo["kind"] == "report" and "좌측 대퇴부 종괴" in memo["content"] and "육종 의심" in memo["content"]

    next(b for b in at.button if b.label == "판독 완료 (Confirm)").click().run()
    assert store.cases["CASE-001"]["status"] == wf.COMPLETED
    assert store.logs[-1]["to_status"] == wf.COMPLETED
    assert len(store.memos) == 1                                  # 리포트는 하나 (수정으로 처리)


def test_start_review_from_viewer(env):
    store = env["store"]
    at = open_page(VIEWER, env, vw_case="CASE-002", vw_roi=False)
    assert at.text_area(key="rd_f_CASE-002").disabled            # 배정됨 상태에서는 아직 못 씀
    next(b for b in at.button if b.label == "검토 시작").click().run()
    assert store.cases["CASE-002"]["status"] == wf.IN_REVIEW
    assert not at.text_area(key="rd_f_CASE-002").disabled
