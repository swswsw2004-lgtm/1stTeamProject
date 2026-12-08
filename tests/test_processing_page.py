"""pages/3_processing.py 화면 테스트 (역할3)
Streamlit AppTest로 화면을 실제로 실행해서, 가짜 CT 시리즈로 동작과 에러 안내를 확인한다.
"""
import copy
from pathlib import Path

import pydicom
import pytest
from pydicom.data import get_testdata_file
from streamlit.testing.v1 import AppTest

from core.auth import User

PAGE = str(Path(__file__).resolve().parents[1] / "pages" / "3_processing.py")


@pytest.fixture
def ct_folder(tmp_path):
    """pydicom 샘플 CT 1장을 높이(z)만 바꿔 5장짜리 시리즈로 만든다."""
    base = pydicom.dcmread(get_testdata_file("CT_small.dcm"))
    for i in range(5):
        ds = copy.deepcopy(base)
        ds.ImagePositionPatient = [0.0, 0.0, float(i * 3)]
        ds.save_as(tmp_path / f"{i}.dcm")
    return str(tmp_path)


def open_page(folder=None, logged_in=True):
    at = AppTest.from_file(PAGE, default_timeout=60)
    # 테스트는 실제 secrets.toml(서버의 절대 경로 storage_dir, Firebase 키)을 쓰지 않는다.
    # at.secrets를 넣으면 설정 파일 대신 이 값만 쓰므로, 결과 PNG는 chdir(tmp_path) 아래에 저장되고
    # 진짜 Firestore·서버 폴더는 건드리지 않는다. (서버 재배포 때 역할1이 발견)
    at.secrets["storage_dir"] = "./data/storage"
    if logged_in:
        at.session_state["user"] = User(uid="u1", email="t@t", name="tester", role="reviewer")
    at.run()
    if folder is not None:
        at.text_input[0].set_value(folder).run()
    return at


def pick(at, label):
    return [w for w in at.selectbox if w.label == label][0]


def test_requires_login():
    at = open_page(logged_in=False)
    assert any("로그인" in w.value for w in at.warning)


def test_missing_folder_shows_error():
    at = open_page("/no/such/folder")
    assert any("폴더를 찾을 수 없습니다" in e.value for e in at.error)


@pytest.mark.parametrize("algo", ["clahe", "bilateral", "otsu"])
def test_each_algorithm_runs(ct_folder, algo):
    at = open_page(ct_folder)
    pick(at, "알고리즘").set_value(algo).run()
    assert not at.exception and not at.error
    assert any(m.label == "평균 밝기" for m in at.metric)


def test_roi_sliders_stay_inside_image(ct_folder):
    """x를 오른쪽 끝 가까이 옮기면 너비 최댓값이 자동으로 줄어서 영상 밖으로 못 나감"""
    at = open_page(ct_folder)
    [s for s in at.slider if s.label == "ROI x"][0].set_value(120).run()
    width = [s for s in at.slider if s.label == "ROI 너비"][0]
    assert width.max == 128 - 120
    assert width.value <= 8
    assert not at.error


def test_roi_at_right_edge_does_not_crash(ct_folder):
    """x를 맨 오른쪽(127)에 두면 너비는 1밖에 못 고름 → 슬라이더 대신 글로 보여 주고 에러 없음"""
    at = open_page(ct_folder)
    [s for s in at.slider if s.label == "ROI x"][0].set_value(127).run()
    assert not at.exception and not at.error
    assert not [s for s in at.slider if s.label == "ROI 너비"]


def test_single_slice_series(tmp_path):
    """1장짜리 시리즈도 슬라이스 슬라이더 없이 열림"""
    base = pydicom.dcmread(get_testdata_file("CT_small.dcm"))
    base.save_as(tmp_path / "only.dcm")
    at = open_page(str(tmp_path))
    assert not at.exception and not at.error
    assert not [s for s in at.slider if s.label == "슬라이스"]


def test_roi_analysis_shows_stats(ct_folder):
    at = open_page(ct_folder)
    labels = [m.label for m in at.metric]
    assert "ROI 평균 (HU)" in labels and "ROI 면적" in labels
    assert not at.exception and not at.error


def test_roi_can_be_turned_off(ct_folder):
    at = open_page(ct_folder)
    [c for c in at.checkbox if c.label == "ROI 사용"][0].uncheck().run()
    assert not [s for s in at.slider if s.label == "ROI x"]
    assert "ROI 평균 (HU)" not in [m.label for m in at.metric]


# ---------------------------------------------------------------
# 7. 처리 이력 — Firestore 대신 가짜 저장소를 끼워서 화면 흐름 확인
# ---------------------------------------------------------------
class _FakeHistoryStore:
    docs = {}

    def __init__(self, db=None):
        pass

    def exists(self, hid):
        return hid in self.docs

    def create(self, hid, doc):
        if hid in self.docs:
            return False
        self.docs[hid] = doc
        return True

    def list_by_case(self, case_id):
        return [d | {"id": k} for k, d in self.docs.items() if d["case_id"] == case_id]


@pytest.fixture
def fake_db(monkeypatch, tmp_path):
    """케이스 1개(검토 중, u1 배정) + 가짜 이력 저장소. 결과 PNG는 tmp_path에."""
    import core.cases, core.firebase, core.history, core.images

    state = {"case": None}
    _FakeHistoryStore.docs = {}
    monkeypatch.setattr(core.firebase, "get_db", lambda: object())
    monkeypatch.setattr(core.cases, "list_cases", lambda store: [state["case"]] if state["case"] else [])
    monkeypatch.setattr(core.images, "list_images", lambda store, cid: [])
    monkeypatch.setattr(core.history, "FirestoreHistoryStore", _FakeHistoryStore)
    monkeypatch.chdir(tmp_path)          # STORAGE 기본값 ./data/storage → tmp_path 아래
    return state


def _set_case(state, ct_folder, **kw):
    pid = pydicom.dcmread(next(Path(ct_folder).glob("*.dcm"))).PatientID
    state["case"] = {"case_id": "CASE-001", "patient_id": pid, "status": "in_review", "assignee": "u1"} | kw


def test_history_no_case_shows_info(ct_folder, fake_db):
    at = open_page(ct_folder)
    assert any("등록된 케이스가 없습니다" in i.value for i in at.info)


def test_history_save_once(ct_folder, fake_db):
    _set_case(fake_db, ct_folder)
    at = open_page(ct_folder)
    btn = [b for b in at.button if "처리 이력 저장" in b.label][0]
    assert not btn.disabled
    btn.click().run()
    assert any("저장했습니다" in s.value for s in at.success)
    assert len(_FakeHistoryStore.docs) == 1
    doc = next(iter(_FakeHistoryStore.docs.values()))
    assert doc["algorithm_version"] and doc["window"] == {"level": 40, "width": 400}
    assert Path("data/storage", doc["result_path"]).exists()

    # 같은 설정으로 한 번 더 누르면 거절 (중복 저장 안 됨)
    [b for b in at.button if "처리 이력 저장" in b.label][0].click().run()
    assert any("이미 저장된" in w.value for w in at.warning)
    assert len(_FakeHistoryStore.docs) == 1


def test_history_button_off_when_completed(ct_folder, fake_db):
    _set_case(fake_db, ct_folder, status="completed")
    at = open_page(ct_folder)
    assert [b for b in at.button if "처리 이력 저장" in b.label][0].disabled
    assert any("완료된 케이스" in c.value for c in at.caption)


# ---------------------------------------------------------------
# 7. 종양 면적·부피 (특화 기능)
# ---------------------------------------------------------------
@pytest.fixture
def ct_with_tumor(ct_folder):
    """ct_folder(5장)에 원형 종양 윤곽 RTSTRUCT(RTstruct_CT)를 같은 환자로 추가한다."""
    import numpy as np
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    ds0 = pydicom.dcmread(next(Path(ct_folder).glob("*.dcm")))
    sp = [float(v) for v in ds0.PixelSpacing]
    cx, cy = 64 * sp[1], 64 * sp[0]                       # 영상 가운데(mm)
    rt = Dataset()
    rt.PatientID, rt.Modality, rt.SeriesDescription = ds0.PatientID, "RTSTRUCT", "RTstruct_CT"
    rt.SeriesInstanceUID, rt.StudyInstanceUID = generate_uid(), ds0.StudyInstanceUID
    rt.SOPClassUID, rt.SOPInstanceUID = "1.2.840.10008.5.1.4.1.1.481.3", generate_uid()
    roi = Dataset()
    roi.ROINumber, roi.ROIName = 1, "GTV_Mass"
    rt.StructureSetROISequence = Sequence([roi])
    rc = Dataset()
    rc.ReferencedROINumber = 1
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    seq = []
    for k in (1, 2, 3):
        c = Dataset()
        c.ContourData = [float(v) for v in np.stack([cx + 10 * np.cos(t), cy + 10 * np.sin(t), np.full(40, k * 3.0)], 1).ravel()]
        seq.append(c)
    rc.ContourSequence = Sequence(seq)
    rt.ROIContourSequence = Sequence([rc])
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = rt.SOPClassUID, rt.SOPInstanceUID
    FileDataset(None, rt, file_meta=meta, preamble=b"\0" * 128).save_as(Path(ct_folder) / "rt.dcm", enforce_file_format=True)
    return ct_folder


def test_tumor_section_shows_volume(ct_with_tumor):
    at = open_page(ct_with_tumor)
    assert not at.exception
    labels = {m.label: m.value for m in at.metric}
    assert "종양 부피" in labels and labels["윤곽 있는 슬라이스"] == "3장"


def test_tumor_section_without_rtstruct(ct_folder):
    at = open_page(ct_folder)
    assert any("RTSTRUCT(종양 윤곽)가 데이터 폴더에 없습니다" in i.value for i in at.info)


# ---------------------------------------------------------------
# 7. AI 종양 분할 — 모델 파일이 없을 때 안내 (CI에는 모델 파일이 없음)
# ---------------------------------------------------------------
def test_ai_section_without_model(ct_with_tumor, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)                      # weights/ 폴더가 없는 곳에서 실행
    at = open_page(ct_with_tumor)
    at.toggle(key="ai_on").set_value(True).run()
    assert not at.exception
    assert [r.options for r in at.radio if r.label == "AI 입력 영상"]
    assert any("AI 모델 파일이 없습니다" in i.value for i in at.info)


def test_ai_section_off_by_default(ct_folder):
    at = open_page(ct_folder)
    assert at.toggle(key="ai_on").value is False
    assert not [r for r in at.radio if r.label == "AI 입력 영상"]


# ---------------------------------------------------------------
# 7+9. AI 3단계: AI 결과를 처리 이력으로 저장 → 사례 모아 보기 → 재현 확인 (가짜 모델 사용)
# ---------------------------------------------------------------
class _FakeSam:
    def __init__(self, *a, **k):
        pass

    def embed(self, image):
        return None, 1.0, image.shape[:2]

    def segment_embedded(self, emb, scale, shape, box):
        import numpy as np
        yy, xx = np.mgrid[:shape[0], :shape[1]]
        return (yy - 64) ** 2 + (xx - 64) ** 2 < 15 ** 2, 0.9


def test_ai_result_saved_to_history(ct_with_tumor, fake_db, monkeypatch):
    import core.ai_seg, core.images
    monkeypatch.setattr(core.ai_seg, "SamOnnx", _FakeSam)
    uid = pydicom.dcmread(next(Path(ct_with_tumor).glob("[0-9]*.dcm"))).SeriesInstanceUID
    monkeypatch.setattr(core.images, "list_images", lambda store, cid: [{"id": "img1", "series_uid": uid}])
    _set_case(fake_db, ct_with_tumor)
    at = open_page(ct_with_tumor)
    at.toggle(key="ai_on").set_value(True).run()
    assert not at.exception
    at.radio(key="hist_target").set_value("ai").run()
    [b for b in at.button if "처리 이력 저장" in b.label][0].click().run()
    assert any("저장했습니다" in s.value for s in at.success)
    doc = next(iter(_FakeHistoryStore.docs.values()))
    assert doc["algorithm"] == "ai_seg" and doc["params"]["input"] in ("CT", "CT+PET", "PET")
    assert doc["features"]["verdict"] in ("잘된 사례", "안된 사례", "정답 없음") and doc["roi_applied"]
    assert any("AI 사례 모아 보기" in e.label for e in at.expander)

    # 재현 확인: 같은 설정으로 다시 추론하면 같은 결과
    [b for b in at.button if "다시 실행" in b.label][0].click().run()
    assert any("재현 성공" in s.value for s in at.success)


# ---------------------------------------------------------------
# 7. AI 종양 장 찾기 (분류) — 가짜 분류 모델로 화면 흐름 확인
# ---------------------------------------------------------------
@pytest.fixture
def ct_pet_tumor(ct_with_tumor):
    """ct_with_tumor에 같은 좌표계의 PET(CT 파일을 PT로 복사)을 추가한다."""
    from pydicom.uid import generate_uid
    folder = Path(ct_with_tumor)
    suid = generate_uid()
    pet_dir = folder / "pet"
    pet_dir.mkdir()
    for f in sorted(folder.glob("[0-9]*.dcm")):
        ds = pydicom.dcmread(f)
        ds.Modality, ds.SeriesInstanceUID, ds.SOPInstanceUID = "PT", suid, generate_uid()
        ds.SeriesDescription = "PET AC"
        ds.save_as(pet_dir / f.name)
    return ct_with_tumor


class _FakeCls:
    def __init__(self, *a, **k):
        pass

    def predict(self, batch):
        import numpy as np
        p = np.linspace(0.1, 0.2, len(batch)).astype("float32")
        p[2] = 0.95                                   # 3번 장이 가장 종양 같음 (정답 윤곽은 2~4번 장)
        return p


def test_cls_section_finds_top_slice(ct_pet_tumor, monkeypatch):
    import core.ai_cls
    monkeypatch.setattr(core.ai_cls, "ClsOnnx", _FakeCls)
    at = open_page(ct_pet_tumor)
    at.toggle(key="cls_on").set_value(True).run()
    assert not at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["최고 확률 장"] == "3번"
    at.button(key="cls_jump").click().run()
    assert at.session_state["slice_idx"] == 3
    assert any("적중" in s.value for s in at.success)


def test_cls_section_without_model(ct_pet_tumor, monkeypatch, tmp_path):
    # st.cache_resource.clear()는 쓰지 않는다: Firebase 연결(get_db)까지 지워져, 진짜 secrets.toml이 있는 PC에서
    # 다음 테스트가 Firebase에 다시 연결하느라 멈춘다. 대신 분류 모델 캐시가 '파일 위치'로 구분되게 했다.
    monkeypatch.chdir(tmp_path)                        # weights/ 없는 곳 → 다른 위치 → 캐시가 새로 만들어짐
    at = open_page(ct_pet_tumor)
    at.toggle(key="cls_on").set_value(True).run()
    assert not at.exception
    assert any("분류 모델 파일이 없습니다" in i.value for i in at.info)


def test_cls_section_without_pet(ct_with_tumor):
    at = open_page(ct_with_tumor)
    at.toggle(key="cls_on").set_value(True).run()
    assert any("PET이 없어" in i.value for i in at.info)


def test_cls_and_tumor_saved_to_history(ct_pet_tumor, fake_db, monkeypatch):
    """7번 분류 결과(ai_cls)와 9번 종양 부피(tumor_volume)를 처리 이력으로 저장 (역할4 리포트·대시보드용)."""
    import core.ai_cls
    monkeypatch.setattr(core.ai_cls, "ClsOnnx", _FakeCls)
    _set_case(fake_db, ct_pet_tumor)
    at = open_page(ct_pet_tumor)
    at.toggle(key="cls_on").set_value(True).run()
    opts = at.radio(key="hist_target").options
    assert any("AI 종양 장 찾기" in o for o in opts) and any("종양 부피" in o for o in opts)

    at.radio(key="hist_target").set_value("cls").run()
    [b for b in at.button if "처리 이력 저장" in b.label][0].click().run()
    at.radio(key="hist_target").set_value("tumor").run()
    [b for b in at.button if "처리 이력 저장" in b.label][0].click().run()

    docs = {d["algorithm"]: d for d in _FakeHistoryStore.docs.values()}
    cls, tum = docs["ai_cls"], docs["tumor_volume"]
    assert cls["features"]["top_slice"] == 3 and cls["features"]["hit"] is True and cls["slice_index"] == 2
    assert cls["params"]["version"] and cls["window"] == {"level": 40, "width": 400}
    assert tum["features"]["num_slices"] == 3 and tum["features"]["volume_ml"] > 0
    assert tum["slice_index"] == tum["features"]["max_slice"] - 1
