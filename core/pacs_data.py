"""
워크리스트·판독 뷰어가 쓰는 데이터 — 팀 Firestore(케이스·영상·메모·상태)를 그대로 읽고 쓴다
담당: 역할3 (화면) · 데이터 규칙은 역할2(케이스·영상), 역할4(메모·리포트·상태 흐름) 모듈을 그대로 사용
위치: core/pacs_data.py

- 워크리스트 = 등록된 케이스 목록 (검토 담당자는 자기에게 배정된 케이스, 관리자는 전체)
- 시리즈 = 케이스에 등록된 영상(images)의 원본 폴더(storage_dir/file_path)에서 DICOM 파일 목록
- 판독문 = 역할4의 '요약 리포트' 메모(core.memos, kind=report)에 [소견]/[결론]/[AI 판정] 형식으로 저장
- 판독 완료 = 역할4의 상태 변경(core.workflow.change_status, 검토 중 → 완료). 권한 규칙도 그대로

이 파일은 역할2·4 모듈의 함수를 불러 쓰기만 하고 그 파일들은 고치지 않는다.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from core import memos as mm
from core import workflow as wf

DICOM_SUFFIX = {".dcm", ""}
MODALITY_ORDER = {"CT": 0, "PT": 1, "RTSTRUCT": 2}
STATUS_BADGE = {wf.RECEIVED: 0, wf.ASSIGNED: 1, wf.IN_REVIEW: 2, wf.RE_REVIEW: 3, wf.COMPLETED: 4}


def storage_root() -> str:
    try:
        return st.secrets.get("storage_dir", "./data/storage")
    except Exception:
        return "./data/storage"


def get_review_store():
    """역할4의 Firestore 저장소 (케이스·사용자·메모·상태 기록). 테스트에서 가짜로 바꿔 끼운다."""
    from core.firebase import get_db
    from core.review_store import FirestoreReviewStore
    return FirestoreReviewStore(get_db())


def get_image_store():
    """역할2의 영상(images) 저장소."""
    from core.firebase import get_db
    from core.images import FirestoreImageStore
    return FirestoreImageStore(get_db())


# ---------------------------------------------------------------
# 워크리스트
# ---------------------------------------------------------------
def worklist_cases(cases: list[dict], user) -> list[dict]:
    """검토 담당자 = 자기에게 배정된 케이스, 관리자 = 전체. 진행 중 → 완료 순, 같은 상태는 최근 등록 순."""
    if user["role"] == wf.REVIEWER:
        cases = [c for c in cases if c.get("assignee") == user["uid"]]
    order = {wf.IN_REVIEW: 0, wf.RE_REVIEW: 1, wf.ASSIGNED: 2, wf.RECEIVED: 3, wf.COMPLETED: 4}
    cases = sorted(cases, key=lambda c: c.get("registered_at") or "", reverse=True)
    return sorted(cases, key=lambda c: order.get(c.get("status"), 9))


def image_summary(images: list[dict]) -> tuple[str, int]:
    """('CT / PT / RT', 전체 파일 수)"""
    mods = sorted({d.get("modality") for d in images if d.get("modality")}, key=lambda m: MODALITY_ORDER.get(m, 9))
    return " / ".join("RT" if m == "RTSTRUCT" else m for m in mods) or "-", sum(int(d.get("num_files") or 0) for d in images)


def sort_images(images: list[dict]) -> list[dict]:
    """등록 영상을 CT → PT → RT 순으로 (같은 종류는 시리즈 이름순). 워크리스트 시리즈 목록용."""
    return sorted(images, key=lambda d: (MODALITY_ORDER.get(d.get("modality"), 9), d.get("series_description") or ""))


# ---------------------------------------------------------------
# 시리즈 (등록된 영상 → DICOM 파일 목록)
# ---------------------------------------------------------------
def series_files(file_path: str, root: str | None = None) -> tuple[str, ...]:
    folder = Path(root or storage_root()) / (file_path or "")
    if not file_path or not folder.is_dir():
        return ()
    return tuple(str(p) for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in DICOM_SUFFIX)


def case_series(images: list[dict], root: str | None = None) -> list[dict]:
    """케이스의 DICOM 영상을 시리즈 목록으로. 원본 폴더가 없는 영상은 missing=True."""
    out = []
    for d in images:
        if d.get("format") not in (None, "DICOM"):
            continue
        files = series_files(d.get("file_path"), root)
        out.append({"image_id": d.get("id"), "modality": d.get("modality"), "series_uid": d.get("series_uid"),
                    "description": d.get("series_description") or d.get("modality") or "",
                    "n_files": len(files) or int(d.get("num_files") or 0), "files": files, "missing": not files})
    return sorted(out, key=lambda s: (MODALITY_ORDER.get(s["modality"], 9), s["description"]))


def pick_reference_rt(series: list[dict]):
    rts = [s for s in series if s["modality"] == "RTSTRUCT" and not s["missing"]]
    return next((s for s in rts if s["description"] == "RTstruct_CT"), rts[0] if rts else None)


# ---------------------------------------------------------------
# 판독문 (역할4 요약 리포트 메모) — [소견] / [결론] / [AI 판정] 형식
# ---------------------------------------------------------------
H_FIND, H_CONC, H_AI = "[소견 FINDINGS]", "[결론 CONCLUSION]", "[AI 판정]"


def compose_report(findings: str, conclusion: str, ai_decision: str | None = None, ai_summary: str | None = None) -> str:
    parts = [H_FIND, (findings or "").strip(), "", H_CONC, (conclusion or "").strip()]
    if ai_decision or ai_summary:
        parts += ["", H_AI, f"{ai_decision or '보류'}" + (f" · {ai_summary}" if ai_summary else "")]
    return "\n".join(parts).strip()


def parse_report(content: str | None) -> dict:
    """compose_report 형식이면 칸별로, 아니면(검토 업무 화면에서 쓴 리포트 등) 전체를 소견 칸에."""
    text = content or ""
    if H_FIND not in text or H_CONC not in text:
        return {"findings": text.strip(), "conclusion": "", "ai": ""}
    find = text.split(H_FIND, 1)[1].split(H_CONC, 1)[0].strip()
    rest = text.split(H_CONC, 1)[1]
    conc, ai = (rest.split(H_AI, 1) + [""])[:2]
    return {"findings": find, "conclusion": conc.strip(), "ai": ai.strip()}


def case_report(store, case_id: str, user):
    """(리포트 메모 또는 None, 전체 메모 목록)"""
    ok, memos = mm.list_case_memos(store, case_id, user)
    if not ok:
        return None, []
    return next((m for m in memos if m.get("kind") == mm.REPORT), None), memos


def save_report(store, case_id: str, user, content: str, request_id: str):
    """요약 리포트가 없으면 새로 쓰고(write_memo), 있으면 수정(edit_memo). (성공 여부, 안내)"""
    report, _ = case_report(store, case_id, user)
    if report is None:
        return mm.write_memo(store, request_id, case_id, user, content, kind=mm.REPORT)
    if (report.get("content") or "").strip() == content.strip():
        return True, "바뀐 내용이 없어 그대로 두었습니다."
    return mm.edit_memo(store, report["id"], user, content)
