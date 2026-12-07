from datetime import datetime, timedelta, timezone

from core.history import AI_ALGORITHM, AI_CLS_ALGORITHM, TUMOR_ALGORITHM
from core.workflow import STATUS_NAMES, check_can_edit_memo, is_logged_in

MEMO = "memo"
REPORT = "report"
KIND_NAMES = {MEMO: "메모", REPORT: "요약 리포트"}
MAX_LENGTH = 2000
KST = timezone(timedelta(hours=9))


def now_text():
    return datetime.now(timezone.utc).isoformat()


def check_content(content):
    text = (content or "").strip()
    if not text:
        return False, "내용을 입력해 주세요."
    if len(text) > MAX_LENGTH:
        return False, f"내용은 {MAX_LENGTH}자 이하로 써 주세요. (현재 {len(text)}자)"
    return True, text


def has_report(memos):
    return any(m.get("kind") == REPORT and (m.get("content") or "").strip() for m in memos)


def write_memo(store, memo_id, case_id, user, content, kind=MEMO,
               image_id=None, history_id=None):
    if kind not in KIND_NAMES:
        return False, f"알 수 없는 종류입니다: {kind}"
    if not memo_id:
        return False, "요청 번호가 없습니다. 새로고침 후 다시 시도해 주세요."

    case = store.get_case(case_id)
    ok, message = check_can_edit_memo(case, user)
    if not ok:
        return False, message

    ok, text = check_content(content)
    if not ok:
        return False, text

    if kind == REPORT and has_report(store.list_memos(case_id)):
        return False, "요약 리포트는 케이스마다 하나만 쓸 수 있습니다. 기존 리포트를 수정해 주세요."

    now = now_text()
    memo = {
        "case_id": case_id,
        "kind": kind,
        "content": text,
        "image_id": image_id,
        "history_id": history_id,
        "author_uid": user["uid"],
        "created_at": now,
        "updated_at": now,
        "edit_log": [],
    }
    if not store.add_memo(memo_id, memo):
        return False, "이미 저장된 요청입니다. 같은 내용이 두 번 저장되지 않았습니다."
    return True, f"{KIND_NAMES[kind]}를 저장했습니다."


def edit_memo(store, memo_id, user, new_content):
    memo = store.get_memo(memo_id)
    if memo is None:
        return False, "메모를 찾을 수 없습니다."

    case = store.get_case(memo["case_id"])
    ok, message = check_can_edit_memo(case, user)
    if not ok:
        return False, message

    ok, text = check_content(new_content)
    if not ok:
        return False, text
    if text == memo["content"]:
        return False, "바뀐 내용이 없습니다."

    now = now_text()
    edit = {"prev": memo["content"], "by_uid": user["uid"], "at": now}
    changes = {
        "content": text,
        "updated_at": now,
        "edit_log": memo.get("edit_log", []) + [edit],
    }
    if not store.update_memo(memo_id, memo["content"], changes):
        return False, "다른 수정이 먼저 저장되었습니다. 새로고침 후 다시 시도해 주세요."
    return True, "수정했습니다."


def list_case_memos(store, case_id, user):
    if not is_logged_in(user):
        return False, "로그인이 필요합니다."
    if store.get_case(case_id) is None:
        return False, "케이스를 찾을 수 없습니다."
    memos = sorted(store.list_memos(case_id), key=lambda m: m["created_at"])
    return True, memos


def to_kst(value):
    if not value:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(KST)


def time_text(value):
    time = to_kst(value)
    return time.strftime("%Y-%m-%d %H:%M") if time else "-"


def sort_key(value):
    return to_kst(value) or datetime.min.replace(tzinfo=KST)


def number(value, digits=0):
    if isinstance(value, (int, float)):
        return f"{value:,.{digits}f}"
    return "-"


def slice_text(h):
    index = h.get("slice_index")
    return f"슬라이스 {index + 1}" if isinstance(index, int) else "슬라이스 -"


def history_line(h):
    parts = [f"- {time_text(h.get('executed_at'))} {h.get('algorithm', '-')}", slice_text(h)]
    params = h.get("params") or {}
    if params:
        parts.append(", ".join(f"{k} {v}" for k, v in params.items()))
    features = h.get("features") or {}
    if "threshold" in features:
        parts.append(f"임계값 {number(features['threshold'])}")
    if "area_mm2" in features:
        parts.append(f"면적 {number(features['area_mm2'])} mm²")
    roi = h.get("roi") or {}
    if "hu_mean" in roi:
        parts.append(f"ROI 평균 {number(roi['hu_mean'], 1)} HU")
    return " · ".join(parts)


def ai_line(h):
    params = h.get("params") or {}
    f = h.get("features") or {}
    parts = [f"- {time_text(h.get('executed_at'))}", slice_text(h), f"입력 {params.get('input', '-')}",
             f"AI 면적 {number(f.get('ai_area_mm2'))} mm²"]
    if "dice" in f:
        parts.append(f"Dice {number(f['dice'], 3)} (박스 전체 {number(f.get('box_dice'), 3)})")
    parts.append(f.get("verdict", "-"))
    if f.get("ai_judge"):
        judge = f"AI 판정 {f['ai_judge']}"
        if isinstance(f.get("pet_hot_ratio"), (int, float)):
            judge += f" (PET 주변 대비 {number(f['pet_hot_ratio'], 1)}배)"
        parts.append(judge)
    return " · ".join(parts)


def tumor_line(h):
    f = h.get("features") or {}
    parts = [f"- {time_text(h.get('executed_at'))}", f"부피 {number(f.get('volume_ml'), 1)} mL",
             f"윤곽 있는 슬라이스 {number(f.get('num_slices'))}장",
             f"가장 큰 단면 {number(f.get('max_area_mm2'))} mm² (슬라이스 {number(f.get('max_slice'))})"]
    if f.get("mean_pet") is not None:
        parts.append(f"PET 평균 {number(f['mean_pet'], 1)} {f.get('pet_unit') or ''}".rstrip())
    return " · ".join(parts)


def cls_line(h):
    f = h.get("features") or {}
    parts = [f"- {time_text(h.get('executed_at'))}",
             f"최고 확률 슬라이스 {number(f.get('top_slice'))} (확률 {number(f.get('top_prob'), 3)})",
             f"기준값 {number(f.get('threshold'), 2)} 이상 {number(f.get('n_above'))}장 / 전체 {number(f.get('n_slices'))}장"]
    if "hit" in f:
        parts.append("정답 종양 장 맞음" if f["hit"] else "정답 종양 장 아님")
        parts.append(f"AUC {number(f.get('auc'), 3)}")
    else:
        parts.append("정답 없음")
    return " · ".join(parts)


def ai_models(ai_histories):
    models = []
    for h in ai_histories:
        params = h.get("params") or {}
        text = f"모델: {params.get('model', '-')} ({h.get('algorithm_version', '-')}) · 출처 {params.get('source', '-')}"
        if text not in models:
            models.append(text)
    return models


def build_report_draft(case, histories, status_logs):
    histories = sorted(histories, key=lambda h: sort_key(h.get("executed_at")))
    ai_histories = [h for h in histories if h.get("algorithm") == AI_ALGORITHM]
    cls_histories = [h for h in histories if h.get("algorithm") == AI_CLS_ALGORITHM]
    tumors = [h for h in histories if h.get("algorithm") == TUMOR_ALGORITHM]
    special = (AI_ALGORITHM, AI_CLS_ALGORITHM, TUMOR_ALGORITHM)
    others = [h for h in histories if h.get("algorithm") not in special]

    lines = [
        f"케이스: {case['case_id']} (환자 {case.get('patient_id') or '-'})",
        f"검사: {case.get('exam_type') or '-'} / {case.get('exam_date') or '-'}",
        f"현재 상태: {STATUS_NAMES.get(case.get('status'), case.get('status'))}",
        "",
        "[처리 이력]",
    ]
    if not others:
        lines.append("- 없음")
    lines += [history_line(h) for h in others]

    lines += ["", "[종양 부피]"]
    if not tumors:
        lines.append("- 없음")
    else:
        lines.append(tumor_line(tumors[-1]))
        lines.append("(정답(RTSTRUCT) 윤곽으로 계산한 교육용 값, 가장 최근 기록)")

    lines += ["", "[AI 종양 장 찾기]"]
    if not cls_histories:
        lines.append("- 없음")
    else:
        lines += ai_models(cls_histories)
        lines += [cls_line(h) for h in cls_histories]

    lines += ["", "[AI 분할 결과]"]
    if not ai_histories:
        lines.append("- 없음")
    else:
        lines += ai_models(ai_histories)
        lines += [ai_line(h) for h in ai_histories]
        lines.append("(Dice: 정답(RTSTRUCT) 윤곽과 AI 결과가 겹친 정도, 1에 가까울수록 일치)")
        if any((h.get("features") or {}).get("ai_judge") for h in ai_histories):
            lines.append("(AI 판정: 정답 없이 AI 결과와 PET 섭취로 내린 교육용 판단)")

    lines += ["", "[상태 변경]"]
    if not status_logs:
        lines.append("- 없음")
    for log in sorted(status_logs, key=lambda log: sort_key(log.get("at"))):
        line = (f"- {time_text(log.get('at'))} {STATUS_NAMES[log['from_status']]} → "
                f"{STATUS_NAMES[log['to_status']]}")
        if log.get("reason"):
            line += f" (사유: {log['reason']})"
        lines.append(line)

    lines += ["", "[소견]", ""]
    return "\n".join(lines)
