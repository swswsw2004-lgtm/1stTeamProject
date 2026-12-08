from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st

from core import workflow as wf
from core.auth import require_login
from core.dashboard import (ai_by_input, ai_summary, cls_summary, judge_counts, needs_attention,
                            reviewer_summary, status_counts)
from core.firebase import get_db
from core.history import AI_CLS_ALGORITHM
from core.review_store import FirestoreReviewStore

KST = timezone(timedelta(hours=9))

st.set_page_config(page_title="진행 현황", layout="wide")
user = require_login()

if user["role"] != wf.ADMIN:
    st.info("진행 현황 대시보드는 관리자만 볼 수 있습니다.")
    st.stop()

store = FirestoreReviewStore(get_db())
cases = store.list_cases()
users = store.list_users()
names = {u["id"]: u.get("name") or u.get("email") or u["id"] for u in users}

st.title("진행 현황")
if st.button("새로고침"):
    st.rerun()

st.subheader(f"상태별 케이스 (전체 {len(cases)}건)")
counts = status_counts(cases)
for col, (status, count) in zip(st.columns(len(counts)), counts.items()):
    col.metric(wf.STATUS_NAMES[status], count)

st.subheader("검토 담당자별 현황")
rows = reviewer_summary(cases, users)
if rows:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
else:
    st.write("검토 담당자 계정이 없습니다.")

problems = needs_attention(cases, users)
if problems:
    st.subheader(f"확인이 필요한 케이스 ({len(problems)})")
    for case_id, reason in problems:
        st.warning(f"{case_id}: {reason}")

st.subheader("최근 상태 변경")
logs = store.list_recent_logs(10)
if not logs:
    st.write("기록이 없습니다.")
else:
    st.dataframe(pd.DataFrame([{
        "시간": datetime.fromisoformat(log["at"]).astimezone(KST).strftime("%Y-%m-%d %H:%M"),
        "케이스 ID": log["case_id"],
        "변경": f"{wf.STATUS_NAMES[log['from_status']]} → {wf.STATUS_NAMES[log['to_status']]}",
        "실행자": names.get(log["actor"], log["actor"]),
        "사유": log.get("reason") or "-",
    } for log in logs]), hide_index=True, width="stretch")


def dice_text(value):
    return "-" if value is None else f"{value:.3f}"


st.subheader("AI 분할 결과")
ai = store.list_ai_histories()
if not ai:
    st.write("저장된 AI 분할 결과가 없습니다.")
else:
    summary = ai_summary(ai)
    summary["평균 Dice"] = dice_text(summary["평균 Dice"])
    for col, (label, value) in zip(st.columns(len(summary)), summary.items()):
        col.metric(label, value)
    st.caption("평균 Dice는 정답(RTSTRUCT)과 비교한 기록만으로 계산합니다. 1에 가까울수록 정답과 잘 겹칩니다.")
    st.dataframe(pd.DataFrame([r | {"평균 Dice": dice_text(r["평균 Dice"])} for r in ai_by_input(ai)]),
                 hide_index=True, width="stretch")
    judges = judge_counts(ai)
    if judges["판정 없음"] < len(ai):
        for col, (label, value) in zip(st.columns(len(judges)), judges.items()):
            col.metric(label, value)
        st.caption("AI 판정은 정답 없이 AI 결과와 PET 섭취로 내린 판단입니다. "
                   "판정 없음은 판정 기능이 생기기 전에 저장된 기록입니다.")

st.subheader("AI 종양 장 찾기")
cls = store.list_ai_histories(AI_CLS_ALGORITHM)
if not cls:
    st.write("저장된 AI 종양 장 찾기 결과가 없습니다.")
else:
    summary = cls_summary(cls)
    summary["평균 AUC"] = dice_text(summary["평균 AUC"])
    for col, (label, value) in zip(st.columns(len(summary)), summary.items()):
        col.metric(label, value)
    st.caption("맞음 = 확률이 가장 높은 슬라이스가 실제로 종양이 있는 슬라이스인 경우입니다. "
               "AUC는 1에 가까울수록 종양 장과 아닌 장을 잘 구분합니다.")
