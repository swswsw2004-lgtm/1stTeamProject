from core.workflow import ASSIGNED, COMPLETED, IN_REVIEW, RE_REVIEW, REVIEWER, STATUS_NAMES

ACTIVE_STATUSES = (ASSIGNED, IN_REVIEW, RE_REVIEW)


def status_counts(cases):
    counts = {status: 0 for status in STATUS_NAMES}
    for case in cases:
        if case.get("status") in counts:
            counts[case["status"]] += 1
    return counts


def reviewer_summary(cases, users):
    rows = []
    for user in users:
        if user.get("role") != REVIEWER:
            continue
        mine = [c for c in cases if c.get("assignee") == user["id"]]
        rows.append({
            "검토 담당자": user.get("name") or user.get("email") or user["id"],
            "배정": sum(c.get("status") == ASSIGNED for c in mine),
            "검토 중": sum(c.get("status") in (IN_REVIEW, RE_REVIEW) for c in mine),
            "완료": sum(c.get("status") == COMPLETED for c in mine),
        })
    return sorted(rows, key=lambda r: (-(r["배정"] + r["검토 중"]), r["검토 담당자"]))


def needs_attention(cases, users):
    reviewers = {u["id"] for u in users if u.get("role") == REVIEWER}
    problems = []
    for case in cases:
        status = case.get("status")
        if status not in STATUS_NAMES:
            problems.append((case["case_id"], f"알 수 없는 상태입니다: {status}"))
        elif status in ACTIVE_STATUSES and not case.get("assignee"):
            problems.append((case["case_id"], f"'{STATUS_NAMES[status]}' 상태인데 담당자가 없습니다."))
        elif case.get("assignee") and case["assignee"] not in reviewers:
            problems.append((case["case_id"], "담당자가 검토 담당자 계정이 아닙니다."))
    return sorted(problems)


VERDICTS = ("잘된 사례", "안된 사례", "정답 없음")
JUDGES = ("종양 의심", "종양 없음", "불확실")


def mean(values):
    return round(sum(values) / len(values), 3) if values else None


def features_of(h):
    return h.get("features") or {}


def dices(histories):
    values = [features_of(h).get("dice") for h in histories]
    return [v for v in values if isinstance(v, (int, float))]


def ai_summary(histories):
    summary = {"실행": len(histories), "케이스": len({h.get("case_id") for h in histories})}
    for verdict in VERDICTS:
        summary[verdict] = sum(features_of(h).get("verdict") == verdict for h in histories)
    summary["평균 Dice"] = mean(dices(histories))
    return summary


def ai_by_input(histories):
    groups = {}
    for h in histories:
        name = (h.get("params") or {}).get("input") or "-"
        groups.setdefault(name, []).append(h)
    rows = []
    for name, items in groups.items():
        rows.append({
            "입력": name,
            "실행": len(items),
            "정답 비교": len(dices(items)),
            "잘된 사례": sum(features_of(h).get("verdict") == "잘된 사례" for h in items),
            "평균 Dice": mean(dices(items)),
        })
    return sorted(rows, key=lambda r: (-r["실행"], r["입력"]))


def cls_summary(histories):
    hits = [features_of(h).get("hit") for h in histories]
    aucs = [features_of(h).get("auc") for h in histories]
    return {
        "실행": len(histories),
        "케이스": len({h.get("case_id") for h in histories}),
        "맞음": hits.count(True),
        "아님": hits.count(False),
        "정답 없음": sum(hit is None for hit in hits),
        "평균 AUC": mean([a for a in aucs if isinstance(a, (int, float))]),
    }


def judge_counts(histories):
    judges = [features_of(h).get("ai_judge") for h in histories]
    counts = {judge: judges.count(judge) for judge in JUDGES}
    counts["판정 없음"] = len(judges) - sum(counts.values())
    return counts
