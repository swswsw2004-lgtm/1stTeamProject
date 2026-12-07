"""
AI 종양 판정 + 판독 소견 초안 — 분할 AI 결과(마스크)에 수치 규칙을 더해 '종양 있음 / 없음 / 불확실'을 판정하고,
판정 결과를 판독문 말투의 문장으로 바꾼다.
담당: 역할3
위치: core/ai_judge.py

왜 필요한가
  - MobileSAM은 박스를 주면 그 안에서 '무조건' 뭔가를 잘라 낸다. 종양이 없는 곳에 박스를 그려도 결과가 나온다.
  - 모델 점수(SAM 점수)는 '경계가 깔끔한가'를 보는 값이라, 잘라 낸 것이 종양인지는 알려 주지 않는다.
  - 그래서 잘라 낸 영역의 PET 섭취(주변 정상 조직 대비 몇 배), 면적, 박스를 채운 비율, CT 평균 HU, 분류 AI 확률을
    함께 보고 판정한다. 기준값은 scripts/eval_judge.py가 검증 환자로 정하고(core/judge_rule.json), 시험 환자로 정확도를 잰다.

주의
  - 학습·검증 데이터가 모두 연부조직 육종 환자라, '육종인지 다른 종양인지'는 판별하지 못한다.
    그래서 결론 문장은 '연부조직 육종 등 악성 종양 가능성을 고려할 수 있음' 수준으로만 쓴다.
  - 교육용 AI 초안이다. 판독의가 고쳐 쓰고 채택/기각을 고른다. '진단'이라는 표현을 쓰지 않는다.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

JUDGE_VERSION = "rule-1.1"          # 판정 규칙이나 특징값 계산 방법이 바뀌면 올린다 (처리 이력에 저장)
RULE_FILE = Path(__file__).with_name("judge_rule.json")
BODY_HU = -300                      # 이 값보다 큰 CT 픽셀 = 몸 안쪽

# 기본 기준값 (scripts/eval_judge.py --write-rule 로 검증 결과에 맞춰 core/judge_rule.json을 만들면 그 값을 쓴다)
DEFAULT_RULE = {
    "min_area_mm2": 50.0,       # 이보다 작으면 점 몇 개를 잡은 것 → 불확실
    "max_box_fill": 0.85,       # 박스를 이 비율 넘게 꽉 채우면 경계를 못 잡은 것 → 불확실
    "min_score": 0.5,           # SAM 점수가 이보다 낮으면 불확실
    "pet_yes": 2.0,             # 주변 대비 PET 섭취가 이 배 이상이면 '종양 의심'
    "pet_no": 1.3,              # 이 배 미만이면 '종양 없음' (사이는 불확실)
    "hu_min": -100.0,           # 연부조직 음영 범위 (공기·지방·뼈를 잡은 경우를 거름)
    "hu_max": 200.0,
    "source": "기본값 (검증 전)",
}

YES, NO, UNSURE = "종양 의심", "종양 없음", "불확실"
VERDICT_ICON = {YES: "🔴", NO: "🟢", UNSURE: "🟡"}


class AiJudgeError(ValueError):
    pass


def load_rule(path: Path | str | None = None) -> dict:
    """core/judge_rule.json이 있으면 그 값을, 없으면 기본값을 쓴다 (빠진 키는 기본값으로 채움)."""
    p = Path(path) if path else RULE_FILE
    rule = dict(DEFAULT_RULE)
    if p.exists():
        try:
            rule.update(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return rule


# ---------------------------------------------------------------
# 특징값 계산
# ---------------------------------------------------------------
def body_mask(ct_hu: np.ndarray) -> np.ndarray:
    return np.asarray(ct_hu) > BODY_HU


def axes_cm(mask: np.ndarray, px_mm: tuple[float, float]) -> tuple[float, float]:
    """가장 큰 덩어리의 긴 지름 × 짧은 지름 (cm). 회전된 최소 사각형(minAreaRect)의 두 변."""
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 0.0, 0.0
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    c = c * np.array([px_mm[1], px_mm[0]], np.float32)          # (x=열, y=행) → mm
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    w, h = w + px_mm[1], h + px_mm[0]                            # 픽셀 중심 기준이라 한 픽셀만큼 더함
    long_, short = max(w, h) / 10, min(w, h) / 10
    return round(float(long_), 1), round(float(short), 1)


SOFT_HU = (-100.0, 200.0)          # 주변 기준(근육 같은 연부조직)으로 쓸 CT 범위 — 지방(섭취 거의 없음)을 빼서 기준이 낮아지지 않게
HOT_PERCENTILE = 90                # '가장 뜨거운 부분' = 영역 안 PET 값의 이 지점 (괴사된 가운데가 평균을 끌어내리는 것을 피함)
PET_COVER = 0.5                    # 몸 안쪽의 이 비율 이상에 PET 값이 있어야 씀 (PET 촬영 범위 밖 장 거르기)


def background_pet(pet: np.ndarray, ct_hu: np.ndarray, exclude: np.ndarray) -> float | None:
    """주변 정상 조직의 PET 기준값 = 영역 밖 몸 안쪽 '연부조직 HU' 픽셀의 PET 중앙값.
    PET이 이 장을 거의 덮지 않으면(촬영 범위 밖) None → 판정하지 않음."""
    v = np.nan_to_num(np.asarray(pet, np.float32), nan=0.0)
    body = body_mask(ct_hu)
    if not body.any() or (v[body] > 0).mean() < PET_COVER:
        return None
    soft = body & ~exclude & (ct_hu >= SOFT_HU[0]) & (ct_hu <= SOFT_HU[1])
    ref = soft if soft.sum() >= 50 else body & ~exclude
    if not ref.any():
        return None
    bg = float(np.median(v[ref]))
    if bg <= 0:
        bg = float(np.mean(v[ref]))
    return bg if bg > 0 else None


def pet_ratio(pet: np.ndarray | None, mask: np.ndarray, ct_hu: np.ndarray) -> tuple[float | None, float | None, float | None]:
    """(평균 배수, 뜨거운 부분 배수(상위 10% 지점), 최댓값 배수) — 모두 '주변 정상 조직 대비 몇 배'.
    PET 단위(Bq/mL 등)와 상관없이 쓸 수 있다. PET이 없거나 이 장을 덮지 않으면 (None, None, None)."""
    mask = np.asarray(mask).astype(bool)
    if pet is None or not mask.any():
        return None, None, None
    bg = background_pet(pet, ct_hu, mask)
    if bg is None:
        return None, None, None
    v = np.nan_to_num(np.asarray(pet, np.float32), nan=0.0)[mask]
    return (round(float(v.mean()) / bg, 2), round(float(np.percentile(v, HOT_PERCENTILE)) / bg, 2),
            round(float(v.max()) / bg, 2))


def box_pet_ratio(pet: np.ndarray | None, box, ct_hu: np.ndarray) -> float | None:
    """박스 안 몸 안쪽에서 가장 뜨거운 곳(상위 5% 지점) ÷ 박스 밖 주변 정상 조직 기준값.
    'AI가 잘라 낸 곳'과 상관없이 박스 안에 고섭취 부위가 있는지 본다 (AI가 종양을 비켜 잡은 경우를 찾는 용도)."""
    if pet is None:
        return None
    x, y, w, h = (int(t) for t in box)
    inbox = np.zeros(np.shape(ct_hu), bool)
    inbox[y:y + h, x:x + w] = True
    inside = inbox & body_mask(ct_hu)
    bg = background_pet(pet, ct_hu, inbox)
    if bg is None or not inside.any():
        return None
    v = np.nan_to_num(np.asarray(pet, np.float32), nan=0.0)
    return round(float(np.percentile(v[inside], 95)) / bg, 2)


def side_of(mask: np.ndarray, body: np.ndarray, orientation=None) -> str | None:
    """환자 기준 좌우. 축면 영상의 행 방향(ImageOrientationPatient 앞 3개)이 +x(환자 왼쪽)면
    영상 왼쪽 = 환자 오른쪽 (표준 축면). 영역 중심이 몸 중심에서 몸 폭의 5% 안이면 '정중앙'."""
    ys, xs = np.nonzero(mask)
    bys, bxs = np.nonzero(body)
    if not len(xs) or not len(bxs):
        return None
    cx, bx0, bx1 = xs.mean(), bxs.min(), bxs.max()
    mid = (bx0 + bx1) / 2
    if abs(cx - mid) < 0.05 * max(bx1 - bx0, 1):
        return "정중앙"
    row_x = 1.0 if orientation is None else float(orientation[0])
    left_of_image = cx < mid
    patient_right = left_of_image if row_x >= 0 else not left_of_image
    return "우측" if patient_right else "좌측"


def region_of(ct_hu: np.ndarray, body: np.ndarray) -> str | None:
    """같은 장의 몸 모양으로 부위를 대충 추정한다 (참고용, 판독의가 확인).
    - 몸 안쪽에 큰 공기 영역(폐)이 있으면 흉부
    - 폐가 없고 크기가 비슷한 큰 덩어리가 2개(두 다리)면 하지
    - 그 밖에는 몸통"""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8))
    areas = sorted((int(a) for a in stats[1:, cv2.CC_STAT_AREA]), reverse=True)
    if not areas:
        return None
    filled = np.zeros_like(body, dtype=np.uint8)
    cs, _ = cv2.findContours(body.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(filled, cs, -1, 1, thickness=-1)
    air_inside = (filled.astype(bool) & (np.asarray(ct_hu) < -500)).sum()
    if air_inside > 0.08 * filled.sum():
        return "흉부"
    big = [a for a in areas if a > 0.15 * areas[0]]
    if len(big) == 2 and big[1] > 0.5 * big[0]:
        return "하지"
    return "몸통"


def judge_features(mask: np.ndarray, score: float, box, ct_hu: np.ndarray, pet: np.ndarray | None,
                   px_mm: tuple[float, float], cls_prob: float | None = None, orientation=None) -> dict:
    """판정에 쓰는 특징값. mask·ct_hu·pet은 같은 축면 장(같은 크기)이어야 한다."""
    mask = np.asarray(mask).astype(bool)
    ct_hu = np.asarray(ct_hu, np.float32)
    if mask.shape != ct_hu.shape or (pet is not None and np.asarray(pet).shape != ct_hu.shape):
        raise AiJudgeError("마스크·CT·PET의 크기가 다릅니다.")
    x, y, w, h = (int(v) for v in box)
    body = body_mask(ct_hu)
    px_mm2 = float(px_mm[0]) * float(px_mm[1])
    area = float(mask.sum()) * px_mm2
    f = {"area_mm2": round(area, 1), "box_fill": round(float(mask.sum()) / max(w * h, 1), 3),
         "score": round(float(score), 3), "hu_mean": round(float(ct_hu[mask].mean()), 1) if mask.any() else None}
    f["pet_ratio"], f["pet_hot_ratio"], f["pet_max_ratio"] = pet_ratio(pet, mask, ct_hu)
    f["box_pet_ratio"] = box_pet_ratio(pet, (x, y, w, h), ct_hu)
    f["long_cm"], f["short_cm"] = axes_cm(mask, px_mm) if mask.any() else (0.0, 0.0)
    f["side"] = side_of(mask, body, orientation) if mask.any() else None
    f["region"] = region_of(ct_hu, body)
    f["cls_prob"] = None if cls_prob is None else round(float(cls_prob), 3)
    return f


# ---------------------------------------------------------------
# 판정
# ---------------------------------------------------------------
def judge(f: dict, rule: dict | None = None) -> tuple[str, list[str]]:
    """(판정, 이유 목록). 이유는 화면과 판독문 [AI 판정]에 그대로 보여 준다.
    순서
      1) PET이 없으면 불확실 (CT만으로는 판정하지 않음)
      2) AI가 잘라 낸 모양이 이상하면(너무 작음, 박스를 꽉 채움, 점수 낮음)
         - 박스 안 어디에도 고섭취가 없으면 → 종양 없음
         - 박스 안에 고섭취가 있으면 → 불확실 (AI가 종양 경계를 못 잡음, 박스 다시 그리기)
      3) 모양이 정상이면 잘라 낸 영역의 PET 섭취로
         - 주변 대비 pet_yes배 이상 + 연부조직 음영 → 종양 의심
         - pet_no배 미만인데 박스 안 다른 곳이 뜨거우면 → 불확실 (AI가 고섭취 부위를 비켜 잡음)
         - pet_no배 미만이고 박스 안도 차가우면 → 종양 없음
         - 그 사이 → 불확실"""
    r = rule or load_rule()
    if f.get("pet_hot_ratio") is None:
        return UNSURE, ["PET이 없거나 이 장이 PET 촬영 범위 밖이라 섭취 정도를 볼 수 없음 (CT만으로는 판정하지 않음)"]
    box_hot = f.get("box_pet_ratio") is not None and f["box_pet_ratio"] >= r["pet_yes"]
    box_txt = (f"박스 안 가장 뜨거운 곳은 주변의 {f['box_pet_ratio']:.1f}배"
               if f.get("box_pet_ratio") is not None else "박스 안 섭취 계산 불가")
    shape_bad = []
    if f["area_mm2"] < r["min_area_mm2"]:
        shape_bad.append(f"잡힌 면적이 {f['area_mm2']:.0f} mm²로 너무 작음 (기준 {r['min_area_mm2']:.0f} mm² 이상)")
    if f["box_fill"] > r["max_box_fill"]:
        shape_bad.append(f"박스를 {f['box_fill'] * 100:.0f}% 채움 (기준 {r['max_box_fill'] * 100:.0f}% 이하)")
    if f["score"] < r["min_score"]:
        shape_bad.append(f"모델 점수 {f['score']:.2f}가 낮음 (기준 {r['min_score']:.2f} 이상)")
    cls = [f"분류 AI가 본 이 장의 종양 확률 {f['cls_prob']:.2f} (참고)"] if f.get("cls_prob") is not None else []
    if shape_bad:
        if box_hot:
            return UNSURE, shape_bad + [box_txt + " → AI가 종양 경계를 못 잡음. 고섭취 부위를 감싸게 박스를 다시 그려 주세요"] + cls
        return NO, shape_bad + [box_txt + f" (종양 기준 {r['pet_yes']:.1f}배 미만) → 박스 안에 뚜렷한 고섭취 없음"] + cls
    hu_ok = f["hu_mean"] is not None and r["hu_min"] <= f["hu_mean"] <= r["hu_max"]
    pr = f["pet_hot_ratio"]
    why = [f"AI가 잡은 영역의 뜨거운 부분(상위 10%) PET 섭취가 주변 정상 조직(근육)의 {pr:.1f}배, 평균은 {f['pet_ratio']:.1f}배 "
           f"(종양 기준 {r['pet_yes']:.1f}배 이상, 정상 기준 {r['pet_no']:.1f}배 미만)",
           f"CT 평균 {f['hu_mean']:.0f} HU " + ("(연부조직 음영)" if hu_ok else
                                               f"(연부조직 범위 {r['hu_min']:.0f}~{r['hu_max']:.0f} HU 밖)")] + cls
    if pr >= r["pet_yes"] and hu_ok:
        return YES, why
    if pr >= r["pet_yes"]:
        return UNSURE, why + ["섭취는 높지만 연부조직 음영이 아님 (뼈·공기·지방을 잡았을 가능성) → 판정 보류"]
    if pr < r["pet_no"]:
        if box_hot:
            return UNSURE, why + [box_txt + " → AI가 고섭취 부위를 비켜 잡음. 박스를 다시 그려 주세요"]
        return NO, why + [box_txt]
    return UNSURE, why + ["종양과 정상의 중간 값이라 판정을 보류함"]


# ---------------------------------------------------------------
# 판독 소견 초안 (판독문 말투)
# ---------------------------------------------------------------
def _where(f: dict) -> str:
    """좌우만 쓴다. 부위(region_of)는 실제 데이터에서 다리 사이 공기·검사대 때문에 자주 '흉부'로 틀려서 문장에 넣지 않는다
    (판독의가 부위를 직접 적음)."""
    side = f.get("side")
    return {"정중앙": "정중앙부"}.get(side, side) or "지정한 영역"


def finding_text(verdict: str, f: dict, slice_no: int) -> tuple[str, str]:
    """(소견 문장, 결론 문장). 불확실이면 둘 다 빈 문자열 (박스를 다시 그리게 함)."""
    if verdict == YES:
        find = (f"{_where(f)} 연부조직에 약 {f['long_cm']:.1f} × {f['short_cm']:.1f} cm 크기의 종괴가 관찰됨 "
                f"(슬라이스 {slice_no}, 단면적 약 {f['area_mm2'] / 100:.1f} cm², CT 평균 {f['hu_mean']:.0f} HU). "
                f"PET에서 주변 정상 근육 대비 섭취가 높은 부분이 약 {f['pet_hot_ratio']:.1f}배"
                f"(영역 평균 {f['pet_ratio']:.1f}배)로 섭취 증가를 보임.")
        conc = ("FDG 섭취가 증가한 연부조직 종괴로, 연부조직 육종 등 악성 종양의 가능성을 고려할 수 있음. "
                "조직검사 등 추가 확인 권고. (교육용 AI 초안, 진단 아님)")
        return find, conc
    if verdict == NO:
        pr = f.get("box_pet_ratio") if f.get("box_pet_ratio") is not None else f["pet_hot_ratio"]
        find = (f"{_where(f)}의 지정 영역(슬라이스 {slice_no})에서 주변보다 뚜렷한 섭취 증가를 보이는 종괴는 관찰되지 않음 "
                f"(지정 영역 최고 섭취가 주변의 약 {pr:.1f}배).")
        conc = "지정 영역 내 뚜렷한 종괴 소견 없음. 다른 장이나 영역 확인 필요. (교육용 AI 초안, 진단 아님)"
        return find, conc
    return "", ""


def judge_summary(verdict: str, f: dict) -> str:
    """판독문 [AI 판정] 줄에 붙는 한 줄 요약."""
    bits = [verdict]
    if f.get("pet_hot_ratio") is not None:
        bits.append(f"PET 주변 대비 {f['pet_hot_ratio']:.1f}배")
    if f.get("long_cm"):
        bits.append(f"{f['long_cm']:.1f}×{f['short_cm']:.1f} cm")
    if f.get("cls_prob") is not None:
        bits.append(f"분류 확률 {f['cls_prob']:.2f}")
    return ", ".join(bits) + f" (규칙 {JUDGE_VERSION})"


def judge_history_fields(verdict: str, f: dict) -> dict:
    """처리 이력(ai_seg) features에 같이 남길 값 (docs/firestore.md 2-4)."""
    return {"ai_judge": verdict, "judge_version": JUDGE_VERSION, "pet_ratio": f.get("pet_ratio"),
            "pet_hot_ratio": f.get("pet_hot_ratio"),
            "long_cm": f.get("long_cm"), "short_cm": f.get("short_cm"), "hu_mean": f.get("hu_mean"),
            "box_fill": f.get("box_fill"), "box_pet_ratio": f.get("box_pet_ratio")}


# ---------------------------------------------------------------
# 기준값 정하기·평가 (scripts/eval_judge.py에서 씀)
# ---------------------------------------------------------------
POS, NEG, MISS = "tumor", "normal", "miss"      # 표본 종류: 종양 감싼 박스 / 정상 장 박스 / 종양 장에서 종양 비켜 그린 박스
WANT = {POS: "종양 의심이어야 함", NEG: "종양 없음이어야 함", MISS: "종양 의심이 아니어야 함 (없음·불확실)"}


def is_correct(kind: str, verdict: str) -> bool:
    if kind == POS:
        return verdict == YES
    if kind == NEG:
        return verdict == NO
    return verdict != YES


def eval_table(samples: list[dict], rule: dict) -> dict:
    """samples: [{"kind": POS|NEG|MISS, "f": 특징값}] → 종류별 판정 개수, 정확도, 잘못된 '종양 의심' 비율, 불확실 비율."""
    table = {k: {YES: 0, NO: 0, UNSURE: 0} for k in (POS, NEG, MISS)}
    for s in samples:
        table[s["kind"]][judge(s["f"], rule)[0]] += 1
    n = sum(sum(v.values()) for v in table.values())
    ok = sum(table[k][v] for k in table for v in table[k] if is_correct(k, v))
    not_tumor = sum(sum(table[k].values()) for k in (NEG, MISS))
    false_yes = table[NEG][YES] + table[MISS][YES]
    pos = sum(table[POS].values())
    return {"table": table, "n": n, "accuracy": round(ok / n, 3) if n else None,
            "sensitivity": round(table[POS][YES] / pos, 3) if pos else None,
            "false_yes_rate": round(false_yes / not_tumor, 3) if not_tumor else None,
            "unsure_rate": round(sum(t[UNSURE] for t in table.values()) / n, 3) if n else None}


def tune_rule(samples: list[dict], base: dict | None = None) -> tuple[dict, dict]:
    """검증 표본으로 기준값을 고른다 (격자 탐색).
    점수 = 맞힌 수 − 2 × 잘못된 '종양 의심' 수 (정상을 종양이라 하는 쪽이 더 위험해서 두 배로 깎음).
    점수가 같으면 불확실이 적은 쪽, 그래도 같으면 기본값에 가까운 쪽."""
    base = dict(base or DEFAULT_RULE)
    best, best_key = None, None
    for pet_yes in np.arange(1.5, 8.01, 0.25):
        for pet_no in np.arange(1.1, min(pet_yes, 4.0) + 1e-9, 0.1):
            for min_area in (25.0, 50.0, 100.0, 200.0):
                for max_fill in (0.7, 0.8, 0.85, 0.9, 0.95):
                    r = dict(base, pet_yes=round(float(pet_yes), 2), pet_no=round(float(pet_no), 2),
                             min_area_mm2=min_area, max_box_fill=max_fill)
                    t = eval_table(samples, r)
                    ok = round(t["accuracy"] * t["n"])
                    fy = t["table"][NEG][YES] + t["table"][MISS][YES]
                    near = -(abs(r["pet_yes"] - base["pet_yes"]) + abs(r["pet_no"] - base["pet_no"]) +
                             abs(r["min_area_mm2"] - base["min_area_mm2"]) / 100 + abs(r["max_box_fill"] - base["max_box_fill"]))
                    key = (ok - 2 * fy, -t["unsure_rate"], near)     # 그래도 같으면 기본값에 가까운 쪽 (극단값 피하기)
                    if best_key is None or key > best_key:
                        best, best_key = (r, t), key
    return best
