"""core.ai_judge — 종양 판정 규칙과 판독 소견 문장 (역할3)."""
import json

import numpy as np
import pytest

from core import ai_judge as aj

S = 128
YY, XX = np.mgrid[:S, :S]


def slice_with_tumor(cx=40, cy=64, r=10):
    """몸(타원) HU 40 / PET 1000, 종양(원) HU 50 / PET 5000, 몸 밖 HU -1000 / PET 0."""
    body = ((XX - 64) / 58) ** 2 + ((YY - 64) / 50) ** 2 < 1
    tum = (XX - cx) ** 2 + (YY - cy) ** 2 < r ** 2
    ct = np.where(body, 40.0, -1000.0).astype(np.float32)
    ct[tum] = 50
    pet = np.where(body, 1000.0, 0.0).astype(np.float32)
    pet[tum] = 5000
    return ct, pet, tum


def box_around(mask, pad=6):
    ys, xs = np.nonzero(mask)
    return (xs.min() - pad, ys.min() - pad, xs.max() - xs.min() + 1 + 2 * pad, ys.max() - ys.min() + 1 + 2 * pad)


RULE = dict(aj.DEFAULT_RULE)


def run(mask, box, ct, pet, score=0.9, cls=None):
    f = aj.judge_features(mask, score, box, ct, pet, (1.0, 1.0), cls_prob=cls)
    return f, aj.judge(f, RULE)


def test_tumor_mask_is_yes_and_text_has_size():
    ct, pet, tum = slice_with_tumor()
    f, (v, why) = run(tum, box_around(tum), ct, pet, cls=0.97)
    assert v == aj.YES
    assert f["pet_ratio"] == pytest.approx(5.0) and f["pet_hot_ratio"] == pytest.approx(5.0)
    assert 1.9 <= f["long_cm"] <= 2.2 and 1.9 <= f["short_cm"] <= 2.2      # 지름 20 px × 1 mm
    assert any("분류 AI" in w for w in why)
    find, conc = aj.finding_text(v, f, 28)
    assert "cm 크기의 종괴" in find and "슬라이스 28" in find and "약 5.0배" in find
    assert "연부조직 육종" in conc and "진단 아님" in conc


def test_cold_region_is_no():
    ct, pet, tum = slice_with_tumor()
    normal = (XX - 90) ** 2 + (YY - 64) ** 2 < 64
    f, (v, _) = run(normal, box_around(normal), ct, pet)
    assert v == aj.NO
    find, conc = aj.finding_text(v, f, 10)
    assert "관찰되지 않음" in find and "없음" in conc


def test_ai_missed_hot_spot_in_box_is_unsure():
    """박스는 종양을 감쌌는데 AI가 옆의 차가운 작은 곳을 잡은 경우 (배포 사이트에서 본 Dice 0 사례)."""
    ct, pet, tum = slice_with_tumor()
    box = box_around(tum, pad=12)
    vessel = np.zeros_like(tum)
    vessel[box[1] + 1:box[1] + 4, box[0] + 1:box[0] + 4] = True             # 9 mm², 박스 귀퉁이
    f, (v, why) = run(vessel, box, ct, pet)
    assert v == aj.UNSURE
    assert any("다시 그려" in w for w in why)
    assert aj.finding_text(v, f, 28) == ("", "")


def test_mask_off_hot_spot_with_good_shape_is_unsure():
    ct, pet, tum = slice_with_tumor(cx=40, r=8)
    box = (25, 40, 50, 50)                                                    # 종양 + 오른쪽 정상 조직
    cold = (XX - 62) ** 2 + (YY - 64) ** 2 < 64
    f, (v, why) = run(cold, box, ct, pet)
    assert f["box_pet_ratio"] >= RULE["pet_yes"]
    assert v == aj.UNSURE and any("비켜" in w for w in why)


def test_box_filled_and_cold_is_no():
    ct, pet, _ = slice_with_tumor()
    box = (80, 50, 20, 20)
    full = np.zeros((S, S), bool)
    full[50:70, 80:100] = True
    f, (v, why) = run(full, box, ct, pet)
    assert f["box_fill"] == 1.0
    assert v == aj.NO and any("채움" in w for w in why)


def test_no_pet_is_unsure():
    ct, _, tum = slice_with_tumor()
    f, (v, why) = run(tum, box_around(tum), ct, None)
    assert v == aj.UNSURE and "PET" in why[0]


def test_fat_density_is_not_yes():
    ct, pet, tum = slice_with_tumor()
    ct[tum] = -150                                                           # 지방 음영
    _, (v, _) = run(tum, box_around(tum), ct, pet)
    assert v != aj.YES


def test_side_follows_orientation():
    ct, pet, tum = slice_with_tumor(cx=30)                                   # 영상 왼쪽
    body = aj.body_mask(ct)
    assert aj.side_of(tum, body, [1, 0, 0, 0, 1, 0]) == "우측"              # 표준 축면: 영상 왼쪽 = 환자 오른쪽
    assert aj.side_of(tum, body, [-1, 0, 0, 0, 1, 0]) == "좌측"
    mid = (XX - 64) ** 2 + (YY - 64) ** 2 < 16
    assert aj.side_of(mid, body) == "정중앙"


def test_region_guess():
    legs = ((XX - 35) ** 2 + (YY - 64) ** 2 < 400) | ((XX - 93) ** 2 + (YY - 64) ** 2 < 400)
    ct = np.where(legs, 40.0, -1000.0)
    assert aj.region_of(ct, aj.body_mask(ct)) == "하지"
    chest = ((XX - 64) / 58) ** 2 + ((YY - 64) / 50) ** 2 < 1
    ct = np.where(chest, 40.0, -1000.0)
    lungs = (((XX - 40) / 15) ** 2 + ((YY - 60) / 25) ** 2 < 1) | (((XX - 88) / 15) ** 2 + ((YY - 60) / 25) ** 2 < 1)
    ct[lungs] = -800
    assert aj.region_of(ct, aj.body_mask(ct)) == "흉부"
    ct[lungs] = 40
    assert aj.region_of(ct, aj.body_mask(ct)) == "몸통"


def test_where_text_uses_side_and_region():
    ct, pet, tum = slice_with_tumor(cx=30)
    f = aj.judge_features(tum, 0.9, box_around(tum), ct, pet, (1, 1), orientation=[1, 0, 0, 0, 1, 0])
    find, _ = aj.finding_text(aj.YES, f, 5)
    assert find.startswith("우측 연부조직에")                          # 부위 추정은 문장에 넣지 않음


def test_size_mismatch_raises():
    ct, pet, tum = slice_with_tumor()
    with pytest.raises(aj.AiJudgeError):
        aj.judge_features(tum[:64], 0.9, (0, 0, 10, 10), ct, pet, (1, 1))


def test_load_rule_reads_json_and_fills_missing(tmp_path):
    p = tmp_path / "rule.json"
    p.write_text(json.dumps({"pet_yes": 3.1, "source": "검증 8명"}), encoding="utf-8")
    r = aj.load_rule(p)
    assert r["pet_yes"] == 3.1 and r["source"] == "검증 8명"
    assert r["pet_no"] == aj.DEFAULT_RULE["pet_no"]
    assert aj.load_rule(tmp_path / "없음.json")["pet_yes"] == aj.DEFAULT_RULE["pet_yes"]


def test_summary_and_history_fields():
    ct, pet, tum = slice_with_tumor()
    f, (v, _) = run(tum, box_around(tum), ct, pet, cls=0.9)
    s = aj.judge_summary(v, f)
    assert s.startswith("종양 의심") and "배" in s and aj.JUDGE_VERSION in s
    h = aj.judge_history_fields(v, f)
    assert h["ai_judge"] == aj.YES and h["judge_version"] == aj.JUDGE_VERSION and h["pet_ratio"] == f["pet_ratio"]


def _f(pet, area=300.0, fill=0.5, score=0.9, hu=40.0, box_pet=None):
    return {"area_mm2": area, "box_fill": fill, "score": score, "hu_mean": hu, "pet_ratio": pet, "pet_hot_ratio": pet,
            "pet_max_ratio": pet, "box_pet_ratio": pet if box_pet is None else box_pet,
            "long_cm": 2.0, "short_cm": 1.5, "side": None, "region": None, "cls_prob": None}


def test_eval_table_counts_and_rates():
    samples = [{"kind": aj.POS, "f": _f(4.0)}, {"kind": aj.POS, "f": _f(1.6)},
               {"kind": aj.NEG, "f": _f(1.0)}, {"kind": aj.NEG, "f": _f(3.0)},
               {"kind": aj.MISS, "f": _f(1.0, area=10, box_pet=4.0)}]
    t = aj.eval_table(samples, RULE)
    assert t["table"][aj.POS] == {aj.YES: 1, aj.NO: 0, aj.UNSURE: 1}
    assert t["table"][aj.NEG][aj.YES] == 1 and t["table"][aj.MISS][aj.UNSURE] == 1
    assert t["accuracy"] == 0.6 and t["sensitivity"] == 0.5
    assert t["false_yes_rate"] == pytest.approx(1 / 3, abs=1e-3)


def test_tune_rule_separates_classes():
    samples = ([{"kind": aj.POS, "f": _f(p)} for p in (3.2, 3.5, 4.0, 5.0)] +
               [{"kind": aj.NEG, "f": _f(p)} for p in (0.9, 1.0, 1.2, 1.4)])
    rule, t = aj.tune_rule(samples)
    assert t["accuracy"] == 1.0
    assert 1.4 < rule["pet_yes"] <= 3.2 and rule["pet_no"] > 1.4


def test_necrotic_tumor_uses_hot_part():
    """가운데가 괴사된(차가운) 큰 종양: 평균은 낮아도 테두리가 뜨거우면 종양 의심."""
    ct, pet, tum = slice_with_tumor(r=20)
    core = (XX - 40) ** 2 + (YY - 64) ** 2 < 14 ** 2
    pet[core] = 1000                                                         # 가운데 절반 이상이 정상 수준
    rule = dict(RULE, pet_yes=4.0, pet_no=2.0)
    f = aj.judge_features(tum, 0.9, box_around(tum), ct, pet, (1.0, 1.0))
    assert f["pet_ratio"] < rule["pet_yes"] <= f["pet_hot_ratio"]           # 평균 3배, 뜨거운 부분 5배
    assert aj.judge(f, rule)[0] == aj.YES


def test_fat_does_not_lower_background():
    """몸 안쪽 대부분이 지방(섭취 거의 없음)이어도 기준은 근육(연부조직 HU)으로 잡는다."""
    ct, pet, tum = slice_with_tumor()
    fat = (((XX - 64) / 58) ** 2 + ((YY - 64) / 50) ** 2 < 1) & (XX > 70)
    ct[fat], pet[fat] = -100.5, 100                                         # 지방: HU -100 아래, PET 아주 낮음
    f, _ = run(tum, box_around(tum), ct, pet)
    assert f["pet_ratio"] == pytest.approx(5.0)                              # 근육 1000 기준 그대로


def test_slice_outside_pet_range_is_unsure():
    ct, pet, tum = slice_with_tumor()
    pet[:, :] = 0
    pet[tum] = 5000                                                          # PET이 거의 안 덮은 장 (촬영 범위 끝)
    f, (v, why) = run(tum, box_around(tum), ct, pet)
    assert f["pet_hot_ratio"] is None and v == aj.UNSURE and "촬영 범위" in why[0]
