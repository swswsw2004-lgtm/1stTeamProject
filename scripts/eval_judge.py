"""
AI 종양 판정 규칙 검증 — 검증 환자로 기준값을 정하고, 시험 환자로 정확도를 잰다
담당: 역할3
위치: scripts/eval_judge.py

하는 일
  1) 분류 AI와 같은 환자 나눔(seed 0)을 쓴다. 검증(val) 환자로 기준값을 정하고, 시험(test) 환자로 딱 한 번 평가한다.
  2) 환자마다 표본 박스를 만든다 (정답 윤곽 RTstruct_CT를 이용)
       tumor  : 종양이 있는 장에서 종양을 감싼 박스 (사람이 종양 둘레에 박스를 그린 상황) → '종양 의심'이 나와야 정답
                (윤곽 면적이 최대 면적의 절반 이상인 '몸통' 장만. 위아래 끝 장은 종양이 너무 작아 제외)
       miss   : 같은 장에서 종양을 비켜 옆에 그린 박스 (배포 사이트에서 본 Dice 0 상황) → '종양 의심'이 아니면 정답
       normal : 종양에서 멀리 떨어진 장의 몸 안쪽 아무 곳에 그린 박스 → '종양 없음'이 나와야 정답
  3) 판독 뷰어와 똑같이 MobileSAM(CT+PET 입력)으로 분할하고, core.ai_judge로 특징값을 계산한다.
  4) 검증 표본으로 기준값을 격자 탐색으로 고르고(core.ai_judge.tune_rule), 그 기준값을 시험 표본에 그대로 적용한다.

사용법 (맥, 프로젝트 폴더에서 · weights/에 MobileSAM ONNX 두 개 필요)
    python scripts/eval_judge.py                     # 검증 + 시험, 결과만 저장
    python scripts/eval_judge.py --write-rule        # 정한 기준값을 core/judge_rule.json에 저장 (Git에 올림 → 서버도 같은 기준)
    python scripts/eval_judge.py --limit 2           # 나눔별 2명만 시험 실행

결과 (results/, Git 제외 — 보고서에 그림·표로 첨부)
  eval_judge.json          : 정한 기준값, 검증·시험 표(종류 × 판정), 정확도, 민감도, 잘못된 '종양 의심' 비율, 불확실 비율
  eval_judge_samples.csv   : 표본마다 특징값과 판정
  eval_judge_pet.png       : 표본 종류별 PET 섭취 비율 분포 + 기준선 (규칙이 왜 이 값인지 보여 주는 그림)
  eval_judge_cases.png     : 시험 표본 중 맞힌 사례와 틀린 사례 (그림 안 글자는 영어)
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import ai_judge as aj                                                             # noqa: E402
from core.ai_cls import slice_labels, split_patients, tumor_roi_name                       # noqa: E402
from core.ai_seg import SamOnnx, make_input, pet_to_uint8                                  # noqa: E402
from core.dicom_io import load_rtstruct, load_series                                       # noqa: E402
from core.fusion import pet_on_ct_slice, roi_names                                         # noqa: E402
from core.processing import window_to_uint8                                                # noqa: E402
from core.tumor import mask_on_slice, overlap                                              # noqa: E402
from scripts.make_cls_dataset import pick_series                                           # noqa: E402

CORE_FRAC = 0.5          # 종양 장 중 윤곽 면적이 최대 면적의 이 비율 이상인 장만 표본으로 (끝부분 장 제외)
KIND_EN = {aj.POS: "tumor box", aj.NEG: "normal slice", aj.MISS: "box beside tumor"}
VERDICT_EN = {aj.YES: "TUMOR", aj.NO: "NO TUMOR", aj.UNSURE: "UNSURE"}


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def pad_box(box, shape, frac=0.2, min_pad=6):
    x, y, w, h = box
    px, py = max(int(w * frac), min_pad), max(int(h * frac), min_pad)
    x0, y0 = max(x - px, 0), max(y - py, 0)
    x1, y1 = min(x + w + px, shape[1]), min(y + h + py, shape[0])
    return x0, y0, x1 - x0, y1 - y0


def miss_box(truth, box, body, rng):
    """종양과 거의 안 겹치게(박스 안 종양 10% 미만) 옆으로 옮긴 같은 크기 박스. 몸 안쪽이어야 함. 못 찾으면 None."""
    x, y, w, h = box
    H, W = truth.shape
    for _ in range(60):
        dx, dy = rng.choice([-1, 1]) * rng.uniform(0.8, 1.6) * w, rng.uniform(-0.5, 0.5) * h
        nx, ny = int(x + dx), int(y + dy)
        if nx < 0 or ny < 0 or nx + w > W or ny + h > H:
            continue
        inbox = np.zeros_like(truth)
        inbox[ny:ny + h, nx:nx + w] = True
        if (inbox & truth).sum() < 0.1 * truth.sum() and (inbox & body).mean() > 0.6 * inbox.mean():
            return nx, ny, w, h
    return None


def normal_box(body, size, rng):
    w, h = size
    H, W = body.shape
    ys, xs = np.nonzero(body)
    for _ in range(60):
        i = rng.integers(len(xs))
        nx, ny = int(xs[i] - w // 2), int(ys[i] - h // 2)
        if nx < 0 or ny < 0 or nx + w > W or ny + h > H:
            continue
        if body[ny:ny + h, nx:nx + w].mean() > 0.6:
            return nx, ny, w, h
    return None


def patient_samples(pid, ct_s, pt_s, rt_s, sam, per, rng):
    ct, pt, rt = load_series(ct_s.files), load_series(pt_s.files), load_rtstruct(rt_s.files[0])
    roi = tumor_roi_name(roi_names(rt))
    if roi is None:
        raise ValueError("종양 윤곽(GTV)이 없습니다")
    y = slice_labels(rt, ct, roi)
    tum = np.flatnonzero(y)
    if not len(tum):
        raise ValueError("종양 장이 없습니다")
    far = [k for k in range(len(y)) if np.min(np.abs(tum - k)) >= 10]
    # 종양의 '몸통' 장만 뽑는다 (윤곽 면적이 가장 큰 장의 절반 이상). 위아래 끝 장은 종양이 손톱만 해서
    # 사람이 박스를 그리는 상황과 다르고, PET도 부분 용적 효과로 흐려진다 → 판정 대상에서 뺌 (보고서 한계에 적기)
    areas = {int(k): int(m.sum()) for k in tum if (m := mask_on_slice(rt, roi, ct, int(k))) is not None}
    top = max(areas.values()) if areas else 0
    core = np.array([k for k, a in sorted(areas.items()) if a >= CORE_FRAC * top]) if top else tum
    picks_t = core[np.linspace(0, len(core) - 1, min(per, len(core))).round().astype(int)]
    picks_n = [far[i] for i in np.linspace(0, len(far) - 1, min(per, len(far))).round().astype(int)] if far else []
    px = ct.pixel_spacing
    out, cache = [], {}

    def run(k, box, kind, truth):
        if k not in cache:
            hu = ct.volume[k]
            body = hu > aj.BODY_HU
            pet = pet_on_ct_slice(ct, pt, k)[0]
            inp = make_input("CT+PET", window_to_uint8(hu, level=40, width=400), pet_to_uint8(pet, body))
            cache[k] = (hu, pet, sam.embed(inp))
        hu, pet, (emb, s, shape) = cache[k]
        mask, score = sam.segment_embedded(emb, s, shape, box)
        f = aj.judge_features(mask, score, box, hu, pet, px, orientation=ct.orientation)
        rec = {"patient": pid, "slice": int(k) + 1, "kind": kind, "box": box, "f": f, "mask": mask,
               "dice": overlap(mask, truth)["dice"] if truth is not None and truth.any() else None}
        out.append(rec)

    sizes = []
    for k in picks_t:
        truth = mask_on_slice(rt, roi, ct, int(k))
        if truth is None or not truth.any():
            continue
        box = pad_box(bbox(truth), truth.shape)
        sizes.append(box[2:])
        run(int(k), box, aj.POS, truth)
        mb = miss_box(truth, box, ct.volume[k] > aj.BODY_HU, rng)
        if mb:
            run(int(k), mb, aj.MISS, truth)
    for i, k in enumerate(picks_n):
        size = sizes[i % len(sizes)] if sizes else (60, 60)
        nb = normal_box(ct.volume[k] > aj.BODY_HU, size, rng)
        if nb:
            run(int(k), nb, aj.NEG, None)
    return out, (ct, pt, cache)


def pet_png(val, test, rule, path):
    """종류별 PET 섭취 비율(로그 축) 점 그림 + 종양/정상 기준선."""
    W, H, L, B = 900, 420, 70, 50
    img = np.full((H, W, 3), 255, np.uint8)
    groups = [(aj.POS, (40, 40, 220)), (aj.MISS, (0, 150, 230)), (aj.NEG, (60, 160, 60))]
    allv = [s["f"]["pet_hot_ratio"] for s in val + test if s["f"]["pet_hot_ratio"]]
    lo, hi = np.log(min(allv + [0.5])), np.log(max(allv + [rule["pet_yes"] * 2]))
    ypos = lambda v: int(H - B - (np.log(max(v, 1e-3)) - lo) / (hi - lo) * (H - B - 30))
    for v, color, name in ((rule["pet_yes"], (0, 0, 200), f"tumor >= {rule['pet_yes']:.2f}x"),
                           (rule["pet_no"], (0, 140, 0), f"normal < {rule['pet_no']:.2f}x")):
        cv2.line(img, (L, ypos(v)), (W - 20, ypos(v)), color, 1, cv2.LINE_AA)
        cv2.putText(img, name, (W - 190, ypos(v) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    for v in (0.5, 1, 2, 5, 10, 20, 50):
        if lo <= np.log(v) <= hi:
            cv2.putText(img, f"{v:g}x", (L - 40, ypos(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
            cv2.line(img, (L - 4, ypos(v)), (L, ypos(v)), (120, 120, 120), 1)
    rng = np.random.default_rng(1)
    for gi, (kind, color) in enumerate(groups):
        for si, (data, tag) in enumerate(((val, "val"), (test, "test"))):
            cx = L + 60 + gi * 260 + si * 110
            cv2.putText(img, tag, (cx - 12, H - B + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
            for s in data:
                if s["kind"] == kind and s["f"]["pet_hot_ratio"]:
                    cv2.circle(img, (int(cx + rng.uniform(-25, 25)), ypos(s["f"]["pet_hot_ratio"])), 3, color, -1, cv2.LINE_AA)
        cv2.putText(img, KIND_EN[kind], (L + 40 + gi * 260, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.putText(img, "PET uptake (top 10% in AI mask) / muscle background (log scale)", (L, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (30, 30, 30), 1, cv2.LINE_AA)
    cv2.line(img, (L, 30), (L, H - B), (120, 120, 120), 1)
    cv2.imwrite(str(path), img)


def cases_png(recs, rule, path, n=8):
    """시험 표본에서 종류별로 맞힌 것·틀린 것을 골고루 골라 그림 (CT 위 PET, 노란 박스, 하늘색 AI 마스크)."""
    good = [r for r in recs if aj.is_correct(r["kind"], aj.judge(r["f"], rule)[0])]
    bad = [r for r in recs if r not in good]
    pick = (bad[:n // 2] + good)[:n] if bad else good[:n]
    tiles = []
    for r in pick:
        ct, pt, cache = r["vol"]
        hu, pet, _ = cache[r["slice"] - 1]
        g = cv2.cvtColor(window_to_uint8(hu, level=40, width=400), cv2.COLOR_GRAY2BGR)
        p8 = pet_to_uint8(pet, hu > aj.BODY_HU)
        heat = cv2.applyColorMap(p8, cv2.COLORMAP_HOT)
        img = np.where((p8 > 60)[..., None], cv2.addWeighted(g, 0.5, heat, 0.5, 0), g)
        x, y, w, h = r["box"]
        cs, _ = cv2.findContours(r["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (250, 206, 135), 1)
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), (0, 230, 255), 1)
        cx, cy = x + w // 2, y + h // 2
        half = max(w, h)
        x0, y0 = max(cx - half, 0), max(cy - half, 0)
        crop = cv2.resize(img[y0:cy + half, x0:cx + half], (220, 220), interpolation=cv2.INTER_NEAREST)
        v = aj.judge(r["f"], rule)[0]
        ok = aj.is_correct(r["kind"], v)
        bar = np.full((52, 220, 3), 255, np.uint8)
        cv2.putText(bar, f"{r['patient']} #{r['slice']} {KIND_EN[r['kind']]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (30, 30, 30), 1, cv2.LINE_AA)
        pr = r["f"]["pet_hot_ratio"]
        cv2.putText(bar, f"AI: {VERDICT_EN[v]}  PET x{pr if pr else 0:.1f}", (4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 140, 0) if ok else (0, 0, 220), 1, cv2.LINE_AA)
        cv2.putText(bar, "correct" if ok else "WRONG", (4, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 140, 0) if ok else (0, 0, 220), 1, cv2.LINE_AA)
        tiles.append(np.vstack([crop, bar]))
    if not tiles:
        return
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(path), np.vstack(rows))


def table_text(t):
    lines = [f"  {'':18s} {'종양 의심':>6s} {'종양 없음':>6s} {'불확실':>6s}"]
    for k in (aj.POS, aj.MISS, aj.NEG):
        row = t["table"][k]
        lines.append(f"  {KIND_EN[k]:18s} {row[aj.YES]:>8d} {row[aj.NO]:>8d} {row[aj.UNSURE]:>7d}   ({aj.WANT[k]})")
    lines.append(f"  정확도 {t['accuracy']} · 종양 박스 민감도 {t['sensitivity']} · "
                 f"잘못된 '종양 의심' 비율 {t['false_yes_rate']} · 불확실 비율 {t['unsure_rate']} · 표본 {t['n']}개")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/sts", help="DICOM 데이터 폴더")
    ap.add_argument("--out", default="results", help="결과 폴더")
    ap.add_argument("--seed", type=int, default=0, help="환자 나누기 seed (분류 AI와 같게 0)")
    ap.add_argument("--per", type=int, default=4, help="환자마다 종양 장·정상 장을 몇 장씩 뽑을지")
    ap.add_argument("--limit", type=int, default=0, help="나눔마다 이 수만큼만 (시험 실행용, 0 = 전부)")
    ap.add_argument("--write-rule", action="store_true", help="정한 기준값을 core/judge_rule.json에 저장")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print(f"[1/4] {args.root}에서 시리즈 찾는 중...")
    chosen, _ = pick_series(args.root)
    split = split_patients(chosen, seed=args.seed)
    print(f"  환자 나누기 (seed {args.seed}): 검증 {len(split['val'])}명 {split['val']} · 시험 {len(split['test'])}명 {split['test']}")
    sam = SamOnnx()

    data = {}
    for step, name in ((2, "val"), (3, "test")):
        ids = split[name][:args.limit] if args.limit else split[name]
        print(f"[{step}/4] {name} 환자 {len(ids)}명 표본 만들기 + MobileSAM 분할 (한 명에 수십 초)")
        recs = []
        for i, pid in enumerate(ids, 1):
            t0 = time.time()
            try:
                r, vol = patient_samples(pid, *chosen[pid], sam, args.per, rng)
            except Exception as e:                       # 한 명이 실패해도 나머지는 계속
                print(f"  ({i}/{len(ids)}) {pid}: 실패 → 제외 ({e})")
                continue
            for x in r:
                x["vol"] = vol if name == "test" else None   # 그림용 (시험만 들고 있음)
            recs += r
            cnt = {k: sum(1 for x in r if x["kind"] == k) for k in (aj.POS, aj.MISS, aj.NEG)}
            print(f"  ({i}/{len(ids)}) {pid}: 종양 박스 {cnt[aj.POS]} · 비켜 그린 박스 {cnt[aj.MISS]} · "
                  f"정상 장 박스 {cnt[aj.NEG]} · {time.time() - t0:.0f}초")
        data[name] = recs
    if not data["val"] or not data["test"]:
        raise SystemExit("검증이나 시험 표본이 없습니다. 데이터 폴더와 split을 확인하세요.")

    print("[4/4] 검증 표본으로 기준값 고르기 → 시험 표본에 그대로 적용")
    rule, t_val = aj.tune_rule(data["val"])
    t_test = aj.eval_table(data["test"], rule)
    t_default = aj.eval_table(data["test"], aj.DEFAULT_RULE)
    keys = ("min_area_mm2", "max_box_fill", "min_score", "pet_yes", "pet_no", "hu_min", "hu_max")
    print("  고른 기준값: " + ", ".join(f"{k}={rule[k]}" for k in keys))
    print("\n[검증 (기준값을 고른 데이터)]\n" + table_text(t_val))
    print("\n[시험 (처음 보는 환자, 최종 성적)]\n" + table_text(t_test))
    print(f"\n  (참고) 기본값을 그대로 썼을 때 시험 정확도 {t_default['accuracy']}")

    n_val, n_test = len({s["patient"] for s in data["val"]}), len({s["patient"] for s in data["test"]})
    rule_out = {k: rule[k] for k in keys}
    rule_out["source"] = (f"scripts/eval_judge.py · 검증 {n_val}명으로 정함 · 시험 {n_test}명 정확도 {t_test['accuracy']} "
                          f"(잘못된 종양 의심 {t_test['false_yes_rate']}) · {time.strftime('%Y-%m-%d')}")
    summary = {"rule": rule_out, "judge_version": aj.JUDGE_VERSION, "val": t_val, "test": t_test,
               "test_with_default_rule": t_default, "patients": {"val": n_val, "test": n_test}, "per": args.per}
    (out / "eval_judge.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "eval_judge_samples.csv", "w", newline="", encoding="utf-8") as fh:
        fields = ["split", "patient", "slice", "kind", "verdict", "correct", "dice", "box"] + list(data["val"][0]["f"])
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for name in ("val", "test"):
            for s in data[name]:
                v = aj.judge(s["f"], rule)[0]
                w.writerow({"split": name, "patient": s["patient"], "slice": s["slice"], "kind": s["kind"], "verdict": v,
                            "correct": aj.is_correct(s["kind"], v), "dice": s["dice"], "box": s["box"], **s["f"]})
    pet_png(data["val"], data["test"], rule, out / "eval_judge_pet.png")
    cases_png(data["test"], rule, out / "eval_judge_cases.png")
    print(f"\n결과 저장: {out}/eval_judge.json, eval_judge_samples.csv, eval_judge_pet.png, eval_judge_cases.png")
    if args.write_rule:
        aj.RULE_FILE.write_text(json.dumps(rule_out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"기준값 저장: {aj.RULE_FILE} (이 파일을 커밋하면 서버도 같은 기준으로 판정)")


if __name__ == "__main__":
    main()
