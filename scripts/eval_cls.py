"""
분류 AI 최종 평가 — 시험 환자(학습·검증에 한 번도 안 쓴 환자)로 딱 한 번
담당: 역할3
위치: scripts/eval_cls.py

사용법 (ONNX 변환 후, 맥에서)
    python scripts/eval_cls.py
    → 서버와 같은 ONNX 모델(core.ai_cls.ClsOnnx)로 시험 환자 전체 장을 추론

기준값(threshold)은 검증 데이터에서 정한 값(weights/cls_mobilenetv3.json)을 그대로 쓴다.
시험 데이터를 보고 기준값을 다시 고르면 점수가 부풀려지므로 하지 않는다.

결과 (results/, Git 제외 — 보고서에 그림으로 첨부)
  eval_cls.json          : 전체 지표 (AUC, 민감도, 특이도, 정확도, 혼동행렬, 최고 확률 장 적중률, 기준 비교)
  eval_cls_patients.csv  : 환자별 지표
  eval_cls_curves.png    : 환자별 장 번호 vs 종양 확률 그래프 (회색 띠 = 실제 종양 장)
  eval_cls_cases.png     : 잘된 사례(맞힌 종양 장, 맞힌 정상 장)와 안된 사례(놓친 종양 장, 잘못 잡은 장)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.ai_cls import ClsOnnx, auc_score, confusion, top1_hit  # noqa: E402


def load_patients(folder: Path):
    files = sorted(folder.glob("*.npz"))
    if not files:
        raise SystemExit(f"{folder}에 환자 파일이 없습니다.")
    return [(f.stem, np.load(f)) for f in files]


def curves_png(per, path):
    """환자마다 한 줄: 확률(선), 기준값(빨간 가로선), 실제 종양 장(회색 띠).
    확률이 낮게 몰려 있어도 모양이 보이게 줄마다 세로축을 '그 환자 최고 확률'에 맞춘다 (오른쪽에 최고값 표시)."""
    h, w, pad = 110, 900, 8
    canvas = np.full((h * len(per) + pad, w, 3), 255, np.uint8)
    for i, (pid, y, p, t) in enumerate(per):
        y0 = i * h + pad
        n = len(p)
        xs = (np.arange(n) / max(n - 1, 1) * (w - 120) + 110).astype(int)
        for k in np.where(y == 1)[0]:
            cv2.line(canvas, (xs[k], y0 + 5), (xs[k], y0 + h - 15), (215, 215, 215), 3)
        top = max(float(p.max()), t * 1.2, 1e-6)
        p = p / top
        t = t / top
        cv2.putText(canvas, f"max {top:.3f}", (w - 95, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1,
                    cv2.LINE_AA)
        ty = int(y0 + h - 15 - t * (h - 20))
        cv2.line(canvas, (110, ty), (w - 10, ty), (60, 60, 230), 1)
        pts = np.stack([xs, (y0 + h - 15 - p * (h - 20)).astype(int)], 1)
        cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, (200, 90, 20), 2, cv2.LINE_AA)
        cv2.putText(canvas, pid, (5, y0 + h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def cases_png(groups, path, size=150):
    """4줄: 맞힌 종양 장 / 맞힌 정상 장 / 놓친 종양 장 / 잘못 잡은 정상 장 (각 최대 5장, 확률 표시)."""
    rows = []
    for title, items in groups:
        tiles = []
        for pid, k, prob, img in items[:5]:
            t = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (size, size))
            cv2.putText(t, f"{pid} {k + 1} p={prob:.3f}", (3, size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        tiles += [np.zeros((size, size, 3), np.uint8)] * (5 - len(tiles))
        label = np.full((size, 170, 3), 255, np.uint8)
        cv2.putText(label, title, (5, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.hstack([label] + tiles))
    cv2.imwrite(str(path), np.vstack(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cls_dataset")
    ap.add_argument("--onnx", default="weights/cls_mobilenetv3.onnx")
    ap.add_argument("--info", default="weights/cls_mobilenetv3.json")
    ap.add_argument("--split", default="test", help="평가할 그룹 (기본 test, 확인용으로 val도 가능)")
    args = ap.parse_args()

    info = json.loads(Path(args.info).read_text(encoding="utf-8"))
    t = float(info["threshold"])
    clf = ClsOnnx(args.onnx)
    patients = load_patients(Path(args.data) / args.split)
    print(f"{args.split} 환자 {len(patients)}명 · 기준값 {t:.4f} (검증에서 정한 값)")

    Y, P, per, rows = [], [], [], []
    groups = {"tp": [], "tn": [], "fn": [], "fp": []}
    for pid, d in patients:
        y, X = d["y"], d["X"]
        p = clf.predict(X)
        Y.append(y)
        P.append(p)
        per.append((pid, y, p, t))
        c = confusion(y, p, t)
        hit = top1_hit(y, p) if y.any() else None
        rows.append({"patient_id": pid, "slices": len(y), "tumor_slices": int(y.sum()),
                     "auc": round(auc_score(y, p), 4), **c, "top1_slice": int(np.argmax(p)) + 1,
                     "top1_prob": round(float(p.max()), 3), "top1_hit": hit})
        print(f"  {pid}: {len(y)}장(종양 {int(y.sum())}) AUC {rows[-1]['auc']} · 민감도 {c['sensitivity']} · "
              f"특이도 {c['specificity']} · 최고 확률 장 {rows[-1]['top1_slice']}번 → {'적중' if hit else '빗나감'}")
        pred = p >= t
        for key, sel, order in (("tp", y.astype(bool) & pred, -p), ("tn", ~y.astype(bool) & ~pred, p),
                                ("fn", y.astype(bool) & ~pred, p), ("fp", ~y.astype(bool) & pred, -p)):
            for k in np.where(sel)[0][np.argsort(order[sel])][:2]:
                groups[key].append((pid, int(k), float(p[k]), X[k]))

    Y, P = np.concatenate(Y), np.concatenate(P)
    c = confusion(Y, P, t)
    hits = [r["top1_hit"] for r in rows if r["top1_hit"] is not None]
    result = {"split": args.split, "patients": len(patients), "slices": int(len(Y)), "tumor_slices": int(Y.sum()),
              "threshold_from_val": t, "auc": round(auc_score(Y, P), 4), **c,
              "top1_hit_rate": round(float(np.mean(hits)), 3) if hits else None,
              "baseline_all_negative_accuracy": round(float(1 - Y.mean()), 3),
              "model": info.get("model"), "val_metrics": info.get("val_metrics")}

    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / f"eval_cls_{args.split}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / f"eval_cls_{args.split}_patients.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    curves_png(per, out / f"eval_cls_{args.split}_curves.png")
    # OpenCV 글자는 한글이 안 나와서 그림 안 제목은 영어 (TP 맞힌 종양 장, TN 맞힌 정상 장, FN 놓친 종양 장, FP 잘못 잡은 장)
    cases_png([("TP: tumor found", groups["tp"]), ("TN: normal OK", groups["tn"]),
               ("FN: tumor missed", groups["fn"]), ("FP: false alarm", groups["fp"])],
              out / f"eval_cls_{args.split}_cases.png")

    print(f"\n[전체 {args.split}] {len(Y)}장 · AUC {result['auc']} · 민감도 {c['sensitivity']} · 특이도 {c['specificity']} · "
          f"정확도 {c['accuracy']} (전부 '없음'이라고 했을 때 {result['baseline_all_negative_accuracy']})")
    print(f"  혼동행렬: 맞힌 종양 {c['tp']} · 놓친 종양 {c['fn']} · 잘못 잡은 정상 {c['fp']} · 맞힌 정상 {c['tn']}")
    print(f"  최고 확률 장 적중: {sum(hits)}/{len(hits)}명")
    print(f"  결과: results/eval_cls_{args.split}.json, _patients.csv, _curves.png, _cases.png")


if __name__ == "__main__":
    main()
