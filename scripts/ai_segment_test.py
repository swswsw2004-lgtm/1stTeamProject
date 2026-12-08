"""
AI 분할 시험: MobileSAM에 박스를 주고 종양 마스크를 추론해 RTSTRUCT 정답과 비교 (역할3)
위치: scripts/ai_segment_test.py

입력 영상을 바꿔 가며 비교한다 (같은 장, 같은 박스)
  ct400 : CT 연부조직 창 L40/W400
  ct150 : CT 좁은 창 L40/W150 (종양-근육 대비를 키움)
  pet   : CT 격자에 맞춘 PET (종양이 FDG를 많이 먹으면 밝게 보임)
  fused : RGB 3채널 = [CT, PET, CT] (CT 해부 구조 + PET 대사 정보를 같이 줌)

모델: MobileSAM (사전학습, 박스 프롬프트 분할) https://github.com/ChaoningZhang/MobileSAM
가중치: weights/mobile_sam.pt (약 40MB, Git에 올리지 않음)
  다운로드: https://github.com/ultralytics/assets/releases/download/v8.3.0/mobile_sam.pt

사용법 (저장소 맨 위 폴더에서)
  python scripts/ai_segment_test.py                       # 4가지 입력 전부 비교
  python scripts/ai_segment_test.py --inputs pet fused    # 고른 것만
  python scripts/ai_segment_test.py --margin 3            # 박스 여유(정답 둘레 + n px), 기본 10
  python scripts/ai_segment_test.py --multimask           # 후보 3개 중 모델 점수 1등 사용
결과: 터미널 표, results/ai_segment_test.png (입력별 한 줄: 입력 영상 / AI 결과)
"""
import argparse
import contextlib
import io
import resource
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.dicom_io import find_series, load_rtstruct, load_series  # noqa: E402
from core.fusion import contours_on_slice, pet_on_ct_slice  # noqa: E402
from core.processing import apply_otsu, window_to_uint8  # noqa: E402

WEIGHTS = ROOT / "weights" / "mobile_sam.pt"
NAMES = {"ct400": "CT W400", "ct150": "CT W150", "pet": "PET", "fused": "CT+PET"}


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 / 1024 if sys.platform == "darwin" else r / 1024


def metrics(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int((pred & gt).sum())
    s = pred.sum() + gt.sum()
    return {"dice": 2 * tp / s if s else 0.0,
            "sens": tp / gt.sum() if gt.sum() else 0.0,
            "prec": tp / pred.sum() if pred.sum() else 0.0}


def gt_mask(rt, roi, ct, i):
    _, rows, cols = ct.volume.shape
    m = np.zeros((rows, cols), np.uint8)
    polys = [np.round(p).astype(np.int32).reshape(-1, 1, 2) for p in contours_on_slice(rt, roi, ct, i) if len(p) >= 3]
    if polys:
        cv2.fillPoly(m, polys, 1)
    return m.astype(bool)


def pet_to_uint8(pet, body):
    """PET을 8비트로: 몸 안쪽 값의 99.5% 지점을 255로 (아주 밝은 몇 픽셀 때문에 전체가 어두워지지 않게)."""
    v = np.nan_to_num(pet, nan=0.0)
    top = np.percentile(v[body], 99.5) if body.any() else v.max()
    return np.clip(v / max(top, 1e-6) * 255, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sts")
    ap.add_argument("--patient", default="STS_001")
    ap.add_argument("--rt", default="RTstruct_CT")
    ap.add_argument("--roi", default="GTV_Mass")
    ap.add_argument("--inputs", nargs="+", default=list(NAMES), choices=list(NAMES))
    ap.add_argument("--margin", type=int, default=10, help="박스 = 정답 둘레 + margin 픽셀")
    ap.add_argument("--multimask", action="store_true", help="후보 3개를 받아 모델 점수가 가장 높은 것 사용")
    args = ap.parse_args()
    if not WEIGHTS.exists():
        raise SystemExit(f"가중치 파일이 없습니다: {WEIGHTS}\n"
                         "다운로드: https://github.com/ultralytics/assets/releases/download/v8.3.0/mobile_sam.pt")

    # 1) 데이터: CT, PET 볼륨과 정답 윤곽, 종양이 가장 큰 장
    print(f"{args.data}에서 {args.patient} 읽는 중 (CT, PET 전체를 읽어서 20~40초)...")
    ss = [s for s in find_series(args.data) if s.patient_id == args.patient]
    ct = load_series(next(s for s in ss if s.modality == "CT").files)
    pts = [s for s in ss if s.modality == "PT"]
    pt = load_series(pts[0].files) if pts else None
    rt = load_rtstruct(next(s for s in ss if s.description == args.rt).files[0])
    i = int(np.argmax([gt_mask(rt, args.roi, ct, k).sum() for k in range(ct.volume.shape[0])]))
    gt = gt_mask(rt, args.roi, ct, i)
    ys, xs = np.nonzero(gt)
    m = args.margin
    x, y = int(xs.min() - m), int(ys.min() - m)
    w, h = int(xs.max() - xs.min() + 1 + 2 * m), int(ys.max() - ys.min() + 1 + 2 * m)
    base = np.zeros_like(gt)
    base[y:y + h, x:x + w] = True
    print(f"CT 슬라이스 {i + 1}/{ct.volume.shape[0]}, 정답 {int(gt.sum())} px, "
          f"박스 (x={x}, y={y}, 너비={w}, 높이={h}) = {int(base.sum())} px")

    hu = ct.volume[i]
    ct400 = window_to_uint8(hu, level=40, width=400)
    ct150 = window_to_uint8(hu, level=40, width=150)
    images = {"ct400": cv2.cvtColor(ct400, cv2.COLOR_GRAY2RGB), "ct150": cv2.cvtColor(ct150, cv2.COLOR_GRAY2RGB)}
    if pt is not None:
        pet, _ = pet_on_ct_slice(ct, pt, i)
        pet8 = pet_to_uint8(pet, hu > -300)
        images["pet"] = cv2.cvtColor(pet8, cv2.COLOR_GRAY2RGB)
        images["fused"] = np.dstack([ct400, pet8, ct400])
        print(f"PET 평균: 종양 안 {np.nanmean(pet[gt]):.0f}, 박스 안 종양 밖 {np.nanmean(pet[base & ~gt]):.0f} "
              "(종양 안이 훨씬 크면 PET에서 종양이 잘 보인다는 뜻)")
    else:
        print("이 환자는 PET이 없어 CT 입력만 비교합니다.")
    inputs = [k for k in args.inputs if k in images]

    # 2) AI 모델
    import torch
    from mobile_sam import SamPredictor, sam_model_registry
    with contextlib.redirect_stderr(io.StringIO()):
        predictor = SamPredictor(sam_model_registry["vit_t"](checkpoint=str(WEIGHTS)).eval())
    box = np.array([x, y, x + w, y + h])

    otsu, _ = apply_otsu(ct400, roi=(x, y, w, h), ignore_bright=True, invert=True)
    rows = [("기준값: 박스 전체", base, None, None), ("Otsu 개선 (CT W400)", otsu > 0, None, None)]
    results = {}
    for k in inputs:
        t0 = time.perf_counter()
        with torch.no_grad():
            predictor.set_image(images[k])
            masks, scores, _ = predictor.predict(box=box, multimask_output=args.multimask)
        j = int(np.argmax(scores))
        results[k] = masks[j].astype(bool)
        rows.append((f"AI MobileSAM ({NAMES[k]})", results[k], float(scores[j]), time.perf_counter() - t0))

    print(f"\n{'방법':<26}{'면적(px)':>9}{'Dice':>7}{'민감도':>7}{'정밀도':>7}{'점수':>7}{'초':>6}")
    print("-" * 72)
    for name, mk, score, sec in rows:
        mt = metrics(mk, gt)
        print(f"{name:<26}{int(mk.sum()):>9}{mt['dice']:>7.3f}{mt['sens']:>7.3f}{mt['prec']:>7.3f}"
              f"{'' if score is None else f'{score:.3f}':>7}{'' if sec is None else f'{sec:.1f}':>6}")
    print(f"\n최대 메모리 약 {peak_mb():.0f} MB (PyTorch 포함, 서버는 ONNX라 더 작음)")
    print("읽는 법: AI 면적이 박스 넓이와 비슷하고 Dice가 기준값과 비슷하면 '박스를 통째로 칠한' 실패")

    # 3) 그림: 입력별 한 줄 [입력 영상 + 정답(초록)·박스(노랑) | AI 결과(빨강)]
    pad = 40
    sl = (slice(max(y - pad, 0), y + h + pad), slice(max(x - pad, 0), x + w + pad))
    cs, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    lines = []
    for k in inputs:
        left = cv2.cvtColor(images[k], cv2.COLOR_RGB2BGR)
        over = left.copy()
        over[results[k]] = (0, 0, 255)
        right = cv2.addWeighted(left, 0.55, over, 0.45, 0)
        for p in (left, right):
            cv2.drawContours(p, cs, -1, (0, 255, 0), 1)
            cv2.rectangle(p, (x, y), (x + w, y + h), (0, 255, 255), 1)
        row = np.hstack([cv2.resize(p[sl], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) for p in (left, right)])
        cv2.putText(row, NAMES[k], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        lines.append(row)
    out = ROOT / "results" / "ai_segment_test.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), np.vstack(lines))
    print(f"저장: {out}  (줄마다 왼쪽 입력 영상, 오른쪽 AI 결과 / 초록=정답, 노랑=박스, 빨강=AI)")


if __name__ == "__main__":
    main()
