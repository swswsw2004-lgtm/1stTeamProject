"""
비교 실험: 창(window)·전처리 필터에 따라 Otsu 종양 분할이 얼마나 달라지는지 (역할3, 보고서 03장 근거)

같은 CT 장, 같은 종양 ROI에서 여러 조합을 돌리고, RTSTRUCT 정답 종양 윤곽과 비교한다.
  - 창: 연부조직 L40/W400, 좁은 연부조직 L40/W150
  - 방법: Otsu 기본 / Otsu 개선(뼈 제외 + 어두운 쪽) / 필터(Median, Bilateral, CLAHE) 먼저 + Otsu 개선
  - 기준값: ROI 전체를 종양이라고 칠했을 때 (이것보다 Dice가 높아야 의미 있는 분할)

지표
  - Dice   : 정답과 겹친 정도 (1 = 완전히 같음)
  - 민감도 : 정답 종양 중 잡아낸 비율 (놓친 게 적을수록 높음)
  - 정밀도 : 잡아낸 것 중 진짜 종양 비율 (엉뚱한 걸 덜 잡을수록 높음)

사용법 (저장소 맨 위 폴더에서, 경로를 몰라도 됨)
  python scripts/compare_methods.py                        # STS_001, RTstruct_CT, 종양이 가장 큰 장
  python scripts/compare_methods.py --patient STS_001 --rt RTstruct_CT --data data/sts

결과
  - 터미널 표
  - results/compare_methods.csv (보고서 표용)
  - results/compare_methods.png (창 2개 × 방법별 결과 그림)
"""
import argparse
import csv
import sys
import warnings
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pydicom  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_otsu import bbox_roi, contour_mask, dice  # noqa: E402
from core.dicom_io import find_series  # noqa: E402
from core.processing import apply_bilateral, apply_clahe, apply_otsu, window_to_uint8  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path("results")

WINDOWS = {"W400": (40, 400), "W150": (40, 150)}

# (이름, 전처리 함수, Otsu 개선 옵션 사용 여부)
METHODS = [
    ("Otsu 기본", None, False),
    ("Otsu 개선", None, True),
    ("Median5 + 개선", lambda im: cv2.medianBlur(im, 5), True),
    ("Bilateral(9,50) + 개선", lambda im: apply_bilateral(im, d=9, sigma_color=50, sigma_space=50), True),
    ("Bilateral(15,100) + 개선", lambda im: apply_bilateral(im, d=15, sigma_color=100, sigma_space=100), True),
    ("CLAHE(2.0) + 개선", lambda im: apply_clahe(im, clip_limit=2.0, tile=8), True),
]


def metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Dice, 민감도(놓치지 않은 비율), 정밀도(맞게 잡은 비율)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int((pred & gt).sum())
    return {
        "dice": dice(pred, gt),
        "sensitivity": tp / gt.sum() if gt.sum() else 0.0,
        "precision": tp / pred.sum() if pred.sum() else 0.0,
    }


def roi_mask(shape, roi) -> np.ndarray:
    x, y, w, h = roi
    m = np.zeros(shape, bool)
    m[y:y + h, x:x + w] = True
    return m


def pick_largest_slice(ct_files, rt):
    """정답 종양 윤곽이 가장 큰 CT 장을 고른다 (헤더만 읽어서 빠르게)."""
    best, best_area = None, 0
    import contextlib
    import io
    for f in ct_files:
        ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
        with contextlib.redirect_stdout(io.StringIO()):   # contour_mask의 안내 출력 숨김
            area = int(contour_mask(ds, rt).sum())
        if area > best_area:
            best, best_area = f, area
    return best


def run(hu, ds, rt, roi=None):
    """한 장에 대해 모든 창 × 방법 조합을 돌린다. (결과 행 목록, 그림용 영상, 정답, ROI)"""
    gt = contour_mask(ds, rt)
    if not gt.any():
        raise SystemExit("이 CT 장에 정답 종양 윤곽이 없습니다.")
    roi = roi or bbox_roi(gt, gt.shape)
    px_mm2 = float(ds.PixelSpacing[0]) * float(ds.PixelSpacing[1])

    rows, images = [], {}
    base = metrics(roi_mask(gt.shape, roi), gt)
    rows.append({"window": "-", "method": "기준값: ROI 전체", "threshold": "-",
                 "area_px": int(roi[2] * roi[3]), "area_mm2": round(roi[2] * roi[3] * px_mm2, 1), **base})

    for wname, (level, width) in WINDOWS.items():
        img = window_to_uint8(hu, level=level, width=width)
        images[(wname, "원본")] = img
        for name, pre, improved in METHODS:
            src = pre(img) if pre else img
            out, feat = apply_otsu(src, roi=roi, ignore_bright=improved, invert=improved)
            m = metrics(out > 0, gt)
            rows.append({"window": wname, "method": name, "threshold": round(float(feat["threshold"])),
                         "area_px": int(feat["area_px"]), "area_mm2": round(feat["area_px"] * px_mm2, 1), **m})
            images[(wname, name)] = out
    for r in rows:
        r["dice_vs_base"] = round(r["dice"] - base["dice"], 3)
    return rows, images, gt, roi


def print_table(rows):
    print(f"\n{'창':<5} {'방법':<24} {'임계값':>5} {'면적(px)':>9} {'Dice':>6} {'민감도':>6} {'정밀도':>6} {'기준값 대비':>9}")
    print("-" * 82)
    for r in rows:
        print(f"{r['window']:<5} {r['method']:<24} {str(r['threshold']):>5} {r['area_px']:>9} "
              f"{r['dice']:>6.3f} {r['sensitivity']:>6.3f} {r['precision']:>6.3f} {r['dice_vs_base']:>+9.3f}")


def save(rows, images, gt, roi):
    OUT.mkdir(exist_ok=True)
    with open(OUT / "compare_methods.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

    x, y, w_, h_ = roi
    pad = 30
    crop = (slice(max(y - pad, 0), y + h_ + pad), slice(max(x - pad, 0), x + w_ + pad))
    cols = ["원본"] + [m[0] for m in METHODS]
    labels = ["Original", "Otsu basic", "Otsu improved", "Median5", "Bilateral(9,50)", "Bilateral(15,100)", "CLAHE"]
    dice_of = {(r["window"], r["method"]): r["dice"] for r in rows}
    fig, axes = plt.subplots(len(WINDOWS), len(cols), figsize=(3 * len(cols), 3.3 * len(WINDOWS)))
    for i, wname in enumerate(WINDOWS):
        for j, col in enumerate(cols):
            a = axes[i, j]
            a.imshow(images[(wname, col)][crop], cmap="gray", vmin=0, vmax=255)
            a.contour(gt[crop], levels=[0.5], colors="lime", linewidths=1)
            a.add_patch(plt.Rectangle((x - crop[1].start, y - crop[0].start), w_, h_,
                                      fill=False, edgecolor="red", linewidth=1))
            title = f"{wname} {labels[j]}"
            if col != "원본":
                title += f"\nDice={dice_of[(wname, col)]:.2f}"
            a.set_title(title, fontsize=9)
            a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "compare_methods.png", dpi=110)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/sts")
    ap.add_argument("--patient", default="STS_001")
    ap.add_argument("--rt", default="RTstruct_CT", help="정답 윤곽 RTSTRUCT 시리즈 이름 (재현 실험과 같은 RTstruct_CT 권장)")
    args = ap.parse_args()

    print(f"{args.data}에서 {args.patient} 찾는 중...")
    ss = [s for s in find_series(args.data) if s.patient_id == args.patient]
    cts = [s for s in ss if s.modality == "CT"]
    rts = [s for s in ss if s.description == args.rt]
    if not cts or not rts:
        names = ", ".join(s.description for s in ss if s.modality == "RTSTRUCT") or "없음"
        raise SystemExit(f"CT 또는 {args.rt}를 찾지 못했습니다. (있는 RTSTRUCT: {names})")
    rt = pydicom.dcmread(rts[0].files[0], force=True)

    ct_file = pick_largest_slice(cts[0].files, rt)
    ds = pydicom.dcmread(ct_file, force=True)
    hu = ds.pixel_array * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
    print(f"CT 장: {Path(ct_file).name} (z={float(ds.ImagePositionPatient[2]):.1f} mm), 정답 윤곽: {args.rt}")

    print("[정답 윤곽]")
    rows, images, gt, roi = run(hu, ds, rt)
    px_mm2 = float(ds.PixelSpacing[0]) * float(ds.PixelSpacing[1])
    print(f"  정답 종양 면적: {gt.sum()} px ({gt.sum() * px_mm2:.0f} mm²), ROI={roi}")
    print_table(rows)
    save(rows, images, gt, roi)
    print(f"\n저장: {OUT / 'compare_methods.csv'}, {OUT / 'compare_methods.png'}")
    print("읽는 법: '기준값 대비'가 +이면 ROI를 통째로 칠한 것보다 나은 분할, 0 근처나 -면 사실상 분할 실패")


if __name__ == "__main__":
    main()
