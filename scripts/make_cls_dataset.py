"""
분류 AI 학습 데이터 만들기 — 환자마다 장별 입력 영상(CT+PET)과 정답(종양 있음/없음)
담당: 역할3
위치: scripts/make_cls_dataset.py

하는 일
  1) data/sts에서 CT·PET·RTstruct_CT가 모두 있는 환자를 찾는다
  2) 환자 단위로 학습(train)/검증(val)/시험(test)으로 나눈다 (seed 고정 → 언제 돌려도 같은 나눔)
  3) 환자마다 모든 장을 [CT, PET, CT] 224×224로 만들고, 정답(윤곽이 걸친 장 = 1)을 붙여
     <out>/<split>/<환자ID>.npz 로 저장한다 (X: 영상, y: 정답, k: 장 번호)
  4) <out>/meta.csv (환자별 장 수·종양 장 수·사용한 시리즈) 와 <out>/split.json 저장

사용법 (맥, 프로젝트 폴더에서)
    python scripts/make_cls_dataset.py --root data/sts --out data/cls_dataset
    python scripts/make_cls_dataset.py --root data/sts --out data/cls_dataset --limit 3   # 3명만 먼저 시험

이미 만든 환자 파일은 건너뛰므로 중간에 멈춰도 다시 실행하면 이어서 만든다.
결과 폴더(data/cls_dataset)는 .gitignore의 data/*에 걸려 GitHub에 올라가지 않는다.
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.ai_cls import cls_input, pet_volume_u8, slice_labels, split_patients, tumor_roi_name  # noqa: E402
from core.dicom_io import find_series, load_rtstruct, load_series                         # noqa: E402
from core.fusion import roi_names                                                          # noqa: E402


def pick_series(root):
    """환자별로 CT(장 수가 가장 많은 것) · PT · RTstruct_CT 시리즈를 고른다."""
    by_patient = defaultdict(lambda: {"CT": [], "PT": [], "RT": []})
    for s in find_series(root):
        if s.modality == "CT":
            by_patient[s.patient_id]["CT"].append(s)
        elif s.modality == "PT":
            by_patient[s.patient_id]["PT"].append(s)
        elif s.modality == "RTSTRUCT" and s.description == "RTstruct_CT":
            by_patient[s.patient_id]["RT"].append(s)
    chosen, skipped = {}, []
    for pid, d in sorted(by_patient.items()):
        if d["CT"] and d["PT"] and d["RT"]:
            chosen[pid] = (max(d["CT"], key=lambda s: s.n_files), max(d["PT"], key=lambda s: s.n_files), d["RT"][0])
        else:
            skipped.append(pid)
    return chosen, skipped


def build_patient(ct_s, pt_s, rt_s):
    ct = load_series(ct_s.files)
    pt = load_series(pt_s.files)
    rt = load_rtstruct(rt_s.files[0])
    roi = tumor_roi_name(roi_names(rt))
    if roi is None:
        raise ValueError("종양 윤곽(GTV)이 없습니다")
    y = slice_labels(rt, ct, roi)
    pet8 = pet_volume_u8(ct, pt)
    X = np.stack([cls_input(ct.volume[k], pet8[k]) for k in range(len(y))])
    return X, y, roi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/sts", help="DICOM 데이터 폴더")
    ap.add_argument("--out", default="data/cls_dataset", help="결과 폴더")
    ap.add_argument("--seed", type=int, default=0, help="환자 나누기 seed (바꾸면 나눔이 달라짐)")
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 이 수만큼만 만들기 (시험용, 0 = 전부)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[1/3] {args.root}에서 시리즈 찾는 중...")
    chosen, skipped = pick_series(args.root)
    print(f"  CT·PET·RTstruct_CT 모두 있음: {len(chosen)}명 / 빠져서 제외: {skipped or '없음'}")

    split = split_patients(chosen, seed=args.seed)
    (out / "split.json").write_text(json.dumps({"seed": args.seed, **split}, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(f"[2/3] 환자 나누기 (seed {args.seed}): 학습 {len(split['train'])}명 · 검증 {len(split['val'])}명 · "
          f"시험 {len(split['test'])}명 → {out / 'split.json'}")

    which = {pid: name for name, ids in split.items() for pid in ids}
    todo = sorted(chosen)[:args.limit] if args.limit else sorted(chosen)
    meta_path = out / "meta.csv"
    rows = {}
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            rows = {r["patient_id"]: r for r in csv.DictReader(f)}

    print(f"[3/3] 환자별 영상·정답 만들기 ({len(todo)}명, 한 명에 수십 초 정도)")
    t_all = time.time()
    for i, pid in enumerate(todo, 1):
        dest = out / which[pid] / f"{pid}.npz"
        if dest.exists() and pid in rows:
            print(f"  ({i}/{len(todo)}) {pid}: 이미 있음, 건너뜀")
            continue
        ct_s, pt_s, rt_s = chosen[pid]
        t0 = time.time()
        try:
            X, y, roi = build_patient(ct_s, pt_s, rt_s)
        except Exception as e:                       # 한 명이 실패해도 나머지는 계속
            print(f"  ({i}/{len(todo)}) {pid}: 실패 → 제외 ({e})")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, X=X, y=y, k=np.arange(len(y)))
        rows[pid] = {"patient_id": pid, "split": which[pid], "n_slices": len(y), "n_tumor": int(y.sum()),
                     "roi": roi, "ct_series_uid": ct_s.series_uid, "pet_series_uid": pt_s.series_uid,
                     "rt_series_uid": rt_s.series_uid}
        with open(meta_path, "w", newline="", encoding="utf-8") as f:   # 한 명 끝날 때마다 저장 (중간에 멈춰도 안전)
            w = csv.DictWriter(f, fieldnames=list(next(iter(rows.values())).keys()))
            w.writeheader()
            w.writerows(rows[p] for p in sorted(rows))
        print(f"  ({i}/{len(todo)}) {pid} [{which[pid]}]: {len(y)}장 중 종양 {int(y.sum())}장 · "
              f"{time.time() - t0:.0f}초")

    total = defaultdict(lambda: [0, 0, 0])
    for r in rows.values():
        t = total[r["split"]]
        t[0] += 1
        t[1] += int(r["n_slices"])
        t[2] += int(r["n_tumor"])
    print(f"\n완료 ({time.time() - t_all:.0f}초). 결과 폴더: {out}")
    for name in ("train", "val", "test"):
        p, n, tum = total[name]
        if p:
            print(f"  {name:5s}: 환자 {p}명 · {n}장 · 종양 있는 장 {tum}장 ({tum / max(n, 1) * 100:.1f}%)")


if __name__ == "__main__":
    main()
