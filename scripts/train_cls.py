"""
분류 AI 학습 — MobileNetV3-Small 전이학습 (이 장에 종양이 있나 없나)
담당: 역할3
위치: scripts/train_cls.py   ※ 맥에서만 실행 (PyTorch 필요). 서버에는 PyTorch를 설치하지 않는다.

준비
    pip install torch torchvision        # 맥 가상환경에만. requirements.txt에는 넣지 않는다
    python scripts/make_cls_dataset.py   # 먼저 data/cls_dataset 만들기

사용법
    python scripts/train_cls.py                       # 기본: 10번 반복(epoch)
    python scripts/train_cls.py --epochs 3            # 빠르게 시험
    python scripts/train_cls.py --no-pretrained       # 사전학습 가중치 없이 (비교 실험용)

하는 일
  1) data/cls_dataset/train, val 의 환자 파일을 읽는다 (test는 내일 최종 평가 때만 쓴다)
  2) 종양 있는 장과 없는 장을 1:1로 뽑아 학습 (없는 장이 훨씬 많아서 그냥 하면 '전부 없음'만 외우게 됨)
  3) 매 반복마다 검증 환자 전체 장으로 AUC·민감도·특이도·'최고 확률 장 적중률'을 계산
  4) 검증 AUC가 가장 좋았던 모델을 weights/cls_mobilenetv3.pt 로 저장,
     정보(기준값·지표·나눈 환자·설정)는 weights/cls_mobilenetv3.json, 반복별 기록은 results/train_cls_log.csv
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.ai_cls import MEAN, STD, auc_score, best_threshold, confusion, top1_hit  # noqa: E402


def load_split(folder: Path):
    """폴더 안의 환자 파일을 모두 읽어 (영상, 정답, 환자 번호 배열, 환자 ID 목록)."""
    files = sorted(folder.glob("*.npz"))
    if not files:
        raise SystemExit(f"{folder}에 환자 파일이 없습니다. scripts/make_cls_dataset.py를 먼저 실행해 주세요.")
    X, y, who, ids = [], [], [], []
    for i, f in enumerate(files):
        d = np.load(f)
        X.append(d["X"])
        y.append(d["y"])
        who.append(np.full(len(d["y"]), i))
        ids.append(f.stem)
    return np.concatenate(X), np.concatenate(y).astype(np.float32), np.concatenate(who), ids


class SliceSet(Dataset):
    def __init__(self, X, y, train: bool):
        self.X, self.y, self.train = X, y, train
        self.mean = torch.tensor(MEAN).view(3, 1, 1)
        self.std = torch.tensor(STD).view(3, 1, 1)
        if train:
            from torchvision.transforms import v2
            # 데이터 늘리기: 좌우 뒤집기(왼쪽·오른쪽 다리 모두 나옴), 살짝 회전·이동·확대
            self.aug = v2.Compose([v2.RandomHorizontalFlip(),
                                   v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1))])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i]).permute(2, 0, 1)          # (3, H, W) uint8
        if self.train:
            x = self.aug(x)
        x = (x.float() / 255.0 - self.mean) / self.std            # core.ai_cls.normalize 와 같은 계산
        return x, torch.tensor(self.y[i])


def build_model(pretrained: bool) -> nn.Module:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)   # 1000가지 사물 → '종양 있음' 점수 1개
    return model


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for x, _ in loader:
        out.append(torch.sigmoid(model(x.to(device)).squeeze(1)).cpu().numpy())
    return np.concatenate(out)


def evaluate(y, p, who):
    t = best_threshold(y, p)
    c = confusion(y, p, t)
    hits = [top1_hit(y[who == i], p[who == i]) for i in np.unique(who) if y[who == i].any()]
    return {"auc": round(auc_score(y, p), 4), "threshold": round(t, 4), **c,
            "top1_hit_rate": round(float(np.mean(hits)), 3) if hits else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cls_dataset")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=150, help="반복(epoch) 한 번에 학습할 묶음(batch) 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out", default="weights/cls_mobilenetv3")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.data)

    Xtr, ytr, _, train_ids = load_split(data / "train")
    Xva, yva, wva, val_ids = load_split(data / "val")
    print(f"장치: {device} · 학습 환자 {len(train_ids)}명 {len(ytr)}장(종양 {int(ytr.sum())}) · "
          f"검증 환자 {len(val_ids)}명 {len(yva)}장(종양 {int(yva.sum())})")
    if ytr.sum() == 0:
        raise SystemExit("학습 데이터에 종양 있는 장이 하나도 없습니다.")

    # 종양 있는 장과 없는 장이 같은 확률로 뽑히게 (1:1)
    pos = ytr.sum()
    weights = np.where(ytr == 1, 0.5 / pos, 0.5 / (len(ytr) - pos))
    sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), args.steps * args.batch,
                                    replacement=True, generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(SliceSet(Xtr, ytr, True), batch_size=args.batch, sampler=sampler)
    val_loader = DataLoader(SliceSet(Xva, yva, False), batch_size=64)

    model = build_model(not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    log_path = Path("results/train_cls_log.csv")
    best_auc, best = -1.0, None
    log = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total = 0.0
        for x, yb in train_loader:
            x, yb = x.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x).squeeze(1), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
        sched.step()
        m = evaluate(yva, predict(model, val_loader, device), wva)
        row = {"epoch": ep, "train_loss": round(total / (args.steps * args.batch), 4), **m,
               "seconds": round(time.time() - t0)}
        log.append(row)
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(log)
        mark = ""
        if m["auc"] > best_auc:
            best_auc, best = m["auc"], row
            torch.save(model.state_dict(), f"{args.out}.pt")
            mark = "  ← 지금까지 가장 좋음, 저장"
        print(f"[{ep}/{args.epochs}] 손실 {row['train_loss']:.3f} · 검증 AUC {m['auc']:.3f} · "
              f"민감도 {m['sensitivity']} · 특이도 {m['specificity']} · 최고 확률 장 적중 {m['top1_hit_rate']} · "
              f"{row['seconds']}초{mark}")

    info = {"model": "mobilenet_v3_small", "pretrained": not args.no_pretrained, "input": "CT+PET [CT, PET, CT] 224",
            "best_epoch": best["epoch"], "val_metrics": best, "threshold": best["threshold"],
            "train_patients": train_ids, "val_patients": val_ids, "args": vars(args)}
    Path(f"{args.out}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n완료. 가장 좋은 반복 {best['epoch']}: 검증 AUC {best['auc']} · 기준값 {best['threshold']} · "
          f"민감도 {best['sensitivity']} · 특이도 {best['specificity']} · 최고 확률 장 적중 {best['top1_hit_rate']}")
    print(f"모델: {args.out}.pt · 정보: {args.out}.json · 기록: {log_path}")


if __name__ == "__main__":
    main()
