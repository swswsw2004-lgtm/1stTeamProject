"""
AI 두 번째 task: 슬라이스 분류 (이 장에 종양이 있나 없나)
담당: 역할3
위치: core/ai_cls.py

흐름: ① 분류 AI가 CT 전체 장을 훑어 '종양일 확률'을 매김 → ② 확률이 높은 장에서 분할 AI(core/ai_seg.py)가 경계를 그림

- 입력: 분할과 같은 CT+PET 컬러 3칸 [CT, PET, CT], 224×224
- 정답(라벨): RTstruct_CT의 GTV_Mass 윤곽이 걸친 장 = 1(있음), 없는 장 = 0
- 모델: ImageNet 사전학습 MobileNetV3-Small을 저희 데이터로 전이학습 (scripts/train_cls.py, 맥에서만)
- 서버: 학습된 모델을 ONNX로 바꿔 onnxruntime만으로 추론 (PyTorch 설치 금지)

※ 학습 스크립트와 웹 화면이 '같은 전처리'를 써야 결과가 맞다. 그래서 전처리는 모두 이 파일에 둔다.
   이 파일은 numpy·OpenCV만 쓴다 (torch import 금지).
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

CLS_SIZE = 224                                   # 모델 입력 크기 (정사각형)
CLS_WINDOW = (40, 400)                           # CT 창 (연부조직 L40 / W400) — 학습과 추론에서 고정
BODY_HU = -300                                   # 이 값보다 큰 CT 픽셀 = 몸 안쪽 (PET 밝기 기준 계산용)
PET_TOP_PERCENTILE = 99.5                        # 환자 전체 몸 안쪽 PET 값의 이 지점을 255로
MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # ImageNet 사전학습 모델의 정규화 값
STD = np.array([0.229, 0.224, 0.225], np.float32)
CLS_MODEL_NAME = "MobileNetV3-Small (전이학습, ONNX)"
CLS_MODEL_VERSION = "mobilenetv3s-cls-1.1"          # 모델을 다시 학습하거나 전처리가 바뀌면 올린다 (처리 이력에 저장)
CLS_MODEL_SOURCE = "torchvision MobileNetV3-Small (ImageNet 사전학습) → TCIA STS 34명 전이학습"
CLS_ONNX = "weights/cls_mobilenetv3.onnx"


class AiClsError(Exception):
    pass


# ---------------------------------------------------------------
# 전처리 (학습·추론 공통)
# ---------------------------------------------------------------
def ct_to_uint8(hu: np.ndarray, window=CLS_WINDOW) -> np.ndarray:
    level, width = window
    lo = level - width / 2
    return np.clip((hu.astype(np.float32) - lo) / width * 255, 0, 255).astype(np.uint8)


def cls_volume(ct, pt, size: int = CLS_SIZE) -> np.ndarray:
    """환자 한 명의 모든 장 모델 입력 (장 수, size, size, 3) uint8 = [CT, PET, CT].

    메모리 절약: 예전엔 PET 전체를 512×512 float32로 쌓은 뒤 줄여서 한 명에 약 0.9GB.
    지금은 장마다 먼저 size×size로 줄인 뒤 쌓는다 (약 0.2GB).
    PET 밝기 기준은 그대로 '환자 하나 기준': 몸 안쪽(CT > BODY_HU) PET 값의 99.5% 지점을 255로."""
    from core.fusion import pet_on_ct_slice        # DICOM 읽기 모듈은 필요할 때만

    n = ct.volume.shape[0]
    ct8 = np.empty((n, size, size), np.uint8)
    pet = np.empty((n, size, size), np.float32)
    body = np.empty((n, size, size), bool)
    for k in range(n):
        hu = ct.volume[k]
        ct8[k] = to_square(ct_to_uint8(hu), size)
        pet[k] = to_square(np.nan_to_num(pet_on_ct_slice(ct, pt, k)[0], nan=0.0), size)
        body[k] = to_square((hu > BODY_HU).astype(np.uint8) * 255, size) >= 128   # 여백(0)은 몸 밖
    top = float(np.percentile(pet[body], PET_TOP_PERCENTILE)) if body.any() else float(pet.max())
    np.multiply(pet, 255.0 / max(top, 1e-6), out=pet)        # 복사본 없이 제자리 계산
    pet8 = np.clip(pet, 0, 255, out=pet).astype(np.uint8)
    return np.stack([ct8, pet8, ct8], axis=-1)


def to_square(img: np.ndarray, size: int = CLS_SIZE) -> np.ndarray:
    """가로세로 비율을 지키며 검은 여백을 붙여 정사각형으로 만든 뒤 size×size로 줄인다."""
    h, w = img.shape[:2]
    s = max(h, w)
    pad = np.zeros((s, s) + img.shape[2:], img.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    pad[y0:y0 + h, x0:x0 + w] = img
    return cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA)


def cls_input(ct_hu: np.ndarray, pet_u8: np.ndarray, size: int = CLS_SIZE) -> np.ndarray:
    """한 장의 모델 입력: RGB [CT, PET, CT] uint8 (size, size, 3)."""
    ct8 = ct_to_uint8(ct_hu)
    if pet_u8.shape != ct8.shape:
        raise AiClsError("CT와 PET 크기가 다릅니다. PET을 CT 격자에 먼저 맞춰 주세요.")
    return to_square(np.dstack([ct8, pet_u8, ct8]), size)


def normalize(batch_u8: np.ndarray) -> np.ndarray:
    """(N, H, W, 3) uint8 → (N, 3, H, W) float32, ImageNet 평균·표준편차로 정규화."""
    x = batch_u8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


# ---------------------------------------------------------------
# 정답(라벨)과 환자 나누기
# ---------------------------------------------------------------
def tumor_roi_name(names) -> str | None:
    """RTSTRUCT 안에서 종양 윤곽 이름 찾기: GTV_Mass 우선, 없으면 이름에 'gtv'가 들어간 첫 번째."""
    names = list(names)
    if "GTV_Mass" in names:
        return "GTV_Mass"
    return next((n for n in names if "gtv" in n.lower()), None)


def slice_labels(rtstruct, ct, roi_name: str) -> np.ndarray:
    """장마다 정답: 윤곽 마스크가 한 픽셀이라도 있으면 1. (장 수,) uint8"""
    from core.tumor import TumorError, mask_on_slice

    out = np.zeros(ct.volume.shape[0], np.uint8)
    for k in range(len(out)):
        try:
            m = mask_on_slice(rtstruct, roi_name, ct, k)
        except TumorError:
            continue
        out[k] = 1 if m is not None and m.any() else 0
    return out


def split_patients(ids, seed: int = 0, val: float = 0.15, test: float = 0.15) -> dict:
    """환자 단위로 학습/검증/시험 나누기. 같은 seed면 항상 같은 결과 (재현용).
    장 단위로 섞으면 옆 장(거의 같은 영상)이 학습과 시험에 동시에 들어가 점수가 부풀려진다."""
    ids = sorted(set(ids))
    if len(ids) < 3:
        raise AiClsError("환자가 3명 이상 있어야 학습/검증/시험으로 나눌 수 있습니다.")
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_test = max(1, round(len(ids) * test))
    n_val = max(1, round(len(ids) * val))
    return {"test": sorted(ids[:n_test]), "val": sorted(ids[n_test:n_test + n_val]),
            "train": sorted(ids[n_test + n_val:])}


# ---------------------------------------------------------------
# 평가 지표 (sklearn 없이)
# ---------------------------------------------------------------
def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    """ROC 곡선 아래 넓이. 0.5 = 찍기 수준, 1.0 = 완벽. (순위 합 방법, 같은 점수는 평균 순위)"""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, dtype=np.float64)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sp = p[order]
    i = 0
    while i < len(sp):                      # 같은 점수 묶음은 평균 순위
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def confusion(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """기준값 threshold 이상을 '있음'으로 볼 때 혼동행렬과 민감도·특이도·정확도."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(p) >= threshold
    tp, tn = int((pred & y).sum()), int((~pred & ~y).sum())
    fp, fn = int((pred & ~y).sum()), int((~pred & y).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "sensitivity": round(tp / (tp + fn), 3) if tp + fn else float("nan"),
            "specificity": round(tn / (tn + fp), 3) if tn + fp else float("nan"),
            "accuracy": round((tp + tn) / len(y), 3) if len(y) else float("nan")}


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """검증 데이터에서 '민감도 + 특이도'가 가장 큰 기준값 (Youden 지수). 시험 데이터로 고르면 안 된다."""
    p = np.asarray(p, dtype=np.float64)
    cands = np.unique(p)
    if len(cands) > 2000:                     # 후보가 너무 많으면 2000개 지점만 (계산 시간)
        cands = np.unique(np.quantile(p, np.linspace(0, 1, 2000)))
    if len(cands) == 0:
        return 0.5
    best, best_t = -1.0, 0.5
    for t in cands:
        c = confusion(y, p, t)
        j = (c["sensitivity"] if c["sensitivity"] == c["sensitivity"] else 0) + \
            (c["specificity"] if c["specificity"] == c["specificity"] else 0)
        if j > best:
            best, best_t = j, float(t)
    return best_t


def top1_hit(y: np.ndarray, p: np.ndarray) -> bool:
    """환자 한 명에서 '확률이 가장 높은 장'이 실제로 종양이 있는 장인가 (웹의 '최고 확률 장으로 이동' 기능 평가)."""
    return bool(np.asarray(y)[int(np.argmax(p))])


# ---------------------------------------------------------------
# 처리 이력(ai_cls)에 남길 값과 그림
# ---------------------------------------------------------------
def cls_features(probs: np.ndarray, threshold: float, truth: np.ndarray | None = None) -> dict:
    """처리 이력 features. 장 번호는 화면과 같은 1부터 (top_slice). 정답이 있으면 적중 여부와 지표도."""
    p = np.asarray(probs, dtype=np.float64)
    top = int(np.argmax(p))
    out = {"top_slice": top + 1, "top_prob": round(float(p[top]), 4), "n_slices": int(len(p)),
           "threshold": round(float(threshold), 4), "n_above": int((p >= threshold).sum())}
    if truth is not None and np.asarray(truth).any():
        y = np.asarray(truth).astype(bool)
        c = confusion(y, p, threshold)
        out.update({"truth_slices": int(y.sum()), "hit": bool(y[top]), "auc": round(auc_score(y, p), 4),
                    "sensitivity": c["sensitivity"], "specificity": c["specificity"]})
    return out


def cls_curve_image(probs: np.ndarray, threshold: float, truth: np.ndarray | None = None,
                    current: int | None = None, w: int = 900, h: int = 240) -> np.ndarray:
    """장별 확률 그래프 그림 (처리 이력 결과 PNG, BGR). 회색 = 정답 종양 장, 파랑 = 확률, 빨강 = 기준값, 초록 = 최고 확률 장."""
    img = np.full((h, w, 3), 255, np.uint8)
    p = np.asarray(probs, dtype=np.float64)
    n = len(p)
    left, right, top_m, bottom = 40, 10, 10, 25
    xs = (np.arange(n) / max(n - 1, 1) * (w - left - right) + left).astype(int)
    ys = (h - bottom - p * (h - top_m - bottom)).astype(int)
    if truth is not None:
        for k in np.where(np.asarray(truth).astype(bool))[0]:
            cv2.line(img, (xs[k], top_m), (xs[k], h - bottom), (215, 215, 215), max(1, (w - 50) // max(n, 1)))
    ty = int(h - bottom - threshold * (h - top_m - bottom))
    cv2.line(img, (left, ty), (w - right, ty), (60, 60, 230), 1)
    cv2.polylines(img, [np.stack([xs, ys], 1).reshape(-1, 1, 2)], False, (200, 90, 20), 2, cv2.LINE_AA)
    best = int(np.argmax(p))
    cv2.circle(img, (xs[best], ys[best]), 5, (40, 160, 40), -1)
    cv2.putText(img, f"top {best + 1} p={p[best]:.3f}", (min(xs[best] + 8, w - 140), max(ys[best], 22)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 120, 40), 1, cv2.LINE_AA)
    if current is not None and 0 <= current < n:
        cv2.line(img, (xs[current], top_m), (xs[current], h - bottom), (0, 150, 255), 1)
    cv2.line(img, (left, h - bottom), (w - right, h - bottom), (0, 0, 0), 1)
    for v in (0, 0.5, 1):
        y = int(h - bottom - v * (h - top_m - bottom))
        cv2.putText(img, f"{v:g}", (8, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(img, f"slice 1 ~ {n}", (w // 2 - 40, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1,
                cv2.LINE_AA)
    return img


# ---------------------------------------------------------------
# 서버 추론 (ONNX) — 내일 웹 화면에서 사용
# ---------------------------------------------------------------
class ClsOnnx:
    def __init__(self, path: str | Path = CLS_ONNX, threads: int = 2):
        if not Path(path).exists():
            raise AiClsError(f"분류 모델 파일이 없습니다: {path} (맥에서 학습 후 ONNX로 바꿔 weights/에 넣어 주세요)")
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.enable_cpu_mem_arena = False   # 추론에 쓴 메모리를 붙잡아 두지 않고 돌려준다 (서버 RAM 2GB, 12/7 측정)
        self.sess = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def predict(self, batch_u8: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """(N, 224, 224, 3) uint8 → 장마다 종양일 확률 (N,) float32"""
        out = []
        for i in range(0, len(batch_u8), batch_size):
            logits = self.sess.run(None, {self.input_name: normalize(batch_u8[i:i + batch_size])})[0]
            out.append(1 / (1 + np.exp(-logits.reshape(-1))))
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)
