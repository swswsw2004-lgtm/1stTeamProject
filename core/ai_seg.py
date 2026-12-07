"""
AI 종양 분할 (박스 프롬프트) — MobileSAM을 ONNX Runtime으로 실행
담당: 역할3
위치: core/ai_seg.py

왜 ONNX인가
  서버(CPU, RAM 2GiB, 디스크 여유 약 2.9GB)에는 PyTorch를 깔지 않는다.
  맥에서 PyTorch로 만든 모델을 ONNX 파일로 바꿔(scripts/export_mobilesam_onnx.py) 서버는 onnxruntime만 쓴다.
  측정(가짜 영상 512×512): CPU 2스레드 추론 약 0.9초, 프로세스 최대 메모리 약 530MB, PyTorch 결과와 Dice 0.998

입력과 출력
  입력: 8비트 영상(흑백 또는 RGB 3채널) + 박스 (x, y, 너비, 높이)
        CT+PET은 RGB = [CT, PET, CT]로 넣는다 (make_input 참고)
  출력: 영상과 같은 크기의 True/False 마스크 + 모델이 스스로 매긴 점수(예상 IoU)

모델 출처: MobileSAM (Zhang et al., 2023) https://github.com/ChaoningZhang/MobileSAM
  Segment Anything(SAM)의 가벼운 버전. 의료 영상 전용 학습은 아님 → 한계로 보고서에 적기

사용 예:
    from core.ai_seg import SamOnnx
    sam = SamOnnx("weights/mobile_sam_encoder.onnx", "weights/mobile_sam_decoder.onnx")
    mask, score = sam.segment(img_uint8, (x, y, w, h))
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MODEL_NAME = "MobileSAM (ONNX)"
MODEL_VERSION = "mobilesam-onnx-1.0"                # 모델 파일이나 입력 만드는 방법이 바뀌면 올린다 (처리 이력에 저장)
MODEL_SOURCE = "https://github.com/ChaoningZhang/MobileSAM"
GOOD_GAIN = 0.05                                    # 박스 전체 칠하기보다 Dice가 이만큼 이상 높으면 '잘된 사례'
ENCODER = Path("weights/mobile_sam_encoder.onnx")
DECODER = Path("weights/mobile_sam_decoder.onnx")
INPUT_SIZE = 1024                                   # SAM 인코더 입력 크기
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


class AiSegError(RuntimeError):
    """화면에 그대로 보여 줄 한국어 메시지를 담는 오류."""


class SamOnnx:
    def __init__(self, encoder=ENCODER, decoder=DECODER, threads: int = 2):
        for f in (encoder, decoder):
            if not Path(f).exists():
                raise AiSegError(f"AI 모델 파일이 없습니다: {f} (scripts/export_mobilesam_onnx.py로 만들거나 받아 주세요)")
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise AiSegError("onnxruntime이 설치되어 있지 않습니다. pip install onnxruntime") from e
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads           # 서버 CPU를 다 쓰지 않게
        so.enable_cpu_mem_arena = False             # 추론에 쓴 메모리를 붙잡아 두지 않고 돌려준다 (서버 RAM 2GB, 12/7 측정)
        self.enc = ort.InferenceSession(str(encoder), so, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(decoder), so, providers=["CPUExecutionProvider"])

    @staticmethod
    def preprocess(image: np.ndarray):
        """흑백이면 RGB로, 긴 변을 1024로 맞추고 정규화, 1024×1024로 채운다. (입력 텐서, 배율)"""
        if image.dtype != np.uint8 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
            raise AiSegError("AI 입력은 8비트 흑백 또는 RGB 3채널 영상이어야 합니다.")
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else image
        h, w = rgb.shape[:2]
        s = INPUT_SIZE / max(h, w)
        nh, nw = int(h * s + 0.5), int(w * s + 0.5)
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = (rgb.astype(np.float32) - MEAN) / STD
        pad = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), np.float32)
        pad[:nh, :nw] = x
        return pad.transpose(2, 0, 1)[None], s

    def embed(self, gray: np.ndarray):
        """영상 특징 계산 (무거운 부분, 같은 장이면 한 번만 하면 됨)."""
        x, s = self.preprocess(gray)
        return self.enc.run(None, {"image": x})[0], s, gray.shape[:2]

    def segment_embedded(self, embedding, scale, shape, box):
        """미리 계산한 특징으로 박스 하나를 분할 (가벼운 부분)."""
        x, y, w, h = [float(v) for v in box]
        if w < 1 or h < 1:
            raise AiSegError("박스 너비와 높이는 1픽셀 이상이어야 합니다.")
        coords = np.array([[[x * scale, y * scale], [(x + w) * scale, (y + h) * scale]]], np.float32)
        masks, iou, _ = self.dec.run(None, {
            "image_embeddings": embedding,
            "point_coords": coords,
            "point_labels": np.array([[2, 3]], np.float32),       # 2 = 박스 왼쪽 위, 3 = 오른쪽 아래
            "mask_input": np.zeros((1, 1, 256, 256), np.float32),
            "has_mask_input": np.zeros(1, np.float32),
            "orig_im_size": np.array(shape, np.float32),
        })
        return masks[0, 0] > 0, float(iou[0, 0])

    def segment(self, gray: np.ndarray, box):
        emb, s, shape = self.embed(gray)
        return self.segment_embedded(emb, s, shape, box)


# ---------------------------------------------------------------
# 입력 영상 만들기 (CT / PET / CT+PET)
# ---------------------------------------------------------------
INPUT_MODES = ("CT+PET", "PET", "CT")


def pet_to_uint8(pet: np.ndarray, body: np.ndarray) -> np.ndarray:
    """PET 값을 8비트로: 몸 안쪽 값의 99.5% 지점을 255로 (아주 밝은 몇 픽셀 때문에 전체가 어두워지지 않게)."""
    v = np.nan_to_num(pet.astype(np.float32), nan=0.0)
    top = float(np.percentile(v[body], 99.5)) if body.any() else float(v.max())
    return np.clip(v / max(top, 1e-6) * 255, 0, 255).astype(np.uint8)


def make_input(mode: str, ct8: np.ndarray, pet8: np.ndarray | None = None) -> np.ndarray:
    """AI에 넣을 영상. CT+PET = RGB [CT, PET, CT] (CT 해부 구조 + PET 대사 정보)."""
    if mode == "CT":
        return ct8
    if pet8 is None:
        raise AiSegError("이 환자는 PET이 없어 CT 입력만 쓸 수 있습니다.")
    if mode == "PET":
        return pet8
    if mode == "CT+PET":
        return np.dstack([ct8, pet8, ct8])
    raise AiSegError(f"알 수 없는 입력 방식입니다: {mode}")


def ai_features(mask: np.ndarray, score: float, px_mm2: float, box, truth: np.ndarray | None = None) -> dict:
    """처리 이력(features)에 남길 AI 결과 값.
    정답(truth)이 있으면 Dice·민감도·정밀도, 박스를 통째로 칠한 기준값과의 차이, 잘된/안된 사례 판정까지 넣는다."""
    from core.tumor import overlap
    mask = mask.astype(bool)
    out = {"ai_area_mm2": round(float(mask.sum()) * px_mm2, 1), "ai_px": int(mask.sum()),
           "model_score": round(float(score), 3)}
    if truth is None or not truth.any():
        out["verdict"] = "정답 없음"
        return out
    x, y, w, h = (int(v) for v in box)
    box_mask = np.zeros_like(truth, dtype=bool)
    box_mask[y:y + h, x:x + w] = True
    o, b = overlap(mask, truth), overlap(box_mask, truth)
    gain = round(o["dice"] - b["dice"], 3)
    out.update({"dice": o["dice"], "sensitivity": o["sensitivity"], "precision": o["precision"],
                "box_dice": b["dice"], "dice_gain": gain,
                "truth_area_mm2": round(float(truth.sum()) * px_mm2, 1),
                "verdict": "잘된 사례" if gain >= GOOD_GAIN else "안된 사례"})
    return out
