"""
분류 AI를 서버용 ONNX 파일로 바꾸고, PyTorch 결과와 같은지 확인
담당: 역할3
위치: scripts/export_cls_onnx.py   ※ 맥에서만 실행 (PyTorch 필요)

사용법
    python scripts/export_cls_onnx.py
    → weights/cls_mobilenetv3.onnx 생성 (서버에는 이 파일만 올림, GitHub에는 올리지 않음)

확인: 검증 환자 영상 64장을 PyTorch와 ONNX(core.ai_cls.ClsOnnx, 웹과 같은 코드)로 각각 추론해
     확률 차이가 0.001보다 작은지 본다.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.ai_cls import CLS_SIZE, ClsOnnx, normalize  # noqa: E402
from train_cls import build_model, load_split          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/cls_mobilenetv3.pt")
    ap.add_argument("--out", default="weights/cls_mobilenetv3.onnx")
    ap.add_argument("--data", default="data/cls_dataset")
    args = ap.parse_args()

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()
    dummy = torch.zeros(1, 3, CLS_SIZE, CLS_SIZE)
    torch.onnx.export(model, dummy, args.out, input_names=["image"], output_names=["logit"],
                      dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17,
                      dynamo=False)
    size = Path(args.out).stat().st_size / 1e6
    print(f"ONNX 저장: {args.out} ({size:.1f} MB)")

    X, _, _, _ = load_split(Path(args.data) / "val")
    sample = X[np.linspace(0, len(X) - 1, 64).astype(int)]
    with torch.no_grad():
        p_torch = torch.sigmoid(model(torch.from_numpy(normalize(sample))).squeeze(1)).numpy()
    p_onnx = ClsOnnx(args.out).predict(sample)
    diff = float(np.abs(p_torch - p_onnx).max())
    print(f"PyTorch와 ONNX 확률 최대 차이: {diff:.6f} → {'같음 (통과)' if diff < 1e-3 else '다름! 확인 필요'}")


if __name__ == "__main__":
    main()
