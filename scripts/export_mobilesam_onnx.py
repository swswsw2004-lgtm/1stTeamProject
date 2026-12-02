"""
MobileSAM(PyTorch)을 ONNX 파일 2개로 바꾸고, 실제 CT 장에서 PyTorch 결과와 같은지 확인 (역할3, 맥에서 한 번만)
위치: scripts/export_mobilesam_onnx.py

필요: pip install torch torchvision timm onnx onnxscript onnxruntime
      pip install git+https://github.com/ChaoningZhang/MobileSAM.git
      weights/mobile_sam.pt (scripts/ai_segment_test.py 맨 위의 주소에서 받기)

결과: weights/mobile_sam_encoder.onnx (약 28MB), weights/mobile_sam_decoder.onnx (약 17MB)
      → 서버에는 이 두 파일과 onnxruntime만 있으면 됨 (PyTorch 불필요)

사용법 (저장소 맨 위 폴더에서)
  python scripts/export_mobilesam_onnx.py              # 데이터 폴더 기본 data/sts
  python scripts/export_mobilesam_onnx.py 다른/폴더     # 데이터 폴더 직접 지정
"""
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
import pydicom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from compare_otsu import contour_mask  # noqa: E402
from core.ai_seg import DECODER, ENCODER, SamOnnx  # noqa: E402
from core.dicom_io import find_series  # noqa: E402
from core.processing import window_to_uint8  # noqa: E402

PT = ROOT / "weights" / "mobile_sam.pt"


def export():
    import torch
    from mobile_sam import sam_model_registry
    from mobile_sam.utils.onnx import SamOnnxModel
    with contextlib.redirect_stderr(io.StringIO()):
        sam = sam_model_registry["vit_t"](checkpoint=str(PT)).eval()
    enc, dec = ROOT / ENCODER, ROOT / DECODER
    torch.onnx.export(sam.image_encoder, torch.randn(1, 3, 1024, 1024), str(enc),
                      input_names=["image"], output_names=["embeddings"], opset_version=17, dynamo=False)
    dummy = {
        "image_embeddings": torch.randn(1, 256, 64, 64),
        "point_coords": torch.randint(0, 1024, (1, 5, 2), dtype=torch.float),
        "point_labels": torch.randint(0, 4, (1, 5), dtype=torch.float),
        "mask_input": torch.randn(1, 1, 256, 256),
        "has_mask_input": torch.tensor([1], dtype=torch.float),
        "orig_im_size": torch.tensor([512, 512], dtype=torch.float),
    }
    torch.onnx.export(SamOnnxModel(sam, return_single_mask=True), tuple(dummy.values()), str(dec),
                      input_names=list(dummy), output_names=["masks", "iou_predictions", "low_res_masks"],
                      dynamic_axes={"point_coords": {1: "n"}, "point_labels": {1: "n"}}, opset_version=17, dynamo=False)
    for f in (enc, dec):
        print(f"만듦: {f.relative_to(ROOT)} ({f.stat().st_size / 1e6:.1f} MB)")


def tumor_slice(data=sys.argv[1] if len(sys.argv) > 1 else "data/sts", patient="STS_001", rt_name="RTstruct_CT"):
    ss = [s for s in find_series(data) if s.patient_id == patient]
    ct = next(s for s in ss if s.modality == "CT")
    rt = pydicom.dcmread(next(s for s in ss if s.description == rt_name).files[0], force=True)
    best, best_area = None, 0
    for f in ct.files:
        ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
        with contextlib.redirect_stdout(io.StringIO()):
            a = int(contour_mask(ds, rt).sum())
        if a > best_area:
            best, best_area = f, a
    ds = pydicom.dcmread(best, force=True)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = contour_mask(ds, rt)
    hu = ds.pixel_array * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
    ys, xs = np.nonzero(gt)
    box = (xs.min() - 10, ys.min() - 10, xs.max() - xs.min() + 21, ys.max() - ys.min() + 21)
    return window_to_uint8(hu, level=40, width=400), gt, box


def main():
    if not PT.exists():
        raise SystemExit(f"{PT}가 없습니다. 먼저 받아 주세요 (scripts/ai_segment_test.py 맨 위 주소).")
    export()

    img, gt, box = tumor_slice()
    x, y, w, h = box
    import torch
    from mobile_sam import SamPredictor, sam_model_registry
    # ONNX로 바꾸는 과정에서 모델 내부가 바뀔 수 있어서, 비교용 PyTorch 모델은 새로 불러온다
    with contextlib.redirect_stderr(io.StringIO()):
        sam = sam_model_registry["vit_t"](checkpoint=str(PT)).eval()
    p = SamPredictor(sam)
    with torch.no_grad():
        p.set_image(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))
        m_torch = p.predict(box=np.array([x, y, x + w, y + h]), multimask_output=False)[0][0]

    t0 = time.perf_counter()
    onnx = SamOnnx(ROOT / ENCODER, ROOT / DECODER)
    t1 = time.perf_counter()
    m_onnx, score = onnx.segment(img, box)
    t2 = time.perf_counter()

    def dice(a, b):
        return 2 * (a & b).sum() / (a.sum() + b.sum())

    print(f"ONNX 불러오기 {t1 - t0:.2f}초, 추론 {t2 - t1:.2f}초 (CPU 2스레드), 모델 점수 {score:.3f}")
    print(f"PyTorch와 ONNX 마스크 일치 Dice {dice(m_torch, m_onnx):.4f}  (0.99 이상이면 같은 결과)")
    print(f"정답 대비 Dice: PyTorch {dice(m_torch, gt):.3f}, ONNX {dice(m_onnx, gt):.3f}")
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"(참고) 이 스크립트 최대 메모리 약 {r / 1024 / 1024 if sys.platform == 'darwin' else r / 1024:.0f} MB "
          "— PyTorch까지 올라가 있어서 서버 실제 사용량보다 큼")
    print("서버에 올릴 파일: weights/mobile_sam_encoder.onnx, weights/mobile_sam_decoder.onnx")


if __name__ == "__main__":
    main()
