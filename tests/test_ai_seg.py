"""core/ai_seg.py 테스트 — 모델 파일 없이 확인할 수 있는 부분 (전처리, 오류 안내)."""
import numpy as np
import pytest

from core.ai_seg import INPUT_SIZE, AiSegError, SamOnnx


def test_전처리_크기와_배율():
    x, s = SamOnnx.preprocess(np.zeros((512, 256), np.uint8))
    assert x.shape == (1, 3, INPUT_SIZE, INPUT_SIZE) and x.dtype == np.float32
    assert s == pytest.approx(2.0)                      # 긴 변 512 → 1024
    assert np.all(x[0, :, :, 512:] == 0)                # 짧은 쪽은 0으로 채움


def test_전처리는_8비트_흑백만():
    with pytest.raises(AiSegError, match="8비트 흑백"):
        SamOnnx.preprocess(np.zeros((10, 10, 3), np.uint8))
    with pytest.raises(AiSegError):
        SamOnnx.preprocess(np.zeros((10, 10), np.float32))


def test_모델_파일이_없으면_안내(tmp_path):
    with pytest.raises(AiSegError, match="모델 파일이 없습니다"):
        SamOnnx(tmp_path / "enc.onnx", tmp_path / "dec.onnx")
