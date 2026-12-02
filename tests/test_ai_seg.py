"""core/ai_seg.py 테스트 — 모델 파일 없이 확인할 수 있는 부분 (전처리, 오류 안내)."""
import numpy as np
import pytest

from core.ai_seg import INPUT_SIZE, AiSegError, SamOnnx, make_input, pet_to_uint8


def test_전처리_크기와_배율():
    x, s = SamOnnx.preprocess(np.zeros((512, 256), np.uint8))
    assert x.shape == (1, 3, INPUT_SIZE, INPUT_SIZE) and x.dtype == np.float32
    assert s == pytest.approx(2.0)                      # 긴 변 512 → 1024
    assert np.all(x[0, :, :, 512:] == 0)                # 짧은 쪽은 0으로 채움


def test_전처리는_8비트_흑백이나_RGB만():
    x, _ = SamOnnx.preprocess(np.zeros((10, 10, 3), np.uint8))      # RGB 허용 (CT+PET 입력)
    assert x.shape == (1, 3, INPUT_SIZE, INPUT_SIZE)
    with pytest.raises(AiSegError, match="8비트"):
        SamOnnx.preprocess(np.zeros((10, 10, 4), np.uint8))
    with pytest.raises(AiSegError):
        SamOnnx.preprocess(np.zeros((10, 10), np.float32))


def test_PET_8비트_변환():
    pet = np.full((20, 20), 100.0)
    pet[5:10, 5:10] = 1000.0
    pet[0, 0] = np.nan                                  # PET 범위 밖
    out = pet_to_uint8(pet, np.ones((20, 20), bool))
    assert out.dtype == np.uint8 and out[7, 7] == 255 and out[0, 0] == 0
    assert 0 < out[15, 15] < 100


def test_입력_방식():
    ct, pet = np.full((8, 8), 50, np.uint8), np.full((8, 8), 200, np.uint8)
    assert make_input("CT", ct) is ct
    assert make_input("PET", ct, pet) is pet
    fused = make_input("CT+PET", ct, pet)
    assert fused.shape == (8, 8, 3) and list(fused[0, 0]) == [50, 200, 50]
    with pytest.raises(AiSegError, match="PET이 없어"):
        make_input("CT+PET", ct, None)


def test_모델_파일이_없으면_안내(tmp_path):
    with pytest.raises(AiSegError, match="모델 파일이 없습니다"):
        SamOnnx(tmp_path / "enc.onnx", tmp_path / "dec.onnx")
