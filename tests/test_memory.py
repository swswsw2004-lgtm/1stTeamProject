"""서버 메모리 설정·절약 테스트 (역할1, 12/7)"""
import sys

import numpy as np
import pytest

from core.memory import limit_heap_growth


def test_limit_heap_growth_never_crashes():
    result = limit_heap_growth()
    assert result is (True if sys.platform.startswith("linux") else False)


def test_limit_heap_growth_skips_other_platforms(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert limit_heap_growth() is False


@pytest.mark.parametrize("module, cls", [("core.ai_seg", "SamOnnx"), ("core.ai_cls", "ClsOnnx")])
def test_ai_sessions_release_memory(module, cls):
    """AI 모델이 추론에 쓴 메모리를 붙잡아 두지 않도록 arena를 끈다 (분할 2번에 1.3GB → 0.5GB)."""
    import importlib, inspect
    src = inspect.getsource(getattr(importlib.import_module(module), cls).__init__)
    assert "enable_cpu_mem_arena = False" in src


def test_load_series_same_volume_and_keeps_header(tmp_path):
    """메모리를 아끼도록 바꾼 load_series가 예전 방식(np.stack)과 같은 볼륨을 만들고,
    Series.header(첫 파일)의 픽셀은 지우지 않는지. 파일 순서를 섞어 header가 맨 앞이 아니게 만든다."""
    import pydicom
    from core.dicom_io import load_series, sort_datasets, to_physical
    from tests.test_dicom_io import make_slice
    files = []
    for name, z in (("c.dcm", 30.0), ("a.dcm", 10.0), ("b.dcm", 20.0)):
        p = tmp_path / name
        make_slice(p, z=z, raw_value=int(z) * 10, series_uid="1.2.3", intercept=-1024.0)
        files.append(p)
    s = load_series(files)                                  # 첫 파일 c.dcm(z=30)은 정렬 후 맨 뒤
    ds = [pydicom.dcmread(f) for f in files]
    expected = np.stack([to_physical(ds[i].pixel_array, ds[i]) for i in sort_datasets(ds)])
    assert s.volume.dtype == np.float32 and np.array_equal(s.volume, expected)
    assert "PixelData" in s.header and s.header.pixel_array.shape == s.volume.shape[1:]
