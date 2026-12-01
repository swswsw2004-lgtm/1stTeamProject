"""core/cache.py 테스트 — 같은 파일 묶음은 다시 읽지 않고, 최대 개수를 넘으면 오래된 것부터 버리는지."""
import copy

import pydicom
import pytest
from pydicom.data import get_testdata_file

import core.cache as cache


@pytest.fixture
def series(tmp_path):
    """샘플 CT로 3장짜리 시리즈를 (최대 개수 + 1)개 만든다."""
    base = pydicom.dcmread(get_testdata_file("CT_small.dcm"))
    out = []
    for s in range(cache.MAX_VOLUMES + 1):
        files = []
        for i in range(3):
            ds = copy.deepcopy(base)
            ds.SeriesInstanceUID = f"1.2.3.{s}"
            ds.ImagePositionPatient = [0.0, 0.0, float(i * 3)]
            path = tmp_path / f"s{s}_{i}.dcm"
            ds.save_as(path)
            files.append(str(path))
        out.append(tuple(files))
    return out


@pytest.fixture(autouse=True)
def clear_cache():
    cache.load_volume_cached.clear()
    yield
    cache.load_volume_cached.clear()


def test_같은_시리즈는_다시_안읽음(series, monkeypatch):
    calls = []
    real = cache.load_series
    monkeypatch.setattr(cache, "load_series", lambda f: calls.append(1) or real(f))
    a = cache.load_volume_cached(series[0])
    b = cache.load_volume_cached(series[0])
    assert a is b and len(calls) == 1
    assert a.volume.shape[0] == 3


def test_최대_개수를_넘으면_오래된것부터_버림(series, monkeypatch):
    calls = []
    real = cache.load_series
    monkeypatch.setattr(cache, "load_series", lambda f: calls.append(tuple(f)) or real(f))
    for s in series:                      # 최대 개수보다 1개 더 읽기 → 첫 번째는 버려짐
        cache.load_volume_cached(s)
    cache.load_volume_cached(series[0])   # 다시 읽어야 함
    assert cache.MAX_VOLUMES == 3
    assert calls.count(series[0]) == 2
