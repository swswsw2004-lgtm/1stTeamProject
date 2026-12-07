"""core/pacs_data.sort_images 테스트 — 워크리스트 시리즈 목록 CT → PT → RT 순."""
from core.pacs_data import sort_images


def test_sort_images_ct_pt_rt():
    docs = [{"modality": "RTSTRUCT"}, {"modality": "PT"}, {"modality": "CT", "series_description": "b"},
            {"modality": "CT", "series_description": "a"}]
    assert [(d["modality"], d.get("series_description")) for d in sort_images(docs)] == \
           [("CT", "a"), ("CT", "b"), ("PT", None), ("RTSTRUCT", None)]
