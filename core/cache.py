"""
화면들이 같이 쓰는 영상 캐시 (Streamlit 전용)
담당: 역할3 (만들기) · 역할2 (뷰어 적용)
위치: core/cache.py

서버 RAM이 2GiB라서 CT 볼륨(267장, 약 280MB)은 앱 전체에서 최근 2개만 메모리에 둔다.
뷰어(2번)와 영상처리(3번)가 이 함수 하나로 읽어야 개수 제한이 앱 전체에 걸린다.
(core/dicom_io.py, core/viewer.py는 Streamlit 없이 테스트되도록 캐시를 넣지 않고 여기에 모은다)

사용 예:
    from core.cache import load_volume_cached
    ct = load_volume_cached(tuple(파일_경로_목록))
"""
import streamlit as st

from core.dicom_io import load_rtstruct, load_series

MAX_VOLUMES = 2       # CT 2개 ≈ 560MB. 서버 RAM 2GiB 기준
MAX_RTSTRUCTS = 4     # RTSTRUCT는 몇 KB~MB라서 넉넉하게


@st.cache_resource(max_entries=MAX_VOLUMES, show_spinner="영상을 읽는 중입니다 (CT는 처음 한 번 10~20초)...")
def load_volume_cached(files: tuple[str, ...]):
    """DICOM 시리즈를 3D 볼륨으로 읽는다. 같은 파일 묶음이면 다시 읽지 않는다.
    files는 캐시 키로 쓰이므로 list가 아니라 tuple로 넘긴다."""
    return load_series(list(files))


@st.cache_resource(max_entries=MAX_RTSTRUCTS, show_spinner=False)
def load_rtstruct_cached(file: str):
    """RTSTRUCT 파일 하나를 읽는다."""
    return load_rtstruct(file)
