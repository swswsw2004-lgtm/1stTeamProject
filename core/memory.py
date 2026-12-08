"""서버 메모리 설정 (역할1)
위치: core/memory.py

DICOM을 읽을 때 장마다 0.5MB짜리 배열을 만들고 버리는데, 리눅스(glibc) 기본 설정은 다 쓴 메모리를
운영체제에 돌려주지 않고 프로세스가 계속 붙잡고 있다. 그래서 CT 하나(볼륨 267MB)를 읽고 나면 약 860MB가 남았다.
mmap 기준을 128KB로 고정하면 큰 배열은 버리는 즉시 돌려줘서 같은 일을 해도 약 340MB만 남는다.
(12/7 서버 메모리 측정 → docs/deploy.md 3장)

app.py 맨 위에서 한 번 호출한다. Windows·맥에는 이 기능이 없어서 아무것도 하지 않는다.
"""
import ctypes
import sys

M_MMAP_THRESHOLD = -3          # glibc mallopt 옵션 번호
MMAP_THRESHOLD = 128 * 1024    # 128KB보다 큰 배열은 버리면 바로 운영체제에 반납


def limit_heap_growth() -> bool:
    """설정에 성공하면 True, 리눅스가 아니거나 지원하지 않으면 False (앱은 그대로 동작)."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        return bool(ctypes.CDLL("libc.so.6").mallopt(M_MMAP_THRESHOLD, MMAP_THRESHOLD))
    except (OSError, AttributeError):
        return False
