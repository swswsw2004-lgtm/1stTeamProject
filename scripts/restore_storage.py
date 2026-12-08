"""
케이스에 등록된 영상 원본을 이 컴퓨터(또는 서버)의 저장 폴더에 채워 넣는 도구
위치: scripts/restore_storage.py

언제 쓰나
  다른 컴퓨터에서 등록한 케이스를 열면 뷰어에 "원본 폴더를 찾을 수 없습니다"가 뜬다.
  Firestore에는 영상 정보(file_path, series_uid)만 있고 파일은 등록한 컴퓨터에만 있기 때문이다.
  이 스크립트는 Firestore images 문서를 읽어서, data/sts에 있는 같은 시리즈(series_uid가 같은 것)를
  storage_dir/file_path 자리로 복사한다. Firestore는 읽기만 하고 아무것도 바꾸지 않는다.

사용법 (저장소 맨 위 폴더에서, 가상환경 켠 상태)
  python scripts/restore_storage.py CASE-001            # 무엇을 복사할지 보여 주기만 함
  python scripts/restore_storage.py CASE-001 --apply    # 실제로 복사
  옵션: --data data/sts (원본 DICOM 폴더), --storage 경로 (기본: secrets.toml의 storage_dir)
"""
import argparse
import shutil
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.dicom_io import find_series  # noqa: E402


def storage_from_secrets(default="./data/storage") -> str:
    path = Path(".streamlit/secrets.toml")
    if not path.exists():
        return default
    return tomllib.loads(path.read_text(encoding="utf-8")).get("storage_dir", default)


def plan(images: list[dict], series_list, storage_root) -> list[tuple]:
    """(image 문서, 찾은 시리즈 또는 None, 복사할 폴더, 이미 있는지) 목록"""
    by_uid = {s.series_uid: s for s in series_list}
    rows = []
    for img in images:
        if img.get("format") != "DICOM" or not img.get("file_path"):
            continue
        dst = Path(storage_root) / img["file_path"]
        exists = dst.is_dir() and any(dst.iterdir())
        rows.append((img, by_uid.get(img.get("series_uid")), dst, exists))
    return rows


def copy_series(series, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(series.files):
        shutil.copy2(f, dst / f"{i:04d}_{Path(f).name}")
    return len(series.files)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case_id")
    ap.add_argument("--data", default="data/sts", help="원본 DICOM 폴더 (기본 data/sts)")
    ap.add_argument("--storage", default=None, help="저장 폴더 (기본: secrets.toml의 storage_dir)")
    ap.add_argument("--apply", action="store_true", help="실제로 복사 (없으면 보여 주기만)")
    args = ap.parse_args()

    from core.firebase import get_db
    from core.images import FirestoreImageStore, list_images

    storage = args.storage or storage_from_secrets()
    images = list_images(FirestoreImageStore(get_db()), args.case_id)
    print(f"케이스 {args.case_id}: 등록 영상 {len(images)}개 / 저장 폴더 {storage}")
    print(f"{args.data} 폴더를 훑는 중...")
    rows = plan(images, find_series(args.data), storage)

    missing = 0
    for img, series, dst, exists in rows:
        name = f"{img.get('modality')} {img.get('file_path')}"
        if exists:
            print(f"  [이미 있음] {name}")
        elif series is None:
            missing += 1
            print(f"  [못 찾음]   {name} — {args.data}에 같은 series_uid가 없음")
        elif args.apply:
            print(f"  [복사함]   {name} ({copy_series(series, dst)}장)")
        else:
            print(f"  [복사 예정] {name} ({series.n_files}장)")
    if not args.apply:
        print("\n확인만 했습니다. 실제로 복사하려면 끝에 --apply를 붙여 다시 실행하세요.")
    if missing:
        print(f"\n못 찾은 영상 {missing}개는 배포 사이트 cases 화면에서 다시 등록해야 합니다.")


if __name__ == "__main__":
    main()
