# JCloud 배포 기록 (역할1)

> 키 파일(.pem), 비밀번호, secrets.toml 내용은 이 문서에 적지 않는다. (팀 단톡방으로만 공유)

## 1. 서버 정보 (2026-11-27 접속 확인)

| 항목 | 값 |
|---|---|
| 클라우드 | JCloud (`students` 공용 프로젝트) |
| 인스턴스 이름 | `202312718-asw` |
| 운영체제 | Ubuntu 26.04 (`ubuntu.26.04.image.v10.16`) |
| 사양 | micro — vCPU 2, RAM 2GiB (+ 스왑 2GiB), 디스크 10GiB |
| Python | 3.14.4 |
| 시계 동기화 | `System clock synchronized: yes` |
| 키 페어 이름 | `swteamproject` (파일은 단톡방으로만 공유) |

### 접속 방식 (포트 포워딩)
JCloud는 서버마다 공인 IP를 주지 않고, 공용 주소 `s.jedutools.io`의 포트를 서버 내부 포트로 연결한다.
외부에서 열 수 있는 내부 포트는 7777, 80, 443, 3000, 8080 뿐이다.

| 내부 포트 | 외부 주소 | 용도 |
|---|---|---|
| 7777 | `s.jedutools.io:11183` | SSH 접속 |
| 8080 | `s.jedutools.io:51183` | **Streamlit 앱 (제출용 주소: http://s.jedutools.io:51183)** |
| 80 / 443 / 3000 | `:21183` / `:31183` / `:41183` | 사용 안 함 |

## 2. 설치 순서 (재현용)

```bash
# 내 컴퓨터 → 서버 접속
ssh -i ~/.ssh/swteamproject.pem -p 11183 ubuntu@s.jedutools.io

# (서버) 메모리 보충: 스왑 2GB
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# (서버) 앱 설치
sudo apt update && sudo apt install -y python3-venv python3-pip git
git clone https://github.com/swswsw2004-lgtm/1stTeamProject.git
cd 1stTeamProject && git switch dev
python3 -m venv .venv && source .venv/bin/activate
pip install --no-cache-dir -r requirements.txt
pytest -q

# (내 컴퓨터) 비밀 설정 파일 보내기  ※ scp는 대문자 -P
scp -i ~/.ssh/swteamproject.pem -P 11183 .streamlit/secrets.toml ubuntu@s.jedutools.io:~/1stTeamProject/.streamlit/
# (서버) 나만 읽을 수 있게
chmod 600 ~/1stTeamProject/.streamlit/secrets.toml

# (서버) 앱 실행 — 8080 포트로 띄워야 외부(51183)에서 접속됨
streamlit run app.py --server.address 0.0.0.0 --server.port 8080 --server.headless true

# (서버) 원본 저장 위치는 절대 경로로 (앱을 어디서 켜도 같은 곳에 저장)
sed -i 's#^storage_dir = .*#storage_dir = "/home/ubuntu/1stTeamProject/data/storage"#' .streamlit/secrets.toml
```

### 2-1. DICOM 데이터 올리기 (11/28)
서버(RAM 2GiB)에서 `scripts/download_sts.py`를 실행하면 메모리 부족으로 `Killed`된다. 그래서 **내 컴퓨터에서 받아 압축해 올린다.**

```bash
# (내 컴퓨터) 받기 → 압축 → 업로드
pip install idc-index
python -X utf8 scripts/download_sts.py --ids STS_001 STS_002 STS_003 --out data/sts
git checkout -- data/sts/series_list.csv          # 스크립트가 다시 쓴 목록 파일 되돌리기
tar -czf ~/sts.tar.gz -C data sts                  # 455MB → 압축 199MB
scp -i ~/.ssh/swteamproject.pem -P 11183 ~/sts.tar.gz ubuntu@s.jedutools.io:~/

# (서버) 풀기 → 압축 파일 삭제 → Windows 줄바꿈 차이로 바뀐 것으로 보이는 CSV 되돌리기
cd ~/1stTeamProject
tar -xzf ~/sts.tar.gz -C data && rm ~/sts.tar.gz
git checkout -- data/sts/series_list.csv data/sts/tag_summary.csv
```
결과: `data/sts/soft_tissue_sarcoma/STS_001~003` (약 436MB), 남은 디스크 약 2.9GB

### 2-2. 앱 상시 실행 (systemd 서비스, 11/28)
SSH를 끊어도, 서버가 재시작돼도 앱이 켜져 있도록 서비스로 등록한다.

```bash
sudo tee /etc/systemd/system/pacs.service > /dev/null <<'UNIT'
[Unit]
Description=PET/CT 교육용 웹 PACS (Streamlit)
After=network-online.target
Wants=network-online.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/1stTeamProject
ExecStart=/home/ubuntu/1stTeamProject/.venv/bin/streamlit run app.py --server.address 0.0.0.0 --server.port 8080 --server.headless true
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now pacs
```
- 상태 확인: `sudo systemctl status pacs --no-pager` → `active (running)`, `enabled`
- 로그 보기 (오류가 날 때): `sudo journalctl -u pacs -n 50 --no-pager`
- 로그의 `External URL: http://113.198.66.75:8080`은 Streamlit의 추측값. **실제 외부 주소는 `http://s.jedutools.io:51183`**

### 2-3. 재배포 (dev에 새 코드가 merge됐을 때)
```bash
cd ~/1stTeamProject && source .venv/bin/activate
git pull
pip install --no-cache-dir -r requirements.txt
pytest -q                          # 서버 환경에서도 통과하는지 먼저 확인
sudo systemctl restart pacs        # 재시작해야 새 코드가 실행됨
```
- 최종 제출 전에는 `git switch main && git pull` 후 재시작해서 **제출 커밋과 서버 코드를 일치**시킨다.

### 2-4. 다른 컴퓨터에서 등록한 케이스 복구 (12/2)
Firestore에는 영상 정보(`file_path`, `series_uid`)만 있고 원본 파일은 등록한 컴퓨터에만 있어서,
로컬에서 등록한 케이스를 배포 사이트에서 열면 "원본 폴더를 찾을 수 없습니다"가 뜬다.
`scripts/restore_storage.py`(역할3)로 서버의 `data/sts`에서 같은 시리즈를 찾아 저장 폴더에 채운다.

```bash
cd ~/1stTeamProject && source .venv/bin/activate
python scripts/restore_storage.py CASE-001          # 미리 보기 (복사 안 함)
python scripts/restore_storage.py CASE-001 --apply  # 실제 복사
```
- Firestore는 읽기만 하므로 잘못 실행해도 기록은 바뀌지 않는다.
- 결과 읽기: `[복사 예정]`/`[복사함]` 정상 · `[이미 있음]` 할 일 없음 · `[못 찾음]` 배포 사이트에서 다시 등록
- 맨 위의 `missing ScriptRunContext` 경고는 웹 화면 밖에서 실행해서 나는 것이라 무시한다.
- 팀 규칙: 시연용 케이스·영상은 **배포 사이트에서 등록**한다. (파일이 서버에 바로 저장됨)

### 2-5. AI 모델 파일 올리기 (12/2)
AI 종양 분할(MobileSAM, `core/ai_seg.py`)은 서버에서 PyTorch 없이 `onnxruntime`만 쓴다.
모델 파일 2개는 용량 때문에 Git에 올리지 않고(`.gitignore`의 `weights/`), 역할3이 맥에서 만든 파일을 받아 서버에 직접 올린다.

```bash
# (서버) 폴더 만들기
mkdir -p ~/1stTeamProject/weights
# (내 컴퓨터, 받은 파일이 있는 폴더에서)  ※ scp는 대문자 -P
scp -i ~/.ssh/swteamproject.pem -P 11183 mobile_sam_encoder.onnx mobile_sam_decoder.onnx ubuntu@s.jedutools.io:~/1stTeamProject/weights/
# (서버) 재시작
sudo systemctl restart pacs
```
- 파일 이름이 바뀌면(예: `(1)`이 붙음) 앱이 못 찾는다 → 원래 이름으로 바꿔서 올린다.
- 파일이 없으면 앱은 멈추지 않고 영상처리 7번에 "AI 모델 파일이 없습니다"를 보여 준다.
- 분류 AI(12/3, `core/ai_cls.py`)도 같은 방법으로 `cls_mobilenetv3.onnx`와 `cls_mobilenetv3.json`(판정 기준값 포함) 2개를 올린다. → `weights/`에 모두 4개

### 2-6. 메모리 재는 법
재시작 직후에는 최고치(peak)가 새로 시작되므로, 재시작 → 브라우저에서 AI 분류·분할을 끝까지 돌림 → 서버에서 측정.
```bash
free -h                                            # available(남은 메모리), Swap used
systemctl status pacs --no-pager | grep -i memory  # 앱 메모리, peak, swap, swap peak
```
판단 기준: `available` 300Mi 이상, 앱 `swap`이 수십 MB 수준이면 시연 가능.

### 2-7. 시연 전 체크리스트
- [ ] 서버 코드가 제출할 커밋인지 확인 (`git log --oneline -1`)
- [ ] `sudo systemctl restart pacs`로 메모리를 비우고 시작
- [ ] 시연할 환자로 영상처리 화면에서 AI 분류를 한 번 미리 켜 두기 (결과가 기억되어 시연 때 바로 나옴)
- [ ] 시연 중에는 한 사람만 조작하고, 한 환자로만 보여 주기
- [ ] 브라우저는 Ctrl+F5로 새로고침해 최신 화면 확인

## 3. 테스트 결과 (11/27~12/7)

| 확인 | 결과 |
|---|---|
| SSH 접속 | ✅ |
| 패키지 설치 (Python 3.14, OpenCV 5.1, Streamlit 1.67) | ✅ |
| 서버에서 pytest | ✅ 237 passed |
| 외부(휴대폰 LTE)에서 `http://s.jedutools.io:51183` 접속 | ✅ |
| 테스트 계정 로그인 | ✅ |
| DICOM 3명분 업로드 (11/28) | ✅ 436MB, 남은 디스크 2.9GB |
| 상시 실행 — SSH 종료 후에도 외부 접속 (11/28) | ✅ `active (running)`, 메모리 약 70MB |
| 재배포 — PR #21(뷰어·융합) 반영 (11/28) | ✅ 서버 pytest 315 passed |
| 재배포 — 공용 CT 캐시, 마우스 ROI, AI 분할(PR #29~#36) 반영 (12/2) | ✅ |
| AI 분할(MobileSAM ONNX, 입력 CT+PET) 서버 실행 (12/2) | ✅ 앱 메모리 1.2G(peak 1.2G), 남은 메모리(available) 640Mi, 스왑 44Mi |
| CASE-001 복구 스크립트 (12/2) | ✅ CT·PT·RTSTRUCT 2개 모두 `[이미 있음]`, 뷰어에서 정상 열림 |
| 재배포 — AI 결과 이력 저장(PR #37) 반영 (12/3) | ✅ 남은 디스크 2.6G (71% 사용) |
| 분류 AI(PR #42) + 분할 서버 실행 (12/3) | ⚠️ 앱 peak 1.6G, swap peak 574M (분류 입력을 원래 크기로 쌓아서) |
| 분류 메모리 수정(PR #47) 후 영상처리 화면만 사용 (12/7) | ❌ 앱 메모리 1.2G + 스왑 1.5G, swap peak 1.7G (스왑 2.0G 중 334Mi만 남음) → 4장 마지막 줄 |
| 메모리 수정(PR #49) 후 재시작 → 영상처리 분류+분할(CT+PET), 1명 사용 (12/7) | ✅ 앱 메모리 1G(peak 1.3G), 스왑 0 |
| 재배포 — AI 판정·판독 소견 초안(PR #50~#53) 반영 (12/8) | ✅ 서버 pytest 612 passed, `core/judge_rule.json` 적용(종양 기준 4.2배) 확인 |

#### 12/7 메모리 원인 측정 (STS_001: CT 267장 512×512, PET 267장 128×128, 영상처리 화면과 같은 순서로 core 함수 실행)

| 단계 | 수정 전 | 수정 후 |
|---|---|---|
| CT 읽은 직후 남은 메모리 | 875MB | 344MB |
| CT 읽는 순간 최고치 | 875MB | 345MB |
| 분류 추론 후 | 918MB | 436MB 안팎 |
| 분할 추론 1번 후 | 1,068MB | 484MB |
| 분할 추론 2번 후 | 1,328~1,364MB (돌릴 때마다 늘어남) | 484MB (더 늘지 않음) |
| 전체 최고치 | 1,364MB | 773MB |

## 4. 막힌 점과 해결

| 문제 | 원인 | 해결 |
|---|---|---|
| Streamlit 기본 포트(8501)로는 외부 접속 불가 | JCloud는 7777·80·443·3000·8080만 외부에 연결 | `--server.port 8080` 사용 |
| SSH 22번 포트가 아님 | JCloud는 내부 7777 → 외부 11183으로 SSH 연결 | `ssh -p 11183` |
| RAM 2GiB로 CT 로딩 시 부족 우려 | micro 사양 | 스왑 2GiB 추가, 앱 전체 공용 영상 캐시 최대 3개(`core/cache.py MAX_VOLUMES`) |
| 서버 Python이 3.14로 매우 최신 | Ubuntu 26.04 기본 | 사용 패키지 모두 3.14용 버전 제공 확인, 테스트 전체 통과 |
| 서버에서 데이터 받기 스크립트가 `Killed` | `idc-index`가 전체 영상 목록을 메모리에 올려 RAM 2GiB 초과 | 내 컴퓨터에서 받아 `tar`로 압축 후 `scp`로 업로드 (2-1) |
| 업로드 후 서버에서 CSV 2개가 `modified`로 표시 | Windows Git이 줄 끝을 CRLF로 바꾼 파일을 그대로 압축해 옮김 | `git checkout -- <파일>`로 되돌림 (안 하면 서버 `git pull`이 막힘) |
| SSH를 끊으면 앱도 꺼짐 | 터미널에서 직접 실행한 프로그램은 접속 종료 시 함께 종료 | systemd 서비스로 등록 (2-2) |
| 서버 pytest에서 `test_history_save_once` 실패 (11/28) | 테스트가 실제 `secrets.toml`의 서버 절대 경로 `storage_dir`을 써서 서버 폴더에 결과 PNG를 만듦 | 테스트에서 `at.secrets["storage_dir"]`를 따로 넣도록 수정 (PR #26), 생긴 PNG 삭제 |
| Windows에서만 처리 이력 테스트 실패 (11/28) | OpenCV `imwrite`/`imread`가 한글이 들어간 경로를 못 읽음 | `cv2.imencode`/`imdecode` + 파일 읽고 쓰기로 변경 (PR #27) |
| 로컬에서 등록한 케이스가 서버에서 안 열림 | 원본 파일은 등록한 컴퓨터에만 저장됨 (Firestore에는 경로만) | 복구 스크립트 (2-4), 시연용은 배포 사이트에서 등록 |
| AI 모델을 서버에서 돌릴 수 있을지 | PyTorch는 설치만 수 GB, 서버 디스크 여유 약 2.9GB·RAM 2GiB | ONNX로 바꿔 `onnxruntime`(약 73MB)만 설치, 모델 파일은 직접 업로드 (2-5) |
| 분류 AI를 켜면 순간 메모리 급증 (12/3) | PET 267장을 512×512 float32로 한꺼번에 쌓음 | 장마다 224로 줄인 뒤 쌓기 (역할3, PR #47) |
| 영상처리만 써도 스왑 1.7G까지 참 (12/7) | ① 리눅스(glibc)가 DICOM 읽을 때 쓰고 버린 메모리를 돌려주지 않음(볼륨 267MB인데 875MB 남음) ② onnxruntime이 추론에 쓴 메모리를 계속 붙잡아 분할할 때마다 늘어남 ③ `load_series`가 원본·디코딩·장 목록·볼륨을 동시에 들고 있어 순간 최고치가 볼륨의 약 3배 | ① `core/memory.py`의 `limit_heap_growth()`를 `app.py`에서 호출(mmap 기준 128KB 고정) ② `enable_cpu_mem_arena = False` ③ 볼륨을 먼저 잡고 장마다 채운 뒤 원본 픽셀을 바로 버림. 결과 최고치 1,364MB → 773MB (3장 표) |

## 5. 남은 일

- [x] 앱 상시 실행 (systemd) — 11/28
- [x] DICOM 데이터 서버에 올리기 — 11/28
- [x] 영상 원본 저장 폴더 절대 경로 — 11/28 (`/home/ubuntu/1stTeamProject/data/storage`)
- [x] 재배포 절차 정리 — 11/28 (2-3)
- [x] 다른 컴퓨터에서 등록한 케이스 복구 — 12/2 (2-4)
- [x] AI 모델 서버 배포·메모리 확인 — 12/2 (2-5)
- [x] 역할별 권한 표·권한 테스트 — 12/2 (`docs/permissions.md`)
- [x] 분류 AI 모델 서버 배포 — 12/3
- [x] 서버 메모리 원인 찾기·수정 — 12/7 (3장, 4장)
- [ ] 역할별 테스트 계정으로 외부 접속 검증 시나리오 실행·기록
- [ ] 최종 제출 전: 서버를 `main` 최종 커밋으로 재배포, 커밋 SHA 기록
