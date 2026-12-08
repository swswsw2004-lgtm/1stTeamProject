# 🩻 PET/CT 융합 기반 교육용 웹 PACS

초급프로젝트 PBL 분반 Term Project · 4인 팀

암 환자의 CT와 PET 영상을 웹에서 등록·검색·조회하고, 두 영상을 겹쳐 보며 **AI로 종양이 있는 장을 찾고(분류) 종양 경계를 그린 뒤(분할) 판정과 판독 소견 초안**까지 만드는 **교육용** PACS입니다.

> ⚠️ 교육용 모의 케이스입니다. 분석 수치와 AI 결과는 진단·임상 결과가 아닙니다.
> 데이터: TCIA Soft-tissue-Sarcoma, DOI 10.7937/K9/TCIA.2015.7GO2GSKS, CC BY 3.0 (자세한 내용: `data/README.md`)

| 항목 | 내용 |
|---|---|
| 배포 주소 | **http://s.jedutools.io:51183** (JCloud, 상시 실행) |
| 시연 계정 | 역할별 3개 (등록 담당자 · 검토 담당자 · 관리자). 이메일·비밀번호는 **LMS 제출물에만** 적습니다 |
| 개발 | Python 3.11 이상 · Streamlit 1.67 |
| 로그인 / DB | Firebase Authentication / Cloud Firestore |
| AI | MobileNetV3-Small 분류 + MobileSAM 분할 (ONNX, 서버는 CPU만 사용) |
| 배포 | JCloud (Ubuntu, systemd 서비스) — `docs/deploy.md` |

---

## 주요 기능

### 화면 (로그인 후 홈에서 아이콘으로 이동)

| 화면 | 할 수 있는 일 | 사용 역할 |
|---|---|---|
| 📋 워크리스트 | 검사 목록에서 환자를 고르고 판독 상태와 판독문 미리 보기 | 검토 담당자 · 관리자 |
| 🖥️ 판독 뷰어 | 1×1·2×2·3×3 격자, MPR, PET/CT 겹쳐 보기, 마우스 ROI, **AI 분류·분할·판정**, 판독문 작성·판독 완료 | 검토 담당자 · 관리자 |
| 🗂️ 케이스 | 모의 케이스 등록, CT·PET·RTSTRUCT 영상 업로드와 검색 | 모든 역할 |
| 🩻 뷰어 · PET/CT 융합 | 영상 보기, 창(window) 조절, 확대, CT 위에 PET 겹쳐 보기, 정답 종양 윤곽 | 모든 역할 |
| 🧪 영상처리 · ROI | 영상처리 알고리즘 3종(CLAHE · Bilateral · Otsu), ROI 통계, AI 분류·분할, 종양 면적·부피, 처리 이력 저장·재현 | 검토 담당자 · 관리자 |
| 📝 검토 업무 | 배정된 케이스 검토, 메모와 요약 리포트, 상태 변경(배정 → 검토 중 → 완료 → 재검토) | 검토 담당자 · 관리자 |
| 📊 진행 현황 | 전체 케이스 진행 현황과 통계 | 관리자 |

역할별로 보이는 메뉴와 할 수 있는 일은 `docs/permissions.md`의 권한 표를 따릅니다. 권한은 **메뉴 → 화면 → 저장 함수** 세 곳에서 확인하고, 거절된 요청은 DB와 저장 폴더에 아무것도 쓰지 않습니다.

### AI 기능 (영상 입력 → AI 추론 → 결과 표시)

```
CT·PET 영상 ─▶ ① 분류: 종양이 있는 장 찾기 ─▶ ② 분할: 박스 안 종양 경계 ─▶ ③ 판정·판독 소견 초안
               MobileNetV3-Small            MobileSAM                    분할 결과 + PET 섭취 규칙
```

| 단계 | 모델 / 방법 | 출처 | 입력 → 결과 |
|---|---|---|---|
| ① 분류 | MobileNetV3-Small (ImageNet 사전학습 → TCIA STS 전이학습, ONNX) | torchvision · `scripts/train_cls.py` | CT 전체 장 → 장마다 종양 확률, 최고 확률 장으로 이동 |
| ② 분할 | MobileSAM (사전학습, ONNX) | https://github.com/ChaoningZhang/MobileSAM | 사용자가 그린 ROI 박스 + CT/PET/CT+PET → 종양 마스크 |
| ③ 판정 | 분할 면적·모델 점수·PET 섭취 비율·CT HU 규칙 (`core/ai_judge.py`) | 기준값: `core/judge_rule.json` | 종양 의심 / 없음 / 불확실 + 판정 이유 + 판독 소견 초안 |

- **평가:** 환자 단위로 학습·검증·시험을 나눠, 기준값은 검증 환자로만 정합니다. 분류 검증 AUC 0.941, 판정 규칙은 시험 환자 8명에서 정확도 0.875입니다. (`scripts/eval_cls.py`, `scripts/eval_judge.py`)
- **정답(RTSTRUCT)은 평가 기준으로만** 씁니다. AI 결과와 겹침 정도(Dice)를 비교해 "잘된 사례 / 안된 사례"를 나누고, 처리 이력에 모델 이름·버전·출처와 함께 저장해 다시 실행했을 때 같은 결과가 나오는지 확인할 수 있습니다.
- **한계:** 학습 데이터가 한 데이터셋(연부조직육종, 환자 수 적음)이라 다른 부위·장비에서는 성능을 보장하지 않습니다. 분할 결과는 박스 위치에 따라 달라지고, 판정이 "불확실"이면 소견 초안을 만들지 않습니다.
- 모델 파일은 용량 때문에 Git에 올리지 않습니다 (`weights/`, 받는 방법은 `docs/deploy.md` 2-5). 파일이 없으면 앱은 멈추지 않고 안내 문구를 보여 줍니다.

---

## 폴더 구조
```
app.py          진입점 (로그인 · 홈 아이콘 · 메뉴)
pages/          화면 7개 (Streamlit 멀티페이지)
core/           핵심 로직 (로그인·권한·DB·DICOM·융합·영상처리·AI·업무 흐름)
tests/          pytest 자동 테스트 (600개 이상, GitHub Actions에서 PR마다 실행)
scripts/        데이터 받기·계정 만들기·AI 학습/평가·서버 복구 스크립트
docs/           설계·배포 문서
data/           시연 데이터 (영상은 Git 제외, data/README.md 참고)
weights/        AI 모델 파일 (Git 제외)
```

## 문서

| 문서 | 내용 |
|---|---|
| `docs/permissions.md` | 역할별 화면·기능 권한 표, 3단계 잠금, 권한 테스트 |
| `docs/firestore.md` | Firestore 컬렉션·필드 설계 |
| `docs/deploy.md` | JCloud 배포 순서, 재배포, 모델 올리기, 메모리 측정, 시연 전 체크리스트, 막힌 점과 해결 |
| `data/README.md`, `data/DATA_NOTES.md` | 데이터 출처·범위·받는 방법, DICOM 태그 해석 |
| `PROJECT_CONTEXT.md` | 팀 공통 맥락 |

---

## 1. 설치 (처음 한 번)
Git Bash 기준입니다.
```bash
git clone https://github.com/swswsw2004-lgtm/1stTeamProject.git
cd 1stTeamProject
git switch dev

python -m venv .venv               # Windows에서 python이 없다고 나오면: py -m venv .venv
source .venv/Scripts/activate      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
프롬프트 앞에 `(.venv)`가 보이면 가상환경이 켜진 상태입니다. **Git Bash를 새로 열 때마다** `source .venv/Scripts/activate`를 다시 실행하세요.

## 2. 비밀 설정 파일
`.streamlit/secrets.toml.example`을 복사해 `.streamlit/secrets.toml`을 만들고 값을 채웁니다. (팀 메신저로 받은 파일을 넣어도 됩니다)
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```
**secrets.toml과 서비스 계정 JSON은 절대 커밋하지 않습니다.** (`.gitignore`로 제외됨)

## 3. 계정 만들기
Firebase Authentication 계정과 Firestore `users/{uid}`(이름·역할)를 한 번에 만듭니다. 저장소 맨 위 폴더에서 실행합니다.
```bash
python scripts/create_user.py --email reviewer1@test.com --name 검토자1 --role reviewer
```
- 역할: `registrar`(등록 담당자) / `reviewer`(검토 담당자) / `admin`(관리자)
- 비밀번호는 명령어에 쓰지 않고, 실행하면 입력합니다 (6자 이상, 화면에 안 보임).
- 이미 있는 이메일이면 비밀번호는 그대로 두고 이름·역할만 다시 저장합니다.

## 4. 실행 · 테스트
```bash
streamlit run app.py     # http://localhost:8501
pytest -q                # 전체 테스트
```

## 5. 데이터 · AI 모델
- DICOM 데이터: `data/README.md`를 참고해 `data/sts/`에 받습니다.
- AI 모델: 팀 메신저로 받은 파일 4개를 `weights/`에 넣습니다. (`mobile_sam_encoder.onnx`, `mobile_sam_decoder.onnx`, `cls_mobilenetv3.onnx`, `cls_mobilenetv3.json`)

## 6. 배포 (JCloud)
서버 정보, 설치 순서, 재배포 방법은 `docs/deploy.md`에 있습니다. `dev`에 새 코드가 merge되면 서버에서:
```bash
cd ~/1stTeamProject && source .venv/bin/activate
git pull && pytest -q && sudo systemctl restart pacs
```
`requirements.txt`가 바뀌었으면 `pip install --no-cache-dir -r requirements.txt`도 실행합니다.

## 7. 협업 규칙
- `main`: 제출·배포용 / `dev`: 통합 (기본 브랜치) / 작업: `feature/기능명`, 버그: `fix/내용`
- `main`, `dev`는 직접 push 금지 — PR로만 merge, PR마다 자동 테스트(pytest) 통과 필수
- 작업 시작 전 `git pull origin dev`로 최신 내용 받기
- 커밋 메시지는 무엇을 왜 바꿨는지 (예: `feat(auth): 이메일 로그인 추가`)
- 비밀 파일(secrets.toml, 서비스 계정 JSON, `.pem` 키)과 계정 비밀번호는 저장소·이슈·PR에 올리지 않습니다.
