# ICU Sepsis Early Warning System (SEWS)

PhysioNet Computing in Cardiology Challenge 2019의 ICU 시계열 데이터를 이용해 패혈증 위험을 조기에 예측하는 교육·연구용 End-to-End AI 프로젝트입니다.

> 이 저장소는 실제 진단이나 진료에 사용하는 의료기기가 아닙니다. 외부 검증과 의료진 검토 없이 임상 의사결정에 사용해서는 안 됩니다.

## 기본 설계

- 데이터: PhysioNet Challenge 2019 `training_setA`, `training_setB`
- 주 라벨: 공식 `SepsisLabel` — 이미 조기 예측 시점이 반영되어 있으므로 이중 시프트 금지
- 환자 ID: 데이터 출처와 파일명을 결합한 값(예: `A_p000001`)
- 데이터 분할: 환자 기준 Train/Validation/Test = 70/15/15, seed 42
- 관찰 창: 최근 24시간
- 모델: Logistic Regression 기준선 + XGBoost + GRU + Soft Voting
- 딥러닝: PyTorch
- 평가: AUROC, AUPRC, Sensitivity@95% Specificity, Brier Score, ECE, Utility Score
- 실험 관리: 로컬 MLflow
- 서비스: FastAPI + Streamlit
- 환경: Python 3.10, uv, Docker Compose, Ruff, Pytest

## 팀 역할

| 이름 | 역할 | 책임 |
|---|---|---|
| 정상민 | 데이터·임상 로직 | EDA, 환자 분리, 결측 처리, 특징 추출, qSOFA·가용 SOFA |
| 이택훈 | 머신러닝·딥러닝 | XGBoost, GRU, 앙상블, 평가, Calibration, SHAP |
| 김진호 | 백엔드 | FastAPI, 스키마, 모델 서빙, 테스트, 추론 지연 측정 |
| 임경수 | 프론트엔드 | Streamlit, 임상 시각화, 경보 UI, API 연동 |

세부 담당 파일과 해야 할 작업은 [`docs/FILE_GUIDE.md`](docs/FILE_GUIDE.md), 협업 규칙은 [`docs/COLLABORATION.md`](docs/COLLABORATION.md)를 참고합니다.

## 빠른 시작

### 대시보드와 실제 모델 세 개 실행

Docker Desktop 또는 Docker Engine과 Compose v2를 실행한 뒤, 이 브랜치를 받은 폴더에서 아래 명령을 실행합니다.

```bash
docker compose up
```

세 모델이 준비되면 [대시보드](http://localhost:8501)에서 환자 PSV를 업로드합니다. Python 설치, 모델 파일 복사, 환경 변수 설정은 필요 없습니다. 첫 빌드에는 인터넷이 필요합니다. CPU용 라이브러리를 설치하고, SHAP에 쓰는 공개 개발 데이터 12건을 [PhysioNet Challenge 2019 v1.0.0](https://physionet.org/content/challenge-2019/1.0.0/)에서 받아 체크섬을 확인합니다. 이후 같은 이미지로 재실행할 때는 빌드 캐시를 사용합니다.

| 서비스 | 로컬 주소 |
|---|---|
| 대시보드 | http://localhost:8501 |
| GRU API | http://localhost:8000/docs |
| LSTM API | http://localhost:8001/docs |
| 앙상블 API | http://localhost:8002/docs |

상태 확인은 `docker compose ps`, 종료는 `docker compose down`을 사용합니다. 기존 서버가 포트를 사용 중이면 해당 서버를 종료하거나 저장소 루트의 `.env`에서 `GRU_PORT`, `LSTM_PORT`, `ENSEMBLE_PORT`, `DASHBOARD_PORT`를 변경합니다. 각 API의 `/health`에서 `model_loaded: true`, `mock_mode: false`를 확인할 수 있습니다.

### 1. 로컬 개발 환경

```bash
uv sync --group dev
cp .env.example .env
```

Windows PowerShell에서는 다음 명령을 사용할 수 있습니다.

```powershell
uv sync --group dev
Copy-Item .env.example .env
```

### 2. 테스트와 코드 검사

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## 데이터 배치

원본 데이터는 Git에 올리지 않습니다. 다운로드한 파일은 다음 경로에 둡니다.

```text
data/raw/
├── training_setA/
│   ├── p000001.psv
│   └── ...
└── training_setB/
    ├── p100001.psv
    └── ...
```

PSV 파일 하나가 환자 한 명이며 각 행은 1시간의 기록입니다. 같은 환자의 데이터가 서로 다른 데이터 분할에 포함되지 않도록 합니다.

## 저장소 구조

```text
configs/                 데이터·모델·서비스 설정
data/                    원본·중간·전처리 데이터(내용은 Git 제외)
artifacts/               모델·보정기·임계값(내용은 Git 제외)
src/icu_sews/data/       데이터 로딩과 환자 분할
src/icu_sews/features/   임상 점수와 Sliding Window 특징
src/icu_sews/models/     XGBoost, GRU, 앙상블
src/icu_sews/evaluation/ 평가·Calibration
src/icu_sews/api/        FastAPI 서버
src/icu_sews/dashboard/  Streamlit 대시보드
tests/                   자동 테스트
docs/                    설계·API·파일별 작업 문서
```

## 핵심 원칙

1. 환자 ID 기준으로 데이터를 먼저 분리한다.
2. 대치값·스케일러·Calibration은 학습 데이터 또는 지정된 검증 데이터에서만 학습한다.
3. 예측 시각 이후의 데이터를 특징에 사용하지 않는다.
4. 공식 `SepsisLabel`을 다시 6시간 이동시키지 않는다.
5. 대시보드는 모델을 직접 로드하지 않고 API만 호출한다.
6. 완전한 SOFA 계산에 필요한 변수가 없으면 `계산 불가`로 표시한다.

## 현재 상태

GRU v1~v3 학습 과정, v2 + Platt 선택 근거, 최종 test 성능과 환자 단위 95% 신뢰구간은
[GRU 실험·최종 평가 보고서 (2026-11-12)](docs/GRU_EXPERIMENT_REPORT_2026-11-12.md)에 정리했습니다.
최종 AUROC는 **0.76316 (95% CI 0.74422–0.78153)**,
Utility는 **0.12141 (0.09736–0.14558)**입니다. 감지율과 병원별 경보 부담의 한계도 함께 보고합니다.

GRU는 [Colab 실행 노트북](https://colab.research.google.com/github/sogang-icu-sews/ICU-SEWS/blob/codex/gru-colab/notebooks/ICU_SEWS_GRU_Colab.ipynb)으로 학습할 수 있습니다.
별도 Python 3.10 GPU 환경, Drive 체크포인트, 환자 단위 5-fold 학습을 제공합니다.
이 경로는 데이터 담당의 새 **dev 85% / test 15%** 공통 분할을 사용하며,
아래 기존 로지스틱 기준선의 70/15/15 분할과 구분합니다.
데이터 준비·실행·검증 범위는 [GRU_COLAB.md](docs/GRU_COLAB.md)를 참고합니다.
v2 + Platt 선택 이후에는 [최종 학습·test 평가 Colab 노트북](https://colab.research.google.com/github/sogang-icu-sews/ICU-SEWS/blob/codex/gru-colab/notebooks/ICU_SEWS_GRU_Final.ipynb)을 사용합니다.
최종 GRU 학습, 별도 환자로 Platt·경보 임계값 설정, 고정 test 평가 순서를 제공하며
설계와 재개 방법은 [GRU_FINAL.md](docs/GRU_FINAL.md)에 설명합니다.
최종 파이프라인은 합성 데이터로 코드 검증했고, 사용자가 공유한 Colab 최종 test·bootstrap 결과를 위 보고서에 기록했습니다.

원본 PSV로 로지스틱 회귀 기준선을 학습하는 실행기를 제공합니다.
설치·실행·평가 규칙은 [`docs/LOGISTIC_BASELINE.md`](docs/LOGISTIC_BASELINE.md)를 참고합니다.

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-baseline.txt
.venv\Scripts\python.exe scripts/train_logistic.py
```

API는 아직 Mock 예측 경로를 사용합니다. 학습 산출물의 실제 API 연결과 임상 적용 검증은 별도 단계입니다.

### 환자 기록 분석

`Start-ICU-SEWS.cmd`를 실행한 뒤 환자별 PSV 또는 CSV 파일을 업로드하고 세 모델 계산을 시작합니다. 계산 후 환자 상세에서 시간별 위험도와 경보 전환, 여섯 생체신호의 최근 24시간 추이를 확인할 수 있습니다.
