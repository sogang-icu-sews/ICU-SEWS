# 파일별 작업 및 담당자

이 문서는 “누가 어느 파일에서 무엇을 했고 다음에 무엇을 해야 하는지”를 추적하기 위한 기준 문서다. 새 파일을 추가하거나 책임이 바뀌면 같은 Pull Request에서 이 문서를 수정한다.

## 앙상블 v2 검증 설계 수정 (2026-12-09)

기존 ens_v1을 보존하는 새 학습 흐름은 [실행·검증 설계 안내](ENSEMBLE_V2_VALIDATION.md)를 따른다.

| 파일 | 역할 | 다음 작업 | 담당 |
|---|---|---|---|
| `notebooks/ICU_SEWS_Ensemble_V2.ipynb` | Python 3.10 Colab 학습, 보정, 임계값, 선택 test | 새 실행 결과 확인 | 모델 담당 |
| `scripts/train_ensemble_v2.py` | 독립 실행 진입점 | 노트북에서 실행 | 모델 담당 |
| `src/icu_sews/models/ensemble_v2.py` | fold 4 격리, nested base 탐색, 가중치 학습, 결과 고정 | 개발 결과 검토 | 모델 담당 |
| `src/icu_sews/models/ensemble_v2_engine.py` | 기존 3개 모델·전처리 창·탐색 범위 재사용 | GPU 학습 | 모델 담당 |
| `requirements-ensemble-v2.txt` | Colab 학습 의존성 | 고정 환경 유지 | 모델 담당 |
| `tests/test_ensemble_v2.py` | 환자 격리·재개·기존 결과 보호·test 잠금 검사 | CI 유지 | 모델 담당 |

## 공통·환경 파일

| 파일 | 초기 작성 내용 | 다음 작업 | 담당 |
|---|---|---|---|
| `README.md` | 프로젝트 개요, 기본값, 실행법, 팀 역할 | 실제 성능·최종 실행법 갱신 | 전원 |
| `pyproject.toml` | Python 3.10, 런타임·개발 의존성, Ruff/Pytest 설정 | 설치 검증 후 버전 잠금 | 전원 |
| `.python-version` | 기본 Python 3.10.13 지정 | 팀 환경 합의 시 수정 | 전원 |
| `.env.example` | API·모델·MLflow 환경 변수 예시 | 비밀값 없이 새 변수 문서화 | 김진호 |
| `.gitignore` | 환자 데이터, 모델, 로그, 비밀정보 제외 | 신규 생성물 반영 | 전원 |
| `docker-compose.yml` | API·대시보드 연결과 Health Check | MLflow 추가, 운영 리소스 제한 | 김진호·임경수 |
| `Dockerfile.api` | Python 3.10 API 이미지 | 의존성 계층·이미지 크기 최적화 | 김진호 |
| `Dockerfile.dashboard` | Streamlit 이미지 | 캐시·헬스체크 보완 | 임경수 |
| `.github/workflows/ci.yml` | Ruff와 Pytest CI | 커버리지·Docker 빌드 검사 | 전원 |
| `data/README.md` | 데이터 단계별 저장 원칙 | 출처·버전·체크섬·생성 명령 | 정상민 |
| `artifacts/README.md` | 모델 산출물 계약 | 최종 버전 배포 방식 | 이택훈·김진호 |

## 설정 파일

| 파일 | 초기 작성 내용 | 다음 작업 | 담당 |
|---|---|---|---|
| `configs/data.yaml` | 데이터 경로, 70/15/15, seed 42, 24시간 창, 공식 라벨 | 실제 처리 결과와 데이터 버전 추가 | 정상민 |
| `configs/model.yaml` | XGBoost+GRU+Soft Voting, Platt, 임시 경보값 | 검증 결과로 파라미터·임계값 갱신 | 이택훈 |
| `configs/serving.yaml` | API·지연 측정·UI 정책 | 실제 배포 조건 반영 | 김진호·임경수 |

## 데이터·특징 파일

| 파일 | 초기 작성 내용 | 다음 작업 | 담당 |
|---|---|---|---|
| `src/icu_sews/config.py` | YAML 설정 로더 | 설정 스키마 검증 | 공동 |
| `data/loaders.py` | 파일명 기반 환자 ID, PSV 로드·통합·정렬 | 40개 열·범위 검증, 대용량 최적화 | 정상민 |
| `data/split.py` | 계층화된 환자 단위 70/15/15 분할 | 분할 파일 저장·재사용 CLI | 정상민 |
| `features/clinical_scores.py` | 결측을 숨기지 않는 qSOFA | 가용 SOFA 구성요소와 검사 | 정상민 |
| `features/windows.py` | 환자별 인과적 rolling 통계 뼈대 | IQR, slope, ROC, CV, 결측 특징 | 정상민 |

## 모델·평가 파일

- [GRU 실험·최종 평가 보고서 (2026-11-12)](GRU_EXPERIMENT_REPORT_2026-11-12.md):
  v1~v3 학습 과정, 보정·경보 비교, 최종 test 성능·95% 신뢰구간, 해석과 후속 과제.

GRU Colab 학습 추가 파일(담당: 이택훈):

- `notebooks/ICU_SEWS_GRU_Colab.ipynb`: Drive 연결, Python 3.10 GPU 환경, 입력 준비, fold 학습·재개.
- `scripts/prepare_gru_colab.py`: 공식 ZIP에서 고정 환자 분할·전처리 기준으로 GRU 입력 생성.
- `scripts/train_gru.py`, `src/icu_sews/models/train_gru.py`: 환자 fold 검증, 학습·체크포인트·OOF 저장.
- `src/icu_sews/models/gru.py`: 가변 길이와 정적 정보를 지원하는 GRU.
- `requirements-gru-colab.txt`: Colab 학습의 Python 3.10 의존성 버전.
- `tests/test_gru_training.py`: 환자·시간 경계, padding, 재개 결과 일치 및 test 제외 검증.
- `docs/GRU_COLAB.md`: 데이터 준비, 실행, 재개, 평가 범위 안내.
- `notebooks/ICU_SEWS_GRU_Compare.ipynb`: v2/v3 보정·경보 비교용 독립 Colab 노트북.
- `scripts/compare_gru.py`, `src/icu_sews/evaluation/compare_gru.py`: 원래 fold 안의 환자 역할 분리, 보정·임계값 평가.
- `tests/test_gru_comparison.py`, `docs/GRU_COMPARISON.md`: 비교 절차 검증과 지표·평가 한계 정의.
- `notebooks/ICU_SEWS_GRU_Final.ipynb`: v2 최종 학습, Platt, 단일 경보 임계값, 고정 test 평가.
- `scripts/final_gru.py`, `src/icu_sews/models/final_gru.py`: 단계별 실행·재개·모델 고정·test 결과 저장.
- `tests/test_final_gru.py`, `docs/GRU_FINAL.md`: 최종 환자 역할 분리, 전처리·재개·test 평가 검증과 실행 안내.
- `notebooks/ICU_SEWS_GRU_Bootstrap.ipynb`, `scripts/bootstrap_gru.py`: 고정된 최종 예측으로 환자 단위 신뢰구간 계산.
- `src/icu_sews/evaluation/bootstrap_gru.py`, `tests/test_gru_bootstrap.py`, `docs/GRU_BOOTSTRAP.md`: 환자 복원추출·가중 지표·검증·해석.

LightGBM·LSTM·GRU 앙상블 추가 파일(담당: 정상민):

- [앙상블 보고서 (2026-11-24)](ENSEMBLE_REPORT_2026-11-24.md): Optuna 탐색, dev 5-fold 비교, 고정 test 평가.
- `notebooks/ICU-7_ensemble.ipynb`: 단일 모델 Optuna 탐색 → 5-fold OOF → 가중 앙상블 → 보정·임계값 → test (Colab T4).
- `data/models/train_ensemble.py`: 위 노트북과 같은 계산을 하는 스크립트 (셀 단위 실행 가능).
- `docs/ensemble/`: 5-fold·임계값 그룹·test 지표 CSV (환자별 데이터 없음).

로지스틱 회귀 기준선 추가 파일(담당: 이택훈):

- `src/icu_sews/models/logistic.py`: 중앙값 대치·표준화·로지스틱 회귀 Pipeline.
- `src/icu_sews/models/train_logistic.py`: 원본 검증, 공통 환자 분할 저장·재사용, 학습·평가·저장.
- `scripts/train_logistic.py`: 저장소 루트에서 실행하는 진입점.
- `configs/logistic.yaml`, `requirements-baseline.txt`: 기준선 설정·최소 의존성.
- `tests/test_logistic.py`: 누수 방지, 분할, 입력 검증, 학습 통합 테스트.
- `docs/LOGISTIC_BASELINE.md`: 실행법, 산출물, 평가 범위와 환경 제약.

| 파일 | 초기 작성 내용 | 다음 작업 | 담당 |
|---|---|---|---|
| `models/base.py` | 모델과 API 사이 예측 계약 | 모델 메타데이터·설명 계약 확장 | 이택훈·김진호 |
| `models/xgboost_model.py` | XGBoost fit/predict/save wrapper | CV, 튜닝, class weight, SHAP | 이택훈 |
| `models/gru.py` | 기본 GRU 네트워크 | Masking, 학습 루프, Focal Loss | 이택훈 |
| `models/ensemble.py` | Soft Voting 함수 | OOF 기반 가중치 선택 | 이택훈 |
| `evaluation/metrics.py` | AUROC, AUPRC, Brier, ECE | 공식 Utility·임계값·신뢰구간 | 이택훈 |
| `evaluation/calibration.py` | Platt Scaling wrapper | Isotonic 비교와 저장 | 이택훈 |

## 백엔드·프론트엔드 파일

| 파일 | 초기 작성 내용 | 다음 작업 | 담당 |
|---|---|---|---|
| `api/schemas.py` | 24시간 요청과 예측 응답 스키마 | 모든 변수 범위, 배치·설명 스키마 | 김진호 |
| `api/service.py` | 모델 생명주기와 명시적 Mock 예측 | 실제 모델·전처리·Calibration 연결 | 김진호·이택훈 |
| `api/main.py` | `/health`, `/predict` | `/predict_batch`, `/explain`, 로깅 | 김진호 |
| `dashboard/api_client.py` | API Health·Predict 호출 | 재시도·타임아웃·오류 분류 | 임경수 |
| `dashboard/app.py` | Mock 통합 화면과 위험도 요청 | 환자 목록, 상세, SHAP, Calibration | 임경수 |

## 테스트·문서 파일

| 파일 | 초기 작성 내용 | 다음 작업 | 담당 |
|---|---|---|---|
| `tests/test_data_loading.py` | 환자 ID와 시간 정렬 테스트 | setA/B·오류 파일·중복 검사 | 정상민 |
| `tests/test_clinical_scores.py` | qSOFA 경계값·결측 테스트 | SOFA 구성요소 테스트 | 정상민 |
| `tests/test_ensemble.py` | Soft Voting 계산 테스트 | 가중치·배열 오류 사례 | 이택훈 |
| `tests/test_api.py` | Health와 Predict 계약 테스트 | 배치·오류·실제 모델 테스트 | 김진호 |
| `docs/ARCHITECTURE.md` | 모듈 경계와 누수 방지 원칙 | 최종 Mermaid 다이어그램 | 전원 |
| `docs/API_CONTRACT.md` | 요청·응답 초안 | 백엔드/프론트 확정 계약 | 김진호·임경수 |
| `docs/COLLABORATION.md` | 브랜치·리뷰·커밋 규칙 | 팀 합의 사항 반영 | 전원 |


## LSTM / ens_v1 API integration (김진호)

- `src/icu_sews/models/lstm.py`: inference architecture matching ICU-7.
- `src/icu_sews/api/ensemble_loader.py`: frozen artifact/hash checks and CPU loading.
- `src/icu_sews/api/ensemble_predictor.py`: published preprocessing, raw logit blend, Platt, threshold.
- `src/icu_sews/api/ens_v1_manifest.json`: pinned model/preprocessing release hashes.
- `src/icu_sews/api/service.py`: model selection and shared sequence response/error conversion.
- `tests/test_ensemble_api.py`: actual-artifact inference and API regression checks.
- `docs/LSTM_ENSEMBLE_API.md`: environment variables, inference contract and validation.
