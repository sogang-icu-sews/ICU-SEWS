# Ensemble v2: 검증 설계 수정 및 Colab 재학습

작성: 2026-12-09. 기존 `ens_v1`, 배포 API, 최종 GRU, 데이터/전처리 모듈은 그대로 보존한다.
이번 변경은 **새 학습 절차와 노트북**이며, 새 실제 학습 성능을 보고하는 문서가 아니다.

[Colab에서 열기](https://colab.research.google.com/github/sogang-icu-sews/ICU-SEWS/blob/model/ensemble-v2-validation/notebooks/ICU_SEWS_Ensemble_V2.ipynb)

## 수정한 문제

기존 앙상블은 전체 dev 5-fold에서 OOF를 생성했다. 가중치 선택에 사용하는 fold 0~3의
OOF 예측을 만든 모델도 fold 4를 학습에 포함했다. 따라서 fold 4를 나중에 보정/임계값용으로
나누더라도, 해당 환자의 정보가 이미 모델 및 가중치 선택 과정에 간접적으로 들어가 있었다.
또한 fold 3으로 고른 하이퍼파라미터를 모든 OOF fold에 공통 적용했으므로, fold 3의
OOF 점수를 완전히 독립적인 검증 성능으로 해석할 수 없었다.

새 절차는 아래처럼 **하이퍼파라미터·학습 길이 선택까지 OOF 평가 환자를 제외**한다.
모델 구조, 입력 피처, 공식 라벨, 24시간 창, 탐색 범위, AUPRC 목적함수는 유지한다.
입력·라벨 오류를 고쳤다는 의미가 아니며, 이번 수정만으로 목표 AUROC 0.82나 AUPRC 0.4
달성을 보장하지 않는다.

## 환자 역할과 학습 순서

`final_gru.roles_for`의 기존 환자 배정을 그대로 사용한다. 환자 분할 seed는 기존 42다.

| 단계 | 학습/선택에 사용하는 환자 | 제외되는 환자 |
|---|---|---|
| OOF k용 탐색, k=0~3 | 0~3 중 k를 뺀 3개 fold. 가장 큰 번호를 inner validation, 나머지 2개를 inner train으로 사용 | k, fold 4, test |
| OOF k용 재학습 | 위 3개 fold 전체, inner 탐색에서 고른 epoch/round 수 고정 | k, fold 4, test |
| OOF k 예측 | k 환자만 예측 | 예측 시 모델/설정 갱신 없음 |
| 앙상블 가중치 선택 | 0~3의 OOF와 라벨, logit 가중합, AUPRC 최대화 | fold 4, test |
| 최종 base 모델 탐색 | fold 0~2 inner train, 3 inner validation | fold 4, test |
| 최종 base 모델 재학습 | 0~3 전체, 선택된 epoch/round 수 고정 | fold 4, test |
| Platt 학습 | fold 4의 기존 calibration 환자 절반 | threshold, test |
| 임계값 결정 | fold 4의 기존 threshold 환자 절반 | calibration, test |
| 선택 test 평가 | 고정된 전체 파이프라인 적용만 | 모델/보정/임계값 갱신 없음 |

- 모든 scaler·결측 처리 통계와 양성 가중치는 해당 단계의 **train 행**에서만 계산한다.
- 원본 `features.parquet`와 시퀀스 파일을 읽기만 한다. 기존 fold별 통계를 덮어쓰지 않는다.
- LightGBM 입력은 등록된 125개 피처이며 `ICULOS`를 제외한다. LSTM/GRU 입력은 기존 그대로다.
- 입력 로더가 row_id, 환자 경계, 시간 순서, 라벨, manifest, 전처리 모듈 해시를 검사한다.
  GPU 창도 출시된 전처리 함수와 표본 비교한다. 이 검사는 전체 피처를 원자료에서 다시
  생성하는 독립 감사까지 대체하지는 않는다.

## 성능표 해석

`base_nested_oof_metrics.csv`는 각 base 모델이 해당 OOF 환자를 설정 선택에서도 제외한
개발 성능이다. fold별 학습 크기는 최종 모델보다 작으며 이미 사용해온 dev 데이터다.

`weight_fit_diagnostic.json`은 **OOF 라벨로 가중치를 맞춘 뒤 같은 행에서 계산한 학습 진단값**이다.
독립적인 앙상블 CV 성능이 아니다. 단순히 이 OOF를 다시 나눠 가중치만 교차검증해도,
다른 OOF 모델의 학습 데이터에 평가 환자가 포함될 수 있어 완전한 독립 평가가 되지 않는다.
독립 앙상블 nested CV가 필요하면 outer 평가 환자를 모든 내부 OOF 모델·탐색·가중치 학습에서
제외하는 별도 전체 중첩 평가가 필요하다. 이번 버전은 그런 성능표를 만들어 주장하지 않는다.

fold 4의 보정·임계값 결과도 설정을 반복 선택하는 검증 점수로 사용하지 않는다.
기존 test는 이전 실험에서 이미 확인했으므로 결과에는 **재사용 holdout**이라고 기록한다.
실행을 새 이름으로 만든다고 그 test가 새로 독립적인 test가 되지는 않는다.

## Colab 실행

1. 노트북을 열고 T4 GPU 런타임을 선택한다.
2. `SOURCE_ROOT`에 기존 전처리 산출물의 `data/`, `artifacts/`가 있는 경로를 지정한다.
   기본값은 `/content/drive/MyDrive/capston`이다.
   해당 폴더에 입력이 없으면 `SEWS_GRU/prepared` 등 Drive 상위 폴더를 탐색한다.
   완전한 입력 폴더가 하나일 때만 자동 선택한다. 여러 개라면 직접 `SOURCE_ROOT`를 지정한다.
   GRU 전용 prepared에 `features.parquet`가 없다면 원래 앙상블용 피처 테이블이 추가로 필요하다.
3. `RUN_NAME='ens_v2_validation'`, `SMOKE=False`를 기본으로 위에서부터 실행한다.
   빠른 동작 점검이 필요하면 먼저 `SMOKE=True`로 실행한다. 표본 dev 환자만 사용하고
   결과는 `ens_v2_validation_smoke`에 저장하며 실제 test는 평가하지 않는다.
4. 본 학습 결과는 `/content/drive/MyDrive/SEWS_ENSEMBLE/ens_v2_validation`에 저장된다.
5. 기본 실행은 최종 모델·가중치·Platt·임계값 고정까지다. test는 기본적으로 꺼져 있다.
   실험 설정을 확정하고 재평가가 필요할 때만 마지막 셀의 `OPEN_REUSED_TEST=True`를 사용한다.

필수 입력:

```text
SOURCE_ROOT/
  data/seq_values.npy
  data/seq_row_start.npy
  data/eval_meta.parquet
  data/features.parquet
  data/gru_static.parquet          # 선택; 없으면 features에서 정적 변수 로드
  artifacts/preprocess_config.json
  artifacts/feature_registry.json
  artifacts/seq_meta.json
  artifacts/patient_split.csv
```

Python은 별도 **3.10**, PyTorch 2.8.0 CUDA 12.6 환경을 사용한다.
첫 실행 코드 커밋을 Drive `v2_code_pins/`에 고정한다. 입력 캐시는 파일 해시로 검증한다.

## 실행 시간 및 재개

기본 탐색 예산은 문맥당 LightGBM 25/LSTM 15/GRU 15 trials다.
OOF 4개 + 최종 1개 문맥이므로 총 275 trials, 이후 각 문맥의 base 모델 3개 재학습 및
앙상블 가중치 200 trials가 수행된다. 이전보다 오래 걸리며 Colab 여러 세션이 필요할 수 있다.
모델 학습 시간의 상한을 보장하지 않는다. 예산을 줄이려면 **첫 실행 전** 설정하고 문서화한다.

- 완료한 trial은 JSON에 저장하고, 완료한 모델·예측은 해시와 함께 재사용한다.
- 연결이 끊긴 **진행 중 trial 또는 모델은 처음부터 다시 학습**한다. epoch 중간 복구는 지원하지 않는다.
- trial마다 번호 기반 sampler seed를 적용하므로 완료 trial을 재사용해도 다음 탐색 제안이 유지된다.
  GPU 종류/연산에 따른 미세한 수치 차이까지 동일함을 보장하지는 않는다.
- 재접속하면 준비 셀부터 실행한다. 완료 결과를 다시 학습할 필요는 없다.
- 같은 실행 이름에서 입력·코드·패키지 버전·설정이 달라지면 중단한다.
- `ens_v1` 경로나 기존의 출처 불명 비어 있지 않은 폴더에는 쓰지 않는다.
- `frozen.json` 이후에는 모델·보정·임계값 변경을 금지한다. test 재실행은 완료된 결과를 재사용한다.
- 동일 결과 폴더를 두 런타임에서 동시에 실행하지 않는다.

## 주요 산출물

| 파일 | 용도 |
|---|---|
| `patient_roles.csv` | 환자별 기존 train/calibration/threshold/test 역할 |
| `oof_0/`~`oof_3/` | 내부 탐색 기록, 전처리 통계, 재학습 모델, 해당 fold 예측 |
| 각 문맥의 `membership.json` | train/inner validation/OOF 평가 행 해시·환자 수·fold 기록 |
| `final/` | 0~3으로 재학습한 3개 모델, 설정, 전처리 |
| `base_nested_oof_metrics.csv` | base 모델별 nested 선택 OOF 개발 성능 |
| `weight_training_oof.parquet` | 0~3만 포함한 가중치 학습용 OOF |
| `weight_fit_diagnostic.json` | 독립 검증이 아닌 가중치 학습 진단값 |
| `weights.json`, `platt.json`, `threshold.json` | 고정된 앙상블·보정·경보 정책 |
| `frozen.json`, `run_identity.json` | 입력·설정·코드·버전 및 산출물 무결성 기록 |
| `test_summary.json`, `test_calibration.png` | 선택 실행한 재사용 test 성능/보정 그래프 |
| `test_predictions.parquet` | 환자 단위 bootstrap 등에 사용할 예측/라벨/행 키 |

원본 `ens_v1` 및 배포 번들은 수정하지 않는다. 새 출력 형식은 기존 API 번들을 자동 대체하지
않으며, 채택 후 별도 내보내기·추론 동일성 검증을 거쳐 백엔드에 연결해야 한다.

## 구현 및 검사

- 실행: `scripts/train_ensemble_v2.py`
- 환자 분리/탐색/보정/잠금: `src/icu_sews/models/ensemble_v2.py`
- 기존 모델·창·탐색 범위를 분리한 엔진: `src/icu_sews/models/ensemble_v2_engine.py`
- 테스트: `tests/test_ensemble_v2.py`

테스트는 합성 데이터로 실제 LightGBM·LSTM·GRU를 작게 학습하며, 내부 선택/OOF/보정/test 분리,
학습 외 데이터 변경에 대한 scaler 불변성, 중단 후 재개, ens_v1 보호, frozen 파일 변경 거부,
명시적 test 실행, Colab 셀 문법을 확인한다. 실제 전체 데이터 GPU 학습은 Colab에서 실행한다.
