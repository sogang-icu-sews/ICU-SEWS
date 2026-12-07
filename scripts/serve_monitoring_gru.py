"""Serve one real monitoring model with single, batch and SHAP endpoints."""

import json
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
from explain_monitoring_gru import explain, reference_windows
from fastapi import FastAPI, HTTPException, Request

from icu_sews.api.main import base_predict, health, lifespan, log_requests
from icu_sews.api.schemas import HealthResponse, PredictionRequest
from sews_batch import batch_router
from sews_batch.clinical import ClinicalPrediction, ClinicalRequest, score_window

background = lru_cache(maxsize=1)(reference_windows)
explain_lock = Lock()
torch.set_num_threads(1)


app = FastAPI(title="ICU SEWS monitoring API", lifespan=lifespan)
app.middleware("http")(log_requests)
app.get("/health", response_model=HealthResponse)(health)
policies = json.loads(Path(__file__).with_name("warning_thresholds.json").read_bytes())


class MonitoringPrediction(ClinicalPrediction):
    warning_threshold: float | None = None


@app.post("/predict", response_model=MonitoringPrediction)
def predict(payload: ClinicalRequest, request: Request):
    result = base_predict(payload, request)
    values = result.model_dump()
    if not result.is_mock and result.threshold is not None:
        policy = policies.get(result.model_version)
        if not policy or policy["alert"] != result.threshold:
            raise HTTPException(503, "모델 버전과 경보 설정이 일치하지 않습니다.")
        warning = policy["warning"]
        values["warning_threshold"] = warning
        if not result.alarm and result.risk_score >= warning:
            values["risk_level"] = "warning"
    return MonitoringPrediction(**values, sofa_score=score_window(payload))


@app.post("/explain")
def explain_last_window(payload: PredictionRequest, request: Request):
    service = request.app.state.predictor
    predictor = service.gru_predictor
    explain_model = explain
    if service.model_type in {"lstm", "ensemble"}:
        from explain_monitoring_sequence import explain_sequence

        predictor = service.ensemble_predictor
        explain_model = explain_sequence
    if service.mock_mode or predictor is None:
        raise HTTPException(503, "실제 예측 모델이 필요합니다.")
    prediction = base_predict(payload, request)
    records = [row.model_dump(by_alias=True) for row in payload.observations]
    latest = {**prediction.model_dump(), "ICULOS": records[-1]["ICULOS"]}
    # Permutation SHAP uses a seeded random generator; serialize explanation calls.
    with explain_lock:
        result = explain_model(predictor, records, background(), latest)
    return {**result, "patient_id": payload.patient_id}


app.include_router(batch_router(predict, MonitoringPrediction))
