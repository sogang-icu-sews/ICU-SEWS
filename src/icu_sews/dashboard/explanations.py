"""Fetch a calibrated SHAP explanation matching the selected patient and prediction."""

from typing import Any

import httpx

from icu_sews.dashboard.api_client import MODEL_URLS


def explain_model(payload: dict[str, Any], model: str) -> dict[str, Any]:
    """SHAP can take longer than ordinary inference. Do not retry costly requests."""
    response = httpx.post(f"{MODEL_URLS[model]}/explain", json=payload, timeout=180.0)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("SHAP 응답 형식을 확인하세요.")
    return data


def fetch_last_explanation(patient_id, frame, latest, model="GRU"):
    # Apply the same 24-hour and gap boundaries as the last history request.
    window = frame.tail(24)
    breaks = window.index[window.ICULOS.diff().gt(1)]
    if len(breaks):
        window = window.loc[breaks[-1] :]
    records = window.astype(object).where(window.notna(), None).to_dict("records")
    result = explain_model({"patient_id": patient_id, "observations": records}, model)
    if (
        result.get("patient_id") != patient_id
        or result.get("hour") != latest["ICULOS"]
        or result.get("model_version") != latest["model_version"]
        or result.get("risk_score") != latest["risk_score"]
    ):
        raise ValueError("설명의 환자·시점·모델 또는 위험도가 현재 예측과 다릅니다.")
    return result
