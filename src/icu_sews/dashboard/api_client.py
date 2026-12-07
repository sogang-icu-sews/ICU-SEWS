"""HTTP client used by the Streamlit dashboard.

The dashboard communicates through FastAPI and never loads model files directly.
"""

import os
from typing import Any

import httpx

API_URL = os.getenv("SEWS_API_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL_URLS = {
    "GRU": API_URL,
    "LSTM": os.getenv("SEWS_LSTM_API_URL", "http://127.0.0.1:8001").rstrip("/"),
    "앙상블": os.getenv("SEWS_ENSEMBLE_API_URL", "http://127.0.0.1:8002").rstrip("/"),
}
HEALTH_TIMEOUT = 5.0
PREDICT_TIMEOUT = 10.0


def _request_json(
    method: str,
    path: str,
    *,
    model: str = "GRU",
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Request JSON with bounded retries for transient connection/server failures."""
    timeout = HEALTH_TIMEOUT if path == "/health" else PREDICT_TIMEOUT
    last_error: Exception | None = None

    if path == "/predict_batch":
        timeout = 120.0
    for attempt in range(2):
        try:
            response = httpx.request(
                method,
                f"{MODEL_URLS[model]}{path}",
                json=payload,
                timeout=timeout,
            )
            # Retry transient server errors once; surface client errors immediately.
            if response.status_code >= 500 and attempt == 0:
                continue
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError(f"{path} 응답은 JSON 객체여야 합니다.")
            return data
        except (httpx.TimeoutException, httpx.TransportError) as error:
            last_error = error
            if attempt == 1:
                raise
        except httpx.HTTPStatusError:
            raise

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"{path} 요청이 완료되지 않았습니다.")


def get_health(model: str = "GRU") -> dict[str, Any]:
    """Read API readiness information."""
    return _request_json("GET", "/health", model=model)


def predict(payload: dict[str, Any], model: str = "GRU") -> dict[str, Any]:
    """Request one patient prediction."""
    return _request_json("POST", "/predict", model=model, payload=payload)


def predict_batch(windows, model):
    return _request_json("POST", "/predict_batch", model=model, payload={"patients": windows})
