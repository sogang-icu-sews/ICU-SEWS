"""Patient file parsing and model prediction history."""

from collections.abc import Callable
from math import isfinite
from os import environ
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from icu_sews.dashboard.api_client import get_health, predict, predict_batch

MODELS = ("GRU", "LSTM", "앙상블")
ROSTER_FILE = (
    Path(
        environ.get(
            "SEWS_ROSTER_DIR", Path(__file__).resolve().parents[3] / "artifacts" / "monitoring"
        )
    )
    / "roster.json"
)


def read_observations(file, filename):
    frame = pd.read_csv(file, sep="|" if filename.lower().endswith(".psv") else ",")
    if frame.empty or "ICULOS" not in frame:
        raise ValueError("관찰값과 ICULOS 열이 필요합니다.")
    frame = frame.drop(columns="SepsisLabel", errors="ignore")
    for column in frame:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if np.isinf(frame.to_numpy(dtype=float)).any():
        raise ValueError("무한대인 관찰값을 확인하세요.")
    hours = frame.ICULOS
    if (
        hours.isna().any()
        or (hours < 1).any()
        or (hours % 1 != 0).any()
        or hours.duplicated().any()
    ):
        raise ValueError("ICULOS에는 중복 없는 양의 정수 시간이 필요합니다.")
    frame["ICULOS"] = hours.astype("int64")
    return frame.sort_values("ICULOS").reset_index(drop=True)


def fetch_gru_history(patient_id, frame, progress: Callable):
    return fetch_model_history(patient_id, frame, progress, "GRU")


def fetch_model_history(patient_id, frame, progress: Callable, model):
    """Build the last 24 ICU hours of history without using future observations."""
    health = get_health(model)
    if health.get("mock_mode") is not False or health.get("model_loaded") is not True:
        raise ValueError(f"실제 모델이 준비되지 않았습니다. {model} 서버 설정을 확인하세요.")
    history = []
    windows = observation_windows(patient_id, frame)
    for window in windows:
        result = predict(window, model=model)
        append_result(history, result, patient_id, model, window["observations"][-1]["ICULOS"])
        progress(len(history) / len(windows))
    return history


def observation_windows(patient_id, frame):
    records = frame.astype(object).where(frame.notna(), None).to_dict("records")
    hours = frame.ICULOS
    targets = set(frame.index[hours > hours.iloc[-1] - 24])
    start = 0
    windows = []
    for index, row in enumerate(records):
        if index and row["ICULOS"] != records[index - 1]["ICULOS"] + 1:
            start = index
        if index not in targets:
            continue
        first = max(start, index - 23)
        window = {"patient_id": patient_id, "observations": records[first : index + 1]}
        prior = [r for r in records[max(0, index - 23) : first] if r["ICULOS"] > row["ICULOS"] - 24]
        if prior:
            window["prior_observations"] = prior
        windows.append(window)
    return windows


def append_result(history, result, patient_id, model, hour):
    prefix = {"GRU": "gru-", "LSTM": "ens-v1-lstm-", "앙상블": "ens-v1-ensemble-"}[model]
    version = result.get("model_version", "")
    score = result.get("risk_score")
    if (
        result.get("patient_id") != patient_id
        or result.get("is_mock") is not False
        or not str(version).startswith(prefix)
        or result.get("risk_level") not in {"alert", "warning", "below_threshold"}
        or type(score) not in (float, int)
        or not isfinite(score)
        or not 0 <= score <= 1
    ):
        raise ValueError(f"응답이 요청한 환자의 실제 {model} 결과인지 확인할 수 없습니다.")
    if history and version != history[0]["model_version"]:
        raise ValueError("요청 중 모델 버전이 변경되었습니다. 다시 요청하세요.")
    history.append({**result, "ICULOS": hour})


def fetch_batch_histories(patients, model):
    """At most four patients per request, each with at most 24 target hours."""
    windows = [
        window for pid, frame in patients.items() for window in observation_windows(pid, frame)
    ]
    histories = {pid: [] for pid in patients}
    errors = {}
    try:
        items = predict_batch(windows, model).get("results")
        if not isinstance(items, list) or len(items) != len(windows):
            raise ValueError("배치 응답의 결과 개수가 다릅니다.")
        for window, item in zip(windows, items, strict=True):
            pid = window["patient_id"]
            hour = window["observations"][-1]["ICULOS"]
            if not isinstance(item, dict) or item.get("patient_id") != pid:
                raise ValueError("배치 응답의 환자 순서가 다릅니다.")
            if item.get("error"):
                errors[pid] = str(item["error"])
                continue
            if item.get("hour") != hour or not isinstance(item.get("prediction"), dict):
                errors[pid] = "배치 응답의 시점 또는 예측값을 확인하세요."
                continue
            try:
                append_result(histories[pid], item["prediction"], pid, model, hour)
            except ValueError as exc:
                errors[pid] = str(exc)
    except (ValueError, httpx.HTTPError) as exc:
        errors = dict.fromkeys(patients, str(exc))
    return histories, errors
