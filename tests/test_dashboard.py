"""Exercise the offline dashboard and its model/source isolation."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from icu_sews.dashboard import explanations, monitoring


def test_default_roster_orders_real_results_by_last_hour(tmp_path, monkeypatch):
    def patient(pid, scores):
        return {
            "observations": [{"ICULOS": 1, "HR": 80}, {"ICULOS": 2, "HR": 90}],
            "history": [
                {
                    "ICULOS": hour,
                    "patient_id": pid,
                    "risk_score": score,
                    "risk_level": "alert"
                    if score >= 0.1
                    else "warning"
                    if score >= 0.04
                    else "below_threshold",
                    "model_version": "gru-test",
                    "threshold": 0.1,
                    "warning_threshold": 0.04,
                    "is_mock": False,
                }
                for hour, score in enumerate(scores, 1)
            ],
        }

    stored = tmp_path / "roster.json"
    stored.write_text(
        json.dumps({"low": patient("low", [0.9, 0.03]), "high": patient("high", [0.04, 0.12])}),
        encoding="utf-8",
    )
    monkeypatch.setattr(monitoring, "ROSTER_FILE", stored)
    app = AppTest.from_file(Path(monitoring.__file__).with_name("app.py")).run()
    assert not app.exception
    assert app.radio(key="page").value == "환자 모니터링"
    assert "병동 현황" not in app.radio(key="page").options
    assert not app.tabs
    app.radio(key="page").set_value("파일 업로드").run()
    assert app.file_uploader
    patients = json.loads(stored.read_bytes())
    app.session_state["uploads"] = {
        p: pd.DataFrame(info["observations"]) for p, info in patients.items()
    }
    app.session_state["live"] = {p: info["history"] for p, info in patients.items()}
    app.run()
    app.radio(key="page").set_value("환자 모니터링").run()
    assert app.session_state["patient"] == "high"
    assert [b.key for b in app.button if b.key and b.key.startswith("select-")] == [
        "select-high",
        "select-low",
    ]
    assert "Alert" in app.button(key="select-high").label and app.metric[0].value == "12.00%"
    layout = json.loads(app.get("plotly_chart")[0].proto.spec)["layout"]
    assert layout["shapes"][0]["line"]["dash"] == "dot"
    assert layout["shapes"][0]["y0"] == layout["shapes"][0]["y1"] == 10
    assert layout["shapes"][1]["y0"] == layout["shapes"][1]["y1"] == 4
    starts = [note for note in layout["annotations"] if note["text"].startswith("Alert 시작")]
    assert [(note["x"], note["y"]) for note in starts] == [(2, 12)]
    lower, upper = layout["yaxis"]["range"]
    assert 0 <= lower < 4 < 10 < 12 < upper < 100
    app.checkbox(key="risk_full_scale").check().run()
    assert json.loads(app.get("plotly_chart")[0].proto.spec)["layout"]["yaxis"]["range"] == [0, 100]
    comparison = app.table[0].value
    assert comparison.loc["GRU", "보정 위험도"] == "12.00%"
    assert comparison.loc["LSTM", "경보 상태"] == "미평가"
    assert app.metric[1].value == "10.00%"
    assert any("2.00%p 높음" in c.value for c in app.caption)
    app.text_input(key="patient_search").set_value(" LO ").run()
    assert app.session_state["patient"] == "low"
    assert any("7.00%p 낮음" in c.value for c in app.caption)
    app.text_input(key="patient_search").set_value("missing").run()
    assert not app.tabs and not app.metric and not app.button
    assert any("일치하는 환자가 없습니다" in i.value for i in app.info)
    app.text_input(key="patient_search").set_value("").run()
    assert app.session_state["patient"] == "high"
    app.selectbox(key="model").select("LSTM").run()
    assert all("미평가" in b.label for b in app.button if b.key and b.key.startswith("select-"))
    app.checkbox(key="check-actual-high").check().run()
    app.checkbox(key="check-actual-low").check().run()
    app.button(key="remove-checked").click().run()
    assert not app.exception and not app.tabs
    app.multiselect(key="restore-ids-actual").select("low").run()
    app.button(key="restore-roster").click().run()
    assert app.session_state["patient"] == "low"
    assert app.session_state["removed_patients"] == {"high"}
    assert not app.checkbox(key="check-actual-low").value
    app.multiselect(key="restore-ids-actual").select("high").run()
    app.button(key="restore-roster").click().run()
    assert app.button(key="select-high") and app.button(key="select-low")


def test_navigation_and_three_model_upload(monkeypatch):
    script = Path(monitoring.__file__).with_name("app.py")
    app = AppTest.from_file(script, default_timeout=30).run()
    assert not app.toggle
    app.radio(key="page").set_value("모델 평가").run()
    assert not app.selectbox
    assert app.table[0].value.values.tolist() == [
        ["0.76316", "0.07032"],
        ["0.77998", "0.07391"],
        ["0.79405", "0.08090"],
    ]
    for limit in (0.1, 1, 0.1):
        if limit == 1:
            app.radio(key="calibration_scale").set_value("0–100% 전체").run()
        elif app.radio(key="calibration_scale").value != "0–10% 확대":
            app.radio(key="calibration_scale").set_value("0–10% 확대").run()
        charts = app.get("plotly_chart")
        assert len(charts) == 3
        for chart in charts:
            spec = json.loads(chart.proto.spec)
            assert len(spec["data"]) == 3
            for axis in ("xaxis", "yaxis"):
                assert spec["layout"][axis]["range"] == [0, limit]
            assert all(sum(trace["customdata"]) == 233321 for trace in spec["data"][1:])
    app.radio(key="page").set_value("파일 업로드").run()
    sample = b"ICULOS|HR\n1|80\n3|82"
    assert not app.selectbox and not app.get("download_button")
    uploader = app.file_uploader[0]
    if not hasattr(uploader, "upload"):
        pytest.skip("Installed Streamlit test runner lacks file upload support")
    uploader.upload("sample.psv", sample, "text/plain").run()

    def history(pid, frame, progress, model):
        assert model in monitoring.MODELS
        return [
            dict(
                ICULOS=int(hour),
                patient_id=pid,
                risk_level="alert",
                risk_score={"GRU": 0.12, "LSTM": 0.18, "앙상블": 0.22}[model],
                threshold=0.08,
                model_version="ens-v1-ensemble-test",
            )
            for hour in frame.ICULOS
        ]

    predict = Mock(side_effect=history)
    explain = Mock(side_effect=ValueError("설명 연결 실패"))
    monkeypatch.setattr(monitoring, "fetch_model_history", predict)
    monkeypatch.setattr(explanations, "fetch_last_explanation", explain)
    app.button[0].click().run()
    assert not app.exception
    assert app.radio(key="page").value == "환자 모니터링"
    assert app.session_state["patient"] == "sample"
    assert app.session_state["live"]["sample"]
    app.selectbox(key="model").select("앙상블").run()
    assert app.metric[0].value == "22.00%"
    assert app.metric[1].label == "앙상블 경보 기준" and app.metric[1].value == "8.00%"
    assert any("14.00%p 높음" in c.value for c in app.caption)
    assert all("sample" in values for values in app.session_state["sequence_live"].values())
    assert app.selectbox(key="model").value == "앙상블"
    assert list(app.table[0].value["보정 위험도"]) == ["12.00%", "18.00%", "22.00%"]
    trace = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
    assert trace["x"] == [1, 2, 3] and trace["y"] == [22, None, 22]
    assert not trace["connectgaps"]
    assert "Alert" in app.button(key="select-sample").label
    assert "설명 재시도" in app.button(key="select-sample").label
    explain.side_effect = None
    explain.return_value = dict(
        hour=3,
        model_version="ens-v1-ensemble-test",
        risk_score=0.22,
        base=0.20,
        contributions={"HR": 0.02},
        background=["ref"],
    )
    next(b for b in app.button if b.label == "SHAP 설명만 재시도").click().run()
    assert not app.exception and predict.call_count == 3 and explain.call_count == 4
    assert "설명 재시도" not in app.button(key="select-sample").label
    assert app.metric[0].value == "22.00%"


def test_gru_history_checks_model_and_uses_only_available_hours():
    frame = pd.DataFrame({"ICULOS": range(1, 19), "HR": [80] * 18})
    reply = dict(
        patient_id="sample",
        is_mock=False,
        model_version="gru-v2-fixture",
        risk_score=0.03,
        risk_level="below_threshold",
    )
    with (
        patch.object(
            monitoring, "get_health", return_value=dict(mock_mode=False, model_loaded=True)
        ),
        patch.object(monitoring, "predict", return_value=reply) as predict,
    ):
        history = monitoring.fetch_gru_history("sample", frame, lambda _: None)
        for item, call in zip(history, predict.call_args_list, strict=True):
            records = call.args[0]["observations"]
            assert [r["ICULOS"] for r in records] == list(range(1, item["ICULOS"] + 1))
        predict.return_value = {**reply, "model_version": "logistic-baseline"}
        with pytest.raises(ValueError):
            monitoring.fetch_gru_history("sample", frame, lambda _: None)


def test_upload_explanation_uses_same_last_window_and_rejects_stale_result():
    frame = (
        pd.DataFrame({"ICULOS": range(1, 19), "HR": [80] * 18})
        .drop(index=14)
        .reset_index(drop=True)
    )
    latest = {"ICULOS": 18, "model_version": "gru-test", "risk_score": 0.05}
    reply = {"hour": 18, "model_version": "gru-test", "risk_score": 0.05, "patient_id": "upload"}
    with patch.object(explanations, "explain_model", return_value=reply) as request:
        assert explanations.fetch_last_explanation("upload", frame, latest) == reply
        assert [r["ICULOS"] for r in request.call_args.args[0]["observations"]] == [16, 17, 18]
        for mismatch in (
            {"hour": 17},
            {"patient_id": "other"},
            {"model_version": "old"},
            {"risk_score": 0.04},
        ):
            request.return_value = {**reply, **mismatch}
            with pytest.raises(ValueError):
                explanations.fetch_last_explanation("upload", frame, latest)


def test_batch_upload_keeps_successes_and_orders_by_latest_risk(monkeypatch):
    calls = []

    def batch(windows, model):
        calls.append((model, [w["patient_id"] for w in windows]))
        results = []
        for window in windows:
            pid = window["patient_id"]
            hour = window["observations"][-1]["ICULOS"]
            result = dict(patient_id=pid, hour=hour)
            if pid == "failed" and model == "GRU":
                result["error"] = "unavailable"
            else:
                prefix = {"GRU": "gru-", "LSTM": "ens-v1-lstm-", "앙상블": "ens-v1-ensemble-"}[
                    model
                ]
                result["prediction"] = dict(
                    patient_id=pid,
                    risk_score={"higher": 0.42, "lower": 0.05, "failed": 0.02}[pid],
                    risk_level="alert",
                    model_version=prefix + "test",
                    threshold=0.03,
                    is_mock=False,
                )
            results.append(result)
        return {"results": results}

    monkeypatch.setattr(monitoring, "predict_batch", batch)
    monkeypatch.setattr(explanations, "fetch_last_explanation", lambda *_: None)
    app = AppTest.from_file(Path(monitoring.__file__).with_name("app.py"), default_timeout=30).run()
    app.radio(key="page").set_value("파일 업로드").run()
    sample = b"ICULOS|HR\n1|80\n2|82"
    app.file_uploader[0].set_value(
        [(f"{pid}.psv", sample, "text/plain") for pid in ("lower", "failed", "higher")]
    ).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.radio(key="page").value == "환자 모니터링"
    assert app.session_state["patient"] == "higher"
    assert calls == [
        (model, ["lower", "lower", "failed", "failed", "higher", "higher"])
        for model in monitoring.MODELS
    ]
    assert set(app.session_state["live"]) == {"lower", "higher"}
    assert all("failed" in values for values in app.session_state["sequence_live"].values())
    ordered = [button.key for button in app.button]
    assert (
        ordered.index("select-higher")
        < ordered.index("select-lower")
        < ordered.index("select-failed")
    )
    assert "미평가" in app.button(key="select-failed").label
    app.button(key="remove-higher").click().run()
    assert "select-higher" not in [button.key for button in app.button]
    app.multiselect(key="restore-ids-actual").select("higher").run()
    app.button(key="restore-roster").click().run()
    assert "42.00%" in app.button(key="select-higher").label
