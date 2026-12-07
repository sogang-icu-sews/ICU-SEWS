"""ICU SEWS patient monitoring dashboard."""

import base64
import json
from html import escape
from io import BytesIO
from itertools import pairwise
from pathlib import Path

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from icu_sews.dashboard.explanations import fetch_last_explanation
from icu_sews.dashboard.monitoring import (
    MODELS,
    fetch_batch_histories,
    fetch_model_history,
    read_observations,
)

st.set_page_config(page_title="ICU SEWS · 환자 모니터링", layout="wide")
state = st.session_state
state.setdefault("uploads", {})
state.setdefault("live", {})
state.setdefault("gru_errors", {})
state.setdefault("removed_patients", set())
if "next_page" in state:
    state["page"] = state.pop("next_page")

LABELS = {
    "alert": "Alert",
    "warning": "Warning",
    "normal": "Normal",
    "below_threshold": "기준 미만",
}
VITALS = {
    "HR": ("심박수", "bpm"),
    "MAP": ("평균동맥압", "mmHg"),
    "Lactate": ("젖산", "mmol/L"),
    "Temp": ("체온", "°C"),
    "Resp": ("호흡수", "/min"),
    "SBP": ("수축기혈압", "mmHg"),
}

st.html("""<style>
[data-testid="stStatusWidgetRunningIcon"] > * {display:none;}
[data-testid="stStatusWidgetRunningIcon"]::after {content:""; display:block;
    width:1rem; height:1rem; box-sizing:border-box; border:2px solid #b7d9cd;
    border-top-color:#087d58; border-radius:50%; animation:sews-spin .75s linear infinite;}
@keyframes sews-spin {to {transform:rotate(360deg);}}
@media (prefers-reduced-motion:reduce) {
    [data-testid="stStatusWidgetRunningIcon"]::after {animation:none;}}
[data-testid="stTable"] thead th {
    background:#daeee3; color:#154e35; border-color:#bedacb;}
[data-testid="stTable"] tbody tr:nth-child(even) :is(td,th) {
    background:color-mix(in srgb,#4b996c 9%,transparent);}
.st-key-main_nav {border-bottom:1px solid #d4e1df; column-gap:clamp(1rem,3vw,3rem);}
.sews-brand {display:flex; align-items:center; gap:.65rem; white-space:nowrap;
    font-size:1.55rem; font-weight:750; letter-spacing:-.035em;}
.sews-brand img {width:2.65rem; height:2.65rem; object-fit:contain;}
.detail-cards {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,12rem),1fr));
    gap:.65rem; margin:.6rem 0 1rem;}
.detail-card {padding:.85rem 1rem; border:1px solid #b8cdca; border-radius:12px;}
.detail-card small,.detail-card strong {display:block;}
.detail-card strong {font-size:1.45rem; font-variant-numeric:tabular-nums; margin:.25rem 0;}
.detail-card small {opacity:.8; line-height:1.5;}
.st-key-page [role=radiogroup] {gap:clamp(.6rem,2.5vw,2.5rem);}
.st-key-page [role=radiogroup] label {margin:0; padding:.95rem .1rem;
    border-bottom:3px solid transparent; cursor:pointer;}
.st-key-page [role=radiogroup] label > div:first-child {position:absolute; opacity:0;}
.st-key-page [role=radiogroup] label:has(input:checked) {border-color:#087d72;}
.st-key-page label:has(input:checked) p {color:#087d72; font-weight:700;}
.st-key-page label:has(input:focus-visible) {outline:2px solid #087d72; outline-offset:-2px;}
.st-key-model {margin-inline-start:auto;}
</style>""")
with st.container(key="main_nav", horizontal=True, vertical_alignment="center"):
    seal = base64.b64encode(Path(__file__).with_name("sogang-seal.png").read_bytes()).decode()
    st.html(
        f'<div class="sews-brand"><img alt="서강대학교 교표" '
        f'src="data:image/png;base64,{seal}">ICU SEWS</div>',
        width="content",
    )
    page = st.radio(
        "화면",
        ["환자 모니터링", "모델 평가", "파일 업로드"],
        horizontal=True,
        key="page",
        label_visibility="collapsed",
        width="content",
    )
    if page != "환자 모니터링" or not state.uploads:
        model = state.get("model", MODELS[0])
        state["model"] = model
    else:
        model = st.selectbox("예측 모델", MODELS, key="model", width=150)

histories_by_model = {
    "GRU": state.live,
    **state.setdefault("sequence_live", {"LSTM": {}, "앙상블": {}}),
}
errors_by_model = {
    "GRU": state.gru_errors,
    **state.setdefault("sequence_errors", {"LSTM": {}, "앙상블": {}}),
}
live = histories_by_model[model]
errors = errors_by_model[model]


def alert_starts(history):
    return [
        current
        for previous, current in pairwise(history)
        if current["ICULOS"] == previous["ICULOS"] + 1
        and previous["risk_level"] in {"below_threshold", "warning"}
        and current["risk_level"] == "alert"
    ]


def chart(figure, height, **layout):
    figure.update_layout(
        height=height, margin=dict(l=4, r=8, t=6, b=4), hovermode="closest", **layout
    )
    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})


def timeline(
    hours,
    values,
    end,
    unit,
    color,
    dots=False,
    height=180,
    limits=None,
    risk_history=None,
):
    if risk_history:
        hours = list(range(max(1, end - 23), end + 1))
        hourly = {row["ICULOS"]: row["risk_score"] * 100 for row in risk_history}
        values = [hourly.get(hour) for hour in hours]
        if limits is None:
            bounds = [value for value in values if value is not None]
            bounds.append(risk_history[-1]["threshold"] * 100)
            if risk_history[-1].get("warning_threshold") is not None:
                bounds.append(risk_history[-1]["warning_threshold"] * 100)
            low, high = min(bounds), max(bounds)
            padding = max(0.5, (high - low) * 0.18)
            limits = [max(0, low - padding), min(100, high + padding)]
    fig = go.Figure(
        go.Scatter(
            x=hours,
            y=values,
            connectgaps=False,
            mode="markers" if dots else "lines+markers",
            marker=dict(size=5),
            line=dict(color=color, width=2),
            hovertemplate="ICU %{x}h · %{y} " + unit + "<extra></extra>",
        )
    )
    if risk_history:
        threshold = risk_history[-1]["threshold"]
        starts = {row["ICULOS"] for row in alert_starts(risk_history)}
        fig.update_traces(
            marker=dict(
                size=[10 if hour == end or hour in starts else 4 for hour in hours],
                color=["#aa3636" if hour in starts else color for hour in hours],
                opacity=1,
            )
        )
        fig.add_hline(
            y=threshold * 100,
            line_dash="dot",
            line_color="#687680",
            annotation_text=f"{model} 경보 기준 {threshold:.2%}",
            annotation_position="top left",
        )
        warning = risk_history[-1].get("warning_threshold")
        if warning is not None:
            fig.add_hline(
                y=warning * 100,
                line_dash="dash",
                line_color="#aa790e",
                annotation_text=f"Warning {warning:.2%}",
                annotation_position="bottom left",
            )
        for current in alert_starts(risk_history):
            fig.add_annotation(
                x=current["ICULOS"],
                y=current["risk_score"] * 100,
                text=f"Alert 시작 · {current['ICULOS']}h",
                showarrow=True,
                ax=-18 if current["ICULOS"] >= end - 2 else 14,
                ay=-32,
                arrowhead=2,
                arrowcolor="#a13833",
                bgcolor="#fff3f1",
                font=dict(color="#862f2c"),
            )
    chart(
        fig,
        height,
        xaxis=dict(title="ICU 경과 시간 (h)", range=[max(0, end - 24), end + 0.5]),
        yaxis=dict(title=unit, range=limits),
    )


def calibration_curve(methods, limit):
    raw, platt = methods["raw"], methods["platt"]
    fig = go.Figure()
    fig.add_scatter(
        x=[0, limit],
        y=[0, limit],
        name="이상적 보정",
        mode="lines",
        line=dict(color="#9daab3", dash="dot"),
    )
    for method, label, color in [(raw, "보정 전", "#bc694b"), (platt, "Platt 보정 후", "#167880")]:
        bins = method["bins"]
        fig.add_scatter(
            x=[b["mean_prediction"] for b in bins],
            y=[b["observed_rate"] for b in bins],
            customdata=[b["rows"] for b in bins],
            mode="lines+markers",
            name=label,
            line=dict(color=color),
            hovertemplate=("평균 예측 %{x:.2%}<br>관측 양성률 %{y:.2%}<br>관찰 %{customdata:,}개"),
        )
    chart(
        fig,
        310,
        showlegend=False,
        xaxis=dict(title="평균 예측 확률", tickformat=".0%", range=[0, limit], fixedrange=True),
        yaxis=dict(title="관측 양성률", tickformat=".0%", range=[0, limit], fixedrange=True),
    )


def evaluation():
    results = {
        name: json.loads(Path(__file__).with_name(f"{slug}_test_evaluation.json").read_bytes())
        for name, slug in (("GRU", "gru"), ("LSTM", "lstm"), ("앙상블", "ensemble"))
    }
    cohort = results["GRU"]
    st.header("모델 평가")
    st.caption(
        f"PhysioNet 2019 · 최종 테스트 · 환자 {cohort['patients']:,}명 · "
        f"시간별 관찰 {cohort['hours']:,}건"
    )
    with st.container(border=True):
        st.subheader("세 모델 성능 비교")
        rows = []
        for name, result in results.items():
            metrics = result["methods"]["platt"]["metrics"]
            rows.append((name, f"{metrics['AUROC']:.5f}", f"{metrics['AUPRC']:.5f}"))
        st.table(pd.DataFrame(rows, columns=["모델", "AUROC", "AUPRC (AP)"]).set_index("모델"))
        st.caption(
            f"양성 관찰 비율은 {cohort['positive_hours'] / cohort['hours']:.2%}입니다. "
            "AUPRC는 이 비율을 기준으로 함께 읽습니다."
        )
    with st.container(border=True):
        title, control = st.columns([2, 1])
        title.subheader("보정 전후 Calibration Curve")
        title.write("대각선에 가까울수록 평균 예측 확률과 실제 양성 비율이 일치합니다.")
        scale = control.radio(
            "표시 범위", ["0–10% 확대", "0–100% 전체"], horizontal=True, key="calibration_scale"
        )
        limit = 0.1 if scale == "0–10% 확대" else 1
        st.html(
            '<p><span style="color:#bc694b">━</span> 보정 전　'
            '<span style="color:#167880">━</span> Platt 보정 후　'
            '<span style="color:#9daab3">┄</span> 이상적 보정</p>'
        )
        for column, (name, result) in zip(st.columns(3), results.items(), strict=True):
            with column:
                st.markdown(f"**{name}**")
                calibration_curve(result["methods"], limit)
        st.caption(
            "각 점은 예측 확률 순으로 나눈 10개 구간의 평균입니다."
            + (" 확대 범위 밖의 점은 전체 보기에서 확인할 수 있습니다." if limit < 1 else "")
        )
    with st.expander("보정 지표 상세"):
        rows = []
        for name, result in results.items():
            for method, label in (("raw", "보정 전"), ("platt", "보정 후")):
                metrics = result["methods"][method]["metrics"]
                rows.append(
                    (name, label, f"{metrics['Brier']:.5f}", f"{metrics['ECE_10_equal_width']:.5f}")
                )
        st.table(
            pd.DataFrame(
                rows, columns=["모델", "보정", "Brier Score", "ECE (동일 너비 10구간)"]
            ).set_index("모델")
        )


def calculate_risk(patient, frame, progress, run_model, prefix="", history=None):
    stage = "위험도"
    model_errors = errors_by_model[run_model]
    model_errors.pop(patient, None)
    try:

        def update(value):
            progress.progress(value, text=f"{prefix}{run_model} 시간별 위험도 계산")

        if history is None:
            history = fetch_model_history(patient, frame, update, run_model)
        histories_by_model[run_model][patient] = history
        stage = "SHAP"
        progress.progress(1.0, text=f"{prefix}{run_model} 마지막 시점의 SHAP 계산")
        history[-1]["explanation"] = fetch_last_explanation(patient, frame, history[-1], run_model)
    except (httpx.HTTPError, ValueError) as error:
        model_errors[patient] = f"{stage} 계산 실패 · {error}"


def upload():
    st.html("""<style>
    .st-key-start_upload button {
        background:#00695f; color:white; border:0; font-weight:700;}
    .st-key-upload_files [data-testid="stFileUploaderDropzone"] {
        border:1px dashed #428e89; border-radius:12px;}
    .st-key-upload_progress [data-testid="stProgressBarTrack"] {background-color:#dcefe3;}
    .st-key-upload_progress [data-testid="stProgressBarTrack"] > div {background-color:#238454;}
    </style>""")
    st.header("환자 파일 업로드")
    st.caption(
        "환자별 파일을 올리면 GRU·LSTM·앙상블의 시간별 위험도와 마지막 시점 SHAP을 계산합니다."
    )
    selection, results = st.columns([1, 1.55], border=True, gap="medium")
    selection.subheader("관찰 파일")
    files = selection.file_uploader(
        "환자별 PSV 파일을 선택하거나 여기에 놓으세요",
        type=["psv", "csv"],
        accept_multiple_files=True,
        key="upload_files",
    )
    results.subheader("환자별 계산 진행 상황")
    if not files:
        results.caption("파일을 선택하면 환자별로 세 모델의 계산 상태가 표시됩니다.")
        return
    selection.caption(f"선택한 파일 {len(files)}개")
    with selection:
        patients = read_upload_selection(files)
        start = st.button(
            "세 모델 계산 시작", key="start_upload", type="primary", disabled=not patients
        )
    if not patients:
        results.caption("환자 ID와 파일 내용을 확인하세요.")
        return
    with results.container(key="upload_progress"):
        overall = st.empty()
        counts = {}
        cells = {}
        for pid in patients:
            with st.container(border=True):
                heading, count = st.columns([2, 1])
                heading.text(pid)
                counts[pid] = count.empty()
                counts[pid].caption("0 / 3 완료")
                for column, candidate in zip(st.columns(len(MODELS)), MODELS, strict=True):
                    column.markdown(f"**{candidate}**")
                    cell = column.empty()
                    cell.caption("대기")
                    cells[pid, candidate] = cell

        total = len(cells)
        overall.progress(0.0, text=f"모델 작업 0 / {total} 완료")
        if start:
            completed = failed = finished_patients = 0
            for pid, frame in patients.items():
                state.uploads[pid] = frame
                state.removed_patients.discard(pid)
                for candidate in MODELS:
                    histories_by_model[candidate].pop(pid, None)
                    errors_by_model[candidate].pop(pid, None)
            patient_done = dict.fromkeys(patients, 0)
            ids = list(patients)
            for candidate in MODELS:
                for offset in range(0, len(ids), 4):
                    group = {pid: patients[pid] for pid in ids[offset : offset + 4]}
                    for pid in group:
                        cells[pid, candidate].progress(0.0, text="시간별 위험도 계산 중")
                    histories, failures = (
                        fetch_batch_histories(group, candidate) if len(ids) > 1 else ({}, {})
                    )
                    for pid, frame in group.items():
                        cell = cells[pid, candidate]
                        if pid in failures:
                            errors_by_model[candidate][pid] = f"위험도 계산 실패 · {failures[pid]}"
                        else:
                            calculate_risk(pid, frame, cell, candidate, history=histories.get(pid))
                        error = errors_by_model[candidate].get(pid)
                        if error:
                            failed += 1
                            cell.warning(
                                "위험도 완료 · SHAP 실패"
                                if pid in histories_by_model[candidate]
                                else "위험도 계산 실패"
                            )
                            with st.expander(f"{pid} · {candidate} 오류 상세"):
                                st.text(error)
                        else:
                            cell.success("✓ 완료")
                            completed += 1
                            patient_done[pid] += 1
                        counts[pid].caption(f"{patient_done[pid]} / {len(MODELS)} 완료")
                        if patient_done[pid] == len(MODELS):
                            finished_patients += 1
                        summary = (
                            f"모델 작업 {completed + failed} / {total} 처리 · "
                            f"환자 {finished_patients} / {len(patients)}명 완료"
                        )
                        if failed:
                            summary += f" · 실패 {failed}건"
                        overall.progress((completed + failed) / total, text=summary)
            state.patient = max(
                patients, key=lambda pid: live[pid][-1]["risk_score"] if pid in live else -1
            )
            state.next_page = "환자 모니터링"
            state["clear_search"] = True
            st.rerun()


def read_upload_selection(files):
    patients = {}
    invalid_ids = False
    for file in files:
        try:
            frame = read_observations(BytesIO(file.getvalue()), file.name)
        except (ValueError, OverflowError) as error:
            st.error(f"{file.name} · 등록 대상에서 제외됩니다. {error}")
            continue
        with st.expander(file.name, expanded=False):
            patient = st.text_input(
                "환자 ID", Path(file.name).stem, max_chars=100, key=f"upload-id-{file.file_id}"
            ).strip()
            st.caption(f"{len(frame)}개 관찰 · ICU {frame.ICULOS.min()}–{frame.ICULOS.max()}h")
            st.dataframe(frame.tail(24), hide_index=True, use_container_width=True)
        if not patient or patient in patients:
            st.warning(f"{file.name} · 다른 파일과 구분되는 환자 ID를 입력하세요.")
            invalid_ids = True
        if patient in state.uploads:
            st.info(f"{patient} · 추가하면 기존 관찰 기록과 예측 이력을 교체합니다.")
        patients[patient] = frame
    return {} if invalid_ids else patients


def vital_cards(frame):
    end = int(frame.ICULOS.iloc[-1])
    records = frame.set_index("ICULOS").reindex(columns=list(VITALS))
    hours = list(range(max(1, end - 23), end + 1))
    st.subheader("생체신호 · 최근 24시간")
    for i, (field, (name, unit)) in enumerate(VITALS.items()):
        if i % 3 == 0:
            columns = st.columns(3, border=True)
        with columns[i % 3]:
            series = records[field].dropna()
            if series.empty:
                st.markdown(f"**{name}**")
                st.caption("미측정 · 전체 기록에 값 없음")
                continue
            last = int(series.index[-1])
            st.markdown(f"**{name}　{series.iloc[-1]:g} {unit}**")
            age = end - last
            st.caption(f"마지막 측정 ICU {last}h · " + (f"{age}시간 전" if age else "현재 시점"))
            values = series.reindex(hours)
            if values.notna().any():
                timeline(hours, values.tolist(), end, unit, "#087d72", field == "Lactate", 145)
            else:
                st.caption("최근 24시간 내 측정값 없음")


def detail_cards(items):
    cards = "".join(
        f'<div class="detail-card"><b>{escape(title)}</b><strong>{escape(value)}</strong>'
        f"<small>{escape(context)}</small></div>"
        for title, value, context in items
    )
    st.html(f'<div class="detail-cards">{cards}</div>')


def clinical(report):
    st.subheader("qSOFA 및 SOFA")
    if not report:
        st.info("현재 관찰 시점의 임상 점수 응답이 없습니다.")
        return
    hour = report["hour"]
    st.caption(f"SOFA · ICU {report['window_start']}–{hour}h · 항목별 가장 나쁜 관찰값")
    sofa = report["components"]
    table = []
    for item in sofa:
        status, score = item["status"], item["score"]
        label = (
            "— 계산 불가"
            if score is None
            else f"최소 {score}점"
            if status == "부분"
            else f"{score}점"
        )
        value = "—" if item["value"] is None else f"{item['value']:g} {item['unit']}"
        when = "—" if item["hour"] is None else f"ICU {item['hour']}h"
        table.append((item["organ"], status, label, value, when, item["reason"]))
    statuses = [row[1] for row in table]
    st.write(
        (
            "전체 SOFA 산출 불가 · "
            if report["total"] is None
            else f"전체 SOFA {report['total']}점 · "
        )
        + " / ".join(f"{kind} {statuses.count(kind)}개" for kind in ("확정", "부분", "계산 불가"))
    )
    available = [
        (f"{organ} · {status}", label, f"{value} · {when}")
        for organ, status, label, value, when, _ in table
        if status != "계산 불가"
    ]
    if available:
        detail_cards(available)
    unavailable = [row[0] for row in table if row[1] == "계산 불가"]
    if unavailable:
        st.caption("계산 불가 · " + ", ".join(unavailable))
    with st.expander("SOFA 항목별 그래프와 채점 근거"):
        observed = [
            (row, details)
            for row, details in zip(sofa, table, strict=True)
            if row["score"] is not None
        ]
        if observed:
            fig = go.Figure(
                go.Bar(
                    x=[row["score"] for row, _ in observed],
                    y=[row["organ"] for row, _ in observed],
                    orientation="h",
                    text=[f"{details[1]} · {details[2]}" for _, details in observed],
                    textposition="outside",
                    cliponaxis=False,
                    marker_color="#197a84",
                )
            )
            chart(fig, 190, xaxis=dict(range=[0, 5], dtick=1, title="관찰 가능한 기준의 점수"))
        st.table(
            pd.DataFrame(
                table, columns=["구성요소", "상태", "점수", "관찰값", "측정 시점", "계산 범위"]
            ).set_index("구성요소")
        )
    st.caption("소변량·승압제 등 누락된 기준이 있어 전체 SOFA 총점은 계산할 수 없습니다.")
    st.markdown(f"**qSOFA · ICU {hour}h**")
    st.table(
        pd.DataFrame(
            [
                (
                    item["name"],
                    "미측정" if item["value"] is None else f"{item['value']:g} {item['unit']}",
                    "계산 불가" if item["score"] is None else f"{item['score']}점",
                )
                for item in report["qsofa"]
            ],
            columns=["항목", "마지막 시점 관찰값", "항목 점수"],
        ).set_index("항목")
    )
    st.caption("의식 상태 기록이 없어 qSOFA 총점을 계산할 수 없습니다.")
    st.markdown("[채점 기준 · Sepsis-3, Table 1](https://doi.org/10.1001/jama.2016.0287)")


def shap_waterfall(values, names, base, prediction):
    # All positions are percentage points on the calibrated probability scale.
    ordered = values.reindex(values.abs().sort_values(ascending=False).index)
    visible = ordered.iloc[:8]
    labels = [names.get(feature, feature) for feature in visible.index]
    changes = visible.tolist()
    remaining = ordered.iloc[8:]
    if not remaining.empty:
        labels.append(f"기타 {len(remaining)}개 변수")
        changes.append(remaining.sum())
    residual = prediction - (base + values.sum())
    if abs(residual) > 1e-7:
        labels.append("합산 잔차")
        changes.append(residual)
    text = [f"{base:.2f}%"] + [f"{v:+.2f}%p" for v in changes] + [f"{prediction:.2f}%"]
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=["absolute", *(["relative"] * len(changes)), "absolute"],
            y=["배경 평균", *labels, "최종 위험도"],
            x=[base, *changes, prediction],
            increasing={"marker": {"color": "#ab5042"}},
            decreasing={"marker": {"color": "#26787a"}},
            totals={"marker": {"color": "#344d60"}},
            connector={"line": {"color": "#9badb0", "dash": "dot"}},
            text=text,
            hovertemplate="%{y} · %{text}<extra></extra>",
        )
    )
    st.markdown("**SHAP Waterfall Plot**")
    st.caption(
        "배경 평균에서 출발해 각 변수의 기여도(%p)를 더하거나 빼면 "
        "선택 시점의 보정 위험도가 됩니다."
    )
    chart(
        fig,
        130 + 28 * len(text),
        xaxis=dict(title="누적 보정 위험도 (%)"),
        yaxis=dict(autorange="reversed", automargin=True),
    )


def explanation(last, actual):
    if actual and last:
        if (
            actual["hour"] == last["ICULOS"]
            and actual["model_version"] == last["model_version"]
            and actual["risk_score"] == last["risk_score"]
        ):
            st.subheader(f"{model} 예측 기여도 · ICU {actual['hour']}h")
            st.caption("보정 확률 기준 · Permutation SHAP")
            values = pd.Series(actual["contributions"]).mul(100)
            names = {key: value[0] for key, value in VITALS.items()}
            names.update({"FiO2": "흡입산소농도", "O2Sat": "산소포화도"})
            top = values[values.gt(0)].nlargest(3)
            st.markdown("**예측 위험도를 높인 요인**")
            if not top.empty:
                feature = top.index[0]
                name = names.get(feature, feature)
                if "가" <= name[-1] <= "힣":
                    subject = name + ("이" if (ord(name[-1]) - ord("가")) % 28 else "가")
                else:
                    subject = f"{name} 항목이"
                st.write(
                    f"{subject} 배경 평균 대비 {model} 예측 위험도를 "
                    f"가장 크게 높였습니다 (+{top.iloc[0]:.2f}%p)."
                )
                detail_cards(
                    [
                        (names.get(feature, feature), f"+{value:.2f}%p", f"{feature} · SHAP 기여도")
                        for feature, value in top.items()
                    ]
                )
            else:
                st.write("이 시점에는 예측 위험도를 높인 요인이 없습니다.")
            with st.container(border=True):
                shap_waterfall(values, names, actual["base"] * 100, last["risk_score"] * 100)
            ranked = values.loc[values.abs().nlargest(8).index].iloc[::-1]
            fig = go.Figure(
                go.Bar(
                    x=ranked.values,
                    y=ranked.index,
                    orientation="h",
                    text=[f"{v:+.2f}" for v in ranked],
                    marker_color=["#167e73" if v >= 0 else "#8193a4" for v in ranked],
                )
            )
            with st.container(border=True):
                chart(fig, 280, xaxis_title="상위 8개 변수의 예측 기여도 (%p)")
                st.caption(f"배경 평균 {actual['base']:.2%} · 전체 기여도 {values.sum():+.2f}%p")
            st.caption(
                f"배경은 개발 환자 {len(actual['background'])}명의 같은 길이 관찰창입니다. "
                "각 변수의 시간별 값·측정 여부·경과 시간을 함께 바꿔 계산했습니다."
            )
            if model == "앙상블":
                st.caption(
                    "여러 변수로 만든 비율·점수·검사 패널 지표는 별도의 모델 입력으로 표시합니다."
                )
            with st.expander("전체 변수 기여도"):
                st.dataframe(
                    values.loc[values.abs().sort_values(ascending=False).index]
                    .rename("기여도 (%p)")
                    .to_frame()
                )
            return
    st.info("선택한 모델의 환자별 설명이 아직 제공되지 않았습니다.")


def restore_selected(removed, widget_key):
    removed.difference_update(state.pop(widget_key, []))


def model_comparison(pid, hour):
    rows = []
    for candidate in MODELS:
        history = histories_by_model[candidate].get(pid, [])
        if history and history[-1]["ICULOS"] == hour:
            last = history[-1]
            rows.append(
                (
                    candidate,
                    f"{last['risk_score']:.2%}",
                    f"{last['threshold']:.2%}",
                    f"{last['warning_threshold']:.2%}"
                    if last.get("warning_threshold") is not None
                    else "—",
                    LABELS[last["risk_level"]],
                )
            )
        else:
            status = "계산 오류" if pid in errors_by_model[candidate] else "미평가"
            rows.append((candidate, "—", "—", "—", status))
    st.markdown(f"**세 모델 비교 · ICU {hour}h**")
    st.table(
        pd.DataFrame(
            rows, columns=["모델", "보정 위험도", "Alert 기준", "Warning 기준", "경보 상태"]
        ).set_index("모델")
    )


def monitoring_intro():
    st.html("""<style>
    .st-key-welcome {max-width:760px; margin:5vh auto 0;}
    .sews-hero {text-align:center; padding:1.8rem 0 1rem;}
    .sews-hero svg {width:74px; height:64px; color:#428e89;}
    .sews-hero h1 {font-size:clamp(2rem,4vw,3.3rem); letter-spacing:-.045em;}
    .st-key-open_upload button {background:#00695f; color:white; border:0;
        min-height:3.6rem; font-weight:700;}
    </style><div class="sews-hero"><svg viewBox="0 0 80 64" aria-hidden="true" fill="none"
    stroke="currentColor" stroke-width="2.4" stroke-linejoin="round">
    <path d="M9 48V15h22l5 6h33v30H11l7-23h55l-7 23H11"/>
    <path d="M27 39h8l4-7 5 14 4-7h9"/></svg>
    <h1>중환자실 패혈증 조기경보</h1>
    <p>환자 파일을 올려 시간별 위험도와 경보 시작 시점을 확인하세요.</p></div>""")
    if st.button(
        "환자 파일 업로드",
        key="open_upload",
        type="primary",
        width="stretch",
        icon=":material/upload:",
    ):
        state.next_page = "파일 업로드"
        st.rerun()
    st.info("Warning은 보정 위험도가 관찰 기준에, Alert는 더 높은 경보 기준에 도달했다는 뜻입니다.")
    with st.expander("패혈증이란?", expanded=False):
        st.markdown(
            "**원인**　패혈증은 감염에 대한 몸의 반응이 장기를 손상시키는 위중한 상태입니다. "
            "세균 감염이 가장 흔한 원인이며 바이러스나 진균 감염으로도 발생할 수 있습니다."
        )
        st.markdown(
            "**주요 위험군**　신생아, 고령자, 임신 중이거나 최근 출산한 사람, "
            "면역 기능이 저하된 사람, 만성질환자와 중환자실 환자에서 위험이 높습니다."
        )
        st.caption(
            "[세계보건기구(WHO) 패혈증 안내](https://www.who.int/news-room/fact-sheets/detail/sepsis)"
        )


def monitoring():
    if not state.uploads:
        with st.container(key="welcome"):
            monitoring_intro()
            st.caption("교육 및 연구용", text_alignment="center")
        return
    st.html("""<style>
    .patient-heading {display:flex; flex-wrap:wrap; align-items:center; gap:.75rem;}
    .patient-heading h2 {margin:0; padding:0; overflow-wrap:anywhere;}
    .patient-status {border-radius:999px; padding:.25rem .75rem; font-size:.9rem;
        font-weight:700; background:#edf1f3; color:#354651;}
    .patient-status.warning {background:#fff0c2; color:#755018;}
    .patient-status.alert {background:#fbe6e5; color:#942d2d;}
    .st-key-current_risk [data-testid="stMetricValue"] {font-size:clamp(2.2rem,4vw,3.4rem);
        font-weight:700; line-height:1.2; font-variant-numeric:tabular-nums;}
    .st-key-model_scores table :is(td,th):nth-child(2),
    .st-key-model_scores table :is(td,th):nth-child(3) {text-align:right;
        font-variant-numeric:tabular-nums; white-space:nowrap;}
    [data-testid="stSidebar"] [class*="st-key-select-"] button {justify-content:flex-start;
        text-align:left; font-variant-numeric:tabular-nums;}
    [data-testid="stSidebar"] [class*="st-key-select-"] button[kind="primary"] {
        background:#e4f3f0; border-color:#087d72; color:#104b45;}
    </style>""")
    details = st.container(key="patient_detail")
    with st.sidebar:
        st.subheader("환자 목록")
        histories = {pid: live.get(pid, []) for pid in state.uploads}
        removed = state.removed_patients
        restore_key = "restore-ids-actual"
        for message in state.pop("upload_errors", []):
            st.warning(message)
        restorable = removed.intersection(histories)
        if restorable:
            with st.expander(f"제거한 환자 ({len(restorable)}명)"):
                restore_ids = st.multiselect("복원할 환자", sorted(restorable), key=restore_key)
                st.button(
                    f"선택한 {len(restore_ids)}명 복원",
                    key="restore-roster",
                    disabled=not restore_ids,
                    on_click=restore_selected,
                    args=(removed, restore_key),
                )
        if state.pop("clear_search", False):
            state.pop("patient_search", None)
        search = st.text_input("환자 ID 검색", key="patient_search").strip().casefold()
        ordered = sorted(
            (pid for pid in histories if pid not in removed and search in pid.casefold()),
            key=lambda p: histories[p][-1]["risk_score"] if histories[p] else -1,
            reverse=True,
        )
        if not ordered:
            state.pop("patient", None)
            if search:
                st.info("검색 결과와 일치하는 환자가 없습니다.")
            else:
                with details:
                    monitoring_intro()
            return
        if state.get("patient") not in ordered:
            state.patient = ordered[0]
        pending = [pid for pid in ordered if not histories[pid] and pid in state.uploads]
        if pending and st.button(f"미평가 업로드 환자 {len(pending)}명 {model} 계산"):
            progress = st.progress(0.0)
            for index, pid in enumerate(pending, 1):
                calculate_risk(
                    pid, state.uploads[pid], progress, model, f"{index}/{len(pending)} · {pid} · "
                )
            st.rerun()
        checked = []
        for pid in ordered:
            rows = histories[pid]
            label = "—　미평가"
            if rows:
                last = rows[-1]
                signal = {"below_threshold": "🟢", "warning": "🟡", "alert": "🔴"}.get(
                    last["risk_level"], ""
                )
                label = f"{last['risk_score']:.2%}　{signal} {LABELS[last['risk_level']]}"
            if pid in errors:
                label += (
                    " · 설명 재시도" if errors[pid].startswith("SHAP") else " · 위험도 계산 오류"
                )
            check, entry = st.columns([1, 6], vertical_alignment="center")
            if check.checkbox(
                f"{pid} 제거 대상으로 선택",
                key=f"check-actual-{pid}",
                label_visibility="collapsed",
            ):
                checked.append(pid)
            entry.button(
                f"{pid}  \n{label}",
                key=f"select-{pid}",
                use_container_width=True,
                type="primary" if state.patient == pid else "secondary",
                on_click=select_patient,
                args=(pid,),
            )
        if st.button(f"선택한 {len(checked)}명 제거", key="remove-checked", disabled=not checked):
            removed.update(checked)
            st.rerun()
    with details:
        pid = state.patient
        frame = state.uploads[pid]
        source = "업로드 관찰값 · 연구용"
        history = histories[pid]
        heading, action = st.columns([3, 1])
        heading.caption("환자 상세")
        level = history[-1]["risk_level"] if history else None
        badge_class = (
            f"patient-status {level}" if level in {"alert", "warning"} else "patient-status"
        )
        heading.html(
            f'<div class="patient-heading"><h2>{escape(pid)}</h2>'
            f'<span class="{badge_class}">{LABELS.get(level, "미평가")}</span></div>'
        )
        action.button(
            "목록에서 제거",
            key=f"remove-{pid}",
            help=f"{pid} 환자를 현재 세션의 목록에서 제외합니다. 목록에서 복원할 수 있습니다.",
            on_click=removed.add,
            args=(pid,),
        )
        st.caption(f"{model}　·　ICU {frame.ICULOS.iloc[-1]}h　·　{source}")
        shap_failed = errors.get(pid, "").startswith("SHAP")
        if pid in errors and not shap_failed:
            st.error(errors[pid])
        if history:
            last = history[-1]
            with st.container(border=True):
                risk, cutoff = st.columns(2)
                with risk.container(key="current_risk"):
                    st.metric(
                        f"{model} 보정 위험도",
                        f"{last['risk_score']:.2%}",
                    )
                cutoff.metric(f"{model} 경보 기준", f"{last['threshold']:.2%}")
                if last.get("warning_threshold") is not None:
                    cutoff.caption(f"Warning 기준 {last['warning_threshold']:.2%}")
                difference = (last["risk_score"] - last["threshold"]) * 100
                if difference == 0:
                    cutoff.caption("위험도가 기준과 같음 (0.00%p)")
                else:
                    gap = f"{abs(difference):.2f}%p" if abs(difference) >= 0.005 else "0.01%p 미만"
                    direction = "높음" if difference > 0 else "낮음"
                    cutoff.caption(f"위험도가 기준보다 {gap} {direction}")
        trend, comparison = st.columns([1.6, 1], border=True, gap="medium")
        with trend:
            st.markdown(f"**{model} 위험도 추이 · 최근 24시간**")
            if history:
                df = pd.DataFrame(history)
                full_scale = st.checkbox("전체 범위 보기 (0–100%)", key="risk_full_scale")
                timeline(
                    df.ICULOS,
                    df.risk_score * 100,
                    int(df.ICULOS.iloc[-1]),
                    "%",
                    "#087d72",
                    limits=[0, 100] if full_scale else None,
                    height=230,
                    risk_history=history,
                )
            else:
                st.info("미평가 · 이 환자의 선택 모델 예측 이력이 없습니다.")
        with comparison.container(key="model_scores"):
            model_comparison(pid, int(frame.ICULOS.iloc[-1]))
        vitals, scores, shap = st.tabs(
            ["생체신호", "임상 점수 · SOFA", "예측 설명(XAI)"], default="생체신호"
        )
        with vitals:
            vital_cards(frame)
            with st.expander("시간별 관찰값 표"):
                st.dataframe(frame, hide_index=True, use_container_width=True)
        with scores:
            hour = int(frame.ICULOS.iloc[-1])
            reports = (
                h[-1].get("sofa_score")
                for models in histories_by_model.values()
                if (h := models.get(pid)) and h[-1]["ICULOS"] == hour
            )
            clinical(next((r for r in reports if r and r["hour"] == hour), None))
        with shap:
            if not history:
                st.info("위험도를 계산하면 해당 시점의 설명을 볼 수 있습니다.")
                return
            last = history[-1]
            starts = alert_starts(history)
            choices = {f"마지막 시점 · ICU {last['ICULOS']}h": last}
            for row in reversed(starts):
                choices[f"Alert 시작 · ICU {row['ICULOS']}h"] = row
            selected = st.radio(
                "설명 시점", list(choices), horizontal=True, key=f"xai-time-{model}-{pid}"
            )
            row = choices[selected]
            if not starts:
                st.caption("최근 24시간에 임계값 미만에서 Alert로 전환된 시점이 없습니다.")
            actual = row.get("explanation")
            is_latest = row is last
            error = errors.get(pid) if is_latest and shap_failed else row.get("shap_error")
            if error:
                st.warning(error)
            if not actual:
                retry = (
                    st.button("SHAP 설명만 재시도" if error else "마지막 시점 SHAP 계산")
                    if error or is_latest
                    else False
                )
                if retry or (not is_latest and not error):
                    try:
                        with st.spinner(f"ICU {row['ICULOS']}h · {model} SHAP 계산 중"):
                            window = frame[frame.ICULOS <= row["ICULOS"]]
                            row["explanation"] = fetch_last_explanation(pid, window, row, model)
                        row.pop("shap_error", None)
                        if is_latest:
                            errors.pop(pid, None)
                    except (httpx.HTTPError, ValueError) as exc:
                        row["shap_error"] = f"SHAP 계산 실패 · {exc}"
                        if is_latest:
                            errors[pid] = row["shap_error"]
                    st.rerun()
            explanation(row, actual)


def select_patient(pid):
    state.patient = pid


if page == "모델 평가":
    evaluation()
elif page == "파일 업로드":
    upload()
else:
    monitoring()
