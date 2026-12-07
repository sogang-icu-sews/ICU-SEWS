"""Clinical scores shared by the single-window and batched prediction APIs."""

from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat, model_validator

from icu_sews.api.schemas import HourlyMeasurement, PredictionRequest, PredictionResponse
from icu_sews.features.clinical_scores import calculate_qsofa


class ClinicalMeasurement(HourlyMeasurement):
    Platelets: FiniteFloat | None = None
    Bilirubin_total: FiniteFloat | None = None
    Creatinine: FiniteFloat | None = None
    MAP: FiniteFloat | None = None


class ClinicalRequest(PredictionRequest):
    observations: list[ClinicalMeasurement] = Field(min_length=1, max_length=24)
    # Earlier observations in the same clinical window, before a gap in model inputs.
    prior_observations: list[ClinicalMeasurement] = Field(default_factory=list, max_length=23)

    @model_validator(mode="after")
    def check_prior_hours(self):
        hours = [r.iculos for r in self.prior_observations]
        first, last = self.observations[0].iculos, self.observations[-1].iculos
        if hours != sorted(set(hours)) or any(not last - 24 < hour < first for hour in hours):
            raise ValueError(
                "prior_observations must precede model inputs within the last 24 hours"
            )
        return self


class Component(BaseModel):
    organ: str
    status: Literal["확정", "부분", "계산 불가"]
    score: int | None
    value: float | None = None
    unit: str = ""
    hour: int | None = None
    reason: str


class Criterion(BaseModel):
    name: str
    value: float | None
    unit: str
    score: int | None


class SofaScore(BaseModel):
    hour: int
    window_start: int
    total: int | None
    components: list[Component]
    qsofa: list[Criterion]


class ClinicalPrediction(PredictionResponse):
    sofa_score: SofaScore


def score_window(request: ClinicalRequest) -> SofaScore:
    latest = request.observations[-1]
    window = [
        r
        for r in request.prior_observations + request.observations
        if r.iculos > latest.iculos - 24
    ]
    components = []
    for organ, field, unit, low, cuts, reason in (
        ("응고", "Platelets", "×10³/µL", True, (150, 100, 50, 20), "측정됨"),
        ("간", "Bilirubin_total", "mg/dL", False, (1.2, 2, 6, 12), "측정됨"),
        ("신장", "Creatinine", "mg/dL", False, (1.2, 2, 3.5, 5), "Cr 기준 · 소변량 미제공"),
        ("심혈관", "MAP", "mmHg", True, (70,), "MAP 기준 하한 · 승압제 미제공"),
    ):
        measured = [
            (getattr(row, field), row.iculos) for row in window if getattr(row, field) is not None
        ]
        if not measured:
            components.append(
                Component(organ=organ, status="계산 불가", score=None, reason="관찰 구간 미측정")
            )
            continue
        value, hour = max(measured, key=lambda pair: (-pair[0] if low else pair[0], pair[1]))
        score = sum(value < cut if low else value >= cut for cut in cuts)
        status = "부분" if organ in {"신장", "심혈관"} and score < 4 else "확정"
        components.append(
            Component(
                organ=organ,
                status=status,
                score=score,
                value=value,
                unit=unit,
                hour=hour,
                reason=reason,
            )
        )
    for organ, reason in [("호흡", "PaO₂ 및 호흡 보조 정보 미제공"), ("중추신경", "GCS 미제공")]:
        components.append(Component(organ=organ, status="계산 불가", score=None, reason=reason))
    q = calculate_qsofa(latest.Resp, latest.SBP, None)
    return SofaScore(
        hour=latest.iculos,
        window_start=window[0].iculos,
        total=None,
        components=components,
        qsofa=[
            Criterion(name="호흡수", value=latest.Resp, unit="/min", score=q.respiratory),
            Criterion(
                name="수축기혈압", value=latest.SBP, unit="mmHg", score=q.systolic_blood_pressure
            ),
            Criterion(name="의식 변화", value=None, unit="", score=None),
        ],
    )
