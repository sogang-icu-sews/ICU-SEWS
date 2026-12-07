"""Shared batch transport for both SEWS FastAPI entry points."""

from typing import Generic, TypeVar

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, ValidationError

from .clinical import ClinicalRequest

T = TypeVar("T", bound=BaseModel)
MAX_WINDOWS = 96


class BatchRequest(BaseModel):
    """Ordered prediction windows. Invalid patient records receive individual errors."""

    patients: list[ClinicalRequest | dict] = Field(min_length=1, max_length=MAX_WINDOWS)


class BatchItem(BaseModel, Generic[T]):
    patient_id: str | None
    hour: int | None
    prediction: T | None = None
    error: str | None = None


class BatchResponse(BaseModel, Generic[T]):
    results: list[BatchItem[T]]


def batch_router(predict, response_type):
    router = APIRouter()

    @router.post("/predict_batch", response_model=BatchResponse[response_type])
    def predict_batch(payload: BatchRequest, request: Request):
        """Run the normal predictor per window, preserving input order and partial successes."""
        results = []
        for item in payload.patients:
            if isinstance(item, dict):
                try:
                    item = ClinicalRequest.model_validate(item)
                except ValidationError as exc:
                    pid = item.get("patient_id")
                    results.append(
                        {
                            "patient_id": pid if isinstance(pid, str) else None,
                            "hour": None,
                            "error": str(exc.errors(include_input=False)[0]["msg"]),
                        }
                    )
                    continue
            result = {"patient_id": item.patient_id, "hour": item.observations[-1].iculos}
            try:
                result["prediction"] = predict(item, request)
            except HTTPException as exc:
                result["error"] = str(exc.detail)
            results.append(result)
        return {"results": results}

    return router
