"""FastAPI inference service (Phase 4 target: ONNX Runtime SoH/RUL model).

Phase 1 ships the service skeleton so the Docker image, healthcheck and CI wiring exist from
day one. /predict returns 503 until a model artifact is placed at MODEL_PATH.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.onnx"))

app = FastAPI(title="EV Battery SoH/RUL API", version="0.1.0")


class CycleFeatures(BaseModel):
    cell_id: str = Field(examples=["B0005"])
    discharge_index: int = Field(ge=1)
    v_min: float
    v_mean: float
    temp_max: float
    throughput_ah: float
    duration_s: float


class Prediction(BaseModel):
    cell_id: str
    soh: float
    rul_cycles: float | None
    model_version: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": MODEL_PATH.exists(), "model_path": str(MODEL_PATH)}


@app.post("/predict", response_model=Prediction)
def predict(features: CycleFeatures) -> Prediction:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="model not deployed yet (Phase 3/4)")
    raise HTTPException(status_code=501, detail="inference wiring lands in Phase 4")
