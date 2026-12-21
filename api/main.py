"""FastAPI inference service backed by ONNX Runtime.

Serves SoH predictions from MODEL_PATH (default: artifacts/model.onnx) paired with
scaler.json in the same directory. Returns 503 on /predict when no model is deployed yet.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="EV Battery SoH/RUL API", version="0.2.0")

_CACHE: dict[str, Any] = {}


def _model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", "artifacts/model.onnx"))


def _get_runtime() -> tuple[ort.InferenceSession, dict[str, Any], str]:
    model_path = _model_path()
    if not model_path.exists():
        raise HTTPException(status_code=503, detail="model not deployed yet")
    scaler_path = Path(os.getenv("SCALER_PATH", str(model_path.parent / "scaler.json")))
    if not scaler_path.exists():
        raise HTTPException(status_code=503, detail=f"missing scaler at {scaler_path}")

    mtime = (model_path.stat().st_mtime_ns, scaler_path.stat().st_mtime_ns)
    if _CACHE.get("key") != (str(model_path), mtime):
        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        scaler = json.loads(scaler_path.read_text())
        meta_path = model_path.parent / "model_meta.json"
        version = (
            json.loads(meta_path.read_text()).get("model_version", "gru-onnx")
            if meta_path.exists()
            else "gru-onnx"
        )
        _CACHE.clear()
        _CACHE.update(
            {"key": (str(model_path), mtime), "sess": sess, "scaler": scaler, "version": version}
        )
    return _CACHE["sess"], _CACHE["scaler"], _CACHE["version"]


class CycleFeatures(BaseModel):
    cell_id: str = Field(examples=["B0005"])
    discharge_index: int = Field(default=1, ge=1)
    v_min: float = 2.7
    v_max: float = 4.2
    v_mean: float = 3.6
    v_std: float = 0.3
    v_drop: float | None = None
    dv_dt_mean: float | None = None
    i_mean: float = -2.0
    i_abs_mean: float = 2.0
    temp_min: float = 24.0
    temp_max: float = 35.0
    temp_mean: float = 29.0
    temp_rise: float | None = None
    duration_s: float = 3000.0
    throughput_ah: float = 1.8
    energy_wh: float = 6.5
    time_in_3p8_3p4v_s: float = 1800.0
    ambient_temperature: float = 24.0
    cutoff_v: float = 2.7
    cum_throughput_ah: float | None = None
    cum_energy_wh: float | None = None
    rolling5_v_mean: float | None = None
    rolling5_temp_max: float | None = None
    rolling5_duration_s: float | None = None
    window: list[dict[str, float]] | None = None


class Prediction(BaseModel):
    cell_id: str
    soh: float
    rul_cycles: float | None
    model_version: str


def _row_to_vec(
    row: dict[str, Any], feat_cols: list[str], defaults: dict[str, float]
) -> np.ndarray:
    v_drop = row.get("v_drop")
    if v_drop is None and "v_max" in row and "v_min" in row:
        v_drop = float(row["v_max"]) - float(row["v_min"])
    temp_rise = row.get("temp_rise")
    if temp_rise is None and "temp_max" in row and "temp_min" in row:
        temp_rise = float(row["temp_max"]) - float(row["temp_min"])
    dv_dt = row.get("dv_dt_mean")
    if dv_dt is None and v_drop is not None and row.get("duration_s"):
        dv_dt = float(v_drop) / max(float(row["duration_s"]), 1e-6)

    enriched = dict(row)
    if v_drop is not None:
        enriched["v_drop"] = v_drop
    if temp_rise is not None:
        enriched["temp_rise"] = temp_rise
    if dv_dt is not None:
        enriched["dv_dt_mean"] = dv_dt

    return np.array(
        [float(enriched[c]) if enriched.get(c) is not None else defaults[c] for c in feat_cols],
        dtype=np.float32,
    )


@app.get("/health")
def health() -> dict:
    model_path = _model_path()
    return {"status": "ok", "model_loaded": model_path.exists(), "model_path": str(model_path)}


@app.post("/predict", response_model=Prediction)
def predict(features: CycleFeatures) -> Prediction:
    sess, scaler, version = _get_runtime()
    feat_cols: list[str] = scaler["feature_columns"]
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)
    seq_len = int(scaler["seq_len"])
    defaults = {c: float(m) for c, m in zip(feat_cols, mean, strict=True)}

    if features.window:
        rows = features.window[-seq_len:]
        vecs = np.stack([_row_to_vec(r, feat_cols, defaults) for r in rows], axis=0)
        if len(vecs) < seq_len:
            pad = np.repeat(vecs[:1], seq_len - len(vecs), axis=0)
            vecs = np.concatenate([pad, vecs], axis=0)
    else:
        single = _row_to_vec(
            features.model_dump(exclude={"cell_id", "window"}), feat_cols, defaults
        )
        vecs = np.repeat(single[None, :], seq_len, axis=0)

    x = ((vecs - mean) / std)[None, :, :].astype(np.float32)
    soh = float(sess.run(["soh"], {"features": x})[0][0])
    return Prediction(cell_id=features.cell_id, soh=soh, rul_cycles=None, model_version=version)
