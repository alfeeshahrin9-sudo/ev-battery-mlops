"""Tests for PyTorch -> ONNX (dynamo=True) parity, INT8 quantization, and FastAPI inference."""

from __future__ import annotations

import numpy as np
import pytest


def test_onnx_export_parity_int8_and_api(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("fastapi")

    from fastapi.testclient import TestClient

    from api import main as api_main
    from src.features.extract import run as extract_run
    from src.models.benchmark import run_benchmark
    from src.models.export_onnx import export_onnx_models
    from src.models.seq_model import train_seq_model
    from src.pipeline import generate_synthetic_processed

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")

    data_dir = generate_synthetic_processed(tmp_path / "syn", n_cycles=20, seed=11)
    feat_path = extract_run(data_dir)
    art_dir = tmp_path / "artifacts"

    train_seq_model(feat_path, art_dir, epochs=3, seq_len=4)
    meta = export_onnx_models(art_dir)
    assert meta["parity"]["passed"] is True
    assert (art_dir / "model_fp32.onnx").exists()
    assert (art_dir / "model_int8.onnx").exists()

    sess_int8 = ort.InferenceSession(
        str(art_dir / "model_int8.onnx"), providers=["CPUExecutionProvider"]
    )
    probe = np.zeros((2, 4, meta["n_features"]), dtype=np.float32)
    int8_out = sess_int8.run(["soh"], {"features": probe})[0]
    assert int8_out.shape == (2,)
    assert np.isfinite(int8_out).all()

    bench = run_benchmark(art_dir, feat_path)
    assert len(bench["benchmarks"]) == 3
    assert (art_dir / "benchmark.md").exists()

    # FastAPI endpoint test with real exported ONNX model
    api_main._CACHE.clear()
    monkeypatch.setenv("MODEL_PATH", str(art_dir / "model.onnx"))
    client = TestClient(api_main.app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["model_loaded"] is True

    resp = client.post(
        "/predict",
        json={
            "cell_id": "SYN001",
            "discharge_index": 5,
            "v_min": 2.7,
            "v_mean": 3.55,
            "temp_max": 32.0,
            "time_in_3p8_3p4v_s": 1400.0,
            "prev_cum_throughput_ah": 7.4,
            "v_mean_rel_c1": -0.05,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["cell_id"] == "SYN001"
    assert np.isfinite(body["soh"])
    assert body["model_version"] == "gru-onnx-0.1.0"
