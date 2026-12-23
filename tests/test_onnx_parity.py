"""Thorough Phase 3 tests: causal windows, GRU/LSTM training, ONNX parity, INT8, bench & API."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest


def test_causal_windows_padding_cell_isolation_and_no_future_leakage():
    pytest.importorskip("torch")
    from src.models.seq_model import apply_scaler, build_causal_windows, fit_scaler

    feat_cols = ["f1", "f2", "const_col"]
    train_df = pd.DataFrame(
        {
            "cell_id": ["A", "A", "B", "B"],
            "discharge_index": [1, 2, 1, 2],
            "f1": [1.0, 2.0, 3.0, np.nan],
            "f2": [10.0, 20.0, 30.0, 40.0],
            "const_col": [5.0, 5.0, 5.0, 5.0],
            "soh": [0.95, 0.90, 0.92, 0.88],
        }
    )
    scaler = fit_scaler(train_df, feat_cols, seq_len=3)
    assert scaler["std"][2] == 1.0  # zero-variance column guarded against division by zero
    assert np.isfinite(scaler["mean"]).all()

    with pytest.raises(ValueError, match="seq_len"):
        fit_scaler(train_df, feat_cols, seq_len=0)
    with pytest.raises(ValueError, match="empty"):
        fit_scaler(train_df.iloc[0:0], feat_cols, seq_len=3)
    with pytest.raises(ValueError, match="feature_columns"):
        fit_scaler(train_df, [], seq_len=3)

    # Interleave cell rows out of order to ensure grouping & sorting isolate cells cleanly.
    interleaved = pd.DataFrame(
        {
            "cell_id": ["C1", "C2", "C1", "C2", "C1"],
            "discharge_index": [2, 1, 1, 2, 3],
            "f1": [2.0, 100.0, 1.0, 200.0, 3.0],
            "f2": [20.0, 1000.0, 10.0, 2000.0, 30.0],
            "const_col": [5.0, 5.0, 5.0, 5.0, 5.0],
            "soh": [0.90, 0.85, 0.95, 0.80, 0.86],
        }
    )
    X, y, meta = build_causal_windows(interleaved, scaler)
    assert X.shape == (5, 3, 3)
    assert y.shape == (5,)
    assert np.isfinite(X).all()

    # Cell C1 cycle 1 must be left-padded with its own cycle-1 scaled row (no C2 leakage).
    c1_r1_idx = meta.index[(meta["cell_id"] == "C1") & (meta["discharge_index"] == 1)][0]
    expected_c1_r1 = apply_scaler(np.array([[1.0, 10.0, 5.0]], dtype=np.float32), scaler)[0]
    assert np.allclose(X[c1_r1_idx, 0], expected_c1_r1)
    assert np.allclose(X[c1_r1_idx, 1], expected_c1_r1)
    assert np.allclose(X[c1_r1_idx, 2], expected_c1_r1)

    # Perturbing C1 cycle 3 must NOT affect C1 cycle 1 or cycle 2 windows.
    perturbed = interleaved.copy()
    perturbed.loc[(perturbed["cell_id"] == "C1") & (perturbed["discharge_index"] == 3), "f1"] = 999
    X_p, _, meta_p = build_causal_windows(perturbed, scaler)
    for idx in (1, 2):
        i_a = meta.index[(meta["cell_id"] == "C1") & (meta["discharge_index"] == idx)][0]
        i_b = meta_p.index[(meta_p["cell_id"] == "C1") & (meta_p["discharge_index"] == idx)][0]
        assert np.array_equal(X[i_a], X_p[i_b])


def test_seq_model_reproducibility_monotonicity_holdout_and_mlflow(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    mlflow = pytest.importorskip("mlflow")
    import torch

    from src.features.extract import run as extract_run
    from src.models.seq_model import build_seq_model, monotonicity_loss, train_seq_model
    from src.pipeline import generate_synthetic_processed

    # Monotonicity loss: decreasing sequence -> 0; upward jump > mono_eps -> > 0.
    dec = torch.tensor([[0.95, 0.94, 0.93, 0.92]])
    inc = torch.tensor([[0.90, 0.95, 0.95, 0.95]])
    assert monotonicity_loss(dec, mono_eps=0.005).item() == pytest.approx(0.0)
    assert monotonicity_loss(inc, mono_eps=0.005).item() > 0.0

    # Invalid arch/epoch guards.
    with pytest.raises(ValueError, match="Unsupported arch"):
        build_seq_model("transformer", n_features=4)

    mlflow_db = tmp_path / "mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{mlflow_db.as_posix()}")

    data_dir = generate_synthetic_processed(tmp_path / "syn", n_cycles=20, seed=13)
    feat_path = extract_run(data_dir)

    res_a = train_seq_model(feat_path, tmp_path / "art_a", epochs=3, seq_len=4, seed=13, arch="gru")
    res_b = train_seq_model(feat_path, tmp_path / "art_b", epochs=3, seq_len=4, seed=13, arch="gru")
    assert res_a["test"]["rmse"] == pytest.approx(res_b["test"]["rmse"], abs=1e-7)
    assert res_a["test"]["mae"] == pytest.approx(res_b["test"]["mae"], abs=1e-7)
    assert 1 <= res_a["best_epoch"] <= 3
    assert res_a["test_per_cell"]
    assert res_a["test_per_regime"]

    # Regime holdout (no val split) on LSTM.
    res_holdout = train_seq_model(
        feat_path,
        tmp_path / "art_lstm_ho",
        epochs=2,
        seq_len=4,
        seed=13,
        arch="lstm",
        holdout_group="low_temp",
    )
    assert res_holdout["arch"] == "lstm"
    assert res_holdout["split"] == "holdout_low_temp"
    assert res_holdout["val"] == {}
    assert set(res_holdout["test_per_regime"]) == {"low_temp"}

    # Verify MLflow logged params, per-cell & per-regime metrics, and artifacts.
    client = mlflow.tracking.MlflowClient(tracking_uri=f"sqlite:///{mlflow_db.as_posix()}")
    exp = client.get_experiment_by_name("ev-battery-soh")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) >= 3
    lstm_run = next(r for r in runs if r.data.params.get("arch") == "lstm")
    assert lstm_run.data.params["split"] == "holdout_low_temp"
    assert any(k.startswith("test_rmse_cell_") for k in lstm_run.data.metrics)
    assert any(k.startswith("test_mae_regime_") for k in lstm_run.data.metrics)


@pytest.mark.parametrize("arch", ["gru", "lstm"])
def test_onnx_export_parity_dynamic_batches_gru_and_lstm(tmp_path, monkeypatch, arch):
    pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")

    from src.features.extract import run as extract_run
    from src.models.export_onnx import export_onnx_models
    from src.models.seq_model import load_seq_checkpoint, train_seq_model
    from src.pipeline import generate_synthetic_processed

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")

    data_dir = generate_synthetic_processed(tmp_path / "syn", n_cycles=16, seed=11)
    feat_path = extract_run(data_dir)
    art_dir = tmp_path / "artifacts"

    train_seq_model(feat_path, art_dir, epochs=2, seq_len=4, arch=arch)
    meta = export_onnx_models(art_dir, batch_sizes=(1, 5, 17))

    assert meta["arch"] == arch
    assert meta["model_version"] == f"{arch}-onnx-0.1.0"
    assert meta["parity"]["passed"] is True
    assert meta["parity"]["batch_sizes_checked"] == [1, 5, 17]
    assert np.isfinite(meta["int8_parity"]["max_abs_diff_vs_pt"])
    assert meta["sizes_mb"]["onnx_int8"] > 0

    fp32_path = art_dir / "model_fp32.onnx"
    int8_path = art_dir / "model_int8.onnx"
    assert not (art_dir / "model_fp32.onnx.data").exists(), "model_fp32.onnx must be self-contained"
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    # Verify model.onnx works when copied alone to a fresh directory (no sidecar dependency).
    isolated_dir = tmp_path / "isolated_serving"
    isolated_dir.mkdir()
    isolated_model = isolated_dir / "model.onnx"
    isolated_model.write_bytes((art_dir / "model.onnx").read_bytes())
    ort.InferenceSession(str(isolated_model), providers=["CPUExecutionProvider"])

    pt_model, _ = load_seq_checkpoint(art_dir / "seq_model.pt")
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    import torch

    for batch_size in (1, 8):
        probe = (
            np.random.default_rng(batch_size)
            .normal(size=(batch_size, 4, meta["n_features"]))
            .astype(np.float32)
        )
        with torch.no_grad():
            pt_out = pt_model(torch.from_numpy(probe)).numpy()
        int8_out = sess_int8.run(["soh"], {"features": probe})[0]
        assert int8_out.shape == pt_out.shape == (batch_size,)
        assert np.isfinite(int8_out).all()

    # Error paths: missing checkpoint and impossible tolerance.
    with pytest.raises(FileNotFoundError, match="seq_model.pt"):
        export_onnx_models(tmp_path / "missing_dir")
    with pytest.raises(AssertionError, match="parity failed"):
        export_onnx_models(art_dir, atol=0.0, rtol=0.0, batch_sizes=(2,))


def test_benchmark_and_end_to_end_pipeline(tmp_path, monkeypatch):
    pytest.importorskip("xgboost")
    pytest.importorskip("lightgbm")
    pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    mlflow = pytest.importorskip("mlflow")

    from src.pipeline import run_pipeline

    mlflow_db = tmp_path / "mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{mlflow_db.as_posix()}")

    art_dir = tmp_path / "artifacts"
    summary = run_pipeline(artifacts_dir=art_dir, synthetic=True, epochs=3, seq_len=4, arch="lstm")

    bench = summary["benchmark"]
    assert bench["arch"] == "lstm"
    assert len(bench["benchmarks"]) == 3
    assert len(bench["baseline_comparison"]) == 2  # xgboost + lightgbm

    by_rt = {r["runtime"]: r for r in bench["benchmarks"]}
    for r in bench["benchmarks"]:
        assert r["size_mb"] > 0
        assert r["p50_ms"] > 0
        assert r["p95_ms"] >= r["p50_ms"]
        assert np.isfinite(r["test_rmse"])
        assert np.isfinite(r["test_mae"])
    assert by_rt["ONNX Runtime FP32"]["max_abs_diff_vs_pt"] < 1e-4

    md = (art_dir / "benchmark.md").read_text()
    assert "PyTorch FP32" in md
    assert "ONNX Runtime INT8" in md
    assert "Tabular Baseline Comparison" in md

    client = mlflow.tracking.MlflowClient(tracking_uri=f"sqlite:///{mlflow_db.as_posix()}")
    exp = client.get_experiment_by_name("ev-battery-soh")
    assert exp is not None
    bench_runs = [
        r
        for r in client.search_runs([exp.experiment_id])
        if r.data.params.get("model_type") == "lstm_benchmark"
    ]
    assert len(bench_runs) == 1
    assert "onnx_int8_p50_ms" in bench_runs[0].data.metrics


def test_fastapi_serving_503_single_and_window_parity(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from api import main as api_main
    from src.features.extract import run as extract_run
    from src.models.export_onnx import export_onnx_models
    from src.models.seq_model import build_causal_windows, train_seq_model
    from src.pipeline import generate_synthetic_processed

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")

    # 503 when model is missing.
    api_main._CACHE.clear()
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "does_not_exist.onnx"))
    client = TestClient(api_main.app)
    assert client.get("/health").json()["model_loaded"] is False
    assert client.post("/predict", json={"cell_id": "B0005"}).status_code == 503

    # Build real GRU ONNX artifacts.
    data_dir = generate_synthetic_processed(tmp_path / "syn", n_cycles=16, seed=19)
    feat_path = extract_run(data_dir)
    art_dir = tmp_path / "artifacts"
    train_seq_model(feat_path, art_dir, epochs=2, seq_len=4, arch="gru")
    export_onnx_models(art_dir, batch_sizes=(1, 4))

    # 503 when scaler is missing.
    scaler_backup = (art_dir / "scaler.json").read_text()
    (art_dir / "scaler.json").unlink()
    api_main._CACHE.clear()
    monkeypatch.setenv("MODEL_PATH", str(art_dir / "model.onnx"))
    assert client.post("/predict", json={"cell_id": "SYN001"}).status_code == 503

    # Restore scaler and verify single, short-window, long-window, and exact parity.
    (art_dir / "scaler.json").write_text(scaler_backup)
    api_main._CACHE.clear()
    assert client.get("/health").json()["model_loaded"] is True

    # Single-cycle payload.
    r_single = client.post(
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
    assert r_single.status_code == 200
    assert np.isfinite(r_single.json()["soh"])
    assert r_single.json()["model_version"] == "gru-onnx-0.1.0"

    # Exact parity between API window payload and direct ORT inference on build_causal_windows.
    df = pd.read_parquet(feat_path)
    scaler = json.loads(scaler_backup)
    cell_df = df[df["cell_id"] == "SYN001"].sort_values("discharge_index").reset_index(drop=True)
    feat_cols = scaler["feature_columns"]
    window_rows = cell_df.iloc[:6][feat_cols].to_dict(orient="records")

    r_win = client.post("/predict", json={"cell_id": "SYN001", "window": window_rows})
    assert r_win.status_code == 200

    X_cell, _, _ = build_causal_windows(cell_df.iloc[:6], scaler)
    sess = ort.InferenceSession(str(art_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    expected_soh = float(sess.run(["soh"], {"features": X_cell[5:6]})[0][0])
    assert r_win.json()["soh"] == pytest.approx(expected_soh, abs=1e-6)

    # Short window (< seq_len=4) left-pads identically to build_causal_windows at cycle 2.
    short_rows = cell_df.iloc[:2][feat_cols].to_dict(orient="records")
    r_short = client.post("/predict", json={"cell_id": "SYN001", "window": short_rows})
    assert r_short.status_code == 200
    expected_short = float(sess.run(["soh"], {"features": X_cell[1:2]})[0][0])
    assert r_short.json()["soh"] == pytest.approx(expected_short, abs=1e-6)
