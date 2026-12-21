"""Tests for causal no-proxy feature extraction, RUL censoring, and ML/GRU training."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.validate import validate
from src.features.extract import FEATURE_COLUMNS, _compute_rul_targets, extract_features


def test_extract_features_schema_no_proxy_and_censored_rul(synthetic_tables, cfg):
    vres = validate(synthetic_tables, cfg)
    feats = extract_features(vres.clean, synthetic_tables["discharge_timeseries"], cfg)
    for col in FEATURE_COLUMNS:
        assert col in feats.columns
        assert feats[col].notna().all(), f"NaNs found in {col}"

    # Current-cycle capacity proxies must never appear in FEATURE_COLUMNS.
    for proxy in ("capacity_ah", "soh", "throughput_ah", "energy_wh", "duration_s", "dv_dt_mean"):
        assert proxy not in FEATURE_COLUMNS

    # All synthetic cells have capacity >= 1.45 Ah (> 70% of 2.0 Ah = 1.40 Ah), so RUL is censored.
    assert feats["rul_censored"].all()
    assert feats["rul_cycles"].isna().all()

    # Baseline-relative & lagged features at cycle 1 should be anchored to 0.0.
    first_cycles = feats.sort_values("discharge_index").groupby("cell_id").first()
    assert np.allclose(first_cycles["v_mean_rel_c1"], 0.0)
    assert np.allclose(first_cycles["temp_rise_rel_c1"], 0.0)
    assert np.allclose(first_cycles["prev_cum_throughput_ah"], 0.0)
    assert np.allclose(first_cycles["prev_cum_energy_wh"], 0.0)
    assert np.allclose(first_cycles["prev_rolling5_duration_s"], 0.0)


def test_extract_features_uncensored_rul_when_eol_crossed(cfg):
    cycles = pd.DataFrame(
        [
            {
                "cell_id": "B0005",
                "discharge_index": k,
                "ambient_temperature": 24.0,
                "capacity_ah": 1.8 - 0.15 * (k - 1),
                "n_samples": 20,
                "duration_s": 1000.0,
                "v_min": 2.7,
                "v_max": 4.2,
                "v_mean": 3.6,
                "i_mean": -2.0,
                "i_abs_mean": 2.0,
                "temp_min": 24.0,
                "temp_max": 32.0,
                "temp_mean": 28.0,
                "throughput_ah": 1.5,
                "regime": "baseline_24C_2A",
                "regime_group": "baseline",
                "cutoff_v": 2.7,
            }
            for k in range(1, 6)
        ]
    )
    feats = extract_features(cycles, pd.DataFrame(), cfg)
    # 1.8, 1.65, 1.50, 1.35 (SoH=0.675 <= 0.70 at cycle 4), 1.20
    assert not feats["rul_censored"].any()
    assert feats["rul_cycles"].tolist() == [3.0, 2.0, 1.0, 0.0, 0.0]

    # Verify _compute_rul_targets is safe on non-0-based DataFrame indices.
    non_zero = feats[["cell_id", "discharge_index", "soh"]].copy()
    non_zero.index = [10, 20, 30, 40, 50]
    res = _compute_rul_targets(non_zero, cfg["targets"]["eol_soh_threshold"])
    assert res["rul_cycles"].tolist() == [3.0, 2.0, 1.0, 0.0, 0.0]


def test_extract_features_is_strictly_causal_and_no_current_cycle_proxy(synthetic_tables, cfg):
    vres = validate(synthetic_tables, cfg)
    clean = vres.clean.copy()
    ts = synthetic_tables["discharge_timeseries"].copy()

    base = extract_features(clean, ts, cfg)

    # 1. Perturb the final discharge cycle of B0005 (discharge_index == 3): cycles < 3 unchanged.
    mask_c = (clean["cell_id"] == "B0005") & (clean["discharge_index"] == 3)
    clean_p = clean.copy()
    ts_p = ts.copy()
    clean_p.loc[mask_c, ["v_mean", "temp_max", "duration_s", "throughput_ah"]] *= 1.5
    mask_t = (ts_p["cell_id"] == "B0005") & (ts_p["discharge_index"] == 3)
    ts_p.loc[mask_t, "voltage_v"] -= 0.3

    perturbed = extract_features(clean_p, ts_p, cfg)

    earlier = (base["cell_id"] == "B0005") & (base["discharge_index"] < 3)
    pd.testing.assert_frame_equal(
        base.loc[earlier, list(FEATURE_COLUMNS)].reset_index(drop=True),
        perturbed.loc[earlier, list(FEATURE_COLUMNS)].reset_index(drop=True),
    )

    # 2. Perturbing ONLY cycle 3's throughput_ah & duration_s must NOT change cycle 3 features.
    clean_proxy = clean.copy()
    clean_proxy.loc[mask_c, ["throughput_ah", "duration_s"]] *= 3.0
    proxy_feats = extract_features(clean_proxy, ts, cfg)
    cyc3 = (base["cell_id"] == "B0005") & (base["discharge_index"] == 3)
    pd.testing.assert_frame_equal(
        base.loc[cyc3, list(FEATURE_COLUMNS)].reset_index(drop=True),
        proxy_feats.loc[cyc3, list(FEATURE_COLUMNS)].reset_index(drop=True),
    )


def test_baselines_and_seq_model_train_on_synthetic(tmp_path, monkeypatch):
    pytest.importorskip("xgboost")
    pytest.importorskip("lightgbm")
    pytest.importorskip("torch")
    joblib = pytest.importorskip("joblib")
    mlflow = pytest.importorskip("mlflow")

    from src.features.extract import run as extract_run
    from src.models.baseline import train_baselines
    from src.models.seq_model import train_seq_model
    from src.pipeline import generate_synthetic_processed

    mlflow_db = tmp_path / "mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{mlflow_db.as_posix()}")

    # n_cycles=60 creates a mix of uncensored (low_temp/high_power) and right-censored cells.
    data_dir = generate_synthetic_processed(tmp_path / "syn", n_cycles=60, seed=7)
    feat_path = extract_run(data_dir)
    art_dir = tmp_path / "artifacts"

    base_res = train_baselines(feat_path, art_dir)
    assert set(base_res["models"]) == {"xgboost", "lightgbm"}
    assert np.isfinite(base_res["models"]["xgboost"]["test"]["rmse"])
    assert (art_dir / "baselines" / "soh_xgboost.joblib").exists()
    assert (art_dir / "baselines" / "soh_lightgbm.joblib").exists()

    # Verify saved baseline model loads and predicts cleanly.
    bundle = joblib.load(art_dir / "baselines" / "soh_xgboost.joblib")
    assert bundle["target"] == "soh"
    assert bundle["feature_columns"] == list(FEATURE_COLUMNS)

    # Verify right-censored RUL baselines trained and audited censoring explicitly.
    rul = base_res["rul"]
    assert rul["status"] == "trained"
    assert rul["censoring"]["train"]["n_uncensored"] > 0
    assert rul["censoring"]["test"]["n_censored"] > 0
    assert set(rul["models"]) == {"xgboost", "lightgbm"}
    assert np.isfinite(rul["models"]["xgboost"]["test"]["rmse"])
    assert np.isfinite(rul["models"]["xgboost"]["test_censored_eval"]["lower_bound_violation_rate"])
    assert (art_dir / "baselines" / "rul_xgboost.joblib").exists()
    assert (art_dir / "baselines" / "rul_lightgbm.joblib").exists()

    # Verify MLflow logged per-cell, per-regime MAE/RMSE and hyperparameters.
    client = mlflow.tracking.MlflowClient(tracking_uri=f"sqlite:///{mlflow_db.as_posix()}")
    exp = client.get_experiment_by_name("ev-battery-soh")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) >= 4  # 2 SoH + 2 RUL baseline runs
    soh_run = next(r for r in runs if r.data.params.get("target") == "soh")
    assert "max_depth" in soh_run.data.params
    assert any(k.startswith("test_mae_cell_") for k in soh_run.data.metrics)
    assert any(k.startswith("test_rmse_regime_") for k in soh_run.data.metrics)
    assert any(k.startswith("test_mae_regime_") for k in soh_run.data.metrics)

    seq_res = train_seq_model(feat_path, art_dir, epochs=3, seq_len=4)
    assert np.isfinite(seq_res["test"]["rmse"])
    assert (art_dir / "seq_model.pt").exists()
    assert (art_dir / "scaler.json").exists()

    import torch

    from src.models.seq_model import BatteryGRU

    ckpt = torch.load(art_dir / "seq_model.pt", map_location="cpu", weights_only=True)
    m = BatteryGRU(
        n_features=int(ckpt["n_features"]),
        hidden_size=int(ckpt["hidden_size"]),
        num_layers=int(ckpt["num_layers"]),
        dropout=float(ckpt["dropout"]),
    )
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    x = torch.randn(3, 4, int(ckpt["n_features"]))
    with torch.no_grad():
        seq_out = m.forward_sequence(x)
        last_out = m(x)
    assert seq_out.shape == (3, 4)
    assert torch.allclose(seq_out[:, -1], last_out)
