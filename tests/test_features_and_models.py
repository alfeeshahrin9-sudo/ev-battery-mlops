"""Tests for causal feature extraction, RUL censoring, and ML/GRU training."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.validate import validate
from src.features.extract import FEATURE_COLUMNS, extract_features


def test_extract_features_schema_and_censored_rul(synthetic_tables, cfg):
    vres = validate(synthetic_tables, cfg)
    feats = extract_features(vres.clean, synthetic_tables["discharge_timeseries"], cfg)
    for col in FEATURE_COLUMNS:
        assert col in feats.columns
        assert feats[col].notna().all(), f"NaNs found in {col}"

    # All synthetic cells have capacity >= 1.45 Ah (> 70% of 2.0 Ah = 1.40 Ah), so RUL is censored.
    assert feats["rul_censored"].all()
    assert feats["rul_cycles"].isna().all()

    # Baseline-relative causal features should be 0.0 at each cell's first cycle.
    first_cycles = feats.sort_values("discharge_index").groupby("cell_id").first()
    assert np.allclose(first_cycles["v_mean_rel_c1"], 0.0)
    assert np.allclose(first_cycles["temp_rise_rel_c1"], 0.0)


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


def test_extract_features_is_strictly_causal(synthetic_tables, cfg):
    vres = validate(synthetic_tables, cfg)
    clean = vres.clean.copy()
    ts = synthetic_tables["discharge_timeseries"].copy()

    base = extract_features(clean, ts, cfg)

    # Perturb the final discharge cycle of B0005 (discharge_index == 3).
    mask_c = (clean["cell_id"] == "B0005") & (clean["discharge_index"] == 3)
    clean.loc[mask_c, ["v_mean", "temp_max", "duration_s", "throughput_ah"]] *= 1.5
    mask_t = (ts["cell_id"] == "B0005") & (ts["discharge_index"] == 3)
    ts.loc[mask_t, "voltage_v"] -= 0.3

    perturbed = extract_features(clean, ts, cfg)

    earlier = (base["cell_id"] == "B0005") & (base["discharge_index"] < 3)
    pd.testing.assert_frame_equal(
        base.loc[earlier, list(FEATURE_COLUMNS)].reset_index(drop=True),
        perturbed.loc[earlier, list(FEATURE_COLUMNS)].reset_index(drop=True),
    )


def test_baselines_and_seq_model_train_on_synthetic(tmp_path):
    pytest.importorskip("xgboost")
    pytest.importorskip("lightgbm")
    pytest.importorskip("torch")

    from src.features.extract import run as extract_run
    from src.models.baseline import train_baselines
    from src.models.seq_model import train_seq_model
    from src.pipeline import generate_synthetic_processed

    data_dir = generate_synthetic_processed(tmp_path / "syn", n_cycles=20, seed=7)
    feat_path = extract_run(data_dir)
    art_dir = tmp_path / "artifacts"

    base_res = train_baselines(feat_path, art_dir)
    assert set(base_res["models"]) == {"xgboost", "lightgbm"}
    assert np.isfinite(base_res["models"]["xgboost"]["test"]["rmse"])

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
