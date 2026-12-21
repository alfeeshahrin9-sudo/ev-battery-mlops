"""Causal, no-proxy per-cycle physics feature extraction and SoH/RUL target construction.

Every feature at cycle t uses ONLY measurements from cycle <= t of that cell (zero future
leakage). Full-cycle capacity proxies (current-cycle throughput_ah, energy_wh, duration_s,
and full-cycle dv_dt_mean) are excluded from FEATURE_COLUMNS; cumulative usage and rolling
duration history are strictly lagged to cycles < t (t - 1).

Usage:
  python -m src.features.extract [--processed-dir data/processed]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import PROCESSED_DIR, load_config

log = logging.getLogger(__name__)

FEATURE_COLUMNS: tuple[str, ...] = (
    "discharge_index",
    "v_min",
    "v_max",
    "v_mean",
    "v_std",
    "v_drop",
    "i_mean",
    "i_abs_mean",
    "temp_min",
    "temp_max",
    "temp_mean",
    "temp_rise",
    "time_in_3p8_3p4v_s",
    "ambient_temperature",
    "cutoff_v",
    "prev_cum_throughput_ah",
    "prev_cum_energy_wh",
    "rolling5_v_mean",
    "rolling5_temp_max",
    "prev_rolling5_duration_s",
    "v_mean_rel_c1",
    "temp_rise_rel_c1",
    "time_in_3p8_3p4v_rel_c1",
)


def _timeseries_aggregates(ts_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-(cell_id, discharge_index) timeseries physics features."""
    cols = ["cell_id", "discharge_index", "v_std", "energy_wh", "time_in_3p8_3p4v_s"]
    if ts_df.empty:
        return pd.DataFrame(
            {
                "cell_id": pd.Series(dtype="object"),
                "discharge_index": pd.Series(dtype="int64"),
                "v_std": pd.Series(dtype="float64"),
                "energy_wh": pd.Series(dtype="float64"),
                "time_in_3p8_3p4v_s": pd.Series(dtype="float64"),
            }
        )

    rows: list[dict] = []
    for (cell_id, dis_idx), grp in ts_df.groupby(["cell_id", "discharge_index"], sort=False):
        grp_sorted = grp.sort_values("time_s")
        t = grp_sorted["time_s"].to_numpy(dtype=float)
        v = grp_sorted["voltage_v"].to_numpy(dtype=float)
        i = grp_sorted["current_a"].to_numpy(dtype=float)

        v_finite = v[np.isfinite(v)]
        v_std = float(np.std(v_finite)) if v_finite.size > 0 else 0.0

        p = v * np.abs(i)
        finite_p = np.isfinite(t) & np.isfinite(p)
        energy_wh = (
            float(np.trapezoid(p[finite_p], t[finite_p]) / 3600.0) if finite_p.sum() > 1 else 0.0
        )

        if t.size > 1:
            dt = np.diff(t)
            v_mid = 0.5 * (v[:-1] + v[1:])
            in_band = (
                np.isfinite(dt) & (dt >= 0) & np.isfinite(v_mid) & (v_mid >= 3.4) & (v_mid <= 3.8)
            )
            time_band = float(dt[in_band].sum())
        else:
            time_band = 0.0

        rows.append(
            {
                "cell_id": cell_id,
                "discharge_index": int(dis_idx),
                "v_std": v_std,
                "energy_wh": energy_wh,
                "time_in_3p8_3p4v_s": time_band,
            }
        )
    return pd.DataFrame(rows, columns=cols)


def _compute_rul_targets(df: pd.DataFrame, eol_threshold: float) -> pd.DataFrame:
    """Compute right-censored RUL (cycles remaining until first cycle with soh <= eol_threshold)."""
    out = df.copy()
    rul_vals = pd.Series(np.nan, index=out.index, dtype=float)
    censored = pd.Series(True, index=out.index, dtype=bool)

    for _, idx in out.groupby("cell_id", sort=False).groups.items():
        sub = out.loc[idx].sort_values("discharge_index")
        hit = sub[sub["soh"] <= eol_threshold]
        if hit.empty:
            continue
        eol_cycle = int(hit.iloc[0]["discharge_index"])
        mask_before_or_at = sub["discharge_index"] <= eol_cycle
        sub_idx = sub.index[mask_before_or_at]
        rul_vals.loc[sub_idx] = (eol_cycle - sub.loc[sub_idx, "discharge_index"]).astype(float)
        censored.loc[sub_idx] = False
        # Cycles strictly after the first EOL crossing have 0 remaining life and are uncensored.
        after_idx = sub.index[~mask_before_or_at]
        if len(after_idx):
            rul_vals.loc[after_idx] = 0.0
            censored.loc[after_idx] = False

    out["rul_cycles"] = rul_vals
    out["rul_censored"] = censored
    return out


def extract_features(
    cycles_df: pd.DataFrame,
    ts_df: pd.DataFrame,
    cfg: dict | None = None,
) -> pd.DataFrame:
    """Extract causal per-cycle features and SoH/RUL targets from clean discharge tables."""
    cfg = cfg or load_config()
    nominal = float(cfg["cell"]["nominal_capacity_ah"])
    eol_threshold = float(cfg["targets"]["eol_soh_threshold"])

    df = cycles_df.sort_values(["cell_id", "discharge_index"]).reset_index(drop=True).copy()
    ts_agg = _timeseries_aggregates(ts_df)
    df = df.merge(ts_agg, on=["cell_id", "discharge_index"], how="left")
    df["v_std"] = pd.to_numeric(df["v_std"], errors="coerce").fillna(0.0)
    df["energy_wh"] = pd.to_numeric(df["energy_wh"], errors="coerce").fillna(0.0)
    df["time_in_3p8_3p4v_s"] = pd.to_numeric(df["time_in_3p8_3p4v_s"], errors="coerce").fillna(0.0)

    df["v_drop"] = df["v_max"] - df["v_min"]
    df["temp_rise"] = df["temp_max"] - df["temp_min"]

    # Strictly causal per-cell history (sorted by discharge_index).
    # Cumulative throughput/energy and rolling duration are lagged to cycles < t (t - 1) so
    # current-cycle capacity proxies never enter the feature vector.
    grouped = df.groupby("cell_id", sort=False)
    df["prev_cum_throughput_ah"] = grouped["throughput_ah"].transform(
        lambda s: s.fillna(0.0).shift(1, fill_value=0.0).cumsum()
    )
    df["prev_cum_energy_wh"] = grouped["energy_wh"].transform(
        lambda s: s.fillna(0.0).shift(1, fill_value=0.0).cumsum()
    )
    df["rolling5_v_mean"] = grouped["v_mean"].transform(
        lambda s: s.rolling(window=5, min_periods=1).mean()
    )
    df["rolling5_temp_max"] = grouped["temp_max"].transform(
        lambda s: s.rolling(window=5, min_periods=1).max()
    )
    df["prev_rolling5_duration_s"] = (
        grouped["duration_s"]
        .transform(lambda s: s.shift(1).rolling(window=5, min_periods=1).mean())
        .fillna(0.0)
    )

    # Baseline-relative causal features anchored to each cell's earliest cycle (cycle 1).
    df["v_mean_rel_c1"] = df["v_mean"] - grouped["v_mean"].transform("first")
    df["temp_rise_rel_c1"] = df["temp_rise"] - grouped["temp_rise"].transform("first")
    first_band = grouped["time_in_3p8_3p4v_s"].transform("first").clip(lower=1.0)
    df["time_in_3p8_3p4v_rel_c1"] = df["time_in_3p8_3p4v_s"] / first_band

    df["soh"] = df["capacity_ah"].astype(float) / nominal
    df = _compute_rul_targets(df, eol_threshold)

    meta_cols = [
        c
        for c in ("cell_id", "regime", "regime_group", "soh", "rul_cycles", "rul_censored")
        if c in df.columns
    ]
    ordered = meta_cols + [c for c in FEATURE_COLUMNS if c not in meta_cols]
    return df[ordered]


def run(processed_dir: Path = PROCESSED_DIR) -> Path:
    cfg = load_config()
    cycles_path = processed_dir / "discharge_cycles_clean.parquet"
    ts_clean_path = processed_dir / "discharge_timeseries_clean.parquet"
    ts_path = (
        ts_clean_path if ts_clean_path.exists() else processed_dir / "discharge_timeseries.parquet"
    )
    if not cycles_path.exists():
        raise FileNotFoundError(f"Missing {cycles_path}; run src.data.build first.")

    cycles_df = pd.read_parquet(cycles_path)
    ts_df = pd.read_parquet(ts_path) if ts_path.exists() else pd.DataFrame()
    features_df = extract_features(cycles_df, ts_df, cfg)

    out_path = processed_dir / "features.parquet"
    features_df.to_parquet(out_path, index=False)
    schema = {
        "feature_columns": list(FEATURE_COLUMNS),
        "n_rows": int(len(features_df)),
        "n_cells": int(features_df["cell_id"].nunique()),
        "eol_soh_threshold": float(cfg["targets"]["eol_soh_threshold"]),
    }
    (processed_dir / "feature_schema.json").write_text(json.dumps(schema, indent=2))
    log.info("Wrote %s (%d rows, %d features)", out_path, len(features_df), len(FEATURE_COLUMNS))
    return out_path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run(args.processed_dir)


if __name__ == "__main__":
    main()
