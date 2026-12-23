"""End-to-end ML pipeline: extract features -> baselines -> GRU -> ONNX export -> benchmark.

Supports --synthetic to generate a realistic 12-cell, 4-regime synthetic dataset in
data/synthetic/ and run the full training + ONNX + benchmark flow without real .mat files.

Usage:
  python -m src.pipeline
  python -m src.pipeline --synthetic --epochs 5
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import DATA_DIR, PROCESSED_DIR, REPO_ROOT, load_config
from src.data.splits import grouped_split
from src.features.extract import run as extract_run
from src.models.baseline import train_baselines
from src.models.benchmark import run_benchmark
from src.models.export_onnx import export_onnx_models
from src.models.seq_model import SUPPORTED_ARCHS, train_seq_model

log = logging.getLogger(__name__)


def generate_synthetic_processed(out_dir: Path, n_cycles: int = 50, seed: int = 42) -> Path:
    """Create realistic multi-regime synthetic discharge tables in out_dir for smoke runs."""
    rng = np.random.default_rng(seed)
    cfg = load_config()
    regimes = [
        ("baseline_24C_2A", "baseline", 24.0, 2.0, 2.7, 0.0040),
        ("highpower_24C_4A_square", "high_power", 24.0, 4.0, 2.2, 0.0055),
        ("hightemp_43C_4A", "high_temp", 43.0, 4.0, 2.2, 0.0050),
        ("lowtemp_4C_2A_a", "low_temp", 4.0, 2.0, 2.5, 0.0065),
    ]

    cycle_rows: list[dict] = []
    ts_chunks: list[dict] = []
    cell_num = 1
    for reg_name, reg_group, amb_t, i_amp, cutoff, fade_rate in regimes:
        for _ in range(3):  # 3 cells per regime = 12 cells total
            cell_id = f"SYN{cell_num:03d}"
            cell_num += 1
            init_cap = 1.95 + rng.normal(0.0, 0.03)
            for k in range(1, n_cycles + 1):
                cap = max(0.8, init_cap * (1.0 - fade_rate * k) + rng.normal(0.0, 0.008))
                dur = (cap / i_amp) * 3600.0
                n_pts = 20
                t = np.linspace(0.0, dur, n_pts)
                v = np.linspace(4.15, cutoff, n_pts) + rng.normal(0.0, 0.01, n_pts)
                i_arr = np.full(n_pts, -i_amp)
                temp = np.linspace(amb_t, amb_t + 6.0 + i_amp, n_pts)

                cycle_rows.append(
                    {
                        "cell_id": cell_id,
                        "op_index": k,
                        "discharge_index": k,
                        "ambient_temperature": amb_t,
                        "capacity_ah": float(cap),
                        "n_samples": n_pts,
                        "duration_s": float(dur),
                        "median_dt_s": float(dur / (n_pts - 1)),
                        "v_min": float(v.min()),
                        "v_max": float(v.max()),
                        "v_mean": float(v.mean()),
                        "i_mean": float(i_arr.mean()),
                        "i_abs_mean": float(np.abs(i_arr).mean()),
                        "temp_min": float(temp.min()),
                        "temp_max": float(temp.max()),
                        "temp_mean": float(temp.mean()),
                        "throughput_ah": float(cap),
                        "n_nan_current": 0,
                        "n_nan_voltage": 0,
                        "regime": reg_name,
                        "regime_group": reg_group,
                        "cutoff_v": cutoff,
                        "soh": float(cap / cfg["cell"]["nominal_capacity_ah"]),
                    }
                )
                ts_chunks.append(
                    {
                        "cell_id": np.repeat(cell_id, n_pts),
                        "discharge_index": np.repeat(k, n_pts),
                        "time_s": t,
                        "voltage_v": v,
                        "current_a": i_arr,
                        "temperature_c": temp,
                    }
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    cycles_df = pd.DataFrame(cycle_rows)
    ts_df = pd.DataFrame(
        {c: np.concatenate([chunk[c] for chunk in ts_chunks]) for c in ts_chunks[0]}
    )
    cycles_df.to_parquet(out_dir / "discharge_cycles_clean.parquet", index=False)
    ts_df.to_parquet(out_dir / "discharge_timeseries.parquet", index=False)

    strata = cycles_df.groupby("cell_id")["regime_group"].first().to_dict()
    sp = grouped_split(
        sorted(cycles_df["cell_id"].unique()),
        cfg["splits"]["val_frac"],
        cfg["splits"]["test_frac"],
        seed,
        strata=strata,
    )
    (out_dir / "split_grouped.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "train": sp.train_cells,
                "val": sp.val_cells,
                "test": sp.test_cells,
            },
            indent=2,
        )
    )
    log.info(
        "Generated synthetic dataset in %s (%d cells, %d rows)",
        out_dir,
        cell_num - 1,
        len(cycles_df),
    )
    return out_dir


def run_pipeline(
    processed_dir: Path = PROCESSED_DIR,
    artifacts_dir: Path = REPO_ROOT / "artifacts",
    synthetic: bool = False,
    epochs: int = 40,
    seq_len: int = 8,
    arch: str = "gru",
    holdout_group: str | None = None,
) -> dict:
    if synthetic:
        processed_dir = DATA_DIR / "synthetic"
        generate_synthetic_processed(processed_dir)

    features_path = extract_run(processed_dir)
    baseline_res = train_baselines(features_path, artifacts_dir, holdout_group=holdout_group)
    seq_res = train_seq_model(
        features_path,
        artifacts_dir,
        epochs=epochs,
        seq_len=seq_len,
        arch=arch,
        holdout_group=holdout_group,
    )
    onnx_meta = export_onnx_models(artifacts_dir)
    bench_res = run_benchmark(artifacts_dir, features_path, holdout_group=holdout_group)
    return {
        "features_path": str(features_path),
        "baseline": baseline_res,
        "seq": seq_res,
        "onnx": onnx_meta,
        "benchmark": bench_res,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    p.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT / "artifacts")
    p.add_argument("--synthetic", action="store_true", help="generate synthetic data & run")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--arch", choices=SUPPORTED_ARCHS, default="gru")
    p.add_argument("--regime-holdout", type=str, default=None)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run_pipeline(
        processed_dir=args.processed_dir,
        artifacts_dir=args.artifacts_dir,
        synthetic=args.synthetic,
        epochs=args.epochs,
        seq_len=args.seq_len,
        arch=args.arch,
        holdout_group=args.regime_holdout,
    )


if __name__ == "__main__":
    main()
