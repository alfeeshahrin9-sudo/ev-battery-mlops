"""Benchmark PyTorch FP32 vs ONNX Runtime FP32 vs ONNX Runtime INT8 on CPU.

Reports single-sample p50/p95 CPU latency (ms), artifact size (MB), test RMSE, and RMSE delta.

Usage:
  python -m src.models.benchmark [--artifacts-dir artifacts]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from src.common import PROCESSED_DIR, REPO_ROOT, load_config
from src.models.baseline import load_split
from src.models.seq_model import BatteryGRU, build_causal_windows

log = logging.getLogger(__name__)


def _latency_ms(fn, X: np.ndarray, warmup: int = 10, repeats: int = 50) -> tuple[float, float]:
    n = len(X)
    for k in range(warmup):
        fn(X[k % n : (k % n) + 1])
    times: list[float] = []
    for k in range(repeats):
        sample = X[k % n : (k % n) + 1]
        t0 = time.perf_counter()
        fn(sample)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def run_benchmark(
    artifacts_dir: Path = REPO_ROOT / "artifacts",
    features_path: Path = PROCESSED_DIR / "features.parquet",
) -> dict[str, Any]:
    cfg = load_config()
    ckpt_path = artifacts_dir / "seq_model.pt"
    fp32_path = artifacts_dir / "model_fp32.onnx"
    int8_path = artifacts_dir / "model_int8.onnx"
    scaler = json.loads((artifacts_dir / "scaler.json").read_text())

    df = pd.read_parquet(features_path)
    _, _, te, _ = load_split(df, features_path.parent, cfg)
    X_te, y_te, _ = build_causal_windows(te, scaler)
    if len(X_te) == 0:
        raise ValueError("Test split produced 0 windows for benchmarking.")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pt_model = BatteryGRU(
        n_features=int(ckpt["n_features"]),
        hidden_size=int(ckpt["hidden_size"]),
        num_layers=int(ckpt["num_layers"]),
        dropout=float(ckpt["dropout"]),
    )
    pt_model.load_state_dict(ckpt["state_dict"])
    pt_model.eval()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess_fp32 = ort.InferenceSession(str(fp32_path), opts, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), opts, providers=["CPUExecutionProvider"])

    def pt_fn(batch: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return pt_model(torch.from_numpy(batch)).numpy()

    def ort_fp32_fn(batch: np.ndarray) -> np.ndarray:
        return sess_fp32.run(["soh"], {"features": batch})[0]

    def ort_int8_fn(batch: np.ndarray) -> np.ndarray:
        return sess_int8.run(["soh"], {"features": batch})[0]

    pt_preds = pt_fn(X_te)
    fp32_preds = ort_fp32_fn(X_te)
    int8_preds = ort_int8_fn(X_te)

    pt_rmse = float(np.sqrt(np.mean((y_te - pt_preds) ** 2)))

    rows = []
    for name, path, preds, fn in (
        ("PyTorch FP32", ckpt_path, pt_preds, pt_fn),
        ("ONNX Runtime FP32", fp32_path, fp32_preds, ort_fp32_fn),
        ("ONNX Runtime INT8", int8_path, int8_preds, ort_int8_fn),
    ):
        rmse = float(np.sqrt(np.mean((y_te - preds) ** 2)))
        p50, p95 = _latency_ms(fn, X_te)
        rows.append(
            {
                "runtime": name,
                "size_mb": round(path.stat().st_size / 1e6, 4),
                "p50_ms": round(p50, 4),
                "p95_ms": round(p95, 4),
                "test_rmse": round(rmse, 6),
                "rmse_delta_vs_pt": round(rmse - pt_rmse, 6),
            }
        )

    md_lines = [
        "| Runtime | Size (MB) | p50 (ms) | p95 (ms) | Test RMSE | RMSE Delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['runtime']} | {r['size_mb']:.3f} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | "
            f"{r['test_rmse']:.4f} | {r['rmse_delta_vs_pt']:+.6f} |"
        )
    md = "\n".join(md_lines) + "\n"

    result = {"n_test_windows": int(len(X_te)), "benchmarks": rows}
    (artifacts_dir / "benchmark.json").write_text(json.dumps(result, indent=2))
    (artifacts_dir / "benchmark.md").write_text(md)
    log.info("Benchmark summary:\n%s", md)
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT / "artifacts")
    p.add_argument("--features-path", type=Path, default=PROCESSED_DIR / "features.parquet")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run_benchmark(args.artifacts_dir, args.features_path)


if __name__ == "__main__":
    main()
