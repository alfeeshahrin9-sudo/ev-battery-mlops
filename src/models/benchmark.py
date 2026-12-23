"""Benchmark PyTorch FP32 vs ONNX Runtime FP32 vs ONNX Runtime INT8 on CPU.

Reports single-sample p50/p95 CPU latency (ms), speedup vs PyTorch, artifact size (MB),
test RMSE/MAE, RMSE delta, real test-window parity, optional baseline comparison, and
logs results to MLflow.

Usage:
  python -m src.models.benchmark [--artifacts-dir artifacts] [--regime-holdout low_temp]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from src.common import PROCESSED_DIR, REPO_ROOT, load_config
from src.models.baseline import load_split
from src.models.seq_model import _mlflow_setup, build_causal_windows, load_seq_checkpoint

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


def _load_baseline_comparison(artifacts_dir: Path) -> list[dict[str, Any]]:
    path = artifacts_dir / "baseline_metrics.json"
    if not path.exists():
        return []
    raw = json.loads(path.read_text())
    rows: list[dict[str, Any]] = []
    for name, entry in raw.get("models", {}).items():
        test = entry.get("test", {})
        if not test:
            continue
        rows.append(
            {
                "model": name,
                "test_rmse": round(float(test["rmse"]), 6),
                "test_mae": round(float(test["mae"]), 6),
            }
        )
    return rows


def run_benchmark(
    artifacts_dir: Path = REPO_ROOT / "artifacts",
    features_path: Path = PROCESSED_DIR / "features.parquet",
    holdout_group: str | None = None,
) -> dict[str, Any]:
    cfg = load_config()
    ckpt_path = artifacts_dir / "seq_model.pt"
    fp32_path = artifacts_dir / "model_fp32.onnx"
    int8_path = artifacts_dir / "model_int8.onnx"
    scaler = json.loads((artifacts_dir / "scaler.json").read_text())

    df = pd.read_parquet(features_path)
    _, _, te, split_name = load_split(df, features_path.parent, cfg, holdout_group)
    X_te, y_te, _ = build_causal_windows(te, scaler)
    if len(X_te) == 0:
        raise ValueError("Test split produced 0 windows for benchmarking.")

    pt_model, ckpt = load_seq_checkpoint(ckpt_path)
    arch = str(ckpt.get("arch", "gru"))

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

    rows: list[dict[str, Any]] = []
    pt_p50: float | None = None
    for name, path, preds, fn in (
        ("PyTorch FP32", ckpt_path, pt_preds, pt_fn),
        ("ONNX Runtime FP32", fp32_path, fp32_preds, ort_fp32_fn),
        ("ONNX Runtime INT8", int8_path, int8_preds, ort_int8_fn),
    ):
        rmse = float(np.sqrt(np.mean((y_te - preds) ** 2)))
        mae = float(np.mean(np.abs(y_te - preds)))
        max_abs_diff = float(np.max(np.abs(pt_preds - preds)))
        p50, p95 = _latency_ms(fn, X_te)
        if pt_p50 is None:
            pt_p50 = p50
        rows.append(
            {
                "runtime": name,
                "size_mb": round(path.stat().st_size / 1e6, 4),
                "p50_ms": round(p50, 4),
                "p95_ms": round(p95, 4),
                "speedup_vs_pt": round(pt_p50 / max(p50, 1e-9), 2),
                "test_rmse": round(rmse, 6),
                "test_mae": round(mae, 6),
                "rmse_delta_vs_pt": round(rmse - pt_rmse, 6),
                "max_abs_diff_vs_pt": round(max_abs_diff, 8),
            }
        )

    baseline_rows = _load_baseline_comparison(artifacts_dir)

    md_lines = [
        "| Runtime | Size (MB) | p50 (ms) | p95 (ms) | Speedup vs PT | Test RMSE | "
        "Test MAE | RMSE Delta | Max Abs Diff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['runtime']} | {r['size_mb']:.3f} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | "
            f"{r['speedup_vs_pt']:.2f}x | {r['test_rmse']:.4f} | {r['test_mae']:.4f} | "
            f"{r['rmse_delta_vs_pt']:+.6f} | {r['max_abs_diff_vs_pt']:.2e} |"
        )
    if baseline_rows:
        md_lines.extend(
            [
                "",
                "### Tabular Baseline Comparison (SoH)",
                "",
                "| Model | Test RMSE | Test MAE |",
                "|---|---:|---:|",
            ]
        )
        for b in baseline_rows:
            md_lines.append(f"| {b['model']} | {b['test_rmse']:.4f} | {b['test_mae']:.4f} |")

    md = "\n".join(md_lines) + "\n"

    result: dict[str, Any] = {
        "arch": arch,
        "split": split_name,
        "n_test_windows": int(len(X_te)),
        "benchmarks": rows,
        "baseline_comparison": baseline_rows,
    }
    json_path = artifacts_dir / "benchmark.json"
    md_path = artifacts_dir / "benchmark.md"
    json_path.write_text(json.dumps(result, indent=2))
    md_path.write_text(md)

    by_name = {r["runtime"]: r for r in rows}
    _mlflow_setup()
    with mlflow.start_run(run_name=f"benchmark_{arch}_{split_name}"):
        mlflow.log_params(
            {
                "model_type": f"{arch}_benchmark",
                "arch": arch,
                "split": split_name,
                "n_test_windows": int(len(X_te)),
            }
        )
        mlflow.log_metrics(
            {
                "pt_fp32_p50_ms": by_name["PyTorch FP32"]["p50_ms"],
                "onnx_fp32_p50_ms": by_name["ONNX Runtime FP32"]["p50_ms"],
                "onnx_int8_p50_ms": by_name["ONNX Runtime INT8"]["p50_ms"],
                "onnx_fp32_size_mb": by_name["ONNX Runtime FP32"]["size_mb"],
                "onnx_int8_size_mb": by_name["ONNX Runtime INT8"]["size_mb"],
                "onnx_fp32_max_abs_diff": by_name["ONNX Runtime FP32"]["max_abs_diff_vs_pt"],
                "onnx_int8_rmse_delta": by_name["ONNX Runtime INT8"]["rmse_delta_vs_pt"],
            }
        )
        mlflow.log_artifact(str(json_path), artifact_path="benchmarks")
        mlflow.log_artifact(str(md_path), artifact_path="benchmarks")

    log.info("Benchmark summary:\n%s", md)
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT / "artifacts")
    p.add_argument("--features-path", type=Path, default=PROCESSED_DIR / "features.parquet")
    p.add_argument("--regime-holdout", type=str, default=None)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run_benchmark(args.artifacts_dir, args.features_path, args.regime_holdout)


if __name__ == "__main__":
    main()
