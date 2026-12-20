"""Compact PyTorch GRU sequence model for battery SoH prediction.

Builds strictly causal sliding windows per cell (left-padded for early cycles) and fits
feature standardization ONLY on training cells.

Usage:
  python -m src.models.seq_model [--features-path data/processed/features.parquet] [--epochs 40]
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common import PROCESSED_DIR, REPO_ROOT, load_config
from src.features.extract import FEATURE_COLUMNS
from src.models.baseline import load_split

log = logging.getLogger(__name__)


class BatteryGRU(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, 1)

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Return SoH predictions across every timestep in the window: shape (batch, seq_len)."""
        out, _ = self.gru(x)
        return self.head(self.norm(out)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(x)[:, -1]


def fit_scaler(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    seq_len: int,
) -> dict[str, Any]:
    raw = train_df[feature_columns].to_numpy(dtype=np.float32)
    mean = np.nanmean(raw, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    filled = np.where(np.isfinite(raw), raw, mean)
    std = np.std(filled, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return {
        "feature_columns": list(feature_columns),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "seq_len": int(seq_len),
    }


def apply_scaler(arr: np.ndarray, scaler: dict[str, Any]) -> np.ndarray:
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)
    filled = np.where(np.isfinite(arr), arr, mean)
    return ((filled - mean) / std).astype(np.float32)


def build_causal_windows(
    df: pd.DataFrame,
    scaler: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build (N, seq_len, n_features) causal windows per cell, left-padding early cycles."""
    feat_cols: list[str] = scaler["feature_columns"]
    seq_len = int(scaler["seq_len"])
    windows: list[np.ndarray] = []
    targets: list[float] = []
    meta_rows: list[pd.DataFrame] = []

    for _, grp in df.groupby("cell_id", sort=False):
        g = grp.sort_values("discharge_index").reset_index(drop=True)
        x = apply_scaler(g[feat_cols].to_numpy(dtype=np.float32), scaler)
        y = g["soh"].to_numpy(dtype=np.float32)
        for t in range(len(g)):
            start = max(0, t - seq_len + 1)
            chunk = x[start : t + 1]
            if len(chunk) < seq_len:
                pad = np.repeat(chunk[:1], seq_len - len(chunk), axis=0)
                chunk = np.concatenate([pad, chunk], axis=0)
            windows.append(chunk)
            targets.append(float(y[t]))
        meta_rows.append(g[[c for c in ("cell_id", "discharge_index", "regime_group") if c in g]])

    if not windows:
        return (
            np.zeros((0, seq_len, len(feat_cols)), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            pd.DataFrame(),
        )
    return (
        np.stack(windows, axis=0).astype(np.float32),
        np.asarray(targets, dtype=np.float32),
        pd.concat(meta_rows, ignore_index=True),
    )


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def train_seq_model(
    features_path: Path = PROCESSED_DIR / "features.parquet",
    out_dir: Path = REPO_ROOT / "artifacts",
    epochs: int = 40,
    seq_len: int = 8,
    batch_size: int = 32,
    lr: float = 1e-3,
    mono_weight: float = 0.05,
    mono_eps: float = 0.005,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)

    cfg = load_config()
    df = pd.read_parquet(features_path)
    tr, va, te, split_name = load_split(df, features_path.parent, cfg)
    feat_cols = [c for c in FEATURE_COLUMNS if c in df.columns]

    scaler = fit_scaler(tr, feat_cols, seq_len)
    X_tr, y_tr, _ = build_causal_windows(tr, scaler)
    X_va, y_va, _ = build_causal_windows(va, scaler) if len(va) else (None, None, None)
    X_te, y_te, te_meta = build_causal_windows(te, scaler)

    model = BatteryGRU(n_features=len(feat_cols), hidden_size=64, num_layers=2, dropout=0.15)
    loss_fn = nn.SmoothL1Loss(beta=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_val_rmse = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            seq_preds = model.forward_sequence(xb)
            data_loss = loss_fn(seq_preds[:, -1], yb)
            if mono_weight > 0 and seq_preds.shape[1] > 1:
                mono_loss = torch.relu(seq_preds[:, 1:] - seq_preds[:, :-1] - mono_eps).mean()
                loss = data_loss + mono_weight * mono_loss
            else:
                loss = data_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        if X_va is not None and len(X_va):
            model.eval()
            with torch.no_grad():
                va_pred = model(torch.from_numpy(X_va)).numpy()
            val_rmse = _rmse(y_va, va_pred)
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_state = copy.deepcopy(model.state_dict())
        else:
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_pred = model(torch.from_numpy(X_te)).numpy()
        va_pred = model(torch.from_numpy(X_va)).numpy() if X_va is not None and len(X_va) else None

    te_metrics = {"rmse": _rmse(y_te, te_pred), "mae": _mae(y_te, te_pred), "n": int(len(y_te))}
    va_metrics = (
        {"rmse": _rmse(y_va, va_pred), "mae": _mae(y_va, va_pred), "n": int(len(y_va))}
        if va_pred is not None
        else {}
    )

    per_regime: dict[str, dict[str, Any]] = {}
    if "regime_group" in te_meta.columns:
        for reg, grp_idx in te_meta.groupby("regime_group").groups.items():
            idx = list(grp_idx)
            per_regime[str(reg)] = {
                "rmse": _rmse(y_te[idx], te_pred[idx]),
                "mae": _mae(y_te[idx], te_pred[idx]),
                "n": len(idx),
            }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scaler.json").write_text(json.dumps(scaler, indent=2))
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_features": len(feat_cols),
            "hidden_size": 64,
            "num_layers": 2,
            "dropout": 0.15,
            "seq_len": seq_len,
            "feature_columns": feat_cols,
        },
        out_dir / "seq_model.pt",
    )
    metrics = {
        "split": split_name,
        "epochs": epochs,
        "seq_len": seq_len,
        "mono_weight": mono_weight,
        "mono_eps": mono_eps,
        "val": va_metrics,
        "test": te_metrics,
        "test_per_regime": per_regime,
    }
    (out_dir / "seq_metrics.json").write_text(json.dumps(metrics, indent=2))

    mlruns_dir = REPO_ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(mlruns_dir / 'mlflow.db').as_posix()}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ev-battery-soh")
    with mlflow.start_run(run_name=f"gru_{split_name}"):
        mlflow.log_params(
            {
                "model_type": "BatteryGRU",
                "epochs": epochs,
                "seq_len": seq_len,
                "mono_weight": mono_weight,
                "mono_eps": mono_eps,
            }
        )
        mlflow.log_metrics({f"test_{k}": v for k, v in te_metrics.items() if k != "n"})
        if va_metrics:
            mlflow.log_metrics({f"val_{k}": v for k, v in va_metrics.items() if k != "n"})

    log.info("BatteryGRU | test RMSE=%.4f MAE=%.4f", te_metrics["rmse"], te_metrics["mae"])
    return metrics


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features-path", type=Path, default=PROCESSED_DIR / "features.parquet")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seq-len", type=int, default=8)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    train_seq_model(args.features_path, args.out_dir, epochs=args.epochs, seq_len=args.seq_len)


if __name__ == "__main__":
    main()
