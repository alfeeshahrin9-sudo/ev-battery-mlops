"""Compact PyTorch GRU/LSTM sequence models for battery SoH prediction.

Builds strictly causal sliding windows per cell (left-padded for early cycles) and fits
feature standardization ONLY on training cells.

Usage:
  python -m src.models.seq_model [--arch gru|lstm] [--regime-holdout low_temp] [--epochs 40]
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
from sklearn.metrics import r2_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common import PROCESSED_DIR, REPO_ROOT, load_config
from src.features.extract import FEATURE_COLUMNS
from src.models.baseline import load_split

log = logging.getLogger(__name__)

SUPPORTED_ARCHS = ("gru", "lstm")


class BatterySeqModel(nn.Module):
    """Causal recurrent regressor supporting both GRU and LSTM backbones."""

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
        arch: str = "gru",
    ) -> None:
        super().__init__()
        if arch not in SUPPORTED_ARCHS:
            raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_ARCHS}")
        self.arch = arch
        rnn_dropout = dropout if num_layers > 1 else 0.0
        if arch == "gru":
            self.gru = nn.GRU(
                input_size=n_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
            )
        else:
            self.lstm = nn.LSTM(
                input_size=n_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
            )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, 1)

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Return SoH predictions across every timestep in the window: shape (batch, seq_len)."""
        rnn = self.gru if self.arch == "gru" else self.lstm
        out, _ = rnn(x)
        return self.head(self.norm(out)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(x)[:, -1]


class BatteryGRU(BatterySeqModel):
    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__(
            n_features=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            arch="gru",
        )


class BatteryLSTM(BatterySeqModel):
    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__(
            n_features=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            arch="lstm",
        )


def build_seq_model(
    arch: str,
    n_features: int,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.15,
) -> BatterySeqModel:
    if arch == "gru":
        return BatteryGRU(n_features, hidden_size, num_layers, dropout)
    if arch == "lstm":
        return BatteryLSTM(n_features, hidden_size, num_layers, dropout)
    raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_ARCHS}")


def load_seq_checkpoint(ckpt_path: Path) -> tuple[BatterySeqModel, dict[str, Any]]:
    """Load a saved BatteryGRU or BatteryLSTM checkpoint safely on CPU in eval mode."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing {ckpt_path}; run src.models.seq_model first.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    arch = str(ckpt.get("arch", "gru"))
    model = build_seq_model(
        arch=arch,
        n_features=int(ckpt["n_features"]),
        hidden_size=int(ckpt["hidden_size"]),
        num_layers=int(ckpt["num_layers"]),
        dropout=float(ckpt["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def monotonicity_loss(seq_preds: torch.Tensor, mono_eps: float = 0.005) -> torch.Tensor:
    """Penalize upward SoH jumps exceeding mono_eps across consecutive timesteps."""
    if seq_preds.shape[1] <= 1:
        return seq_preds.new_tensor(0.0)
    return torch.relu(seq_preds[:, 1:] - seq_preds[:, :-1] - mono_eps).mean()


def fit_scaler(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    seq_len: int,
) -> dict[str, Any]:
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if train_df.empty:
        raise ValueError("train_df must not be empty when fitting scaler")
    if not feature_columns:
        raise ValueError("feature_columns must not be empty when fitting scaler")

    raw = train_df[feature_columns].to_numpy(dtype=np.float32)
    with np.errstate(invalid="ignore"):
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
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")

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


def _eval_split_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "rmse": _rmse(y_true, y_pred),
        "mae": _mae(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "n": int(len(y_true)),
    }


def _breakdown(
    meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_col: str,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if group_col not in meta.columns or len(meta) == 0:
        return out
    for key, grp_idx in meta.groupby(group_col).groups.items():
        idx = list(grp_idx)
        out[str(key)] = {
            "rmse": _rmse(y_true[idx], y_pred[idx]),
            "mae": _mae(y_true[idx], y_pred[idx]),
            "n": len(idx),
        }
    return out


def _mlflow_setup() -> None:
    mlruns_dir = REPO_ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(mlruns_dir / 'mlflow.db').as_posix()}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ev-battery-soh")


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
    arch: str = "gru",
    holdout_group: str | None = None,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.15,
) -> dict[str, Any]:
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_ARCHS}")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    cfg = load_config()
    df = pd.read_parquet(features_path)
    tr, va, te, split_name = load_split(df, features_path.parent, cfg, holdout_group)
    feat_cols = [c for c in FEATURE_COLUMNS if c in df.columns]

    scaler = fit_scaler(tr, feat_cols, seq_len)
    X_tr, y_tr, _ = build_causal_windows(tr, scaler)
    X_va, y_va, _ = build_causal_windows(va, scaler) if len(va) else (None, None, None)
    X_te, y_te, te_meta = build_causal_windows(te, scaler)

    model = build_seq_model(
        arch=arch,
        n_features=len(feat_cols),
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
    loss_fn = nn.SmoothL1Loss(beta=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )

    best_val_rmse = float("inf")
    best_epoch = epochs
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            seq_preds = model.forward_sequence(xb)
            data_loss = loss_fn(seq_preds[:, -1], yb)
            if mono_weight > 0 and seq_preds.shape[1] > 1:
                loss = data_loss + mono_weight * monotonicity_loss(seq_preds, mono_eps)
            else:
                loss = data_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        if X_va is not None and y_va is not None and len(X_va):
            model.eval()
            with torch.no_grad():
                va_pred = model(torch.from_numpy(X_va)).numpy()
            val_rmse = _rmse(y_va, va_pred)
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
        else:
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_pred = model(torch.from_numpy(X_te)).numpy()
        va_pred = model(torch.from_numpy(X_va)).numpy() if X_va is not None and len(X_va) else None

    te_metrics = _eval_split_metrics(y_te, te_pred)
    va_metrics = (
        _eval_split_metrics(y_va, va_pred) if va_pred is not None and y_va is not None else {}
    )
    per_regime = _breakdown(te_meta, y_te, te_pred, "regime_group")
    per_cell = _breakdown(te_meta, y_te, te_pred, "cell_id")

    out_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = out_dir / "scaler.json"
    ckpt_path = out_dir / "seq_model.pt"
    scaler_path.write_text(json.dumps(scaler, indent=2))
    torch.save(
        {
            "arch": arch,
            "state_dict": model.state_dict(),
            "n_features": len(feat_cols),
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "seq_len": seq_len,
            "feature_columns": feat_cols,
        },
        ckpt_path,
    )
    metrics: dict[str, Any] = {
        "arch": arch,
        "split": split_name,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "seq_len": seq_len,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout": dropout,
        "mono_weight": mono_weight,
        "mono_eps": mono_eps,
        "seed": seed,
        "val": va_metrics,
        "test": te_metrics,
        "test_per_regime": per_regime,
        "test_per_cell": per_cell,
    }
    (out_dir / "seq_metrics.json").write_text(json.dumps(metrics, indent=2))

    _mlflow_setup()
    run_name = f"{arch}_{split_name}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "model_type": type(model).__name__,
                "arch": arch,
                "target": "soh",
                "split": split_name,
                "epochs": epochs,
                "best_epoch": best_epoch,
                "seq_len": seq_len,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "dropout": dropout,
                "batch_size": batch_size,
                "lr": lr,
                "mono_weight": mono_weight,
                "mono_eps": mono_eps,
                "seed": seed,
                "n_features": len(feat_cols),
                "n_train_cells": int(tr["cell_id"].nunique()),
                "n_val_cells": int(va["cell_id"].nunique()) if len(va) else 0,
                "n_test_cells": int(te["cell_id"].nunique()),
            }
        )
        metrics_to_log: dict[str, float] = {}
        for prefix, block in (("test", te_metrics), ("val", va_metrics)):
            for k, v in block.items():
                if k != "n" and isinstance(v, (int, float)) and np.isfinite(v):
                    metrics_to_log[f"{prefix}_{k}"] = float(v)
        for reg_name, rm in per_regime.items():
            metrics_to_log[f"test_rmse_regime_{reg_name}"] = float(rm["rmse"])
            metrics_to_log[f"test_mae_regime_{reg_name}"] = float(rm["mae"])
        for cell_id, cm in per_cell.items():
            metrics_to_log[f"test_rmse_cell_{cell_id}"] = float(cm["rmse"])
            metrics_to_log[f"test_mae_cell_{cell_id}"] = float(cm["mae"])
        mlflow.log_metrics(metrics_to_log)
        mlflow.log_dict(metrics, f"{run_name}_metrics.json")
        mlflow.log_artifact(str(scaler_path), artifact_path="models")
        mlflow.log_artifact(str(ckpt_path), artifact_path="models")

    log.info(
        "%s | best_epoch=%d/%d | test RMSE=%.4f MAE=%.4f",
        type(model).__name__,
        best_epoch,
        epochs,
        te_metrics["rmse"],
        te_metrics["mae"],
    )
    return metrics


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features-path", type=Path, default=PROCESSED_DIR / "features.parquet")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts")
    p.add_argument("--arch", choices=SUPPORTED_ARCHS, default="gru")
    p.add_argument("--regime-holdout", type=str, default=None)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    train_seq_model(
        args.features_path,
        args.out_dir,
        epochs=args.epochs,
        seq_len=args.seq_len,
        seed=args.seed,
        arch=args.arch,
        holdout_group=args.regime_holdout,
    )


if __name__ == "__main__":
    main()
