"""Tabular ML baselines (XGBoost & LightGBM) with cell-grouped splits and MLflow logging.

Usage:
  python -m src.models.baseline [--features-path data/processed/features.parquet]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.common import PROCESSED_DIR, REPO_ROOT, load_config
from src.data.splits import assert_no_leakage, grouped_split, regime_holdout
from src.features.extract import FEATURE_COLUMNS

log = logging.getLogger(__name__)


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
    }


def _breakdown(df: pd.DataFrame, y_pred: np.ndarray, group_col: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if group_col not in df.columns:
        return out
    work = df[[group_col, "soh"]].copy()
    work["pred"] = y_pred
    for key, grp in work.groupby(group_col):
        m = _eval_metrics(grp["soh"].to_numpy(), grp["pred"].to_numpy())
        m["n"] = int(len(grp))
        out[str(key)] = m
    return out


def load_split(
    df: pd.DataFrame,
    processed_dir: Path,
    cfg: dict,
    holdout_group: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    if holdout_group:
        sp = regime_holdout(df, holdout_group)
        tr, _, te = sp.frames(df)
        assert_no_leakage(tr, te)
        return tr, pd.DataFrame(columns=df.columns), te, sp.name

    split_json = processed_dir / "split_grouped.json"
    if split_json.exists():
        raw = json.loads(split_json.read_text())
        tr = df[df["cell_id"].isin(raw["train"])].reset_index(drop=True)
        va = df[df["cell_id"].isin(raw["val"])].reset_index(drop=True)
        te = df[df["cell_id"].isin(raw["test"])].reset_index(drop=True)
        assert_no_leakage(tr, va, te)
        return tr, va, te, "grouped_persisted"

    strata = (
        df.groupby("cell_id")["regime_group"].first().to_dict()
        if "regime_group" in df.columns
        else None
    )
    sp = grouped_split(
        sorted(df["cell_id"].unique()),
        cfg["splits"]["val_frac"],
        cfg["splits"]["test_frac"],
        cfg["splits"]["seed"],
        strata=strata,
    )
    tr, va, te = sp.frames(df)
    assert_no_leakage(tr, va, te)
    return tr, va, te, sp.name


def train_baselines(
    features_path: Path = PROCESSED_DIR / "features.parquet",
    out_dir: Path = REPO_ROOT / "artifacts",
    holdout_group: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    cfg = load_config()
    df = pd.read_parquet(features_path)
    tr, va, te, split_name = load_split(df, features_path.parent, cfg, holdout_group)

    feat_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    X_tr, y_tr = tr[feat_cols], tr["soh"].to_numpy()
    X_va, y_va = (va[feat_cols], va["soh"].to_numpy()) if len(va) else (None, None)
    X_te, y_te = te[feat_cols], te["soh"].to_numpy()

    candidates = {
        "xgboost": XGBRegressor(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=2,
        ),
        "lightgbm": LGBMRegressor(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        ),
    }

    mlruns_dir = REPO_ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(mlruns_dir / 'mlflow.db').as_posix()}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ev-battery-soh")

    results: dict[str, Any] = {"split": split_name, "n_features": len(feat_cols), "models": {}}
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, reg in candidates.items():
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", reg)])
        pipe.fit(X_tr, y_tr)

        te_pred = pipe.predict(X_te)
        te_metrics = _eval_metrics(y_te, te_pred)
        va_metrics = _eval_metrics(y_va, pipe.predict(X_va)) if X_va is not None else {}

        model_entry = {
            "val": va_metrics,
            "test": te_metrics,
            "test_per_cell": _breakdown(te, te_pred, "cell_id"),
            "test_per_regime": _breakdown(te, te_pred, "regime_group"),
        }
        results["models"][name] = model_entry

        with mlflow.start_run(run_name=f"baseline_{name}_{split_name}"):
            mlflow.log_params(
                {
                    "model_type": name,
                    "split": split_name,
                    "n_features": len(feat_cols),
                    "n_train_cells": int(tr["cell_id"].nunique()),
                    "n_test_cells": int(te["cell_id"].nunique()),
                }
            )
            mlflow.log_metrics({f"test_{k}": v for k, v in te_metrics.items() if np.isfinite(v)})
            if va_metrics:
                mlflow.log_metrics({f"val_{k}": v for k, v in va_metrics.items() if np.isfinite(v)})
            for reg_name, rm in model_entry["test_per_regime"].items():
                mlflow.log_metric(f"test_rmse_{reg_name}", rm["rmse"])

        log.info(
            "Baseline %-8s | test RMSE=%.4f MAE=%.4f",
            name,
            te_metrics["rmse"],
            te_metrics["mae"],
        )

    (out_dir / "baseline_metrics.json").write_text(json.dumps(results, indent=2))
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features-path", type=Path, default=PROCESSED_DIR / "features.parquet")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts")
    p.add_argument("--regime-holdout", type=str, default=None)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    train_baselines(args.features_path, args.out_dir, args.regime_holdout)


if __name__ == "__main__":
    main()
