"""Tabular ML baselines (XGBoost & LightGBM) for SoH and right-censored RUL.

Uses strictly cell-grouped splits, training-only imputation, validation early stopping,
full MLflow logging (hyperparameters, per-cell & per-regime MAE/RMSE, censoring audit,
and saved model artifacts).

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

import joblib
import lightgbm as lgb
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

MODEL_HYPERPARAMS: dict[str, Any] = {
    "n_estimators": 250,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
}
EARLY_STOPPING_ROUNDS = 25


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
    }


def _breakdown(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    group_col: str,
    target_col: str = "soh",
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if group_col not in df.columns or len(df) == 0:
        return out
    work = df[[group_col, target_col]].copy()
    work["pred"] = y_pred
    for key, grp in work.groupby(group_col):
        m = _eval_metrics(grp[target_col].to_numpy(), grp["pred"].to_numpy())
        m["n"] = int(len(grp))
        out[str(key)] = m
    return out


def _censoring_summary(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty or "rul_censored" not in df.columns:
        return {"n_total": 0, "n_uncensored": 0, "n_censored": 0, "censored_cells": []}
    cens_mask = df["rul_censored"].astype(bool) | df["rul_cycles"].isna()
    cens_cells = sorted(df.loc[cens_mask, "cell_id"].unique().tolist())
    return {
        "n_total": int(len(df)),
        "n_uncensored": int((~cens_mask).sum()),
        "n_censored": int(cens_mask.sum()),
        "censored_cells": cens_cells,
    }


def _eval_censored_rul_lower_bound(
    censored_df: pd.DataFrame,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Evaluate predictions on right-censored cells using their observed lower bound.

    If a cell never crosses EOL up to its last observed discharge cycle k_max, its true RUL
    at cycle k must satisfy RUL(k) > k_max - k. Predicting less than k_max - k violates
    the observed survival lower bound.
    """
    if censored_df.empty:
        return {
            "n_rows": 0,
            "n_cells": 0,
            "lower_bound_violation_rate": float("nan"),
            "mean_underprediction_cycles": float("nan"),
        }
    work = censored_df[["cell_id", "discharge_index"]].copy()
    max_cycle = work.groupby("cell_id")["discharge_index"].transform("max")
    min_remaining = (max_cycle - work["discharge_index"]).to_numpy(dtype=float)
    underpred = np.maximum(0.0, min_remaining - y_pred)
    return {
        "n_rows": int(len(work)),
        "n_cells": int(work["cell_id"].nunique()),
        "lower_bound_violation_rate": float(np.mean(y_pred < min_remaining)),
        "mean_underprediction_cycles": float(np.mean(underpred)),
    }


def _build_regressor(name: str, seed: int, use_early_stopping: bool) -> Any:
    if name == "xgboost":
        kwargs: dict[str, Any] = {
            **MODEL_HYPERPARAMS,
            "random_state": seed,
            "n_jobs": 2,
        }
        if use_early_stopping:
            kwargs["early_stopping_rounds"] = EARLY_STOPPING_ROUNDS
        return XGBRegressor(**kwargs)
    if name == "lightgbm":
        return LGBMRegressor(
            **MODEL_HYPERPARAMS,
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        )
    raise ValueError(f"Unknown baseline model: {name}")


def _fit_pipeline(
    name: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame | None,
    y_va: np.ndarray | None,
    seed: int,
) -> tuple[Pipeline, int | None]:
    """Fit imputer on train only, then fit regressor (with early stopping if val exists)."""
    has_val = X_va is not None and y_va is not None and len(X_va) > 0
    imputer = SimpleImputer(strategy="median")
    X_tr_imp = imputer.fit_transform(X_tr)
    reg = _build_regressor(name, seed, use_early_stopping=has_val)

    best_iteration: int | None = None
    if has_val:
        X_va_imp = imputer.transform(X_va)
        if name == "xgboost":
            reg.fit(X_tr_imp, y_tr, eval_set=[(X_va_imp, y_va)], verbose=False)
            best_iteration = int(getattr(reg, "best_iteration", MODEL_HYPERPARAMS["n_estimators"]))
        else:
            reg.fit(
                X_tr_imp,
                y_tr,
                eval_set=[(X_va_imp, y_va)],
                callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
            )
            best_iteration = int(getattr(reg, "best_iteration_", MODEL_HYPERPARAMS["n_estimators"]))
    else:
        reg.fit(X_tr_imp, y_tr)

    return Pipeline([("imputer", imputer), ("model", reg)]), best_iteration


def _log_mlflow_run(
    run_name: str,
    params: dict[str, Any],
    model_entry: dict[str, Any],
    model_artifact_path: Path,
) -> None:
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)

        metrics_to_log: dict[str, float] = {}
        for split_prefix, block in (
            ("test", model_entry.get("test", {})),
            ("val", model_entry.get("val", {})),
        ):
            for k, v in block.items():
                if isinstance(v, (int, float)) and np.isfinite(v):
                    metrics_to_log[f"{split_prefix}_{k}"] = float(v)

        for reg_name, rm in model_entry.get("test_per_regime", {}).items():
            for metric_name in ("rmse", "mae"):
                val = rm.get(metric_name)
                if isinstance(val, (int, float)) and np.isfinite(val):
                    metrics_to_log[f"test_{metric_name}_regime_{reg_name}"] = float(val)

        for cell_id, cm in model_entry.get("test_per_cell", {}).items():
            for metric_name in ("rmse", "mae"):
                val = cm.get(metric_name)
                if isinstance(val, (int, float)) and np.isfinite(val):
                    metrics_to_log[f"test_{metric_name}_cell_{cell_id}"] = float(val)

        cens_eval = model_entry.get("test_censored_eval")
        if cens_eval and cens_eval.get("n_rows", 0) > 0:
            for src_key, log_key in (
                ("lower_bound_violation_rate", "test_censored_lb_violation_rate"),
                ("mean_underprediction_cycles", "test_censored_mean_underpred"),
            ):
                val = cens_eval.get(src_key)
                if isinstance(val, (int, float)) and np.isfinite(val):
                    metrics_to_log[log_key] = float(val)

        if metrics_to_log:
            mlflow.log_metrics(metrics_to_log)

        mlflow.log_dict(model_entry, f"{run_name}_metrics.json")
        if model_artifact_path.exists():
            mlflow.log_artifact(str(model_artifact_path), artifact_path="models")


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


def _train_rul_baselines(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
    feat_cols: list[str],
    split_name: str,
    models_dir: Path,
    seed: int,
) -> dict[str, Any]:
    censoring = {
        "train": _censoring_summary(tr),
        "val": _censoring_summary(va),
        "test": _censoring_summary(te),
    }
    if "rul_cycles" not in tr.columns or "rul_censored" not in tr.columns:
        return {"status": "skipped_missing_rul_columns", "censoring": censoring, "models": {}}

    tr_unc = tr[~tr["rul_censored"].astype(bool) & tr["rul_cycles"].notna()].reset_index(drop=True)
    va_unc = (
        va[~va["rul_censored"].astype(bool) & va["rul_cycles"].notna()].reset_index(drop=True)
        if len(va)
        else pd.DataFrame(columns=tr.columns)
    )
    te_unc = te[~te["rul_censored"].astype(bool) & te["rul_cycles"].notna()].reset_index(drop=True)
    te_cens = te[te["rul_censored"].astype(bool) | te["rul_cycles"].isna()].reset_index(drop=True)

    if len(tr_unc) < 2:
        log.warning(
            "Skipping RUL baselines: only %d uncensored training rows (%d censored).",
            len(tr_unc),
            censoring["train"]["n_censored"],
        )
        return {
            "status": "skipped_insufficient_uncensored_train_rows",
            "censoring": censoring,
            "models": {},
        }

    X_tr, y_tr = tr_unc[feat_cols], tr_unc["rul_cycles"].to_numpy(dtype=float)
    X_va, y_va = (
        (va_unc[feat_cols], va_unc["rul_cycles"].to_numpy(dtype=float))
        if len(va_unc)
        else (None, None)
    )

    rul_models: dict[str, Any] = {}
    for name in ("xgboost", "lightgbm"):
        pipe, best_iter = _fit_pipeline(name, X_tr, y_tr, X_va, y_va, seed)

        va_metrics = (
            _eval_metrics(y_va, np.clip(pipe.predict(X_va), 0.0, None))
            if X_va is not None and y_va is not None
            else {}
        )
        if len(te_unc):
            te_pred = np.clip(pipe.predict(te_unc[feat_cols]), 0.0, None)
            te_metrics = _eval_metrics(te_unc["rul_cycles"].to_numpy(dtype=float), te_pred)
            per_cell = _breakdown(te_unc, te_pred, "cell_id", target_col="rul_cycles")
            per_regime = _breakdown(te_unc, te_pred, "regime_group", target_col="rul_cycles")
        else:
            te_metrics = {}
            per_cell = {}
            per_regime = {}

        if len(te_cens):
            cens_pred = np.clip(pipe.predict(te_cens[feat_cols]), 0.0, None)
            cens_eval = _eval_censored_rul_lower_bound(te_cens, cens_pred)
        else:
            cens_eval = _eval_censored_rul_lower_bound(te_cens, np.array([], dtype=float))

        model_path = models_dir / f"rul_{name}.joblib"
        joblib.dump(
            {
                "pipeline": pipe,
                "feature_columns": feat_cols,
                "target": "rul_cycles",
                "model_type": name,
                "split": split_name,
            },
            model_path,
        )

        model_entry = {
            "val": va_metrics,
            "test": te_metrics,
            "test_per_cell": per_cell,
            "test_per_regime": per_regime,
            "test_censored_eval": cens_eval,
            "best_iteration": best_iter,
            "artifact_path": str(model_path),
        }
        rul_models[name] = model_entry

        params = {
            **MODEL_HYPERPARAMS,
            "model_type": name,
            "target": "rul_cycles",
            "split": split_name,
            "seed": seed,
            "n_features": len(feat_cols),
            "n_train_cells": int(tr_unc["cell_id"].nunique()),
            "n_val_cells": int(va_unc["cell_id"].nunique()) if len(va_unc) else 0,
            "n_test_cells_uncensored": int(te_unc["cell_id"].nunique()) if len(te_unc) else 0,
            "n_test_cells_censored": int(te_cens["cell_id"].nunique()) if len(te_cens) else 0,
            "n_train_censored_rows": censoring["train"]["n_censored"],
            "n_test_censored_rows": censoring["test"]["n_censored"],
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS if best_iter is not None else 0,
            "best_iteration": (
                best_iter if best_iter is not None else MODEL_HYPERPARAMS["n_estimators"]
            ),
        }
        _log_mlflow_run(f"baseline_rul_{name}_{split_name}", params, model_entry, model_path)

        if te_metrics:
            log.info(
                "Baseline RUL %-8s | uncensored test RMSE=%.2f MAE=%.2f | censored LB viol=%.2f",
                name,
                te_metrics["rmse"],
                te_metrics["mae"],
                cens_eval["lower_bound_violation_rate"]
                if np.isfinite(cens_eval["lower_bound_violation_rate"])
                else 0.0,
            )

    return {"status": "trained", "censoring": censoring, "models": rul_models}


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
    X_tr, y_tr = tr[feat_cols], tr["soh"].to_numpy(dtype=float)
    X_va, y_va = (va[feat_cols], va["soh"].to_numpy(dtype=float)) if len(va) else (None, None)
    X_te, y_te = te[feat_cols], te["soh"].to_numpy(dtype=float)

    mlruns_dir = REPO_ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(mlruns_dir / 'mlflow.db').as_posix()}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ev-battery-soh")

    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "baselines"
    models_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "split": split_name,
        "n_features": len(feat_cols),
        "feature_columns": feat_cols,
        "models": {},
    }

    for name in ("xgboost", "lightgbm"):
        pipe, best_iter = _fit_pipeline(name, X_tr, y_tr, X_va, y_va, seed)

        te_pred = pipe.predict(X_te)
        te_metrics = _eval_metrics(y_te, te_pred)
        va_metrics = (
            _eval_metrics(y_va, pipe.predict(X_va)) if X_va is not None and y_va is not None else {}
        )

        model_path = models_dir / f"soh_{name}.joblib"
        joblib.dump(
            {
                "pipeline": pipe,
                "feature_columns": feat_cols,
                "target": "soh",
                "model_type": name,
                "split": split_name,
            },
            model_path,
        )

        model_entry = {
            "val": va_metrics,
            "test": te_metrics,
            "test_per_cell": _breakdown(te, te_pred, "cell_id", target_col="soh"),
            "test_per_regime": _breakdown(te, te_pred, "regime_group", target_col="soh"),
            "best_iteration": best_iter,
            "artifact_path": str(model_path),
        }
        results["models"][name] = model_entry

        params = {
            **MODEL_HYPERPARAMS,
            "model_type": name,
            "target": "soh",
            "split": split_name,
            "seed": seed,
            "n_features": len(feat_cols),
            "n_train_cells": int(tr["cell_id"].nunique()),
            "n_val_cells": int(va["cell_id"].nunique()) if len(va) else 0,
            "n_test_cells": int(te["cell_id"].nunique()),
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS if best_iter is not None else 0,
            "best_iteration": (
                best_iter if best_iter is not None else MODEL_HYPERPARAMS["n_estimators"]
            ),
        }
        _log_mlflow_run(f"baseline_soh_{name}_{split_name}", params, model_entry, model_path)

        log.info(
            "Baseline SoH %-8s | test RMSE=%.4f MAE=%.4f",
            name,
            te_metrics["rmse"],
            te_metrics["mae"],
        )

    results["rul"] = _train_rul_baselines(tr, va, te, feat_cols, split_name, models_dir, seed)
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
