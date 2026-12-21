"""Data-quality validation for parsed NASA PCoE tables.

Every known dataset defect is turned into a named, counted flag. Flags listed under
validation.quarantine_flags in the config remove a row from the clean set; the rest are
warn-only. Nothing is dropped silently: all counts go to validation_summary.json.

Known defects this catches (see docs/adr and PROJECT_PLAN.md):
  * Capacity NaN / <= 0 (B0050, B0052, B0053, B0054)
  * NaN current samples in charge ops (B0018, 25-28, 33-44, 49-52)
  * Discharges below 1 V and above-rating capacities in 4 degC cells (B0049-B0052)
  * Discharge never reaching its cutoff (e.g. B0050)
  * Current_load ~ 0 (why we use Current_measured)
  * Coarse sampling (~11 s median) vs 0.05 Hz square-wave load in B0025-B0028
  * Complex-valued (failed) EIS fits, e.g. B0049
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_DISCHARGE_COLUMNS = {
    "cell_id": "object",
    "discharge_index": "int",
    "capacity_ah": "float",
    "n_samples": "int",
    "v_min": "float",
    "v_max": "float",
    "temp_min": "float",
    "temp_max": "float",
    "throughput_ah": "float",
    "n_nan_current": "int",
    "regime": "object",
    "regime_group": "object",
    "cutoff_v": "float",
}

REQUIRED_CHARGE_COLUMNS = {
    "cell_id": "object",
    "op_index": "int",
    "n_samples": "int",
    "n_nan_current": "int",
}

REQUIRED_IMPEDANCE_COLUMNS = {
    "cell_id": "object",
    "op_index": "int",
    "after_op_type": "object",
    "re_ohm": "float",
    "re_imag": "float",
    "rct_ohm": "float",
    "rct_imag": "float",
}


class SchemaError(ValueError):
    pass


@dataclass
class ValidationResult:
    clean: pd.DataFrame
    quarantined: pd.DataFrame
    flagged: pd.DataFrame  # all rows with boolean flag columns + quarantine reason
    summary: dict[str, Any] = field(default_factory=dict)


def _check_table_schema(
    df: pd.DataFrame,
    required: dict[str, str],
    table_name: str,
    unique_key: list[str] | None = None,
) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"{table_name} missing columns: {missing}")
    for col, kind in required.items():
        s = df[col]
        if kind == "float" and not pd.api.types.is_float_dtype(s):
            raise SchemaError(f"{table_name}.{col} should be float, got {s.dtype}")
        if kind == "int" and not pd.api.types.is_integer_dtype(s):
            raise SchemaError(f"{table_name}.{col} should be integer, got {s.dtype}")
    if unique_key and df.duplicated(unique_key).any():
        raise SchemaError(f"{table_name}: duplicate {tuple(unique_key)} rows")


def check_schema(df: pd.DataFrame) -> None:
    _check_table_schema(
        df,
        REQUIRED_DISCHARGE_COLUMNS,
        "discharge_cycles",
        unique_key=["cell_id", "discharge_index"],
    )


def check_charge_schema(df: pd.DataFrame) -> None:
    _check_table_schema(
        df,
        REQUIRED_CHARGE_COLUMNS,
        "charge_ops",
        unique_key=["cell_id", "op_index"],
    )


def check_impedance_schema(df: pd.DataFrame) -> None:
    _check_table_schema(
        df,
        REQUIRED_IMPEDANCE_COLUMNS,
        "impedance",
        unique_key=["cell_id", "op_index"],
    )


def flag_discharge_cycles(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    v = cfg["validation"]
    nominal = cfg["cell"]["nominal_capacity_ah"]
    vlo, vhi = v["voltage_bounds_v"]
    tlo, thi = v["temperature_bounds_c"]
    out = df.copy()
    cap = out["capacity_ah"]
    temp_min = out["temp_min"] if "temp_min" in out else out["temp_max"]

    out["flag_capacity_nan"] = cap.isna()
    out["flag_capacity_nonpositive"] = cap.notna() & (cap <= 0)
    out["flag_nan_current"] = out["n_nan_current"] > 0
    out["flag_nan_voltage"] = (
        out["n_nan_voltage"] > 0
        if "n_nan_voltage" in out
        else pd.Series(False, index=out.index)
    )
    out["flag_missing_required_fields"] = (
        out["missing_fields"].fillna("").astype(str).str.len() > 0
        if "missing_fields" in out
        else pd.Series(False, index=out.index)
    )
    out["flag_short_cycle"] = out["n_samples"] < v["min_discharge_samples"]
    out["flag_voltage_out_of_bounds"] = (out["v_min"] < vlo) | (out["v_max"] > vhi)
    out["flag_temperature_out_of_bounds"] = (temp_min < tlo) | (out["temp_max"] > thi)
    # Warn-only physics checks
    out["flag_capacity_above_rating"] = cap > v["capacity_above_rating_frac"] * nominal
    out["flag_deep_discharge_below_1v"] = out["v_min"] < v["deep_discharge_voltage_v"]
    out["flag_cutoff_not_reached"] = out["v_min"] > out["cutoff_v"] + v["cutoff_tolerance_v"]
    if "median_dt_s" in out and "coarse_sampling_dt_s" in v:
        out["flag_coarse_sampling"] = out["median_dt_s"] > v["coarse_sampling_dt_s"]
    if "current_load_abs_mean" in out:
        out["flag_current_load_near_zero"] = out["current_load_abs_mean"].fillna(0) < 0.05
    if {"ambient_temperature", "config_ambient_temp_c"} <= set(out.columns):
        cfg_t = pd.to_numeric(out["config_ambient_temp_c"], errors="coerce")
        out["flag_ambient_mismatch_config"] = cfg_t.notna() & (
            (out["ambient_temperature"] - cfg_t).abs() > v["ambient_temp_tolerance_c"]
        )

    qflags = [f"flag_{f}" for f in v["quarantine_flags"]]
    unknown = [f for f in qflags if f not in out.columns]
    if unknown:
        raise KeyError(f"quarantine_flags not implemented: {unknown}")
    out["quarantined"] = out[qflags].any(axis=1)
    out["quarantine_reason"] = out[qflags].apply(
        lambda r: ",".join(c.removeprefix("flag_") for c, hit in r.items() if hit), axis=1
    )
    return out


def _flag_counts(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    res = {}
    for col in [c for c in df.columns if c.startswith("flag_")]:
        hits = df[df[col]]
        res[col.removeprefix("flag_")] = {
            "rows": int(len(hits)),
            "cells": sorted(hits["cell_id"].unique().tolist()),
        }
    return res


def validate(tables: dict[str, pd.DataFrame], cfg: dict) -> ValidationResult:
    dc = tables["discharge_cycles"]
    check_schema(dc)
    flagged = flag_discharge_cycles(dc, cfg)
    clean = flagged[~flagged["quarantined"]].reset_index(drop=True)
    quarantined = flagged[flagged["quarantined"]].reset_index(drop=True)
    qflag_names = set(cfg["validation"]["quarantine_flags"])
    counts = _flag_counts(flagged)

    summary: dict[str, Any] = {
        "n_cells": int(dc["cell_id"].nunique()),
        "n_discharge_cycles": int(len(dc)),
        "n_clean": int(len(clean)),
        "n_quarantined": int(len(quarantined)),
        "quarantine_flags": {k: c for k, c in counts.items() if k in qflag_names},
        "warning_flags": {k: c for k, c in counts.items() if k not in qflag_names},
        "per_regime_group": (
            flagged.groupby("regime_group")
            .agg(cells=("cell_id", "nunique"), cycles=("cell_id", "size"),
                 quarantined=("quarantined", "sum"))
            .astype(int).to_dict(orient="index")
        ),
        "median_discharge_dt_s": _finite_or_none(dc.get("median_dt_s", pd.Series()).median()),
    }

    charge = tables.get("charge_ops")
    if charge is not None and len(charge):
        check_charge_schema(charge)
        bad = charge[charge["n_nan_current"] > 0]
        summary["charge_ops_with_nan_current"] = {
            "ops": int(len(bad)), "cells": sorted(bad["cell_id"].unique().tolist()),
        }
    eis = tables.get("impedance")
    if eis is not None and len(eis):
        check_impedance_schema(eis)
        cplx = eis[(eis["re_imag"] != 0) | (eis["rct_imag"] != 0)]
        nonfinite = eis[~np.isfinite(eis["re_ohm"]) | ~np.isfinite(eis["rct_ohm"])]
        summary["impedance"] = {
            "ops": int(len(eis)),
            "complex_fit_ops": int(len(cplx)),
            "complex_fit_cells": sorted(cplx["cell_id"].unique().tolist()),
            "nonfinite_ops": int(len(nonfinite)),
        }
    return ValidationResult(clean, quarantined, flagged, summary)


def _finite_or_none(x: Any) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def write_summary(summary: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str))
