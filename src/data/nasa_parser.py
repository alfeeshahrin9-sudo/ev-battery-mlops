"""Parse NASA PCoE B00xx.mat files into tidy Parquet tables.

.mat layout:  B00xx -> cycle[] -> {type, ambient_temperature, time, data}
  type in {'charge', 'discharge', 'impedance'}
  discharge data: Voltage_measured, Current_measured, Temperature_measured,
                  Current_load, Voltage_load, Time, Capacity
  (the bundled README mislabels these as Current_charge/Voltage_charge.)

Design rules (see PROJECT_PLAN.md):
  * Throughput / current statistics are computed from Current_measured ONLY.
    Current_load is near zero in most discharge records; we record its magnitude purely so the
    validator can prove the defect exists.
  * No filtering happens here. The parser is lossless; src/data/validate.py decides what is
    quarantined, so every dropped row is accounted for in validation_summary.json.

Outputs (data/processed/):
  discharge_cycles.parquet      one row per discharge operation (+ regime metadata)
  discharge_timeseries.parquet  long format V/I/T samples per discharge (for sequence models)
  charge_ops.parquet            one row per charge operation (NaN-current audit)
  impedance.parquet             one row per EIS operation (Re, Rct incl. complex-fit failures)
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

from src.common import cell_registry, load_config

log = logging.getLogger(__name__)

DISCHARGE_FIELDS = ("Voltage_measured", "Current_measured", "Temperature_measured", "Time")


def _as_list(x: Any) -> list:
    """loadmat(simplify_cells=True) collapses length-1 struct arrays to a bare dict."""
    if isinstance(x, dict):
        return [x]
    return list(x)


def _vec(data: dict, key: str) -> np.ndarray:
    if key not in data:
        return np.array([], dtype=float)
    return np.atleast_1d(np.asarray(data[key], dtype=float)).ravel()


def _scalar(x: Any) -> complex | float:
    arr = np.atleast_1d(np.asarray(x)).ravel()
    if arr.size == 0:
        return float("nan")
    v = arr[0]
    return complex(v) if np.iscomplexobj(arr) else float(v)


def _start_time(vec: Any) -> pd.Timestamp | None:
    """MATLAB date vector [Y M D h m s(float)] -> Timestamp."""
    try:
        y, mo, d, h, mi, s = (float(v) for v in np.asarray(vec).ravel()[:6])
        sec = int(s)
        return pd.Timestamp(datetime(int(y), int(mo), int(d), int(h), int(mi), sec)) + \
            pd.Timedelta(microseconds=int(round((s - sec) * 1e6)))
    except (TypeError, ValueError):
        return None


def _discharge_row(cell_id: str, op_index: int, discharge_index: int, cyc: dict) -> dict:
    data = cyc["data"]
    t = _vec(data, "Time")
    v = _vec(data, "Voltage_measured")
    i = _vec(data, "Current_measured")
    temp = _vec(data, "Temperature_measured")
    i_load = _vec(data, "Current_load")

    finite = np.isfinite(t) & np.isfinite(i)
    throughput_ah = (
        float(np.trapezoid(np.abs(i[finite]), t[finite]) / 3600.0) if finite.sum() > 1
        else float("nan")
    )
    dt = np.diff(t) if t.size > 1 else np.array([np.nan])

    def stat(fn, arr):
        return float(fn(arr)) if arr.size and np.isfinite(arr).any() else float("nan")

    return {
        "cell_id": cell_id,
        "op_index": op_index,
        "discharge_index": discharge_index,
        "start_time": _start_time(cyc.get("time")),
        "ambient_temperature": float(_scalar(cyc.get("ambient_temperature", np.nan)).real),
        "capacity_ah": float(np.real(_scalar(data.get("Capacity", np.nan)))),
        "n_samples": int(t.size),
        "duration_s": float(t[-1] - t[0]) if t.size > 1 else float("nan"),
        "median_dt_s": stat(np.nanmedian, dt),
        "v_min": stat(np.nanmin, v),
        "v_max": stat(np.nanmax, v),
        "v_mean": stat(np.nanmean, v),
        "i_mean": stat(np.nanmean, i),
        "i_abs_mean": stat(np.nanmean, np.abs(i)),
        "temp_min": stat(np.nanmin, temp),
        "temp_max": stat(np.nanmax, temp),
        "temp_mean": stat(np.nanmean, temp),
        "throughput_ah": throughput_ah,
        "n_nan_current": int(np.isnan(i).sum()),
        "n_nan_voltage": int(np.isnan(v).sum()),
        "current_load_abs_mean": stat(np.nanmean, np.abs(i_load)),
        "missing_fields": ",".join(f for f in DISCHARGE_FIELDS if f not in data),
    }


def parse_cell(path: Path, cell_id: str | None = None) -> dict[str, list[dict]]:
    cell_id = cell_id or path.stem.upper()
    mat = loadmat(path, simplify_cells=True)
    key = next((k for k in mat if k.upper() == cell_id), None)
    if key is None:
        raise KeyError(f"{path.name}: top-level struct {cell_id} not found ({list(mat)})")
    cycles = _as_list(mat[key]["cycle"])

    out: dict[str, list[dict]] = {"discharge": [], "timeseries": [], "charge": [], "impedance": []}
    n_dis = 0
    prev_type: str | None = None
    for op_index, cyc in enumerate(cycles):
        op_type = str(cyc.get("type", "")).strip().lower()
        data = cyc.get("data", {}) or {}
        if op_type == "discharge":
            n_dis += 1
            out["discharge"].append(_discharge_row(cell_id, op_index, n_dis, cyc))
            n = len(_vec(data, "Time"))
            out["timeseries"].append({
                "cell_id": np.repeat(cell_id, n),
                "discharge_index": np.repeat(n_dis, n),
                "time_s": _vec(data, "Time"),
                "voltage_v": _pad(_vec(data, "Voltage_measured"), n),
                "current_a": _pad(_vec(data, "Current_measured"), n),
                "temperature_c": _pad(_vec(data, "Temperature_measured"), n),
            })
        elif op_type == "charge":
            i = _vec(data, "Current_measured")
            out["charge"].append({
                "cell_id": cell_id,
                "op_index": op_index,
                "start_time": _start_time(cyc.get("time")),
                "ambient_temperature": float(np.real(_scalar(cyc.get("ambient_temperature")))),
                "n_samples": int(i.size),
                "n_nan_current": int(np.isnan(i).sum()),
            })
        elif op_type == "impedance":
            re_, rct = _scalar(data.get("Re", np.nan)), _scalar(data.get("Rct", np.nan))
            out["impedance"].append({
                "cell_id": cell_id,
                "op_index": op_index,
                "after_op_type": prev_type,
                "discharges_so_far": n_dis,
                "start_time": _start_time(cyc.get("time")),
                "re_ohm": float(np.real(re_)),
                "re_imag": float(np.imag(re_)),
                "rct_ohm": float(np.real(rct)),
                "rct_imag": float(np.imag(rct)),
            })
        else:
            log.warning("%s op %d: unknown type %r", cell_id, op_index, op_type)
        prev_type = op_type
    return out


def _pad(arr: np.ndarray, n: int) -> np.ndarray:
    if arr.size == n:
        return arr
    out = np.full(n, np.nan)
    out[: min(n, arr.size)] = arr[:n]
    return out


def parse_directory(mat_dir: Path, cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    registry = cell_registry(cfg)
    files = sorted(mat_dir.glob("B*.mat"))
    if not files:
        raise FileNotFoundError(f"No B*.mat files in {mat_dir}")

    acc: dict[str, list] = {"discharge": [], "timeseries": [], "charge": [], "impedance": []}
    for path in files:
        parsed = parse_cell(path)
        for k in acc:
            acc[k].extend(parsed[k])
        log.info("Parsed %s: %d discharges, %d charges, %d EIS", path.stem,
                 len(parsed["discharge"]), len(parsed["charge"]), len(parsed["impedance"]))

    discharge = pd.DataFrame(acc["discharge"])
    meta = pd.DataFrame.from_dict(registry, orient="index").rename_axis("cell_id").reset_index()
    discharge = discharge.merge(meta, on="cell_id", how="left")
    unknown = discharge.loc[discharge["regime"].isna(), "cell_id"].unique()
    if len(unknown):
        log.warning("Cells missing from config regimes: %s", list(unknown))
        discharge["regime"] = discharge["regime"].fillna("unknown")
        discharge["regime_group"] = discharge["regime_group"].fillna("unknown")
    nominal = cfg["cell"]["nominal_capacity_ah"]
    discharge["soh"] = discharge["capacity_ah"] / nominal

    ts_cols = ["cell_id", "discharge_index", "time_s", "voltage_v", "current_a", "temperature_c"]
    timeseries = (
        pd.DataFrame({c: np.concatenate([d[c] for d in acc["timeseries"]]) for c in ts_cols})
        if acc["timeseries"] else pd.DataFrame(columns=ts_cols)
    )
    return {
        "discharge_cycles": discharge,
        "discharge_timeseries": timeseries,
        "charge_ops": pd.DataFrame(acc["charge"]),
        "impedance": pd.DataFrame(acc["impedance"]),
    }


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        log.info("Wrote %s (%d rows)", name, len(df))
