"""Synthetic NASA-PCoE-shaped .mat fixtures with deliberately planted defects.

These let CI exercise the full parse -> validate -> split path in seconds without downloading
the 210 MB archive. Tests marked `realdata` run against data/processed/ when it exists.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from src.common import PROCESSED_DIR, load_config

CYCLE_DTYPE = [("type", "O"), ("ambient_temperature", "O"), ("time", "O"), ("data", "O")]


def _discharge(capacity, n=40, v_end=2.6, i_amp=-2.0, dt=10.0, current_nan=False):
    t = np.arange(n, dtype=float) * dt
    v = np.linspace(4.1, v_end, n)
    i = np.full(n, i_amp)
    if current_nan:
        i[n // 2] = np.nan
    return {
        "Voltage_measured": v,
        "Current_measured": i,
        "Temperature_measured": np.linspace(24.0, 34.0, n),
        "Current_load": np.full(n, 0.0006),
        "Voltage_load": np.zeros(n),
        "Time": t,
        "Capacity": np.array([[capacity]]),
    }


def _charge(n=30, current_nan=False):
    i = np.full(n, 1.5)
    if current_nan:
        i[3] = np.nan
    return {
        "Voltage_measured": np.linspace(3.5, 4.2, n),
        "Current_measured": i,
        "Temperature_measured": np.full(n, 24.0),
        "Current_charge": i,
        "Voltage_charge": np.zeros(n),
        "Time": np.arange(n, dtype=float),
    }


def _impedance(re=0.05, rct=0.08):
    return {
        "Re": re,
        "Rct": rct,
        "Sense_current": np.ones(3, dtype=complex),
        "Battery_current": np.ones(3, dtype=complex),
        "Current_ratio": np.ones(3, dtype=complex),
        "Battery_impedance": np.ones(3, dtype=complex),
        "Rectified_Impedance": np.ones(3, dtype=complex),
    }


def _write_cell(path: Path, cell_id: str, ops: list[tuple[str, float, dict]]) -> None:
    cyc = np.empty((1, len(ops)), dtype=CYCLE_DTYPE)
    for k, (typ, amb, data) in enumerate(ops):
        cyc[0, k] = (typ, float(amb), np.array([2008.0, 4, 2, 13, 8, 17.9 + k]), data)
    savemat(path / f"{cell_id}.mat", {cell_id: {"cycle": cyc}})


@pytest.fixture(scope="session")
def synthetic_mat_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("mat")
    # Healthy baseline cell; one charge op with a NaN current sample.
    _write_cell(
        d,
        "B0005",
        [
            ("charge", 24, _charge()),
            ("discharge", 24, _discharge(1.86)),
            ("impedance", 24, _impedance()),
            ("charge", 24, _charge(current_nan=True)),
            ("discharge", 24, _discharge(1.84)),
            ("charge", 24, _charge()),
            ("discharge", 24, _discharge(1.82)),
        ],
    )
    # High-power cell with a short (aborted) discharge.
    _write_cell(
        d,
        "B0025",
        [
            ("charge", 24, _charge()),
            ("discharge", 24, _discharge(1.80, i_amp=-4.0)),
            ("discharge", 24, _discharge(1.79, n=5, i_amp=-4.0)),
            ("discharge", 24, _discharge(1.78, i_amp=-4.0)),
        ],
    )
    # Low-temp cell packed with known NASA defects.
    _write_cell(
        d,
        "B0050",
        [
            ("discharge", 4, _discharge(np.nan, v_end=2.1)),  # capacity NaN
            ("discharge", 4, _discharge(0.0, v_end=2.1)),  # capacity 0
            ("discharge", 4, _discharge(1.50, v_end=3.0)),  # never reaches 2.2 V cutoff
            ("discharge", 4, _discharge(2.40, v_end=0.8)),  # above rating + below 1 V
            ("discharge", 4, _discharge(1.40, v_end=2.1, current_nan=True)),  # NaN current
            ("discharge", 4, _discharge(1.45, v_end=2.1)),  # clean
            ("impedance", 4, _impedance(rct=complex(0.1, -0.02))),  # failed complex EIS fit
        ],
    )
    return d


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="session")
def synthetic_tables(synthetic_mat_dir, cfg):
    from src.data.nasa_parser import parse_directory

    return parse_directory(synthetic_mat_dir, cfg)


@pytest.fixture(scope="session")
def real_tables():
    """Processed real NASA tables, or skip."""
    import pandas as pd

    needed = ["discharge_cycles", "charge_ops", "impedance", "discharge_cycles_flagged"]
    if not all((PROCESSED_DIR / f"{n}.parquet").exists() for n in needed):
        pytest.skip("real NASA PCoE data not built (python -m src.data.build)")
    return {n: pd.read_parquet(PROCESSED_DIR / f"{n}.parquet") for n in needed}
