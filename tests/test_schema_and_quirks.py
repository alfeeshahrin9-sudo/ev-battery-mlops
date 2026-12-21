"""Schema + known-defect tests. Each test name documents a real NASA PCoE quirk."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.common import PROCESSED_DIR, cell_registry
from src.data.download_data import DatasetUnavailableError, download, extract, verify_archive
from src.data.validate import (
    SchemaError,
    check_charge_schema,
    check_impedance_schema,
    check_schema,
    validate,
)

# ---------------------------------------------------------------- config / registry


def test_registry_covers_exactly_the_34_nasa_cells(cfg):
    reg = cell_registry(cfg)
    expected = (
        {f"B{n:04d}" for n in (5, 6, 7, 18)}
        | {f"B{n:04d}" for n in range(25, 35)}
        | {"B0036"}
        | {f"B{n:04d}" for n in range(38, 57)}
    )
    assert set(reg) == expected
    assert len(reg) == 34


def test_every_cell_has_regime_group_and_plausible_cutoff(cfg):
    for cell, meta in cell_registry(cfg).items():
        assert meta["regime_group"] in {
            "baseline",
            "high_power",
            "high_temp",
            "mixed_load",
            "low_temp",
        }, cell
        assert 2.0 <= meta["cutoff_v"] <= 2.7, cell


# ---------------------------------------------------------------- archive integrity


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, payload in files.items():
            zf.writestr(name, payload)
    return buf.getvalue()


def test_verify_archive_rejects_wrong_size_and_hash(tmp_path):
    f = tmp_path / "a.zip"
    f.write_bytes(b"hello")
    good = hashlib.sha256(b"hello").hexdigest()
    verify_archive(f, 5, good)
    with pytest.raises(ValueError, match="size"):
        verify_archive(f, 6, good)
    with pytest.raises(ValueError, match="sha256"):
        verify_archive(f, 5, "0" * 64)


def test_extract_drops_byte_identical_25_28_p1_duplicate(tmp_path, cfg):
    canonical = _zip_bytes({"B0025.mat": b"cell25", "B0029.mat": b"cell29"})
    dup = _zip_bytes({"B0025.mat": b"cell25"})
    outer = _zip_bytes(
        {
            "5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1.zip": dup,
            "5. Battery Data Set/3. BatteryAgingARC_25-44.zip": canonical,
        }
    )
    (tmp_path / "outer.zip").write_bytes(outer)
    pattern = cfg["dataset"]["duplicate_inner_archive_pattern"]
    m = extract(tmp_path / "outer.zip", tmp_path / "out", pattern)
    assert m["n_cells"] == 2
    assert len(m["skipped_inner_archives"]) == 1
    assert [d["cell_id"] for d in m["duplicates_verified"]] == ["B0025"]
    assert "P1" not in m["cells"]["B0025"]["source"]


def test_extract_fails_loudly_if_duplicate_content_differs(tmp_path, cfg):
    outer = _zip_bytes(
        {
            "x/BatteryAgingARC_25-44.zip": _zip_bytes({"B0025.mat": b"v1"}),
            "x/BatteryAgingARC_25_26_27_28_P1.zip": _zip_bytes({"B0025.mat": b"v2"}),
        }
    )
    (tmp_path / "outer.zip").write_bytes(outer)
    with pytest.raises(ValueError, match="Conflicting"):
        extract(
            tmp_path / "outer.zip",
            tmp_path / "out",
            cfg["dataset"]["duplicate_inner_archive_pattern"],
        )


# ---------------------------------------------------------------- parser


def test_unreachable_mirror_gives_actionable_error(tmp_path):
    with pytest.raises(DatasetUnavailableError, match="--mat-dir"):
        download("http://127.0.0.1:9/nope.zip", tmp_path / "x.zip", 1, "0" * 64)


def test_manually_placed_archive_is_verified_and_used(tmp_path):
    payload = b"pretend-archive"
    manual = tmp_path / "5. Battery Data Set.zip"
    manual.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    got = download(
        "http://127.0.0.1:9/nope.zip", tmp_path / "5.+Battery+Data+Set.zip", len(payload), digest
    )
    assert got == manual


def test_parser_schema_and_counts(synthetic_tables):
    dc = synthetic_tables["discharge_cycles"]
    check_schema(dc)
    assert dc.groupby("cell_id").size().to_dict() == {"B0005": 3, "B0025": 3, "B0050": 6}
    assert len(synthetic_tables["charge_ops"]) == 4
    assert len(synthetic_tables["impedance"]) == 2
    assert dc["discharge_index"].min() == 1


def test_throughput_uses_current_measured_not_current_load(synthetic_tables):
    dc = synthetic_tables["discharge_cycles"]
    row = dc[(dc.cell_id == "B0025") & (dc.discharge_index == 1)].iloc[0]
    expected = 4.0 * row.duration_s / 3600.0  # |Current_measured| = 4 A
    assert row.throughput_ah == pytest.approx(expected, rel=1e-9)
    assert row.current_load_abs_mean < 0.01  # the defective channel really is ~0


def test_timeseries_aligned_with_cycles(synthetic_tables):
    ts = synthetic_tables["discharge_timeseries"]
    dc = synthetic_tables["discharge_cycles"]
    counts = ts.groupby(["cell_id", "discharge_index"]).size()
    merged = dc.set_index(["cell_id", "discharge_index"])["n_samples"]
    pd.testing.assert_series_equal(counts.sort_index(), merged.sort_index(), check_names=False)


def test_regime_metadata_attached(synthetic_tables):
    dc = synthetic_tables["discharge_cycles"].drop_duplicates("cell_id").set_index("cell_id")
    assert dc.loc["B0050", "regime_group"] == "low_temp"
    assert dc.loc["B0025", "regime_group"] == "high_power"
    assert dc.loc["B0005", "cutoff_v"] == 2.7


# ---------------------------------------------------------------- validator


@pytest.fixture(scope="module")
def vres(synthetic_tables, cfg):
    return validate(synthetic_tables, cfg)


def _flags(vres, cell, idx):
    f = vres.flagged
    return f[(f.cell_id == cell) & (f.discharge_index == idx)].iloc[0]


def test_capacity_nan_and_zero_are_quarantined(vres):
    assert _flags(vres, "B0050", 1)["quarantine_reason"] == "capacity_nan"
    assert _flags(vres, "B0050", 2)["quarantine_reason"] == "capacity_nonpositive"


def test_nan_current_and_short_cycles_are_quarantined(vres):
    assert "nan_current" in _flags(vres, "B0050", 5)["quarantine_reason"]
    assert "short_cycle" in _flags(vres, "B0025", 2)["quarantine_reason"]


def test_lowtemp_physics_anomalies_are_flagged_but_kept(vres):
    r = _flags(vres, "B0050", 4)
    assert r.flag_capacity_above_rating and r.flag_deep_discharge_below_1v
    assert not r.quarantined
    r3 = _flags(vres, "B0050", 3)
    assert r3.flag_cutoff_not_reached and not r3.quarantined


def test_clean_set_has_no_quarantined_rows_and_accounting_balances(vres):
    s = vres.summary
    assert s["n_clean"] + s["n_quarantined"] == s["n_discharge_cycles"]
    assert vres.clean["capacity_ah"].gt(0).all()
    assert s["n_quarantined"] == 4


def test_charge_nan_current_and_complex_eis_reported(vres):
    assert vres.summary["charge_ops_with_nan_current"] == {"ops": 1, "cells": ["B0005"]}
    assert vres.summary["impedance"]["complex_fit_cells"] == ["B0050"]


def test_schema_check_rejects_missing_column_and_duplicates(synthetic_tables):
    dc = synthetic_tables["discharge_cycles"]
    with pytest.raises(SchemaError, match="missing"):
        check_schema(dc.drop(columns=["capacity_ah"]))
    with pytest.raises(SchemaError, match="duplicate"):
        check_schema(pd.concat([dc, dc.iloc[:1]]))
    with pytest.raises(SchemaError, match="missing"):
        check_charge_schema(synthetic_tables["charge_ops"].drop(columns=["n_nan_current"]))
    with pytest.raises(SchemaError, match="missing"):
        check_impedance_schema(synthetic_tables["impedance"].drop(columns=["rct_ohm"]))


def test_temp_min_nan_voltage_missing_fields_and_coarse_sampling_flags(synthetic_tables, cfg):
    dc = synthetic_tables["discharge_cycles"].copy()
    # Clean B0005 rows: inject temp_min < -10 C, n_nan_voltage > 0, and missing_fields.
    b5_idx = dc.index[dc["cell_id"] == "B0005"].tolist()
    dc.loc[b5_idx[0], "temp_min"] = -25.0  # temp_max remains normal (~34 C)
    dc.loc[b5_idx[1], "n_nan_voltage"] = 2
    dc.loc[b5_idx[2], "missing_fields"] = "Voltage_measured"

    res = validate({**synthetic_tables, "discharge_cycles": dc}, cfg)
    f = res.flagged.set_index(["cell_id", "discharge_index"])
    assert "temperature_out_of_bounds" in f.loc[("B0005", 1), "quarantine_reason"]
    assert "nan_voltage" in f.loc[("B0005", 2), "quarantine_reason"]
    assert "missing_required_fields" in f.loc[("B0005", 3), "quarantine_reason"]
    # Coarse sampling (~10 s in synthetic fixtures > 5 s threshold) is warn-only, not quarantined.
    assert "coarse_sampling" in res.summary["warning_flags"]
    assert res.summary["warning_flags"]["coarse_sampling"]["rows"] == len(dc)
    assert not f.loc[("B0025", 1), "quarantined"]


def test_build_writes_clean_timeseries_without_quarantined_cycles(synthetic_mat_dir, tmp_path):
    from src.data.build import run as build_run

    out_dir = tmp_path / "processed"
    build_run(mat_dir=synthetic_mat_dir, out_dir=out_dir)

    clean = pd.read_parquet(out_dir / "discharge_cycles_clean.parquet")
    ts_clean = pd.read_parquet(out_dir / "discharge_timeseries_clean.parquet")
    clean_keys = set(zip(clean["cell_id"], clean["discharge_index"], strict=True))
    ts_keys = set(zip(ts_clean["cell_id"], ts_clean["discharge_index"], strict=True))
    assert ts_keys == clean_keys
    assert ("B0050", 1) not in ts_keys  # quarantined NaN capacity excluded


# ---------------------------------------------------------------- real data (optional)


@pytest.mark.realdata
def test_real_all_34_cells_parsed(real_tables):
    assert real_tables["discharge_cycles"]["cell_id"].nunique() == 34


@pytest.mark.realdata
def test_real_known_bad_capacity_cells_are_quarantined(real_tables):
    f = real_tables["discharge_cycles_flagged"]
    bad = f[f.flag_capacity_nan | f.flag_capacity_nonpositive]["cell_id"].unique()
    assert {"B0050", "B0052", "B0053", "B0054"} <= set(bad)
    assert not f.loc[f.quarantined, "capacity_ah"].gt(0).all()


@pytest.mark.realdata
def test_real_current_load_channel_is_mostly_dead(real_tables):
    dc = real_tables["discharge_cycles"]
    assert (dc["current_load_abs_mean"] < 0.05).mean() > 0.5


@pytest.mark.realdata
def test_real_discharge_sampling_is_coarse(real_tables):
    med = real_tables["discharge_cycles"]["median_dt_s"].median()
    assert 5 < med < 25  # ~11 s: too coarse to resolve the 0.05 Hz square wave in B0025-28


@pytest.mark.realdata
def test_real_validation_summary_written():
    p = PROCESSED_DIR / "validation_summary.json"
    if not p.exists():
        pytest.skip("not built")
    s = json.loads(p.read_text())
    assert s["n_clean"] + s["n_quarantined"] == s["n_discharge_cycles"]
    assert np.isfinite(s["median_discharge_dt_s"])
