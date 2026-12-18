"""Leakage tests: no cell may appear in more than one partition, ever."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.common import PROCESSED_DIR, cell_registry
from src.data.splits import (
    LeakageError,
    assert_no_leakage,
    grouped_split,
    leave_one_cell_out,
    regime_holdout,
)


@pytest.fixture(scope="module")
def all_cells(cfg):
    return sorted(cell_registry(cfg))


@pytest.fixture(scope="module")
def strata(cfg):
    return {c: m["regime_group"] for c, m in cell_registry(cfg).items()}


@pytest.fixture(scope="module")
def cycles_df(cfg):
    """Fake per-cycle frame for all 34 cells (50 cycles each)."""
    reg = cell_registry(cfg)
    rows = [
        {"cell_id": c, "discharge_index": k, "regime_group": m["regime_group"]}
        for c, m in reg.items()
        for k in range(1, 51)
    ]
    return pd.DataFrame(rows)


def test_grouped_split_is_disjoint_and_complete(all_cells, strata):
    s = grouped_split(all_cells, 0.15, 0.20, seed=42, strata=strata)
    assert_no_leakage(s.train_cells, s.val_cells, s.test_cells)
    assert sorted(s.train_cells + s.val_cells + s.test_cells) == all_cells


def test_grouped_split_is_deterministic(all_cells, strata):
    a = grouped_split(all_cells, 0.15, 0.20, seed=42, strata=strata)
    b = grouped_split(all_cells, 0.15, 0.20, seed=42, strata=strata)
    c = grouped_split(all_cells, 0.15, 0.20, seed=7, strata=strata)
    assert a == b
    assert a != c


def test_stratified_split_puts_every_regime_in_test(all_cells, strata):
    s = grouped_split(all_cells, 0.15, 0.20, seed=42, strata=strata)
    groups_with_3plus = {
        g for g in set(strata.values()) if sum(v == g for v in strata.values()) >= 3
    }
    assert {strata[c] for c in s.test_cells} >= groups_with_3plus


def test_frames_respect_cell_boundaries(all_cells, strata, cycles_df):
    s = grouped_split(all_cells, 0.15, 0.20, seed=42, strata=strata)
    tr, va, te = s.frames(cycles_df)
    assert_no_leakage(tr, va, te)
    assert len(tr) + len(va) + len(te) == len(cycles_df)


def test_leave_one_cell_out(all_cells):
    folds = list(leave_one_cell_out(all_cells))
    assert len(folds) == 34
    for f in folds:
        assert len(f.test_cells) == 1 and f.test_cells[0] not in f.train_cells


def test_regime_holdout_low_temp(cycles_df, strata):
    s = regime_holdout(cycles_df, "low_temp")
    assert all(strata[c] == "low_temp" for c in s.test_cells)
    assert not any(strata[c] == "low_temp" for c in s.train_cells)
    with pytest.raises(ValueError):
        regime_holdout(cycles_df, "does_not_exist")


def test_assert_no_leakage_catches_overlap(cycles_df):
    with pytest.raises(LeakageError, match="B0005"):
        assert_no_leakage(["B0005", "B0006"], ["B0005"])


def test_random_row_split_WOULD_leak(cycles_df):
    """Documents the failure mode we guard against: a naive shuffled 80/20 row split puts
    almost every cell on both sides."""
    rng = np.random.default_rng(0)
    mask = rng.random(len(cycles_df)) < 0.8
    with pytest.raises(LeakageError):
        assert_no_leakage(cycles_df[mask], cycles_df[~mask])


@pytest.mark.realdata
def test_real_persisted_split_has_no_leakage():
    p = PROCESSED_DIR / "split_grouped.json"
    if not p.exists():
        pytest.skip("not built")
    s = json.loads(p.read_text())
    assert_no_leakage(s["train"], s["val"], s["test"])
