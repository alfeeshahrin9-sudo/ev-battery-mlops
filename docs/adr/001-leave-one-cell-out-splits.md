# ADR 001: Leave-one-cell-out and regime-holdout splits

- **Status:** Accepted
- **Date:** 2026-12-17

## Context
The NASA PCoE dataset has 34 cells and roughly 2,800 discharge cycles. Capacity changes slowly and
smoothly from one cycle to the next. If train and test both contain cycles from the same cell, a
model can predict a test cycle by interpolating between its neighbours from the same cell. The
model then "learns" that one cell's curve instead of how batteries age in general, and the test
error comes out much lower than it would be on a new battery. This is the most common flaw in
published NASA PCoE SoH results.

## Decision
- All partitions are grouped by `cell_id`. `src/data/splits.py` provides:
  - `grouped_split`: a deterministic, seeded train/val/test split, stratified by `regime_group`
    so every operating regime appears in test where possible.
  - `leave_one_cell_out`: 34 folds, used to report the mean and spread of RMSE per cell.
  - `regime_holdout`: trains on some regimes and tests on an unseen one (for example
    `low_temp`). This is the drift scenario.
- `assert_no_leakage` runs inside every split constructor and again in CI
  (`tests/test_no_leakage.py`). That test file also includes a case showing that a naive
  row-level split would leak.

## Consequences
- Reported metrics will look worse than numbers in papers that split rows randomly. That is
  intended, and the README explains it.
- With few cells in each regime, the variance between folds is large. We report a spread,
  not a single number.
