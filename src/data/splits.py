"""Leakage-safe splitting. Every split is grouped by cell_id.

Cycles from the same cell are highly autocorrelated (capacity fades smoothly), so a random
row-level split leaks the test cell's degradation curve into training and produces wildly
optimistic RMSE. See docs/adr/001-leave-one-cell-out-splits.md.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


class LeakageError(AssertionError):
    pass


@dataclass(frozen=True)
class Split:
    name: str
    train_cells: tuple[str, ...]
    val_cells: tuple[str, ...]
    test_cells: tuple[str, ...]

    def frames(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        pick = lambda cells: df[df["cell_id"].isin(cells)].reset_index(drop=True)  # noqa: E731
        return pick(self.train_cells), pick(self.val_cells), pick(self.test_cells)


def assert_no_leakage(*frames_or_cells: pd.DataFrame | Sequence[str]) -> None:
    """Raise if any cell_id appears in more than one partition."""
    sets = []
    for f in frames_or_cells:
        cells = f["cell_id"].unique() if isinstance(f, pd.DataFrame) else f
        sets.append(set(cells))
    for a in range(len(sets)):
        for b in range(a + 1, len(sets)):
            overlap = sets[a] & sets[b]
            if overlap:
                raise LeakageError(f"partitions {a} and {b} share cells: {sorted(overlap)}")


def grouped_split(cells: Sequence[str], val_frac: float, test_frac: float, seed: int,
                  strata: dict[str, str] | None = None) -> Split:
    """Deterministic cell-level train/val/test split, optionally stratified by regime_group
    so every partition sees each operating regime where possible."""
    rng = np.random.default_rng(seed)
    cells = sorted(set(cells))
    groups: dict[str, list[str]] = {}
    for c in cells:
        groups.setdefault(strata.get(c, "all") if strata else "all", []).append(c)

    train, val, test = [], [], []
    for g in sorted(groups):
        members = list(rng.permutation(groups[g]))
        n = len(members)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        if n >= 3:
            n_test, n_val = max(n_test, 1), max(n_val, 1)
        test += members[:n_test]
        val += members[n_test:n_test + n_val]
        train += members[n_test + n_val:]
    split = Split("grouped", tuple(sorted(train)), tuple(sorted(val)), tuple(sorted(test)))
    assert_no_leakage(split.train_cells, split.val_cells, split.test_cells)
    return split


def leave_one_cell_out(cells: Sequence[str]) -> Iterator[Split]:
    cells = sorted(set(cells))
    for held in cells:
        train = tuple(c for c in cells if c != held)
        yield Split(f"loco_{held}", train, (), (held,))


def regime_holdout(df: pd.DataFrame, holdout_group: str, column: str = "regime_group") -> Split:
    """Train on every other regime, test on an unseen one (e.g. low_temp): the drift scenario."""
    per_cell = df.groupby("cell_id")[column].agg(lambda s: s.iloc[0])
    if (df.groupby("cell_id")[column].nunique() > 1).any():
        raise ValueError(f"some cells map to multiple {column} values")
    test = tuple(sorted(per_cell[per_cell == holdout_group].index))
    if not test:
        raise ValueError(f"no cells in {column}={holdout_group!r}")
    train = tuple(sorted(per_cell[per_cell != holdout_group].index))
    split = Split(f"holdout_{holdout_group}", train, (), test)
    assert_no_leakage(split.train_cells, split.test_cells)
    return split
