"""Phase 1 pipeline: download -> verify -> extract -> parse -> validate -> Parquet.

Usage:
  python -m src.data.build                     # full run from the internet
  python -m src.data.build --mat-dir PATH      # skip download, parse existing .mat files
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.common import PROCESSED_DIR, cell_registry, load_config
from src.data import download_data, nasa_parser
from src.data.splits import grouped_split
from src.data.validate import validate, write_summary

log = logging.getLogger(__name__)


def run(mat_dir: Path | None = None, out_dir: Path = PROCESSED_DIR) -> dict:
    cfg = load_config()
    if mat_dir is None:
        mat_dir = download_data.main([])
    tables = nasa_parser.parse_directory(mat_dir, cfg)
    nasa_parser.write_tables(tables, out_dir)

    result = validate(tables, cfg)
    result.flagged.to_parquet(out_dir / "discharge_cycles_flagged.parquet", index=False)
    result.clean.to_parquet(out_dir / "discharge_cycles_clean.parquet", index=False)
    ts = tables["discharge_timeseries"]
    clean_keys = result.clean[["cell_id", "discharge_index"]].drop_duplicates()
    ts_clean = ts.merge(clean_keys, on=["cell_id", "discharge_index"], how="inner")
    ts_clean.to_parquet(out_dir / "discharge_timeseries_clean.parquet", index=False)
    write_summary(result.summary, out_dir / "validation_summary.json")

    registry = cell_registry(cfg)
    present = sorted(result.clean["cell_id"].unique())
    split = grouped_split(present, cfg["splits"]["val_frac"], cfg["splits"]["test_frac"],
                          cfg["splits"]["seed"],
                          strata={c: registry.get(c, {}).get("regime_group", "unknown")
                                  for c in present})
    (out_dir / "split_grouped.json").write_text(json.dumps({
        "seed": cfg["splits"]["seed"], "train": split.train_cells,
        "val": split.val_cells, "test": split.test_cells}, indent=2))

    log.info("Validation: %d clean / %d quarantined of %d discharge cycles across %d cells",
             result.summary["n_clean"], result.summary["n_quarantined"],
             result.summary["n_discharge_cycles"], result.summary["n_cells"])
    return result.summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mat-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        run(args.mat_dir, args.out_dir)
    except download_data.DatasetUnavailableError as exc:
        log.error("%s", exc)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
