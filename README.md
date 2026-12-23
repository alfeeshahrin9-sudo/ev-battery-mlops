# EV Battery Telemetry & Degradation MLOps Platform

A reproducible platform, designed from the start to run both on-vehicle (edge) and in the cloud. It predicts lithium-ion battery
**State of Health (SoH)** and **Remaining Useful Life (RUL)**, detects **operating-regime
drift**, and compares model versions and failure regimes behind **anti-regression gates**. It uses
real, noisy NASA PCoE cycling data.

[![ci](https://github.com/alfeeshahrin9-sudo/ev-battery-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/alfeeshahrin9-sudo/ev-battery-mlops/actions/workflows/ci.yml)

```mermaid
flowchart LR
  A["NASA PCoE zip<br/>SHA-256 verified"] --> B["Parser<br/>Current_measured only"]
  B --> C["Validator<br/>named defect flags"]
  C -->|clean| D["Cell-grouped splits<br/>LOCO / regime holdout"]
  C -->|quarantine| Q["validation_summary.json"]
  D --> E["Baselines + GRU<br/>MLflow"]
  E --> F["ONNX FP32 / INT8<br/>parity + latency"]
  F --> G["FastAPI / Lambda"]
  D --> H["Evidently drift<br/>per regime"]
```

## Status

| Phase | Scope | State |
|---|---|---|
| 1 | Download + integrity, parser, validator, leakage-safe splits, tests, Docker, CI | ✅ Complete |
| 2 | No-proxy causal features, XGBoost/LightGBM SoH & right-censored RUL baselines, MLflow & persisted artifacts | ✅ Complete |
| 3 | GRU/LSTM sequence models, ONNX dynamo export + INT8, multi-batch parity tests, edge benchmark & Gemini bugbot workflow | ✅ Complete (real NASA runs pending mirror) |
| 4 | Interactive MLOps web dashboard (`dashboard/`, port 8501) ✅; Evidently drift & promotion gate ⏳ | In Progress |
| 5 | AWS Lambda + S3 + DynamoDB (Always Free), ADRs | ⏳ Planned |

## Engineering highlights (Phase 1)

- **Integrity first.** The pipeline checks the archive's exact byte count and SHA-256. The
  duplicate `25-28 P1` inner archive is *verified* to match byte-for-byte before it's dropped,
  rather than skipped on assumption. If the content differs, the run stops with an error.
- **Every known defect has a name and a count.** Capacities that are NaN or 0
  (B0050/52/53/54), NaN currents, NaN voltages, missing required fields, aborted cycles,
  out-of-bounds voltages and temperatures (including `temp_min < -10 °C`), discharges below 1 V
  and above-rating capacity at 4 °C, cutoffs that are never reached, coarse sampling
  (`median_dt_s > 5 s`, warn-only), the dead `Current_load` channel, and complex-valued EIS fits
  each get their own flag. Schema checks cover `discharge_cycles`, `charge_ops`, and `impedance`.
  Each flag is either quarantine or warn-only, `discharge_timeseries_clean.parquet` filters out
  quarantined cycles, and every row is accounted for in `validation_summary.json`.
- **No leakage, enforced by tests.** Every split is grouped by `cell_id`. A test also shows
  that a naive row-level split *would* leak. See
  [ADR 001](docs/adr/001-leave-one-cell-out-splits.md).
- **Fast CI with no data download.** Synthetic `.mat` fixtures contain the same planted defects,
  so the whole parse → validate → split path runs in seconds. Real-data tests run automatically
  once `data/processed/` exists.

## Engineering highlights (Phase 2)

- **Strict no-proxy causal features.** Current-cycle full-discharge capacity proxies
  (`throughput_ah`, `energy_wh`, `duration_s`, full-cycle `dv_dt_mean`) are excluded from
  `FEATURE_COLUMNS`. Cumulative usage (`prev_cum_throughput_ah`, `prev_cum_energy_wh`) and rolling
  duration (`prev_rolling5_duration_s`) are lagged strictly to cycles `< t`, forcing models to learn
  degradation from voltage/thermal curves and partial-window timing (`time_in_3p8_3p4v_s`).
- **Right-censored RUL handling.** Cells that never cross `eol_soh_threshold` stay explicitly
  labeled `rul_censored=True, rul_cycles=NaN` (never cast to `0` or dropped silently). RUL
  baselines train on uncensored cycles with training-only imputation and validation early stopping,
  report uncensored per-cell/per-regime MAE & RMSE, and audit right-censored test cells against
  their observed survival lower bound (`k_max - k`).
- **Full MLflow tracking & persisted artifacts.** Every XGBoost and LightGBM run logs
  hyperparameters, validation/test overall metrics, per-cell and per-regime MAE/RMSE, censoring
  audits, and saved `.joblib` pipelines under `artifacts/baselines/`.

## Engineering highlights (Phase 3)

- **Deterministic GRU & LSTM sequence models (`src/models/seq_model.py`).** Supports both
  `--arch gru` and `--arch lstm` with strictly causal per-cell sliding windows (left-padded on
  early cycles), training-only scaling (`scaler.json`), dedicated seeded `DataLoader` generator,
  `--regime-holdout` support, soft monotonicity regularization, per-cell/per-regime metrics, and
  full MLflow logging + model artifacts (`seq_model.pt`, `scaler.json`).
- **ONNX (`dynamo=True`) FP32 + INT8 export & multi-batch parity (`src/models/export_onnx.py`).**
  Exports both GRU and LSTM via `torch.onnx.export(..., dynamo=True)`, validates the graph with
  `onnx.checker.check_model`, quantizes dynamically to INT8 (`QuantType.QInt8`), and checks
  numerical parity across dynamic batch sizes `[1, 8, 16]` with documented `atol`/`rtol`.
- **Single-thread CPU benchmark & baseline comparison (`src/models/benchmark.py`).** Compares
  PyTorch FP32, ONNX Runtime FP32, and ONNX Runtime INT8 on `p50`/`p95` latency (ms), speedup vs
  PyTorch, artifact MB, test RMSE/MAE, RMSE delta, and real test-window parity alongside tabular
  XGBoost/LightGBM baselines — logged to MLflow and `artifacts/benchmark.{json,md}`.
- **Automated Gemini Bugbot PR Review (`.github/workflows/gemini-review.yml`).** Runs on every
  PR (including Draft PRs) and on `/gemini review` or `/gemini summary` comments, enforcing
  `.gemini/styleguide.md` and `.gemini/config.yaml` using the `GEMINI_API_KEY` repository secret.

## Quick start

### Docker (recommended)
```bash
docker compose --profile pipeline run --rm pipeline   # download, verify, parse, validate -> ./data/processed
docker compose --profile pipeline run --rm tests      # Phase 1 test suite incl. real-data checks
docker compose --profile train run --rm train         # Phase 2-3: features, baselines, GRU, ONNX & benchmark
docker compose --profile train run --rm train-tests   # full test suite (Phase 1-3 incl. ML/ONNX/API)
docker compose up -d api dashboard                       # API (:8000/docs) + MLOps UI (:8501)
docker compose --profile tracking up -d mlflow        # MLflow UI (:5000)
```

### Local (Windows PowerShell)
> On Windows 11 with **Smart App Control** enforced, unsigned compiled wheels (for example
> pandas' DLLs) are blocked. Use the Docker workflow above, or a WSL2 distro.
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt   # or requirements-core.txt for Phase 1 only
.\.venv\Scripts\python.exe -m src.data.build                        # Phase 1: download, verify, parse, validate
.\.venv\Scripts\python.exe -m src.features.extract                  # Phase 2: no-proxy causal features
.\.venv\Scripts\python.exe -m src.models.baseline                   # Phase 2: XGBoost/LightGBM SoH & RUL + MLflow
.\.venv\Scripts\python.exe -m pytest
```

### Local (Linux/macOS)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt   # or requirements-core.txt for Phase 1 only
python -m src.data.build && python -m src.features.extract && python -m src.models.baseline && pytest
```

## Repository layout
```
configs/nasa_pcoe.yaml      regimes, cutoffs, EOL threshold, validation rules
src/data/                   download_data · nasa_parser · validate · splits · build
src/features/extract.py     Phase 2: causal no-proxy feature extraction & right-censored RUL targets
src/models/baseline.py      Phase 2: XGBoost/LightGBM SoH & RUL baselines + MLflow logging
src/models/{seq_model,export_onnx,benchmark}.py   Phase 3: GRU, ONNX dynamo FP32/INT8 & benchmark
src/monitoring/             Phase 4: Evidently drift detection
dashboard/                  Phase 4: interactive MLOps web dashboard (app.py + index.html, port 8501)
api/main.py                 FastAPI + ONNX Runtime serving service
tests/                      schema/quirk, leakage, feature/baseline/MLflow & ONNX parity tests
docs/adr/                   architecture decision records
PROJECT_PLAN.md             full spec and phase plan
```

## Data
The data is the NASA Ames PCoE Li-ion Battery Aging dataset (B. Saha and K. Goebel, 2007, *NASA Ames Prognostics
Data Repository*). Raw data is never committed. `src/data/download_data.py` fetches it and
verifies it.
