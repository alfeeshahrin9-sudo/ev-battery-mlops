# Project Spec: EV Battery Telemetry & Degradation MLOps Platform

## Goal
Build a reproducible, edge-to-cloud MLOps platform that:
1. Predicts Li-ion **State of Health** (`SoH = C_t / C_nominal`) and **Remaining Useful Life**
   (cycles until `SoH <= EOL_threshold`, default 70%; RUL labels for cells that never reach EOL
   are right-censored and must be treated as such).
2. Detects **operating-regime distribution drift** (baseline 24 °C / 2 A vs. high-power 4 A vs.
   low-temp 4 °C).
3. Compares model versions and failure regimes side by side, enforcing **anti-regression gates**
   before promotion.
4. Benchmarks **PyTorch FP32 vs. ONNX Runtime FP32 vs. ONNX INT8** (p50/p95 CPU latency, artifact
   MB, RMSE delta) and serves via FastAPI/Docker, with an AWS Lambda + S3 + DynamoDB plan.

## Non-negotiable technical constraints
- **Evidently >= 0.7**: `from evidently import Report`, `from evidently.presets import DataDriftPreset`;
  `Report([DataDriftPreset()]).run(current_df, reference_df)`. Never `evidently.metric_preset` /
  `evidently.report`.
- **ONNX export (torch >= 2.6)**: `torch.onnx.export(..., dynamo=True)` with `onnxscript>=0.3.1`.
  Verify parity with `np.allclose` and documented `atol`/`rtol`.
- **Zero leakage**: every split grouped by `cell_id` (leave-one-cell-out or regime holdout).
- **No raw data committed**: `data/` is gitignored; integrity is enforced by SHA-256.

## Primary dataset: NASA PCoE (`5.+Battery+Data+Set.zip`)
- URL: https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip
- Bytes: `209708670` · SHA-256: `82302a7db4fc1b34e0b6676326610438d43b816bdf11a69d1d012a464ef2f92e`
- Parser rules:
  1. Deduplicate inner archive `25-28 P1` (byte-identical to cells 25–28 in `25–44`).
  2. Use `Voltage_measured`, `Current_measured`, `Temperature_measured`, `Time`, `Capacity`.
     Never `Current_load` (near-zero defect).
  3. Flag/quarantine NaN or `<= 0` capacities, NaN currents and aborted short cycles; log counts
     in `validation_summary.json`.
  4. Tag each cell with its regime from `configs/nasa_pcoe.yaml`.

### Known data defects the validator must catch
| Defect | Cells | Handling |
|---|---|---|
| `Capacity` NaN or 0 | B0050, B0052, B0053, B0054 | quarantine |
| NaN current samples in charge ops | B0018, 25–28, 33–44, 49–52 | reported |
| Discharge < 1 V, above-rating capacity | B0049–B0052 (4 °C) | warn |
| Discharge never reaches cutoff | B0050 | warn |
| `Current_load` ≈ 0 | most | use `Current_measured` |
| ~11 s sampling vs 0.05 Hz square wave | B0025–B0028 | documented limitation |
| Logged capacity integrates only to 2.7 V | B0006/7/18 under-report 0.8–1.5% | documented |
| Capacity regeneration; Rct banding by preceding op | many | `after_op_type` column |
| Complex-valued EIS fits | B0049 | reported |

## Phased build plan
- **Phase 1 — Data & Validation** ✅ `download_data.py`, `nasa_parser.py`, `validate.py`,
  `splits.py`, `build.py`, `tests/test_schema_and_quirks.py`, `tests/test_no_leakage.py`.
- **Phase 2 — Features, Baselines & MLflow**: `src/features/extract.py`,
  `src/models/baseline.py` (XGBoost/LightGBM); log params + per-cell and per-regime MAE/RMSE.
- **Phase 3 — Sequence model & ONNX edge benchmark**: `seq_model.py` (GRU/LSTM),
  `export_onnx.py` (FP32 + INT8 dynamic quant), `tests/test_onnx_parity.py`, `benchmark.py`.
- **Phase 4 — Drift, introspection UI & CI gate**: `src/monitoring/drift_report.py`,
  `api/main.py` inference, `dashboard/app.py`, `.github/workflows/promote_gate.yml`.
- **Phase 5 — Cost-bounded cloud & polish**: Lambda (Always Free) + S3 + DynamoDB, no NAT
  Gateway / idle EC2; ADRs 002–003; README.

## Secondary datasets (later adapters)
Oxford Battery Degradation 1 (dynamic urban drive), CALCE CS2, Severson/Attia MIT–Stanford–TRI
(CC BY 4.0, Toyota Research Institute co-authored), TJU, HUST, Sandia via BatteryArchive.
