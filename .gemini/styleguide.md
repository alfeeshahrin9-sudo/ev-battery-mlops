# Gemini Code Assist Review Styleguide — EV Battery MLOps

Focus reviews on correctness, data-leakage prevention, physics consistency, and edge-to-cloud
container hygiene.

## Non-Negotiable Checks
1. **Zero Data Leakage:** Every train/val/test split must be strictly grouped by `cell_id`
   (`src/data/splits.py`). Flag any random row-level split across cycles, any scaler/imputer fit
   on validation/test data, or any feature that reads cycle `> t` (non-causal rolling/target
   encoding).
2. **NASA PCoE Data Quirks:**
   - Discharge throughput and current stats must use `Current_measured`, never `Current_load`.
   - RUL labels for cells that never cross `eol_soh_threshold` are right-censored (`rul_censored=True`,
     `rul_cycles=NaN`). Flag any code that drops censored cells silently or treats `NaN` RUL as `0`.
   - Archive integrity checks (`expected_bytes`, `expected_sha256`, `25-28 P1` deduplication) must
     fail loudly on mismatches.
3. **API & Library Constraints:**
   - Evidently must use `from evidently import Report` and `from evidently.presets import DataDriftPreset`
     (never legacy `evidently.metric_preset` or `evidently.report`).
   - PyTorch ONNX export must use `torch.onnx.export(..., dynamo=True)` with `onnxscript>=0.3.1`
     and numerical parity verification (`np.allclose`) against ONNX Runtime.
4. **Docker & Serving Hygiene:**
   - Keep `requirements-api.txt` / `--target api` slim (FastAPI + ONNX Runtime + NumPy only; never
     `torch`, `xgboost`, `lightgbm`, or `mlflow` in the serving image).
   - Never commit raw/processed datasets (`data/`), model weights (`*.onnx`, `*.pt`), or secrets.
