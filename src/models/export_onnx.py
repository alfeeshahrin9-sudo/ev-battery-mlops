"""Export BatteryGRU/BatteryLSTM to ONNX (dynamo=True) + INT8 dynamic quantization + parity check.

Usage:
  python -m src.models.export_onnx [--artifacts-dir artifacts]
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from src.common import REPO_ROOT
from src.models.seq_model import load_seq_checkpoint

log = logging.getLogger(__name__)

DEFAULT_PARITY_BATCH_SIZES = (1, 8, 16)


def export_onnx_models(
    artifacts_dir: Path = REPO_ROOT / "artifacts",
    atol: float = 1e-4,
    rtol: float = 1e-3,
    seed: int = 42,
    batch_sizes: tuple[int, ...] = DEFAULT_PARITY_BATCH_SIZES,
) -> dict[str, Any]:
    ckpt_path = artifacts_dir / "seq_model.pt"
    model, ckpt = load_seq_checkpoint(ckpt_path)

    arch = str(ckpt.get("arch", "gru"))
    seq_len = int(ckpt["seq_len"])
    n_features = int(ckpt["n_features"])
    dummy = torch.randn(2, seq_len, n_features, dtype=torch.float32)

    fp32_path = artifacts_dir / "model_fp32.onnx"
    default_path = artifacts_dir / "model.onnx"
    int8_path = artifacts_dir / "model_int8.onnx"

    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        dynamo=True,
        external_data=False,
        input_names=["features"],
        output_names=["soh"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1)}},
    )
    sidecar = Path(f"{fp32_path}.data")
    if sidecar.exists():
        sidecar.unlink()
    onnx.checker.check_model(onnx.load(str(fp32_path)))
    shutil.copy2(fp32_path, default_path)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(seed)
    max_abs_diff = 0.0
    int8_diffs: list[np.ndarray] = []

    for b in batch_sizes:
        probe = rng.normal(size=(int(b), seq_len, n_features)).astype(np.float32)
        with torch.no_grad():
            pt_out = model(torch.from_numpy(probe)).numpy()

        ort_fp32_out = sess_fp32.run(["soh"], {"features": probe})[0]
        diff = float(np.max(np.abs(pt_out - ort_fp32_out)))
        max_abs_diff = max(max_abs_diff, diff)
        if not np.allclose(pt_out, ort_fp32_out, atol=atol, rtol=rtol):
            raise AssertionError(
                f"ONNX FP32 parity failed at batch={b}: "
                f"max_abs_diff={diff:.3e} (atol={atol}, rtol={rtol})"
            )

        ort_int8_out = sess_int8.run(["soh"], {"features": probe})[0]
        if not np.isfinite(ort_int8_out).all():
            raise AssertionError(f"ONNX INT8 produced non-finite output at batch={b}")
        int8_diffs.append(np.abs(pt_out - ort_int8_out).ravel())

    all_int8_diffs = np.concatenate(int8_diffs) if int8_diffs else np.array([0.0])
    fp32_bytes = fp32_path.stat().st_size
    int8_bytes = int8_path.stat().st_size

    meta = {
        "model_version": f"{arch}-onnx-0.1.0",
        "arch": arch,
        "seq_len": seq_len,
        "n_features": n_features,
        "parity": {
            "atol": atol,
            "rtol": rtol,
            "batch_sizes_checked": [int(b) for b in batch_sizes],
            "max_abs_diff": max_abs_diff,
            "passed": True,
        },
        "int8_parity": {
            "max_abs_diff_vs_pt": float(np.max(all_int8_diffs)),
            "mean_abs_diff_vs_pt": float(np.mean(all_int8_diffs)),
        },
        "sizes_mb": {
            "pytorch_pt": round(ckpt_path.stat().st_size / 1e6, 4),
            "onnx_fp32": round(fp32_bytes / 1e6, 4),
            "onnx_int8": round(int8_bytes / 1e6, 4),
            "int8_vs_fp32_ratio": round(int8_bytes / max(fp32_bytes, 1), 4),
        },
    }
    (artifacts_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    log.info(
        "Exported %s ONNX FP32 (%.3f MB) & INT8 (%.3f MB); "
        "batches=%s FP32 max_abs_diff=%.2e INT8 max_abs_diff=%.2e",
        arch.upper(),
        meta["sizes_mb"]["onnx_fp32"],
        meta["sizes_mb"]["onnx_int8"],
        meta["parity"]["batch_sizes_checked"],
        max_abs_diff,
        meta["int8_parity"]["max_abs_diff_vs_pt"],
    )
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT / "artifacts")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    export_onnx_models(args.artifacts_dir)


if __name__ == "__main__":
    main()
