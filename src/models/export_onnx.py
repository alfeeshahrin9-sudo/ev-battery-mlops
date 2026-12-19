"""Export BatteryGRU to ONNX (dynamo=True) + INT8 dynamic quantization + parity verification.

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
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from src.common import REPO_ROOT
from src.models.seq_model import BatteryGRU

log = logging.getLogger(__name__)


def export_onnx_models(
    artifacts_dir: Path = REPO_ROOT / "artifacts",
    atol: float = 1e-4,
    rtol: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    ckpt_path = artifacts_dir / "seq_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing {ckpt_path}; run src.models.seq_model first.")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = BatteryGRU(
        n_features=int(ckpt["n_features"]),
        hidden_size=int(ckpt["hidden_size"]),
        num_layers=int(ckpt["num_layers"]),
        dropout=float(ckpt["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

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
        input_names=["features"],
        output_names=["soh"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1)}},
    )
    shutil.copy2(fp32_path, default_path)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    rng = np.random.default_rng(seed)
    probe = rng.normal(size=(8, seq_len, n_features)).astype(np.float32)
    with torch.no_grad():
        pt_out = model(torch.from_numpy(probe)).numpy()

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_out = sess_fp32.run(["soh"], {"features": probe})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

    if not np.allclose(pt_out, ort_out, atol=atol, rtol=rtol):
        raise AssertionError(
            f"ONNX FP32 parity failed: max_abs_diff={max_abs_diff:.3e} (atol={atol}, rtol={rtol})"
        )

    meta = {
        "model_version": "gru-onnx-0.1.0",
        "seq_len": seq_len,
        "n_features": n_features,
        "parity": {"atol": atol, "rtol": rtol, "max_abs_diff": max_abs_diff, "passed": True},
        "sizes_mb": {
            "pytorch_pt": round(ckpt_path.stat().st_size / 1e6, 4),
            "onnx_fp32": round(fp32_path.stat().st_size / 1e6, 4),
            "onnx_int8": round(int8_path.stat().st_size / 1e6, 4),
        },
    }
    (artifacts_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    log.info(
        "Exported ONNX FP32 (%.3f MB) & INT8 (%.3f MB); max_abs_diff=%.2e",
        meta["sizes_mb"]["onnx_fp32"],
        meta["sizes_mb"]["onnx_int8"],
        max_abs_diff,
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
