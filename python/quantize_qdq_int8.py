#!/usr/bin/env python3
"""
quantize_qdq_int8.py

Export a TensorRT 10 friendly Explicit Quantization (Q/DQ) symmetric INT8 ONNX
graph using onnxruntime.quantization.quantize_static.

Key settings for TensorRT strongly-typed / explicit Q/DQ graphs:
  - QuantFormat.QDQ
  - Signed INT8 (QuantType.QInt8) for both activations and weights
  - Per-channel weight quantization (per_channel=True)
  - Symmetric quantization (zero_point == 0 for both activations and weights)
  - Targets Conv / MatMul / Gemm compute ops

Note: When --calib-dir is omitted, deterministic synthetic ImageNet-normalized
samples are generated for reproducible CI and pipeline smoke calibration. For
production accuracy evaluation, pass a real representative calibration dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, Iterator, List

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)


class ConvNeXtCalibrationReader(CalibrationDataReader):
    """Feeds float32 NCHW samples from a directory (.npy) or synthetic distribution."""

    def __init__(
        self,
        input_name: str,
        input_shape: List[int],
        num_samples: int,
        seed: int = 2026,
        calib_dir: Path | None = None,
    ) -> None:
        self.input_name = input_name
        self.samples: List[np.ndarray] = []

        if calib_dir is not None and calib_dir.is_dir():
            npy_files = sorted(calib_dir.glob("*.npy"))[:num_samples]
            for path in npy_files:
                arr = np.load(str(path)).astype(np.float32)
                if list(arr.shape) != input_shape:
                    raise ValueError(
                        f"Calibration file {path.name} has shape {list(arr.shape)}, "
                        f"expected {input_shape}"
                    )
                self.samples.append(arr)
            if not self.samples:
                raise ValueError(f"No .npy files found in calibration directory: {calib_dir}")
        else:
            # Deterministic ImageNet-normalized synthetic distribution (mean=0, std~1)
            # mixed with uniform bounded edge samples for stable activation ranges.
            rng = np.random.default_rng(seed)
            for idx in range(num_samples):
                if idx % 4 == 0:
                    sample = rng.uniform(-2.1, 2.6, size=input_shape).astype(np.float32)
                else:
                    sample = np.clip(
                        rng.normal(loc=0.0, scale=1.0, size=input_shape), -2.5, 2.8
                    ).astype(np.float32)
                self.samples.append(sample)

        self._iter: Iterator[Dict[str, np.ndarray]] | None = None

    def get_next(self) -> Dict[str, np.ndarray] | None:
        if self._iter is None:
            self._iter = ({self.input_name: arr} for arr in self.samples)
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = None


def verify_qdq_symmetry(onnx_path: Path) -> Dict[str, object]:
    """Inspect Q/DQ node counts and confirm all INT8 zero-points are strictly 0."""
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    init_map = {t.name: t for t in model.graph.initializer}
    q_count = 0
    dq_count = 0
    nonzero_zp_nodes: List[str] = []
    op_counts: Dict[str, int] = {}

    for node in model.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            if node.op_type == "QuantizeLinear":
                q_count += 1
            else:
                dq_count += 1
            if len(node.input) >= 3 and node.input[2] in init_map:
                zp_arr = numpy_helper.to_array(init_map[node.input[2]])
                if np.any(zp_arr != 0):
                    nonzero_zp_nodes.append(node.name or node.output[0])

    in_dim0 = model.graph.input[0].type.tensor_type.shape.dim[0]
    out_dim0 = model.graph.output[0].type.tensor_type.shape.dim[0]
    return {
        "file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "input_batch_dim": in_dim0.dim_param if in_dim0.dim_param else in_dim0.dim_value,
        "output_batch_dim": out_dim0.dim_param if out_dim0.dim_param else out_dim0.dim_value,
        "is_dynamic_batch": bool(in_dim0.dim_param),
        "total_nodes": len(model.graph.node),
        "quantize_linear_count": q_count,
        "dequantize_linear_count": dq_count,
        "nonzero_zero_point_count": len(nonzero_zp_nodes),
        "all_zero_points_symmetric": len(nonzero_zp_nodes) == 0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert FP32 ONNX ConvNeXt model to symmetric Explicit INT8 Q/DQ ONNX."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input FP32 ONNX path.")
    parser.add_argument("--output", type=Path, required=True, help="Output INT8 Q/DQ ONNX path.")
    parser.add_argument("--num-samples", type=int, default=32, help="Number of calibration frames.")
    parser.add_argument("--seed", type=int, default=2026, help="Seed for synthetic calibration data.")
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Optional directory of preprocessed NCHW float32 .npy calibration tensors.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON path to save Q/DQ verification summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Input ONNX not found: {args.input}")

    src_model = onnx.load(str(args.input))
    if not src_model.graph.input:
        raise ValueError("Input ONNX has no graph inputs.")
    inp = src_model.graph.input[0]
    input_name = inp.name
    input_shape = [
        int(d.dim_value) if d.dim_value > 0 else 1
        for d in inp.type.tensor_type.shape.dim
    ]

    reader = ConvNeXtCalibrationReader(
        input_name=input_name,
        input_shape=input_shape,
        num_samples=args.num_samples,
        seed=args.seed,
        calib_dir=args.calib_dir,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    input_abs = args.input.resolve()
    output_abs = args.output.resolve()
    prev_cwd = Path.cwd()
    temp_inferred = input_abs.with_name(f"{input_abs.stem}-inferred.onnx")
    same_dir_output = output_abs.parent == input_abs.parent
    temp_out_name = output_abs.name if same_dir_output else f"__qdq_tmp_{output_abs.name}"
    try:
        # Use relative filenames from input parent to avoid ONNX C++ path issues
        # when parent directories contain non-ASCII characters on Windows.
        os.chdir(str(input_abs.parent))
        quantize_static(
            model_input=input_abs.name,
            model_output=temp_out_name,
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
            extra_options={
                "ActivationSymmetric": True,
                "WeightSymmetric": True,
                "QuantizeBias": False,
                "ForceQuantizeNoInputCheck": False,
            },
        )
        if not same_dir_output:
            shutil.move(str(input_abs.parent / temp_out_name), str(output_abs))
    finally:
        os.chdir(str(prev_cwd))
        if temp_inferred.exists():
            temp_inferred.unlink()

    stats = verify_qdq_symmetry(args.output)
    stats["calibration_source"] = (
        "directory" if (args.calib_dir is not None and args.calib_dir.is_dir()) else "synthetic"
    )
    stats["num_calibration_samples"] = len(reader.samples)
    stats["input_shape"] = input_shape

    if not stats["all_zero_points_symmetric"]:
        raise RuntimeError(
            f"Symmetric Q/DQ invariant violated: {stats['nonzero_zero_point_count']} nodes have non-zero zero_point"
        )

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
