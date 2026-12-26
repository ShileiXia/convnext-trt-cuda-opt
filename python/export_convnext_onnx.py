#!/usr/bin/env python3
"""
export_convnext_onnx.py

Export standard torchvision ConvNeXt models (Tiny / Small / Base) in two
mathematically equivalent ONNX graphs (Opset 13+):
  1. Original graph (native LayerNorm2d + NCHW/NHWC Transpose ops).
  2. Pure-NCHW rewritten graph (4 static 1x1 Conv2d LayerNorm2d + 1/sqrt(C)
     pre-scaling + absorbed LayerScale, eliminating all Transpose ops).

This paired export enables direct cross-hardware benchmarking between
graph-rewrite-friendly NPUs and fusion-oriented NVIDIA GPUs (TensorRT 10).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn
from torchvision import models


class NchwConvLayerNorm2d(nn.Module):
    """Pure-NCHW LayerNorm2d via 4 static 1x1 Conv2d nodes and 1/sqrt(C) scaling."""

    def __init__(self, norm_mod: nn.Module) -> None:
        super().__init__()
        weight = norm_mod.weight.detach().float()
        bias = norm_mod.bias.detach().float()
        channels = int(weight.numel())
        eps = float(norm_mod.eps)

        self.eps = eps
        self.inv_sqrt_c = 1.0 / math.sqrt(channels)

        self.conv_mean = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        self.conv_bcast = nn.Conv2d(1, channels, kernel_size=1, bias=False)
        self.conv_sum = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        self.conv_gamma = nn.Conv2d(1, channels, kernel_size=1, bias=False)

        with torch.no_grad():
            self.conv_mean.weight.fill_(1.0 / channels)
            self.conv_bcast.weight.fill_(1.0)
            self.conv_sum.weight.fill_(1.0)
            self.conv_gamma.weight.copy_(weight.view(channels, 1, 1, 1))

        self.register_buffer("beta", bias.view(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu_1 = self.conv_mean(x)
        mu_c = self.conv_bcast(mu_1)
        diff = x - mu_c
        diff_scaled = diff * self.inv_sqrt_c
        var_1 = self.conv_sum(diff_scaled * diff_scaled)
        inv_std_1 = 1.0 / torch.sqrt(var_1 + self.eps)
        scale_c = self.conv_gamma(inv_std_1)
        return diff * scale_c + self.beta


class NchwCNBlock(nn.Module):
    """Pure-NCHW rewrite of torchvision.models.convnext.CNBlock with fused LayerScale."""

    def __init__(self, cn_block: nn.Module) -> None:
        super().__init__()
        dw_conv = cn_block.block[0]
        ln_mod = cn_block.block[2]
        fc1 = cn_block.block[3]
        act = cn_block.block[4]
        fc2 = cn_block.block[5]
        layer_scale = cn_block.layer_scale.detach().float().view(-1)

        c_in = dw_conv.in_channels
        c_hidden = fc1.out_features

        self.dw = nn.Conv2d(
            c_in,
            dw_conv.out_channels,
            kernel_size=dw_conv.kernel_size,
            stride=dw_conv.stride,
            padding=dw_conv.padding,
            groups=dw_conv.groups,
            bias=(dw_conv.bias is not None),
        )
        self.dw.load_state_dict(dw_conv.state_dict())

        self.ln = NchwConvLayerNorm2d(ln_mod)

        self.pw1 = nn.Conv2d(c_in, c_hidden, kernel_size=1, bias=True)
        with torch.no_grad():
            self.pw1.weight.copy_(fc1.weight.detach().float().view(c_hidden, c_in, 1, 1))
            self.pw1.bias.copy_(fc1.bias.detach().float())

        self.act = nn.GELU(approximate=getattr(act, "approximate", "none"))

        self.pw2 = nn.Conv2d(c_hidden, c_in, kernel_size=1, bias=True)
        with torch.no_grad():
            w2 = fc2.weight.detach().float() * layer_scale.view(c_in, 1)
            b2 = fc2.bias.detach().float() * layer_scale
            self.pw2.weight.copy_(w2.view(c_in, c_hidden, 1, 1))
            self.pw2.bias.copy_(b2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(x)
        y = self.ln(y)
        y = self.pw1(y)
        y = self.act(y)
        y = self.pw2(y)
        return x + y


def _rewrite_module(mod: nn.Module) -> nn.Module:
    cls_name = type(mod).__name__
    if cls_name == "CNBlock":
        return NchwCNBlock(mod)
    if "LayerNorm" in cls_name and isinstance(getattr(mod, "weight", None), torch.Tensor):
        return NchwConvLayerNorm2d(mod)
    if cls_name == "Conv2dNormActivation":
        return nn.Sequential(*[_rewrite_module(child) for child in mod])
    if isinstance(mod, nn.Sequential):
        return nn.Sequential(*[_rewrite_module(child) for child in mod])
    return mod


class ConvNeXtWrapper(nn.Module):
    """Wraps torchvision ConvNeXt features with optional classification head."""

    def __init__(self, features: nn.Module, classifier: nn.Module | None = None) -> None:
        super().__init__()
        self.features = features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) if classifier is not None else None
        self.classifier = classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        if self.classifier is None:
            return feat
        return self.classifier(self.avgpool(feat))


def build_convnext_pair(
    arch: str = "convnext_tiny",
    pretrained: bool = False,
    feature_only: bool = False,
    seed: int = 42,
) -> Tuple[nn.Module, nn.Module]:
    """Build (original_model, nchw_rewritten_model) in eval FP32 mode."""
    builders = {
        "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.DEFAULT),
        "convnext_small": (models.convnext_small, models.ConvNeXt_Small_Weights.DEFAULT),
        "convnext_base": (models.convnext_base, models.ConvNeXt_Base_Weights.DEFAULT),
    }
    if arch not in builders:
        raise ValueError(f"Unsupported architecture: {arch}. Choose from {list(builders)}")

    torch.manual_seed(seed)
    builder, default_weights = builders[arch]
    base_model = builder(weights=default_weights if pretrained else None).float().eval()

    if feature_only:
        orig_mod: nn.Module = ConvNeXtWrapper(base_model.features, classifier=None).eval()
        nchw_mod: nn.Module = ConvNeXtWrapper(_rewrite_module(base_model.features), classifier=None).eval()
    else:
        orig_mod = ConvNeXtWrapper(base_model.features, base_model.classifier).eval()
        rewritten_features = _rewrite_module(base_model.features)
        cls_layers = []
        for layer in base_model.classifier:
            if "LayerNorm" in type(layer).__name__:
                cls_layers.append(NchwConvLayerNorm2d(layer))
            else:
                cls_layers.append(layer)
        nchw_mod = ConvNeXtWrapper(rewritten_features, nn.Sequential(*cls_layers)).eval()

    return orig_mod, nchw_mod


def export_onnx(
    model: nn.Module,
    dummy_input: torch.Tensor,
    out_path: Path,
    opset: int = 13,
    dynamic_batch: bool = False,
) -> Dict[str, object]:
    """Export a PyTorch module to ONNX and collect operator statistics."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
    )
    if dynamic_batch:
        export_kwargs["dynamic_axes"] = {
            "input": {0: "batch"},
            "output": {0: "batch"},
        }
    # Use classic TorchScript exporter on PyTorch 2.6+ for stable graphs.
    try:
        torch.onnx.export(model, dummy_input, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(out_path), **export_kwargs)

    stats: Dict[str, object] = {
        "file": out_path.name,
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 3),
        "dynamic_batch": dynamic_batch,
    }
    try:
        import onnx

        graph_model = onnx.load(str(out_path))
        onnx.checker.check_model(graph_model)
        op_counts: Dict[str, int] = {}
        for node in graph_model.graph.node:
            op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        in_dim0 = graph_model.graph.input[0].type.tensor_type.shape.dim[0]
        out_dim0 = graph_model.graph.output[0].type.tensor_type.shape.dim[0]
        stats["input_batch_dim"] = in_dim0.dim_param if in_dim0.dim_param else in_dim0.dim_value
        stats["output_batch_dim"] = out_dim0.dim_param if out_dim0.dim_param else out_dim0.dim_value
        stats["total_nodes"] = len(graph_model.graph.node)
        stats["op_counts"] = dict(sorted(op_counts.items()))
        stats["transpose_count"] = op_counts.get("Transpose", 0)
        stats["conv_count"] = op_counts.get("Conv", 0)
    except ImportError:
        stats["note"] = "onnx package not installed; skipped checker and op histogram."
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export paired original and pure-NCHW ConvNeXt ONNX graphs."
    )
    parser.add_argument(
        "--arch",
        default="convnext_tiny",
        choices=["convnext_tiny", "convnext_small", "convnext_base"],
        help="Standard torchvision ConvNeXt variant.",
    )
    parser.add_argument("--input-size", type=int, default=224, help="Square spatial input size.")
    parser.add_argument("--batch-size", type=int, default=1, help="Static export batch size.")
    parser.add_argument("--opset", type=int, default=13, help="ONNX opset version (>=13).")
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Load public ImageNet weights via torchvision.",
    )
    parser.add_argument(
        "--feature-only",
        action="store_true",
        help="Export backbone features without pooling/classifier head.",
    )
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Export dynamic batch axis (dim 0 named 'batch') for TensorRT optimization profiles.",
    )
    parser.add_argument(
        "--skip-nchw",
        action="store_true",
        help="Export only the original graph.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("exports"),
        help="Output directory for ONNX models and metadata JSON.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for non-pretrained weights.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    orig_mod, nchw_mod = build_convnext_pair(
        arch=args.arch,
        pretrained=args.pretrained,
        feature_only=args.feature_only,
        seed=args.seed,
    )
    dummy = torch.randn(args.batch_size, 3, args.input_size, args.input_size, dtype=torch.float32)

    suffix = "feat" if args.feature_only else "cls"
    batch_tag = "dyn" if args.dynamic_batch else f"b{args.batch_size}"
    stem = f"{args.arch}_{suffix}_{batch_tag}_{args.input_size}"
    orig_path = args.output_dir / f"{stem}_orig.onnx"

    summary: Dict[str, object] = {
        "arch": args.arch,
        "input_shape": list(dummy.shape),
        "dynamic_batch": args.dynamic_batch,
        "feature_only": args.feature_only,
        "pretrained": args.pretrained,
        "opset": args.opset,
        "original_onnx": export_onnx(
            orig_mod, dummy, orig_path, opset=args.opset, dynamic_batch=args.dynamic_batch
        ),
    }

    if not args.skip_nchw:
        nchw_path = args.output_dir / f"{stem}_nchw.onnx"
        summary["nchw_onnx"] = export_onnx(
            nchw_mod, dummy, nchw_path, opset=args.opset, dynamic_batch=args.dynamic_batch
        )

        # Verify FP32 numerical equivalence before returning.
        with torch.no_grad():
            y_orig = orig_mod(dummy).numpy()
            y_nchw = nchw_mod(dummy).numpy()
        import numpy as np

        diff = np.abs(y_orig - y_nchw)
        summary["pytorch_max_abs_err"] = float(diff.max())
        summary["pytorch_mean_abs_err"] = float(diff.mean())

    report_path = args.output_dir / f"{stem}_export_stats.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
