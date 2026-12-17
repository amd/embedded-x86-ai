#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
PyTorch Model Benchmark Template (S65)
Works on AMD ROCm and NVIDIA CUDA
Includes torch.compile support with TorchDynamo patches.

Usage:
    python benchmark-template.py --model-path /path/to/model.pth --height 480 --width 640
    python benchmark-template.py --onnx-path /path/to/model.onnx --compile --fp16
"""
import os
import sys
import time
import json
import tempfile
import argparse
import numpy as np

# MIOpen autotuning - MUST be set before importing torch
os.environ.setdefault("MIOPEN_FIND_MODE", "1")
os.environ.setdefault("MIOPEN_FIND_ENFORCE", "4")

import torch
import torch._inductor.config as inductor_config


def get_device_info():
    """Get GPU device information for benchmarking reports."""
    info = {
        'pytorch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info['device_name'] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info['total_memory_gb'] = round(props.total_memory / (1024**3), 2)

        if hasattr(torch.version, 'hip') and torch.version.hip:
            info['hip_version'] = torch.version.hip
            info['platform'] = 'AMD ROCm'
        else:
            info['cuda_version'] = torch.version.cuda
            info['platform'] = 'NVIDIA CUDA'
    return info


def benchmark_model(model, inputs, warmup=5, runs=100, model_name="model"):
    """
    Standard benchmarking protocol.

    Args:
        model: PyTorch model in eval mode on GPU
        inputs: Tuple of input tensors
        warmup: Number of warmup runs
        runs: Number of timed runs
        model_name: Name for reporting

    Returns:
        dict with timing statistics
    """
    device = next(model.parameters()).device
    print(f"\nBenchmarking {model_name}...")
    print(f"  Device: {device}")

    # Warmup (includes kernel compilation)
    print(f"  Warmup ({warmup} runs)...")
    for i in range(warmup):
        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=True):
                _ = model(*inputs)
        torch.cuda.synchronize()
        print(f"    Warmup {i+1}/{warmup}")

    # First run timing (separate from stats)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        with torch.amp.autocast('cuda', enabled=True):
            _ = model(*inputs)
    torch.cuda.synchronize()
    first_run_ms = (time.perf_counter() - t0) * 1000
    print(f"  First timed run: {first_run_ms:.2f} ms")

    # Benchmark runs
    print(f"  Running {runs} iterations...")
    times = []
    for i in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=True):
                _ = model(*inputs)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

        if (i + 1) % 25 == 0:
            print(f"    Progress: {i+1}/{runs}, mean: {np.mean(times):.2f} ms")

    times = np.array(times)
    return {
        'model': model_name,
        'first_run_ms': round(first_run_ms, 2),
        'mean_ms': round(float(np.mean(times)), 2),
        'std_ms': round(float(np.std(times)), 2),
        'min_ms': round(float(np.min(times)), 2),
        'max_ms': round(float(np.max(times)), 2),
        'median_ms': round(float(np.median(times)), 2),
        'p95_ms': round(float(np.percentile(times, 95)), 2),
        'p99_ms': round(float(np.percentile(times, 99)), 2),
        'fps': round(1000 / float(np.mean(times)), 2),
        'warmup_runs': warmup,
        'benchmark_runs': runs,
    }


def patch_onnx2torch_for_dynamo():
    """
    Apply TorchDynamo patches to make onnx2torch compatible with torch.compile.
    Required for fullgraph=True compilation with onnx2torch models.

    Note: This is a copy of the authoritative implementation in
    scripts/onnx-to-pytorch-converter.py::patch_onnx2torch_for_dynamo()
    Kept inline here for standalone script usage.
    """
    from onnx2torch.node_converters.reshape import OnnxReshape
    from onnx2torch.node_converters.resize import OnnxResize, _onnx_mode_to_torch_mode
    from onnx2torch.node_converters.gather import OnnxGather

    def _reshape_fwd(self, input_tensor, shape):
        if not hasattr(self, "_static_shape"):
            self._static_shape = [int(v) for v in shape.detach().cpu().flatten().tolist()]
        dims = [input_tensor.shape[i] if d == 0 else d for i, d in enumerate(self._static_shape)]
        return input_tensor.reshape(dims)

    def _resize_fwd(self, input_tensor, roi=None, scales=None, sizes=None):
        mode = _onnx_mode_to_torch_mode(self.onnx_mode, input_tensor.dim() - 2)
        if not hasattr(self, "_static_size"):
            ss = [int(v) for v in sizes.detach().cpu().flatten().tolist()][2:] \
                if (sizes is not None and sizes.nelement()) else None
            sc = [float(v) for v in scales.detach().cpu().flatten().tolist()][2:] \
                if (scales is not None and scales.nelement()) else None
            self._static_size, self._static_scales = ss, sc
        return torch.nn.functional.interpolate(
            input_tensor, size=self._static_size, scale_factor=self._static_scales,
            mode=mode, align_corners=self.align_corners,
        )

    def _gather_fwd(self, input_tensor, indices):
        if not hasattr(self, "_ginfo"):
            idx = indices.detach().cpu()
            self._ginfo = ("scalar", int(idx.item())) if idx.dim() == 0 \
                else ("vec", [int(v) for v in idx.flatten().tolist()])
        ax = input_tensor.dim() + self._axis if self._axis < 0 else self._axis
        kind, val = self._ginfo
        if kind == "scalar":
            return input_tensor.select(ax, val)
        return torch.index_select(
            input_tensor, ax, torch.as_tensor(val, device=input_tensor.device, dtype=torch.long))

    OnnxReshape.forward = _reshape_fwd
    OnnxResize.forward = _resize_fwd
    OnnxGather.forward = _gather_fwd


def load_onnx_model(onnx_path, apply_patches=True):
    """
    Load ONNX model and convert to PyTorch using onnx2torch.

    Args:
        onnx_path: Path to ONNX model
        apply_patches: Apply TorchDynamo patches for torch.compile compatibility
    """
    from onnx2torch import convert

    if apply_patches:
        patch_onnx2torch_for_dynamo()
        print("  Applied TorchDynamo patches")

    print(f"  Converting ONNX to PyTorch...")
    model = convert(onnx_path)
    return model


def load_model(model_path):
    """
    Load model from checkpoint.

    Customize this function for your specific model architecture.
    """
    # Example: Load a TorchScript model
    if model_path.endswith('.pt') or model_path.endswith('.pth'):
        try:
            # Try TorchScript first
            model = torch.jit.load(model_path, map_location='cpu')
        except:
            # Fall back to state dict
            # You need to define your model architecture here
            raise NotImplementedError(
                "Customize load_model() for your model architecture. "
                "Example: model = YourModelClass(); model.load_state_dict(torch.load(path))"
            )
    else:
        raise ValueError(f"Unsupported model format: {model_path}")

    return model


def compile_model(model, mode="max-autotune-no-cudagraphs", fullgraph=True):
    """
    Compile model with torch.compile for optimized inference.

    Args:
        model: PyTorch model
        mode: Compilation mode
        fullgraph: Whether to compile as full graph

    Returns:
        Compiled model
    """
    inductor_config.freezing = True
    compiled = torch.compile(model, mode=mode, fullgraph=fullgraph)
    return compiled


def create_dummy_inputs(height, width, batch_size=1, num_inputs=1):
    """
    Create dummy input tensors for benchmarking.

    Args:
        height: Input height
        width: Input width
        batch_size: Batch size
        num_inputs: Number of input tensors (e.g., 2 for stereo)

    Returns:
        Tuple of input tensors on GPU
    """
    inputs = []
    for _ in range(num_inputs):
        tensor = torch.rand(batch_size, 3, height, width, device='cuda')
        inputs.append(tensor)
    return tuple(inputs)


def print_results(results, device_info):
    """Print benchmark results in a formatted table."""
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(f"Platform:   {device_info.get('platform', 'Unknown')}")
    print(f"Device:     {device_info.get('device_name', 'Unknown')}")
    print(f"PyTorch:    {device_info.get('pytorch_version', 'Unknown')}")
    print("-" * 60)
    print(f"Model:      {results['model']}")
    print(f"Mean:       {results['mean_ms']:.2f} ms")
    print(f"Std:        {results['std_ms']:.2f} ms")
    print(f"Min:        {results['min_ms']:.2f} ms")
    print(f"Max:        {results['max_ms']:.2f} ms")
    print(f"Median:     {results['median_ms']:.2f} ms")
    print(f"P95:        {results['p95_ms']:.2f} ms")
    print(f"P99:        {results['p99_ms']:.2f} ms")
    print(f"FPS:        {results['fps']:.2f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='PyTorch Model Benchmark')
    parser.add_argument('--model-path', type=str, help='Path to model checkpoint (.pt/.pth)')
    parser.add_argument('--onnx-path', type=str, help='Path to ONNX model (uses onnx2torch)')
    parser.add_argument('--model-name', type=str, default='Model', help='Model name for reporting')
    parser.add_argument('--height', type=int, default=480, help='Input height')
    parser.add_argument('--width', type=int, default=640, help='Input width')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size')
    parser.add_argument('--num-inputs', type=int, default=1, help='Number of input tensors')
    parser.add_argument('--warmup', type=int, default=10, help='Warmup runs')
    parser.add_argument('--runs', type=int, default=100, help='Benchmark runs')
    parser.add_argument('--output', type=str, default='benchmark_results.json', help='Output JSON file')
    parser.add_argument('--dummy', action='store_true', help='Use dummy model for testing')
    parser.add_argument('--compile', action='store_true', help='Use torch.compile')
    parser.add_argument('--fp16', action='store_true', help='Use FP16 precision')
    args = parser.parse_args()

    # Get device info
    device_info = get_device_info()
    print("=" * 60)
    print("PyTorch Model Benchmark")
    print("=" * 60)
    for k, v in device_info.items():
        print(f"  {k}: {v}")

    if not torch.cuda.is_available():
        print("\nERROR: CUDA/ROCm not available")
        return

    # Load or create model
    if args.dummy:
        # Create a dummy model for testing the benchmark script
        print("\nUsing dummy model (ResNet-18) for testing...")
        try:
            import torchvision.models as models
        except ImportError:
            print("error: --dummy needs torchvision, which is not installed.")
            print("       pip install torchvision   (or pass --model-path / --onnx-path)")
            return
        model = models.resnet18(weights=None)
        model_name = "ResNet-18 (dummy)"
    elif args.onnx_path:
        # Load ONNX model with onnx2torch (with TorchDynamo patches if compiling)
        print(f"\nLoading ONNX model from {args.onnx_path}...")
        model = load_onnx_model(args.onnx_path, apply_patches=args.compile)
        model_name = args.model_name if args.model_name != 'Model' else os.path.basename(args.onnx_path)
    elif args.model_path:
        print(f"\nLoading model from {args.model_path}...")
        model = load_model(args.model_path)
        model_name = args.model_name
    else:
        print("\nERROR: Specify --model-path, --onnx-path, or use --dummy for testing")
        return

    # Move to GPU and optionally use FP16
    model = model.cuda().eval()
    if args.fp16:
        model = model.half()
        print(f"  Using FP16 precision")

    # Count parameters
    params = sum(p.numel() for p in model.parameters())
    print(f"  Model: {model_name}")
    print(f"  Parameters: {params/1e6:.1f}M")

    # Create inputs
    dtype = torch.float16 if args.fp16 else torch.float32
    inputs = []
    for _ in range(args.num_inputs):
        tensor = torch.rand(args.batch_size, 3, args.height, args.width, device='cuda', dtype=dtype)
        inputs.append(tensor)
    inputs = tuple(inputs)
    print(f"  Input shape: {inputs[0].shape}, dtype: {inputs[0].dtype}")

    # Run one eager pass to cache shapes (required for onnx2torch patches)
    if args.onnx_path:
        print("  Running eager pass to cache shapes...")
        with torch.no_grad():
            _ = model(*inputs)
        torch.cuda.synchronize()

    # Compile if requested
    if args.compile:
        print(f"\n  Compiling with torch.compile (max-autotune-no-cudagraphs)...")
        model = compile_model(model)
        # Trigger compilation
        with torch.no_grad():
            _ = model(*inputs)
        torch.cuda.synchronize()
        print("  Compilation complete!")

    # Run benchmark
    results = benchmark_model(
        model, inputs,
        warmup=args.warmup,
        runs=args.runs,
        model_name=model_name
    )

    # Add metadata
    results['device_info'] = device_info
    results['parameters'] = params
    results['input_shape'] = list(inputs[0].shape)

    # Print results
    print_results(results, device_info)

    # Save results. The benchmark is the expensive part -- never lose it because
    # the output path is unwritable (read-only bind mount, squashed NFS export,
    # container user without write access). Fall back, then fall back to stdout.
    payload = json.dumps(results, indent=2)
    for candidate in (args.output,
                      os.path.join(tempfile.gettempdir(), os.path.basename(args.output))):
        try:
            with open(candidate, 'w') as f:
                f.write(payload)
            print(f"\nResults saved to: {candidate}")
            break
        except OSError as e:
            print(f"\nCould not write {candidate}: {e}")
    else:
        print("\nCould not write results anywhere; emitting to stdout:")
        print(payload)


if __name__ == '__main__':
    main()
