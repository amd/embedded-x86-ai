#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
ONNX to PyTorch Conversion Script (S63)
Converts ONNX models to native PyTorch for cross-platform ROCm/CUDA execution.
Includes TorchDynamo patches for torch.compile compatibility.

This is the AUTHORITATIVE source for patch_onnx2torch_for_dynamo().
Other files reference this implementation.

Usage:
    python onnx-to-pytorch-converter.py input.onnx output.pt [--validate]
    python onnx-to-pytorch-converter.py input.onnx --compile --benchmark
"""
import os
import sys
import argparse
import numpy as np

# MIOpen autotuning - MUST be set before importing torch
os.environ.setdefault("MIOPEN_FIND_MODE", "1")
os.environ.setdefault("MIOPEN_FIND_ENFORCE", "4")

def check_dependencies():
    """Check and report missing dependencies."""
    missing = []
    try:
        import torch
    except ImportError:
        missing.append("torch")
    try:
        import onnx
    except ImportError:
        missing.append("onnx")
    try:
        import onnx2torch
    except ImportError:
        missing.append("onnx2torch")

    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        try:
            import torch as _t
            rocm = _t.version.hip
        except Exception:
            rocm = None
        if rocm:
            # On ROCm, a bare `pip install onnx2torch` resolves torch and
            # torchvision from PyPI -- CUDA builds -- which drags in the whole
            # nvidia-* stack and yields a torchvision whose compiled ops do not
            # bind ("operator torchvision::nms does not exist").
            idx = "https://download.pytorch.org/whl/rocm" + ".".join(rocm.split(".")[:2])
            print("Install on ROCm (do NOT let pip resolve torch/torchvision from PyPI):")
            print(f"  pip install --no-deps --index-url {idx} torchvision")
            print(f"  pip install onnx onnxscript onnx_ir")
            print(f"  pip install --no-deps onnx2torch")
        else:
            print(f"Install with: pip install {' '.join(missing)}")
        return False
    return True


def extract_onnx_weights(onnx_path):
    """Extract weights from ONNX model to numpy dict."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(onnx_path)
    weights = {}
    for initializer in model.graph.initializer:
        weights[initializer.name] = numpy_helper.to_array(initializer)
    return weights


def get_onnx_info(onnx_path):
    """Get ONNX model information."""
    import onnx

    model = onnx.load(onnx_path)

    info = {
        'opset_version': model.opset_import[0].version if model.opset_import else 'unknown',
        'ir_version': model.ir_version,
        'producer': model.producer_name,
        'inputs': [],
        'outputs': [],
        'num_nodes': len(model.graph.node),
        'num_initializers': len(model.graph.initializer),
    }

    for inp in model.graph.input:
        shape = [d.dim_value if d.dim_value else d.dim_param for d in inp.type.tensor_type.shape.dim]
        info['inputs'].append({'name': inp.name, 'shape': shape})

    for out in model.graph.output:
        shape = [d.dim_value if d.dim_value else d.dim_param for d in out.type.tensor_type.shape.dim]
        info['outputs'].append({'name': out.name, 'shape': shape})

    # Check for custom ops
    standard_ops = set()
    custom_ops = set()
    for node in model.graph.node:
        if node.domain in ['', 'ai.onnx', 'com.microsoft']:
            standard_ops.add(node.op_type)
        else:
            custom_ops.add(f"{node.domain}::{node.op_type}")

    info['standard_ops'] = len(standard_ops)
    info['custom_ops'] = list(custom_ops)

    return info


def patch_onnx2torch_for_dynamo():
    """
    Apply TorchDynamo patches to make onnx2torch compatible with torch.compile.

    These patches make data-dependent operations static by caching values
    on the first eager pass. Required for fullgraph=True compilation.
    """
    import torch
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
    print("  Applied TorchDynamo patches (OnnxReshape, OnnxResize, OnnxGather)")


def convert_onnx_to_pytorch(onnx_path, output_path=None, simplify_first=True, apply_dynamo_patches=True):
    """Convert ONNX model to PyTorch."""
    import torch
    import onnx
    from onnx2torch import convert

    # Apply patches for torch.compile compatibility
    if apply_dynamo_patches:
        patch_onnx2torch_for_dynamo()

    print(f"\nLoading ONNX model: {onnx_path}")
    onnx_model = onnx.load(onnx_path)

    # Get model info
    info = get_onnx_info(onnx_path)
    print(f"  Opset version: {info['opset_version']}")
    print(f"  Nodes: {info['num_nodes']}")
    print(f"  Inputs: {info['inputs']}")
    print(f"  Custom ops: {info['custom_ops'] if info['custom_ops'] else 'None'}")

    if info['custom_ops']:
        print("\nWARNING: Model contains custom operators!")
        print("Consider decomposing first with scripts/decompose_custom_ops.py (S47)")

    # Optionally simplify first
    if simplify_first:
        try:
            from onnxsim import simplify
            print("\nSimplifying ONNX model...")
            onnx_model, check = simplify(onnx_model)
            if check:
                print("  Simplification successful")
            else:
                print("  WARNING: Simplification may have changed model behavior")
        except ImportError:
            print("  onnxsim not installed, skipping simplification")
        except Exception as e:
            print(f"  Simplification failed: {e}")

    # Convert to PyTorch
    print("\nConverting to PyTorch...")
    try:
        pytorch_model = convert(onnx_model)
        pytorch_model.eval()
        print("  Conversion successful!")
    except Exception as e:
        print(f"  ERROR: Conversion failed: {e}")
        print("\nTry decomposing custom ops first:")
        print("  python scripts/decompose_custom_ops.py input.onnx decomposed.onnx")
        return None

    # Count parameters
    params = sum(p.numel() for p in pytorch_model.parameters())
    print(f"  Parameters: {params/1e6:.2f}M")

    # Save if output path provided
    if output_path:
        print(f"\nSaving PyTorch model to: {output_path}")
        if output_path.endswith('.pt') or output_path.endswith('.pth'):
            # Save state dict
            torch.save(pytorch_model.state_dict(), output_path)
            print("  Saved as state_dict")
        else:
            # Save as TorchScript
            try:
                scripted = torch.jit.script(pytorch_model)
                scripted.save(output_path)
                print("  Saved as TorchScript")
            except Exception as e:
                print(f"  TorchScript failed: {e}")
                print("  Falling back to state_dict...")
                torch.save(pytorch_model.state_dict(), output_path + ".pth")

    return pytorch_model


def compile_model(model, mode="max-autotune-no-cudagraphs", fullgraph=True):
    """
    Compile model with torch.compile for optimized inference.

    Args:
        model: PyTorch model
        mode: Compilation mode (default: max-autotune-no-cudagraphs)
        fullgraph: Whether to compile as full graph (default: True)

    Returns:
        Compiled model
    """
    import torch
    import torch._inductor.config as inductor_config

    print(f"\nCompiling model with torch.compile...")
    print(f"  Mode: {mode}")
    print(f"  fullgraph: {fullgraph}")

    # Enable freezing for better performance
    inductor_config.freezing = True
    print(f"  inductor.freezing: True")

    compiled_model = torch.compile(model, mode=mode, fullgraph=fullgraph)
    print("  Compilation configured (will compile on first forward pass)")

    return compiled_model


def benchmark_compiled_model(model, inputs, warmup=10, runs=100):
    """
    Benchmark a compiled model with proper warmup and statistics.

    Args:
        model: Compiled PyTorch model
        inputs: Tuple of input tensors
        warmup: Number of warmup iterations
        runs: Number of timed iterations

    Returns:
        dict with timing statistics
    """
    import torch
    import time

    device = next(model.parameters()).device
    print(f"\nBenchmarking on {device}...")

    # Warmup (triggers compilation)
    print(f"  Warmup ({warmup} iterations)...")
    for i in range(warmup):
        with torch.no_grad():
            _ = model(*inputs)
        torch.cuda.synchronize()

    # Measure
    print(f"  Running {runs} iterations...")
    times = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(*inputs)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    times.sort()
    results = {
        'mean_ms': sum(times) / len(times),
        'p50_ms': times[len(times) // 2],
        'p90_ms': times[int(len(times) * 0.9)],
        'p99_ms': times[int(len(times) * 0.99)],
        'min_ms': times[0],
        'max_ms': times[-1],
        'fps': 1000 / (sum(times) / len(times)),
        'runs': runs,
    }

    print(f"\n  Results:")
    print(f"    Mean:  {results['mean_ms']:.2f} ms")
    print(f"    P50:   {results['p50_ms']:.2f} ms")
    print(f"    P90:   {results['p90_ms']:.2f} ms")
    print(f"    FPS:   {results['fps']:.1f}")

    return results


def validate_conversion(onnx_path, pytorch_model, num_tests=3):
    """Validate that ONNX and PyTorch models produce same outputs."""
    import torch
    import onnx
    import onnxruntime as ort

    print("\nValidating conversion...")

    # Get input info
    info = get_onnx_info(onnx_path)

    # Create ONNX Runtime session
    ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    max_diffs = []
    for i in range(num_tests):
        # Create random input
        inputs = {}
        torch_inputs = []
        for inp in info['inputs']:
            # Replace dynamic dims with reasonable values
            shape = []
            for d in inp['shape']:
                if isinstance(d, int) and d > 0:
                    shape.append(d)
                else:
                    shape.append(1)  # Default batch size

            data = np.random.randn(*shape).astype(np.float32)
            inputs[inp['name']] = data
            torch_inputs.append(torch.from_numpy(data))

        # Run ONNX model
        onnx_outputs = ort_session.run(None, inputs)

        # Run PyTorch model
        pytorch_model.eval()
        with torch.no_grad():
            if len(torch_inputs) == 1:
                pytorch_outputs = pytorch_model(torch_inputs[0])
            else:
                pytorch_outputs = pytorch_model(*torch_inputs)

        if not isinstance(pytorch_outputs, (list, tuple)):
            pytorch_outputs = [pytorch_outputs]

        # Compare outputs
        for j, (onnx_out, pytorch_out) in enumerate(zip(onnx_outputs, pytorch_outputs)):
            diff = np.abs(onnx_out - pytorch_out.numpy()).max()
            max_diffs.append(diff)
            print(f"  Test {i+1}, Output {j}: max diff = {diff:.2e}")

    avg_diff = np.mean(max_diffs)
    max_diff = np.max(max_diffs)

    print(f"\nValidation Summary:")
    print(f"  Average max diff: {avg_diff:.2e}")
    print(f"  Maximum diff: {max_diff:.2e}")

    if max_diff < 1e-4:
        print("  Status: PASS (diffs within tolerance)")
        return True
    elif max_diff < 1e-2:
        print("  Status: WARNING (small numerical differences)")
        return True
    else:
        print("  Status: FAIL (significant differences)")
        return False


def main():
    parser = argparse.ArgumentParser(description='Convert ONNX model to PyTorch')
    parser.add_argument('input', help='Input ONNX model path')
    parser.add_argument('output', nargs='?', help='Output PyTorch model path')
    parser.add_argument('--validate', action='store_true', help='Validate conversion')
    parser.add_argument('--no-simplify', action='store_true', help='Skip ONNX simplification')
    parser.add_argument('--info-only', action='store_true', help='Only show ONNX model info')
    parser.add_argument('--compile', action='store_true', help='Compile with torch.compile')
    parser.add_argument('--benchmark', action='store_true', help='Run benchmark after conversion')
    parser.add_argument('--fp16', action='store_true', help='Use FP16 precision')
    parser.add_argument('--warmup', type=int, default=10, help='Warmup iterations for benchmark')
    parser.add_argument('--runs', type=int, default=100, help='Benchmark iterations')
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: Input file not found: {args.input}")
        return 1

    if not check_dependencies():
        return 1

    # Info only mode
    if args.info_only:
        info = get_onnx_info(args.input)
        print("\nONNX Model Info:")
        print(f"  File: {args.input}")
        print(f"  Size: {os.path.getsize(args.input) / 1e6:.1f} MB")
        for k, v in info.items():
            print(f"  {k}: {v}")
        return 0

    # Convert
    pytorch_model = convert_onnx_to_pytorch(
        args.input,
        args.output,
        simplify_first=not args.no_simplify,
        apply_dynamo_patches=args.compile  # Apply patches if compiling
    )

    if pytorch_model is None:
        return 1

    # Validate if requested
    if args.validate:
        try:
            import onnxruntime
            success = validate_conversion(args.input, pytorch_model)
            if not success:
                return 1
        except ImportError:
            print("WARNING: onnxruntime not installed, skipping validation")

    # Move to GPU and optionally use FP16
    if args.compile or args.benchmark:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        pytorch_model = pytorch_model.to(device).eval()
        if args.fp16 and device == 'cuda':
            pytorch_model = pytorch_model.half()
            print(f"\n  Using FP16 precision")

        # Get input shapes from ONNX info
        info = get_onnx_info(args.input)
        inputs = []
        for inp in info['inputs']:
            shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp['shape']]
            dtype = torch.float16 if args.fp16 else torch.float32
            inputs.append(torch.randn(*shape, device=device, dtype=dtype))
        inputs = tuple(inputs)

        # Run one eager pass to cache shapes (required for patches)
        print("\n  Running eager pass to cache shapes...")
        with torch.no_grad():
            _ = pytorch_model(*inputs)
        torch.cuda.synchronize()

    # Compile if requested
    if args.compile:
        pytorch_model = compile_model(pytorch_model)

        # Trigger compilation
        print("  Triggering compilation...")
        import torch
        with torch.no_grad():
            _ = pytorch_model(*inputs)
        torch.cuda.synchronize()
        print("  Compilation complete!")

    # Benchmark if requested
    if args.benchmark:
        results = benchmark_compiled_model(
            pytorch_model, inputs,
            warmup=args.warmup, runs=args.runs
        )

        # Save results
        import json
        results_path = args.input.replace('.onnx', '_benchmark.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n  Results saved to: {results_path}")

    print("\nConversion complete!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
