<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Decomposing Vendor-Proprietary Fused ONNX Operators (S47)

## Overview

Some ONNX models ship with **fused custom operators** that only one vendor's
inference runtime can execute, because the kernel behind the operator lives in a
closed plugin library rather than in the model. The model file is portable; the
operator set is not.

This pattern replaces each such operator with its **standard ONNX equivalent**,
so the model runs on AMD MIGraphX, PyTorch (via onnx2torch), ONNX Runtime and
OpenVINO.

Stereo-depth, detection and segmentation models are the common cases: a vendor
toolchain fuses a Concat/Conv/activation chain, or an Einsum/Softmax cost-volume
computation, into one named plugin op.

---

## Problem

```
Vendor model (.onnx) ─► TensorRT + vendor_plugins.so ─► NVIDIA Only
                              ╳ MIGraphX (AMD)
                              ╳ PyTorch (onnx2torch)
                              ╳ ONNX Runtime
                              ╳ OpenVINO

Error: "Unknown operator: FusedXxxYyy"
```

Every non-vendor runtime fails at **parse** time, before any kernel runs, with
an unknown-operator error naming the fused op.

---

## Step 1 — Inventory the custom operators

Walk the graph and list every node whose `op_type` is not in the standard ONNX
operator set. Record the count of each, because a single op type often appears
several times with different channel configurations.

```bash
python scripts/decompose_custom_ops.py --list model.onnx
```

| # | Plugin op | Instances | What it does |
|---|---|---|---|
| 1 | *(fused concat + convolution)* | | multi-scale feature fusion |
| 2 | *(fused einsum + softmax)* | | correlation / cost-volume computation |
| 3 | *(fused concat + conv + activation)* | | feature refinement |

---

## Step 2 — Map each to standard ONNX

A fused op is a subgraph someone collapsed. Expand it back. The node count goes
up slightly; nothing else about the model changes.

| Fused plugin | Standard ONNX equivalent | Ops |
|---|---|---|
| Fused concat + double convolution | `Concat` → `Conv` → `Conv` | 3 |
| Fused einsum + softmax | `Einsum` → `Transpose` → `Softmax` | 3 |
| Fused concat + conv + activation | `Concat` → `Conv` → `Relu` | 3 |

### Decomposition details

**Fused concat + double convolution**
```
Concat(x1..xN, axis=1) → Conv(3×3, pad=1) → Conv(1×1)
```

**Fused einsum + softmax**
```
Einsum("bchw,bchd->bhwd") → Transpose([0,3,1,2]) → Softmax(axis=1)
```
- Computes the correlation cost volume.
- The transpose restores NCHW ordering — `[B,H,W,D]` → `[B,D,H,W]`. **Getting
  this wrong produces a model that runs and is silently wrong**, so check it
  against the original on real input, not on random tensors.

**Fused concat + conv + activation**
```
Concat(x1, x2, axis=1) → Conv(3×3, pad=1) → Relu
```

> **Read the weights out of the original model, do not re-initialise them.** The
> plugin node carries its convolution weights as attributes or initialisers;
> the decomposition has to move them across unchanged.

---

## Quick Start — MIGraphX

```bash
# 1. Decompose custom operators
python scripts/decompose_custom_ops.py model.onnx model_decomposed.onnx

# 2. Simplify with fixed shapes (required for MIGraphX)
python -c "
from onnxsim import simplify
import onnx
model = onnx.load('model_decomposed.onnx')
model_simp, _ = simplify(model, overwrite_input_shapes={
    'input_left':  [1, 3, H, W],
    'input_right': [1, 3, H, W]
})
onnx.save(model_simp, 'model_simplified.onnx')
"

# 3. Test on MIGraphX
python -c "
import migraphx
model = migraphx.parse_onnx('model_simplified.onnx')
model.compile(migraphx.get_target('gpu'))
print('Success!')
"
```

---

## Quick Start — PyTorch (onnx2torch + torch.compile)

### Step 1: Install dependencies

**AMD — install the torch build matching your installed ROCm:**
```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm<ver>
pip install onnx onnx2torch
```

**NVIDIA (CUDA):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu<ver>
pip install onnx onnx2torch
```

### Step 2: Apply TorchDynamo patches

Required for torch.compile compatibility with onnx2torch.

**Authoritative implementation:** `scripts/onnx-to-pytorch-converter.py::patch_onnx2torch_for_dynamo()`

The patches make OnnxReshape, OnnxResize, and OnnxGather TorchDynamo-traceable by caching
static shapes on first forward pass (converting data-dependent ops to static ops).

```python
# Option A: Import from converter script
from onnx_to_pytorch_converter import patch_onnx2torch_for_dynamo
patch_onnx2torch_for_dynamo()

# Option B: Use the converter script directly
python scripts/onnx-to-pytorch-converter.py model.onnx --compile --benchmark
```

### Step 3: Convert and compile

```python
import os
os.environ["MIOPEN_FIND_MODE"] = "1"       # Enable MIOpen autotuning
os.environ["MIOPEN_FIND_ENFORCE"] = "4"    # Exhaustive search

import torch
import torch._inductor.config as inductor_config
from onnx2torch import convert

# Apply patches BEFORE conversion
patch_onnx2torch_for_dynamo()

# Convert ONNX to PyTorch
model = convert("model_decomposed_simplified.onnx").eval().cuda().half()

# Run one eager pass to cache shapes
left  = torch.randn(1, 3, H, W, device="cuda", dtype=torch.float16)
right = torch.randn(1, 3, H, W, device="cuda", dtype=torch.float16)
with torch.no_grad():
    _ = model(left, right)

# Compile with torch.compile
inductor_config.freezing = True
compiled_model = torch.compile(model, mode="max-autotune-no-cudagraphs", fullgraph=True)

# Trigger compilation
with torch.no_grad():
    _ = compiled_model(left, right)
```

### Step 4: Benchmark

```python
import time

# Warmup
for _ in range(10):
    with torch.no_grad():
        _ = compiled_model(left, right)
    torch.cuda.synchronize()

# Measure
times = []
for _ in range(100):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = compiled_model(left, right)
    torch.cuda.synchronize()
    times.append((time.perf_counter() - t0) * 1000)

print(f"Latency: {sum(times)/len(times):.2f} ms")
print(f"FPS: {1000 / (sum(times)/len(times)):.1f}")
```

See `cuda-hip-benchmarking` for how to make these numbers defensible, and
`cuda-hip-gap-analysis` before attributing any difference to a platform.

---

## What the conversion should and should not change

| Metric | Expectation after decomposition |
|---|---|
| Custom operators | **0** — this is the pass/fail check |
| Total nodes | slightly higher — each fused op becomes 3 or more |
| Model size | **unchanged** — the weights moved, they did not grow |
| Parameter count | **unchanged** |
| Vendor-runtime compatible | still yes |
| MIGraphX / PyTorch / ORT compatible | **now yes** |

**A size or parameter-count change means weights were dropped or
re-initialised.** Treat it as a failed conversion, not a rounding difference.

### Verify numerically, not just structurally

A decomposed model that parses is not yet a correct model. Run the original
through the vendor runtime and the decomposed one through the new runtime on the
**same real input**, and compare outputs with a tolerance you set by measurement
— see S153–S155 and `cuda-hip-unit-testing` UT1.

---

## Key requirements on AMD

1. **Match the torch build to the installed ROCm.** `torch.version.hip` must
   agree with the runtime you have; a mismatch fails at load or at first kernel.
   Very new targets may need a nightly build rather than a stable wheel —
   check before assuming the stable wheel covers yours.

2. **Enable MIOpen autotuning** — and set it **before importing torch**, or it
   has no effect (S64):
   ```python
   os.environ["MIOPEN_FIND_MODE"] = "1"
   os.environ["MIOPEN_FIND_ENFORCE"] = "4"
   ```

3. **Apply the TorchDynamo patches** for onnx2torch compatibility.

---

## Troubleshooting

| Error | Solution |
|---|---|
| `Unknown operator: FusedXxx` | Run `scripts/decompose_custom_ops.py` |
| `Shape inference failed` | Simplify with fixed input shapes |
| `Einsum not supported` | Raise the opset (Einsum needs 12+; 17 is a safe target) |
| `data-dependent expression` | Apply the TorchDynamo patches |
| Segmentation fault on the AMD target | Toolchain too old for the target — use a newer ROCm build |
| `KeyError: 'onnx::Conv_NNN'` | Use the simplified ONNX model, not the raw export |
| Output differs from the original | Check the `Transpose` axis order in the einsum decomposition first |

---

## References

- [ONNX Operators](https://onnx.ai/onnx/operators/)
- [PyTorch ROCm wheels](https://pytorch.org/get-started/locally/)
- [MIGraphX documentation](https://rocm.docs.amd.com/projects/AMDMIGraphX/en/latest/)
