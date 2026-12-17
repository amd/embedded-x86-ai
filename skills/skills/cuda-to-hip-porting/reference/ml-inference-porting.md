<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# ML Inference Framework Porting (S46)

Porting machine learning inference frameworks from CUDA to ROCm, focusing on ONNX Runtime and MIGraphX.

---

## ONNX Runtime: ROCm EP to MIGraphX EP

### Background

- **ROCm EP (Execution Provider)**: Deprecated in ONNX Runtime 1.18+
- **MIGraphX EP**: Recommended replacement for AMD GPU inference
- **CPU EP**: Always available as fallback

### Installation

```bash
# current ROCm.x (check your version first)
cat /opt/rocm/.info/version

# Install from ROCm-matched repository
pip install onnxruntime-migraphx \
    --index-url https://repo.radeon.com/rocm/manylinux/rocm-rel-<ver>/

# Or build from source for custom ROCm versions
git clone https://github.com/microsoft/onnxruntime.git
cd onnxruntime
./build.sh --config Release --use_migraphx --migraphx_home /opt/rocm
```

### Session Setup

```python
import onnxruntime as ort

# BEFORE - CUDA or deprecated ROCm EP
session = ort.InferenceSession(
    "model.onnx",
    providers=['CUDAExecutionProvider']  # NVIDIA
    # or ['ROCMExecutionProvider']        # Deprecated AMD
)

# AFTER - MIGraphX EP (recommended for AMD)
session = ort.InferenceSession(
    "model.onnx",
    providers=[
        ('MIGraphXExecutionProvider', {
            'device_id': 0,
            'fp16_enable': True,           # Halves the weight traffic
            'int8_enable': False,          # INT8 quantization (if model supports)
        }),
        'CPUExecutionProvider'             # Fallback for unsupported ops
    ]
)

# Check which provider is active
print(session.get_providers())  # Should show MIGraphXExecutionProvider
```

---

## Performance Tuning

### Warmup Strategy

**Critical:** First inference includes graph compilation (10-60 seconds). Run warmup before latency-sensitive operations.

```python
import numpy as np

# Create session
session = ort.InferenceSession("model.onnx", providers=['MIGraphXExecutionProvider', 'CPUExecutionProvider'])

# Get input shape from model
input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape
# Handle dynamic dims (replace None/-1 with typical values)
input_shape = [1 if d is None or d < 0 else d for d in input_shape]

# Warmup run (triggers MIGraphX compilation)
dummy_input = np.random.randn(*input_shape).astype(np.float32)
_ = session.run(None, {input_name: dummy_input})

print("Warmup complete - ready for inference")
```

### FP16 for Higher Throughput

```python
# Enable FP16 mixed precision
session = ort.InferenceSession(
    "model.onnx",
    providers=[
        ('MIGraphXExecutionProvider', {
            'fp16_enable': True,
        }),
        'CPUExecutionProvider'
    ]
)
```

**Notes:**
- FP16 requires GPU with native FP16 support (all recent AMD GPUs)
- May cause minor accuracy differences (~0.1%)
- Check model outputs after enabling

### Session Reuse

**Do:** Reuse sessions across inferences
**Don't:** Create new sessions per inference (triggers recompilation)

```python
# GOOD - create once, reuse
class InferenceEngine:
    def __init__(self, model_path):
        self.session = ort.InferenceSession(
            model_path,
            providers=['MIGraphXExecutionProvider', 'CPUExecutionProvider']
        )
        self._warmup()

    def _warmup(self):
        # Run one inference to compile graph
        dummy = self._create_dummy_input()
        self.session.run(None, dummy)

    def infer(self, input_data):
        return self.session.run(None, input_data)

# Create once at startup
engine = InferenceEngine("model.onnx")

# Reuse for all inferences
for data in batch:
    result = engine.infer(data)
```

---

## CRITICAL: MIGraphX Version Performance Fix

**Problem:** MIGraphX 2.15 (apt package) has severe performance degradation on models with gather operations.

**Impact:** a stereo-depth model ran **several times slower** on the packaged
MIGraphX than on one built from source — enough to look like a porting failure
when it is a stale dependency.

**Solution:** build MIGraphX from source if the packaged version predates the
gather fix.

### Check this before attributing a gather-heavy model's latency

| MIGraphX build | Source | Inference | Verdict |
|---|---|---|---|
| packaged | `apt install migraphx` | | |
| from source | build from `develop` | | |

**Root cause:** an inefficient gather kernel implementation in older releases.

**Fixed upstream** by the "mixed length gather merge" change — check whether
your packaged version predates it before investigating anything else.

### Build MIGraphX from Source

**Requirements:**
- current ROCm
- CMake 3.15+
- Python 3.8+

**Full build commands:**

```bash
# 1. Clone MIGraphX
git clone https://github.com/ROCm/AMDMIGraphX.git
cd AMDMIGraphX
git checkout c76451b06f9853a7c4e4cf4dd1d6200e2491aba4

# 2. Install prerequisites
pip3 install --ignore-installed --break-system-packages -r ./tools/requirements-py.txt
./tools/install_prereqs.sh || true  # May fail on some deps, ignore

# 3. Apply patches for current ROCm the AMD target

# Patch 1: Remove unavailable rocm_add_version_resource calls
grep -rl "rocm_add_version_resource" src/ | \
  xargs sed -i '/rocm_add_version_resource/s/^/#/'

# Patch 2: Fix pooling kernel stride assertion for the AMD target
sed -i 's/max_stride_iterations(n, stride) < 256/max_stride_iterations(n, stride) <= 256/g' \
  src/targets/gpu/kernels/include/migraphx/kernels/index.hpp

# 4. Build
mkdir build && cd build
CXX=/opt/rocm/llvm/bin/clang++ cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX=/opt/rocm \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_EXE_LINKER_FLAGS="-L/opt/rocm/lib" \
  -DCMAKE_SHARED_LINKER_FLAGS="-L/opt/rocm/lib" \
  -DGPU_TARGETS=$GPU_ARCH  # Add your GPU arch

make -j$(nproc)
sudo make install

# 5. Verify installation
python3 -c "import migraphx; print(migraphx.__version__)"
```

### Environment Setup

**Required environment variables:**

```bash
# MIGraphX model cache (REQUIRED - prevents crashes)
mkdir -p /tmp/mxr_cache && chmod 777 /tmp/mxr_cache
export ORT_MIGRAPHX_MODEL_CACHE_PATH=/tmp/mxr_cache

# Library paths
export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH
```

### Graph Compilation Timing

**First inference includes graph compilation:**

| Precision | Compilation time | Subsequent inference |
|-----------|------------------|----------------------|
| FP32 | tens of seconds | fast, once cached |
| FP16 | longer — more kernels to tune | fast, once cached |

**Caching behavior:**
- Compiled graphs cached in `$ORT_MIGRAPHX_MODEL_CACHE_PATH`
- Persistent across sessions
- Key includes: model hash, input shapes, GPU architecture

**Warmup pattern for production:**

```python
import onnxruntime as ort
import time

# Set cache directory
import os
os.environ['ORT_MIGRAPHX_MODEL_CACHE_PATH'] = '/tmp/mxr_cache'

session = ort.InferenceSession(
    "model.onnx",
    providers=['MIGraphXExecutionProvider']
)

print("Starting warmup (expect ~50-167s for first run)...")
start = time.time()

# Warmup inference (triggers graph compilation)
dummy_input = create_dummy_input()
_ = session.run(None, dummy_input)

compilation_time = time.time() - start
print(f"Warmup complete: {compilation_time:.1f}s")

# Subsequent inferences are fast
for i in range(10):
    start = time.time()
    _ = session.run(None, dummy_input)
    print(f"Inference {i+1}: {(time.time() - start)*1000:.2f}ms")
```

---

## MIGraphX Limitations

### Graph Complexity Limits

**Problem:** Models with >4000 operators may fall back to CPU.

| Model Size | MIGraphX Behavior | Workaround |
|------------|-------------------|------------|
| <1000 ops | Full GPU execution | None needed |
| 1000-4000 ops | Usually GPU | Monitor perf |
| >4000 ops | May fall back to CPU | Split model or simplify |

**Detection:**

```python
# Check for CPU fallback
providers = session.get_providers()
if 'CPUExecutionProvider' in providers and 'MIGraphXExecutionProvider' not in providers:
    print("WARNING: Model fell back to CPU - may be too complex")

# Or check MIGraphX logs
import os
os.environ['MIGRAPHX_TRACE_COMPILE'] = '1'
# Then examine output during session creation
```

### Unsupported Operators

Some ONNX operators lack MIGraphX kernels:

| Operator | Status | Workaround |
|----------|--------|------------|
| `NonMaxSuppression` | Partial | CPU fallback |
| `TopK` (large K) | Limited | Reduce K or CPU |
| `Einsum` (complex) | Partial | Expand to matmul |
| `DynamicQuantizeLinear` | No | Use static quant |

**Check operator support:**

```bash
# List MIGraphX supported ops
migraphx-driver perf --onnx model.onnx --list-ops
```

---

## Provider Selection Guide

### Decision Tree

```
Is model <4000 operators?
├── Yes → Use MIGraphXExecutionProvider
│   ├── Need FP16? → Enable fp16_enable
│   └── Need INT8? → Enable int8_enable (requires quantized model)
└── No → Consider:
    ├── Split model into sub-graphs
    ├── Use CPUExecutionProvider for complex sections
    └── Simplify model (ONNX optimizer)
```

### Configuration Template

```python
def get_optimal_providers(model_complexity, needs_speed=True):
    """Select providers based on model and requirements."""

    providers = []

    if model_complexity < 4000:  # ops count
        migraphx_options = {
            'device_id': 0,
            'fp16_enable': needs_speed,
        }
        providers.append(('MIGraphXExecutionProvider', migraphx_options))

    # Always include CPU fallback
    providers.append('CPUExecutionProvider')

    return providers

# Usage
providers = get_optimal_providers(model_complexity=2500, needs_speed=True)
session = ort.InferenceSession("model.onnx", providers=providers)
```

---

## Debugging

### Enable Verbose Logging

```python
import onnxruntime as ort

# Set logging level
ort.set_default_logger_severity(0)  # 0=Verbose, 1=Info, 2=Warning, 3=Error

# Or via environment
import os
os.environ['ORT_LOG_LEVEL'] = 'VERBOSE'
```

### Profile Inference

```python
# Enable profiling
options = ort.SessionOptions()
options.enable_profiling = True

session = ort.InferenceSession(
    "model.onnx",
    sess_options=options,
    providers=['MIGraphXExecutionProvider', 'CPUExecutionProvider']
)

# Run inference
result = session.run(None, input_data)

# Get profiling data
profile_file = session.end_profiling()
print(f"Profile saved to: {profile_file}")
```

### Common Error Messages

| Error | Cause | Fix |
|-------|-------|-----|
| `MIGraphX provider not found` | Not installed | `pip install onnxruntime-migraphx` |
| `hipErrorNoBinaryForGpu` | ROCm version mismatch | Rebuild for your ROCm version |
| `Graph compilation failed` | Unsupported op | Check ops with `--list-ops` |
| `Out of memory` | Model too large | Enable FP16, reduce batch |

---

## PyTorch to ONNX for MIGraphX

### Export Best Practices

```python
import torch

model = MyModel()
model.eval()

# Dummy input matching expected inference shape
dummy_input = torch.randn(1, 3, 224, 224)

# Export with MIGraphX-friendly settings
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    opset_version=17,              # Use latest supported opset
    do_constant_folding=True,      # Optimize constants
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={                 # If batch size varies
        'input': {0: 'batch'},
        'output': {0: 'batch'}
    }
)
```

### Optimize ONNX for MIGraphX

```python
import onnx
from onnxruntime.transformers import optimizer

# Load model
model = onnx.load("model.onnx")

# Optimize for inference
optimized = optimizer.optimize_model(
    "model.onnx",
    model_type='bert',  # or 'gpt2', 'vit', etc.
    opt_level=2
)
optimized.save_model_to_file("model_optimized.onnx")
```

---

## MIGraphX Hardcoded Limits (Source Code Analysis)

**Critical:** These limits are hardcoded in ONNX Runtime source, NOT configurable.

### Unsupported Nodes Limit: 10 nodes maximum

From `onnxruntime/core/providers/migraphx/migraphx_execution_provider.cc`:

```cpp
if (unsupported_nodes.size() > 10) {
    return result;  // Rejects ENTIRE graph
}
```

**Impact:** If MIGraphX finds >10 unsupported nodes, it rejects the entire graph without attempting compilation.

### Tensor Size Limit: 300 elements

```cpp
return (std::accumulate(dims.begin(), dims.end(), 1ULL,
        std::multiplies<std::size_t>{}) > 300);
```

**Impact:** Operations (Gemm, MatMul, Conv, LRN, AveragePool, MaxPool) with tensors >300 elements fall back to CPU.

### Model Complexity Examples

| Model | Nodes | Result |
|-------|------:|--------|
| Bi3D FeatNet | 38 | runs on GPU |
| Bi3D SegNet | 27 | runs on GPU |
| CREStereo small | 4,647 | **CPU fallback** |
| FoundationStereo | 10,000+ | **CPU fallback** |

**Pattern:** models with a few dozen nodes compile to the GPU; models with
thousands fall back to the CPU, which is orders of magnitude slower. **Check
which happened before timing anything** — a CPU fallback reads as a catastrophic
GPU result.

### Why Graphs Get Rejected

```
# Bi3D logs (works):
[MIGraphX EP] Model Compile: Begin
[MIGraphX EP] Model Compile: Complete (13.38s)
All nodes placed on [MIGraphXExecutionProvider]. Number of nodes: 1

# CREStereo logs (fails):
[No compile messages]
All nodes placed on [CPUExecutionProvider]. Number of nodes: 4730
```

**Smoking gun:** MIGraphX never even attempts compilation for complex graphs.

### Workarounds

1. **Use simpler models** - Bi3D works, CREStereo doesn't
2. **Model simplification** - Fewer refinement iterations, simpler backbones
3. **Graph splitting** - Manual subgraph division (complex, may not help)
4. **Wait for improvements** - AMD Issue #4164 acknowledges compilation issues
5. **Custom HIP kernels** - Bypass ONNX Runtime entirely

---

## Quick Reference

| Task | Command/Code |
|------|--------------|
| Install | `pip install onnxruntime-migraphx` |
| Create session | `ort.InferenceSession(model, providers=['MIGraphXExecutionProvider', 'CPUExecutionProvider'])` |
| Enable FP16 | `'fp16_enable': True` in provider options |
| Check providers | `session.get_providers()` |
| Warmup | Run one inference before timing |
| Profile | `options.enable_profiling = True` |
| Debug | `ort.set_default_logger_severity(0)` |

---

## S63: ONNX to PyTorch Conversion with torch.compile

**Discovered:** ESS stereo-depth porting (2026-07-23) | **Updated:** 2026-07-29

Convert ONNX models to native PyTorch for cross-platform ROCm/CUDA execution using `onnx2torch` + `torch.compile`.

### When to Use

- Models with TensorRT custom plugins that can't run on MIGraphX
- Need native PyTorch for torch.compile optimization
- Apples-to-apples benchmarking across AMD/NVIDIA

### Detection

```bash
find . -name "*.onnx" -o -name "*.engine"
grep -r "InferenceSession\|TrtModel" . --include="*.py"
```

### Installing onnx2torch on ROCm

`pip install onnx2torch` is wrong on a ROCm box. onnx2torch depends on `torch`
and `torchvision`, and pip resolves both from PyPI — the **CUDA** builds. Two
things go wrong:

- pip pulls a second torch plus the whole `nvidia-*` stack (`nvidia-cublas`,
  `nvidia-cudnn`, `triton`, `cuda-toolkit`), gigabytes that will never be used
  and may exhaust the image's writable layer.
- the PyPI `torchvision` is compiled against CUDA torch, so its ops never
  register: `RuntimeError: operator torchvision::nms does not exist`, raised at
  `import onnx2torch`.

Install torchvision from the ROCm index matching your torch, and keep pip from
re-resolving torch:

```bash
# match the index to torch.version.hip (e.g. X.Y -> .../whl/rocmX.Y)
pip install --no-deps --index-url https://download.pytorch.org/whl/rocm torchvision
pip install onnx onnxscript onnx_ir
pip install --no-deps onnx2torch
```

The ROCm index's newest `torchvision` may be built against a newer torch than
your image ships, and pip will say so:

```
torchvision X.Y.Z+rocm requires torch>=A.B.C, but you have <your torch>
```

That warning is not fatal — the ops still registered and both conversion and
`torch.compile` worked — but pin `torchvision==<version matching your torch>`
from the same index if you want the resolver quiet, and re-run the verify step
below either way rather than trusting the install log.

`onnxscript` and `onnx_ir` are needed by `torch.onnx.export` on torch 2.13+;
without them the export path fails with `ModuleNotFoundError` inside
`torch/onnx/_internal/exporter`, which reads like a torch bug rather than a
missing optional dependency.

Verify the result before converting anything:

```bash
python3 -c "import torch, torchvision, onnx2torch; \
  print(torch.__version__, torchvision.__version__, torch.version.hip)"
# expect both to carry a matching +rocmX.Y local version suffix
```

### Keep Inductor's Temp and Cache Off a Network Filesystem

`torch.compile` fails during lowering if `TMPDIR` points at NFS:

```
torch._inductor.exc.InductorError: LoweringException:
OSError: [Errno 39] Directory not empty: '/.../tmpXXXXXXXX'
```

Inductor builds each kernel in a temp directory and removes it; on NFS a file
deleted while still open is silly-renamed to `.nfsXXXX`, so the directory is
not empty and `rmtree` raises `ENOTEMPTY`. The error names Inductor and the op
being lowered, so it reads like a compiler bug.

Point `TMPDIR` (and the torch/triton caches) at local storage. The same applies
to `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` if you set them.

### Solution (with TorchDynamo Patches)

Three monkeypatches required for torch.compile compatibility with onnx2torch.
**Authoritative implementation:** `scripts/onnx-to-pytorch-converter.py::patch_onnx2torch_for_dynamo()`

```python
import os
os.environ["MIOPEN_FIND_MODE"] = "1"       # Set BEFORE importing torch
os.environ["MIOPEN_FIND_ENFORCE"] = "4"

import torch
import torch._inductor.config as inductor_config
from onnx2torch import convert

from onnx_to_pytorch_converter import patch_onnx2torch_for_dynamo
patch_onnx2torch_for_dynamo()  # Must be called BEFORE convert()

# Convert, run one eager pass to cache shapes, then compile
model = convert("model.onnx").eval().cuda().half()
with torch.no_grad():
    _ = model(left, right)  # caches static shapes in patches
inductor_config.freezing = True
compiled_model = torch.compile(model, mode="max-autotune-no-cudagraphs", fullgraph=True)
```

### Benchmarking the result

| Model | AMD target | NVIDIA baseline | ratio |
|-------|------------|-----------------|-------|
| *(your model, full resolution)* | | | |
| *(your model, reduced resolution)* | | | |

See `cuda-hip-benchmarking` for how to make these defensible — in particular
B4 (prove the GPU actually ran it) before trusting any row.

### Matching the torch build to ROCm

```bash
# install the torch build matching your installed ROCm;
# a very new target may need a nightly rather than a stable wheel
pip install "torch" \
    --index-url https://download.pytorch.org/whl/rocm<ver>
pip install onnx onnx2torch
```

### Caveats

- Apply patches BEFORE `convert()`, run one eager pass before `torch.compile()`
- A ROCm release that predates support for your target can crash at run time —
  use a build that lists it
- See `reference/fused-custom-op-decomposition.md` for the full decomposition workflow

**Effort:** 30 min–2 hours | **Script:** `scripts/onnx-to-pytorch-converter.py`

---

## S64: MIOpen Autotuning Configuration

**Discovered:** ESS stereo-depth benchmarking (2026-07-28)

Configure MIOpen kernel autotuning for optimal convolution performance on AMD GPUs.

### Environment Variables (set BEFORE `import torch`)

```bash
export MIOPEN_FIND_MODE=1           # Enable kernel search
export MIOPEN_FIND_ENFORCE=3        # 1=cache only, 3=search, 4=search+persist
export MIOPEN_USER_DB_PATH=/tmp/miopen_cache
```

```python
import os
os.environ['MIOPEN_FIND_MODE'] = '1'
os.environ['MIOPEN_FIND_ENFORCE'] = '3'
import torch  # now uses MIOpen tuning
```

### Docker

```bash
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
  -e HSA_OVERRIDE_GFX_VERSION=11.5.1 \
  -e MIOPEN_FIND_MODE=1 \
  -e MIOPEN_FIND_ENFORCE=3 \
  -e MIOPEN_USER_DB_PATH=/tmp/miopen_cache \
  rocm/dev-ubuntu-24.04:latest
```

### MIOPEN_FIND_ENFORCE Values

| Value | Behavior | Use Case |
|-------|----------|----------|
| 1 | Cache only | Production (fast startup) |
| 3 | Search for best kernel | First-time tuning |
| 4 | Search + update database | Persist tuning results |

### Caveats

- First run is slow (autotuning overhead); subsequent runs use cache
- Cache is GPU-arch specific: a cache built for one target is not valid for another
- Host-mounted cache directories may have permission errors — use internal paths

**Effort:** 15–30 min

---

## S65: PyTorch Benchmarking Protocol

**Discovered:** ESS stereo-depth benchmarking (2026-07-28)

Standard protocol: warmup → timed runs with `torch.cuda.synchronize()` → p50/mean/FPS statistics.

### Implementation

```python
import time, torch

def benchmark(model, inputs, warmup=10, runs=100):
    model.eval()
    for _ in range(warmup):
        with torch.no_grad():
            _ = model(*inputs)
        torch.cuda.synchronize()

    times = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(*inputs)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    times.sort()
    return {
        'p50_ms': times[len(times)//2],
        'mean_ms': sum(times)/len(times),
        'fps': 1000 / (sum(times)/len(times))
    }
```

### torch.compile Modes

| Mode | Description | Warmup Time |
|------|-------------|-------------|
| `default` | Standard optimization | Fast |
| `reduce-overhead` | Reduce framework overhead | Medium |
| `max-autotune` | Full kernel tuning + CUDAGraphs | Slow (minutes) |
| `max-autotune-no-cudagraphs` | Full tuning without graphs | Slow |

**Effort:** 15–30 min | **Script:** `scripts/benchmark-template.py`

---

## S66: HSA_OVERRIDE_GFX_VERSION for Targets the Runtime Does Not Yet Know

**Discovered:** the AMD target support (2026-07-23) | **Updated:** 2026-07-29

Override GPU version for ROCm when running on GPUs newer than the ROCm stable release.

### When to Use

- current ROCm stable doesn't have native the AMD target support
- Seeing `HSA_STATUS_ERROR_INVALID_ISA` errors or segfaults on the AMD target

### Solution Options

**Option A: ROCm Nightly (Recommended for PyTorch)**
```bash
pip install "torch" \
    --index-url https://download.pytorch.org/whl/rocm<ver>
```
Installs `rocm-sdk-device-the AMD target` — native support, no override needed.

**Option B: HSA Override (Legacy/Docker)**
```bash
export HSA_OVERRIDE_GFX_VERSION=11.5.1
```

### Version Mapping

| GPU | Architecture | Override Value | Alternative |
|-----|--------------|----------------|-------------|
| The AMD target | The AMD target | 11.5.1 | ROCm nightly device packages |
| Discrete wave32 | natively supported | Not needed | N/A |
| Data-center wave64 | natively supported | Not needed | N/A |

### Caveats

- ROCm stable 7.2 with override may crash on some workloads — prefer nightly
- PyTorch ROCm wheel index: `https://download.pytorch.org/whl/rocm<ver>`

**Effort:** 5 min

---

## PyTorch ROCm Deployment

### Installation

**For current ROCm with the AMD target:**

```bash
# Install PyTorch with ROCm backend
pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/rocm

# Verify installation
python3 -c "import torch; print(torch.cuda.is_available())"  # Should print: True
python3 -c "import torch; print(torch.version.hip)"  # Should print: 7.2.x
```

**For current ROCm:**

```bash
pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/rocm
```

### Model Loading Pattern

**IMPORTANT:** PyTorch ROCm uses `"cuda"` as the device string, NOT `"rocm"` or `"hip"`.

```python
import torch

# Device selection (use "cuda" for ROCm)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load model
model = YourModel()
model.load_state_dict(torch.load("checkpoint.pth", map_location=device))
model = model.to(device)
model.eval()

# Inference
with torch.no_grad():
    input_tensor = torch.randn(1, 3, 224, 224).to(device)
    output = model(input_tensor)
```

### torch.compile for Optimization

**Use `torch.compile()` for faster inference** (PyTorch 2.x+):

```python
import torch

model = YourModel().to("cuda")
model.eval()

# Compile model (optimizes graph and kernels)
compiled_model = torch.compile(
    model,
    mode="max-autotune-no-cudagraphs",  # Best for ROCm
    fullgraph=True  # Capture entire model in one graph
)

# First inference triggers compilation (~30-60s)
print("Compiling model...")
with torch.no_grad():
    _ = compiled_model(dummy_input)
print("Compilation complete")

# Subsequent inferences are faster
for data in dataloader:
    output = compiled_model(data)  # Optimized execution
```

**Compilation modes:**

| Mode | Optimization Level | Compile Time | Runtime Speed |
|------|-------------------|--------------|---------------|
| `"default"` | Moderate | Fast | Good |
| `"reduce-overhead"` | Kernel fusion | Medium | Better |
| `"max-autotune"` | Full optimization + CUDA graphs | Slow | Best |
| `"max-autotune-no-cudagraphs"` | Full optimization, no graphs | Medium | Best for ROCm ✅ |

**Why `max-autotune-no-cudagraphs`?**
- CUDA graphs not fully stable on ROCm
- Still gets kernel fusion and optimization
- No graph capture constraints

### Performance Expectations

**Model architecture matters:**

| Architecture | Example | Order of magnitude | Real-time on an embedded GPU? |
|--------------|---------|--------------------|------------|
| CNN (small) | ResNet18 | single-digit ms | ✅ Yes |
| CNN (large) | ResNet50 | tens of ms | ✅ Yes |
| Transformer (small) | ViT-Base | low hundreds of ms | ⚠️ Borderline |
| Transformer (large) | FoundationStereo | **seconds** | ❌ No |

The jump from the third row to the fourth is three orders of magnitude, and it
is a property of the model, not of the port. Establish which band your model is
in **before** treating its latency as a porting problem.

### Environment Variables

```bash
# For the AMD target - only if using ROCm stable 7.2
export HSA_OVERRIDE_GFX_VERSION=11.5.1

# For all GPUs - limit visible devices (optional)
export ROCR_VISIBLE_DEVICES=0  # Use GPU 0 only

# For profiling (optional)
export PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:512
```

### Common Issues

**Issue: `torch.cuda.is_available()` returns `False`**

```bash
# Check ROCm installation
rocminfo | grep gfx

# Verify PyTorch sees GPU
python3 -c "import torch; print(torch.cuda.device_count())"

# If 0, check:
# 1. Did you install rocm-enabled PyTorch? (not CPU-only)
# 2. Is HSA_OVERRIDE_GFX_VERSION set? (only needed for an unrecognised target)
# 3. Are /dev/kfd and /dev/dri accessible?
```

**Issue: Model runs but very slow**

```python
# Check if model is actually on GPU
print(next(model.parameters()).device)  # Should be: cuda:0

# Check if input tensors are on GPU
print(input_tensor.device)  # Should be: cuda:0

# If "cpu", move to GPU:
input_tensor = input_tensor.to("cuda")
```

**Issue: Out of memory**

```python
# Reduce batch size
batch_size = 1  # Start small

# Enable gradient checkpointing (for training)
model.gradient_checkpointing_enable()

# Clear cache between inferences
torch.cuda.empty_cache()
```

### PyTorch vs ONNX Runtime Decision

| Use PyTorch ROCm When | Use ONNX Runtime + MIGraphX When |
|-----------------------|----------------------------------|
| Model is already PyTorch | Model is ONNX or TensorRT |
| Need training capability | Inference-only |
| Transformer-based | CNN-based |
| Frequent model updates | Stable production model |
| Research/experimentation | Embedded deployment |

On a CNN stereo model the ONNX Runtime + MIGraphX path measured faster than
the PyTorch path on the same hardware. Measure both on yours — the gap is
model-dependent.

**Recommendation:** For production inference of CNN models, use ONNX Runtime + MIGraphX. For transformer models or rapid iteration, use PyTorch ROCm.

---

## Source Attribution

MIGraphX source-build instructions and PyTorch ROCm patterns derived from:
- `isaac_ros_ess` — BUILD_AND_RUN notes
- `foundation_stereo` — README

Seeded from real stereo-depth model conversions.
