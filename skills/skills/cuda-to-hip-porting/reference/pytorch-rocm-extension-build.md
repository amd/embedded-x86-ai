<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# PyTorch ROCm Extension Build (S139–S146)

Building, packaging and testing a dual-backend PyTorch C++/HIP extension — the
`setup.py`, container and harness layer around a ported kernel.

Complements **S63–S66** (ML inference / MIOpen / PyTorch deployment), which cover
*running* models on ROCm. This file covers *compiling your own kernels* into a
PyTorch extension.

**Validated on two independent ports:**

- **FlashKDA**, on a ROCm toolchain and an AMD target, with editable and
  non-editable installs, and with and without a GPU visible.
- **fp6_llm**, same toolchain, plus the **NVIDIA half actually exercised**:
  the same `setup.py` built and passed its suite on an NVIDIA reference box with
  a CUDA build of torch. A dual-backend `setup.py` whose CUDA branch has never
  been compiled is a claim, not a feature — see S153.

Two gotchas the second port added, both in a tree that already had a working
HIP backend:

- **Hardcoded `-gencode` blocks every other NVIDIA part.** fp6_llm pins
  a single `compute_XX,sm_XX`; SASS built for one compute capability does not load
on another, and torch will **not**
  append an arch of its own because `extra_compile_args` already contains one —
  so `TORCH_CUDA_ARCH_LIST` is silently ineffective. Give the CUDA branch the
  same env-var override the HIP branch gets, defaulting to the original flags.
- **A cold `import` can fail on `libc10.so`.** torch's extension objects carry
  no RPATH to torch's `lib`, so a package whose `__init__.py` imports the
  extension before importing torch dies at import time. One `import torch` at
  the top of `__init__.py` fixes it; a build-time smoke check (`python -c
  "import yourpkg"`, with torch *not* already imported) catches it.

---

## S139: Dual-Backend `setup.py` via `torch.version.hip`

### Detection Patterns

```python
from torch.utils.cpp_extension import CUDAExtension, BuildExtension, CUDA_HOME
ext_modules = [CUDAExtension(name='mylib_C', sources=['csrc/kernel.cu'], ...)]
```

### Solution

`CUDAExtension` is the correct class on **both** backends — torch's build system
routes it to `hipcc` when the installed torch is a ROCm build. Select the source
set and flags at build time:

```python
import torch

IS_ROCM = torch.version.hip is not None

def cuda_extension():
    # NVIDIA-only submodules are fetched here, not at module scope, so a ROCm
    # build never pulls them.
    subprocess.run(["git", "submodule", "update", "--init", "cutlass"])
    return CUDAExtension(
        name='mylib_C',
        sources=['csrc/binding.cpp', 'csrc/smxx/fwd_launch.cu'],
        ...
    )

def hip_extension():
    rocm_home = os.getenv("ROCM_PATH", "/opt/rocm")
    return CUDAExtension(
        name='mylib_C',
        sources=['csrc/binding.cpp', 'csrc/gfx11/fwd_launch.hip'],
        include_dirs=[os.path.join(this_dir, 'csrc'),
                      os.path.join(rocm_home, 'include')],
        ...
    )

ext_modules = [hip_extension() if IS_ROCM else cuda_extension()]
cmdclass = {"build_ext": BuildExtension}
```

**Move submodule fetches inside the NVIDIA branch.** At module scope, a
`git submodule update --init cutlass` runs on every build including ROCm ones,
fetching hundreds of MB that the HIP path never uses.

### Keep the Host Binding Backend-Neutral

Most of a PyTorch binding is already portable: `tensor.is_cuda()`, `at::kCUDA`,
`torch.cuda.*` and the dispatcher all cover HIP tensors unchanged. Isolate the
few genuinely backend-specific types behind aliases in one header:

```cpp
#ifdef USE_ROCM
  #include <hip/hip_runtime.h>
  #include "gfx11/types.h"
  using kda_stream_t = hipStream_t;
  using kda_bf16_t   = flash_kda::bf16_t;
#else
  #include <cuda_runtime.h>
  #include <cutlass/bfloat16.h>
  using kda_stream_t = cudaStream_t;
  using kda_bf16_t   = cutlass::bfloat16_t;
#endif

template <int D, bool HasStateIn /* ... */>
void launch_fwd(kda_bf16_t const* q_ptr, /* ... */, kda_stream_t stream);
```

`USE_ROCM` is defined automatically by torch's ROCm extension build; you do not
need to pass it yourself. One launcher declaration then serves both backends, and
the `.cpp` body needs no `#ifdef` beyond the stream accessor (S142).

Keep any header included by the host layer free of device intrinsics so it stays
host-compilable — FlashKDA splits `gfx11/types.h` (host-safe storage types) from
`gfx11/common.h` (device intrinsics) for exactly this.

---

## S140: HIP Flags Route Through torch's `'nvcc'` Key

### The Gotcha

`extra_compile_args` uses the key `'nvcc'` for device-compiler flags **on both
backends**. On ROCm those flags are passed to `hipcc`. There is no `'hipcc'` key.

```python
    extra_compile_args={
        'cxx': ['-O3', '-Wno-psabi'],
        'nvcc': [   # torch routes HIP flags through the 'nvcc' key
            '-O3',
            '-std=c++17',
            # torch injects these; rocWMMA's hfloat16_t (__half) needs the
            # conversion operators they suppress.
            '-U__HIP_NO_HALF_OPERATORS__',
            '-U__HIP_NO_HALF_CONVERSIONS__',
            '-ffast-math',
            *get_hip_arch_flags(),
            *os.getenv("MYLIB_EXTRA_HIP_FLAGS", "").split(),
        ],
    },
```

### Required Flags

| Flag | Why |
|---|---|
| `-U__HIP_NO_HALF_OPERATORS__` | torch defines these to prevent implicit `__half` arithmetic. rocWMMA's `hfloat16_t` needs the operators; without the undef you get `no viable conversion` / `invalid operands` errors from inside rocWMMA headers. |
| `-U__HIP_NO_HALF_CONVERSIONS__` | same, for the conversion operators |
| `--offload-arch=gfxNNNN` | one per target; see S141 |
| `-std=c++17` | rocWMMA requires it |

**Add an escape hatch.** An env-var passthrough makes one-off experiments a
command line rather than a source edit — this is what makes the compile-out
profiling of S127 practical:

```bash
MYLIB_EXTRA_HIP_FLAGS="-DBLOCK_LEVEL_K2=-1" pip install --no-build-isolation -e .
```

### `-ffast-math` Interaction

Safe for throughput, but it changes which instruction a math library call lowers
to. If you need a specific instruction, name the builtin rather than the library
function — see S135.

### Always `--no-build-isolation`

```bash
pip install -v --no-build-isolation -e .
```

Build isolation creates a fresh environment without your ROCm torch, so
`torch.version.hip` is `None` at `setup.py` time and the build silently selects
the **NVIDIA** branch. Every install command in the project's scripts and docs
should carry this flag.

---

## S141: Arch Detection With a GPU-less Fallback

### The Requirement

Building on a machine with no AMD GPU is a first-class case — CI, container image
bakes, a dev box that is not the test box. `hipcc` with no `--offload-arch`
produces an object with no device code, and the failure appears much later as
`hipErrorNoBinaryForGpu` at launch.

### Solution — Three-Stage Detection

```python
DEFAULT_HIP_ARCH = None   # detect at run time; see detect_gpu_arch()
SUPPORTED_HIP_ARCHS = [...]   # the gfx targets this extension ships for

def detect_hip_arch():
    """Prefer torch's view of the device, fall back to amdgpu-arch."""
    try:
        if torch.cuda.is_available():
            name = torch.cuda.get_device_properties(0).gcnArchName
            return name.split(":")[0]      # strip target features, e.g. ':xnack-'
    except Exception:
        pass
    try:
        out = subprocess.check_output(["amdgpu-arch"], text=True).strip().splitlines()
        if out:
            return out[0].strip()
    except Exception:
        pass
    return None

def get_hip_arch_flags():
    requested = os.getenv("MYLIB_HIP_ARCHS", "auto").lower()
    if requested == "auto":
        arch = detect_hip_arch()
        if arch is None:
            print(f"no AMD GPU visible, defaulting to --offload-arch={DEFAULT_HIP_ARCH}")
            arch = DEFAULT_HIP_ARCH
        archs = [arch]
    elif requested == "all":
        archs = SUPPORTED_HIP_ARCHS
    else:
        archs = [a.strip() for a in requested.split(",") if a.strip()]
    return [f"--offload-arch={a}" for a in archs]
```

**Split `gcnArchName` on `:`.** It returns strings like `the AMD target:xnack-`; passing
that verbatim to `--offload-arch` fails.

Mirror whatever convention the NVIDIA side already uses (`auto` / `all` /
explicit list) so the two backends are operated the same way.

### `PYTORCH_ROCM_ARCH` for `load_inline()`

`torch.utils.cpp_extension.load_inline` — used by reference implementations and
layout probes (S132, S136) — derives `--offload-arch` from the *visible devices*.
With none it emits no arch at all and the build fails. Pin it in the environment
for GPU-less hosts:

```bash
export PYTORCH_ROCM_ARCH=$GPU_ARCH
```

---

## S142: Stream and Type APIs in torch C++ Extensions

### Detection Patterns

```cpp
#include <c10/cuda/CUDAStream.h>
cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
```

### Solution

The stream accessor is one of the few genuinely backend-specific pieces of a
binding. hipify does not reach inside a torch header path, so do it explicitly:

```cpp
// Stream accessor differs between backends; everything else in this file is
// backend-neutral (torch's is_cuda()/kCUDA cover HIP tensors too).
#ifdef USE_ROCM
#include <c10/hip/HIPStream.h>
#define KDA_CURRENT_STREAM() (c10::hip::getCurrentHIPStream().stream())
#else
#include <c10/cuda/CUDAStream.h>
#define KDA_CURRENT_STREAM() (at::cuda::getCurrentCUDAStream().stream())
#endif

    kda_stream_t stream = KDA_CURRENT_STREAM();
```

| CUDA | HIP |
|---|---|
| `c10/cuda/CUDAStream.h` | `c10/hip/HIPStream.h` |
| `at::cuda::getCurrentCUDAStream()` | `c10::hip::getCurrentHIPStream()` |
| `c10::cuda::CUDAGuard` | `c10::hip::HIPGuard` |
| `cudaStream_t` | `hipStream_t` |

**What needs no change:** `tensor.is_cuda()`, `at::kCUDA`, `tensor.device()`,
`TORCH_CHECK(x.is_cuda())`, `torch.cuda.*` on the Python side. torch presents HIP
devices as CUDA devices throughout. Porting these is not just unnecessary — it
breaks the NVIDIA build.

### Check Launch Errors Explicitly

There is no cluster launch or dynamic-shared-memory attribute to fail on, but LDS
over-budget and bad grid dimensions still surface at launch. Read the sticky flag
after each launch so the failure names the kernel rather than appearing as a
wrong answer several kernels later:

```cpp
inline void check_launch(char const* what) {
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "launch of %s failed: %s\n", what, hipGetErrorString(err));
    }
}
```

`hipGetLastError()` does not synchronize, so this is safe in the hot path.

---

## S143: `HIP_VISIBLE_DEVICES` in Test Harnesses

### The Gotcha

torch's HIP build honours **`HIP_VISIBLE_DEVICES`**. `CUDA_VISIBLE_DEVICES` is
consulted only by the NVIDIA build. A pytest-xdist GPU-sharding `conftest.py`
copied from the CUDA side silently puts every worker on device 0.

### Solution

```python
import os
import torch

# torch's HIP build honours HIP_VISIBLE_DEVICES; CUDA_VISIBLE_DEVICES is only
# consulted on the NVIDIA build.
_VISIBLE_DEVICES_ENV = (
    "HIP_VISIBLE_DEVICES" if torch.version.hip is not None else "CUDA_VISIBLE_DEVICES"
)

def pytest_configure(config):
    if os.environ.get("MYLIB_DIST_GPU") != "1":
        return
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker:
        gpu_id = int(worker.replace("gw", "")) % torch.cuda.device_count()
        os.environ[_VISIBLE_DEVICES_ENV] = str(gpu_id)
        torch.cuda.set_device(0)
```

---

## S144: Container Ergonomics for ROCm Dev Loops

The container recipe in the setup checklist gets a build running. These are the
additions that make an *iterative* build-test-profile loop work. Each was a real
failure.

### Pin torch to the Image's ROCm

```dockerfile
FROM rocm/dev-ubuntu-24.04:latest

ARG TORCH_VERSION=2.13.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/rocm

RUN pip install --index-url ${TORCH_INDEX} "torch==${TORCH_VERSION}"
```

The extension links against the ROCm the image ships. A `+rocmx` wheel in a
current ROCm image produces link or runtime symbol errors that read like source bugs.

This is about matching the **torch wheel** to the image's ROCm, not about the
image tag itself — a `:latest` or a `:<version>-complete` base is fine for a
first build,
as the quick start uses. Pin the exact patch tag once you have a working
combination you need to reproduce.

Measured on the AMD target / the ROCm release under test with a matched `torch` built for your installed ROCm: every
artifact resolves against a versioned `/opt/rocm-<ver>/lib/libamdhip64.so.N`, with no SONAME
symlink and no `LD_LIBRARY_PATH` override. S119 covers the same rule from the
prebuilt-wheel-consumer side, where a mismatch is survivable via a symlink; here,
where you compile against ROCm headers, it is not — match the wheel.

### `--tmpfs /tmp:exec` — the Non-Obvious One

```bash
    --tmpfs "/tmp:exec,size=8g"
```

HIP caches compiled code objects under `$TMPDIR`. If the docker storage
filesystem is full those writes fail — and the symptom is a **segfault on the
first `hipMalloc`**, not a disk error. `exec` is required because HIP mmaps the
code objects.

### Make an Editable Install Survive `--rm`

```bash
    -e PYTHONPATH=/workspace
```

An editable install lives in the image's site-packages and is lost when a `--rm`
container exits. But `pip install -e .` leaves the built `*_C*.so` in the repo
root alongside the package directory, and the repo is bind-mounted — putting the
mount on `PYTHONPATH` makes both importable in later runs without rebuilding.

### Persist `$HOME` for Caches

```bash
    -e HOME=/kdahome -v "${MYLIB_HOME}:/kdahome" -e PYTHONPYCACHEPREFIX=/kdahome/pycache
```

Without it, pip downloads and torch's `load_inline()` extension cache are rebuilt
every run — which for a reference implementation that compiles an inline module
at import is a minute on every single test invocation.

### Writable venv Under `--user`

```dockerfile
ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv ${VIRTUAL_ENV}
ENV PATH=${VIRTUAL_ENV}/bin:/opt/rocm/bin:${PATH}
ENV PIP_NO_CACHE_DIR=1
ENV PYTHONDONTWRITEBYTECODE=1
# Make the venv usable by an arbitrary --user uid (editable installs write here).
RUN chmod -R a+rwX ${VIRTUAL_ENV}
```

The checklist's `--user $(id -u):$(id -g)` (correct, keeps root-owned files out of
the bind mount) means `$HOME` and site-packages are not writable by default.

### Device Passthrough Requires the `render` Group, by Numeric GID

`--group-add video` alone is **not** sufficient. On Ubuntu 24.04 `/dev/kfd` and
`/dev/dri/renderD*` are owned by group `render`, so under
`--user $(id -u):$(id -g)` the container user cannot open the device at all:

```bash
    --device=/dev/kfd --device=/dev/dri --ipc=host \
    --group-add "$(getent group video | cut -d: -f3)" \
    --group-add "$(getent group render | cut -d: -f3)"
```

Pass the **numeric** gid, not the name. `--group-add render` resolves inside the
container, and that gid is usually not the host's — measured on the AMD target, the
container's `render` was `109` against a host `993`, so the name form added the
wrong group and access still failed.

The full measurement table, including why `amdgpu-arch` cannot be used to verify
this, is in `reference/docker-setup.md`. Where you cannot add groups at all —
`sudo -u` sanitizes them, and `--group-add` only applies to PID 1 — use `setpriv`
instead (S114).

### Layer Ordering Around the Torch Layer

```dockerfile
# Profiling dependencies. Deliberately a late layer: rocprofv3 needs libdw
# (elfutils) to resolve symbols, and putting this after the pip install means
# adding it does not invalidate the ~20 GB torch layer.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libdw1 libelf1 elfutils \
    && rm -rf /var/lib/apt/lists/*
```

### Moving the Image to an Air-Gapped Lab Box

```bash
docker save "$IMAGE" | gzip -1 > image.tar.gz     # ~25 GB
# on the target:
gunzip -c image.tar.gz | docker load
```

### A Compile-Only Mode

```bash
NO_GPU=1 docker/run.sh bash -c 'pip install --no-build-isolation -e .'
```

Drop the device flags and set `PYTORCH_ROCM_ARCH` (S141) so the build works on a
host with no GPU. Worth having: it makes compile errors reproducible away from
the single shared test machine.

---

## S145: Make Optional Triton / FLA Baselines Soft

### The Problem

Kernel libraries benchmark and cross-check against Triton-based reference
implementations (`flash-linear-attention`, `triton` kernels of their own). Triton
support for a given gfx target is **not guaranteed** — and an import error at
module scope takes down the whole benchmark or test file, including the parts
that only need your kernel.

### Solution — Degrade, Don't Fail

```python
# flash-linear-attention supplies the Triton baselines. It is optional: Triton
# support for the AMD target is not guaranteed, and the numbers are useful on their own.
try:
    from fla.ops.kda import chunk_kda
    HAS_FLA = True
except Exception as _fla_err:
    chunk_kda = None
    HAS_FLA = False
    print(f"NOTE: flash-linear-attention baselines unavailable ({_fla_err}); "
          f"reporting mylib only")
```

```python
@pytest.mark.skipif(not HAS_FLA, reason="flash-linear-attention unavailable")
def test_against_fla(...):
    ...
```

Catch `Exception`, not `ImportError` — a Triton package that imports but fails to
compile for the target raises something else entirely.

Apply the same treatment in install scripts, so a missing optional dependency is
a note rather than a failed `set -e` script:

```bash
pip install "flash-linear-attention>=0.5.0" matplotlib || \
    echo "NOTE: flash-linear-attention not installed; comparison tests will skip"
```

And make it a build-time switch in the image, so a lean variant is available:

```dockerfile
ARG INSTALL_FLA=1
RUN if [ "${INSTALL_FLA}" = "1" ]; then \
        pip install "flash-linear-attention>=0.5.0" || \
        echo "WARNING: install failed; FLA comparison tests will skip"; \
    fi
```

---

## S146: Strip nvcc-Only Flags From a Third-Party `setup.py`

The mirror image of S140. There, *you* route HIP flags through the `'nvcc'` key
on purpose. Here, a project you are porting has already filled that key with
flags only NVIDIA's compiler understands — and on ROCm torch hands them straight
to `hipcc`, which is clang and rejects them.

### Detection Patterns

```
clang++: error: unknown argument: '--threads=8'
clang++: error: unknown argument: '--ftz=true'
clang++: error: unknown argument: '--fmad=true'
clang++: error: unknown argument: '--prec-div=false'
clang++: error: unknown argument: '--prec-sqrt=false'
clang++: error: unknown argument: '--generate-line-info'
```

The build fails before a single line of kernel source is parsed, and pip buries
the cause under a setuptools "editable mode" wall of text. Find the real error:

```bash
pip install -e . --no-build-isolation --no-deps -v 2>&1 | tee build.log
grep -nE "clang\+\+: error: unknown argument|^\s*error:" build.log | head
```

**Do not pipe the build through `tail`.** A `| tail -40` in a build script
discards the compiler diagnostics and leaves only setuptools' generic advice —
which sends you debugging the wrong layer entirely.

### The Flags That Do Not Port

| nvcc flag | hipcc equivalent |
|---|---|
| `--ftz=true` | `-ffp-contract`/`-ffast-math` family; no direct spelling |
| `--fmad=true` | on by default at `-O3`; `-ffp-contract=fast` |
| `--prec-div=false`, `--prec-sqrt=false` | `-ffast-math` (coarser) |
| `--generate-line-info` | `-g` / `-gline-tables-only` |
| `--threads=N` | none — nvcc's internal parallelism; use `MAX_JOBS` |
| `--allow-unsupported-compiler` | none |

Most exist to relax fp precision, which `-ffast-math` covers on the HIP side
(S140) — but do that deliberately, because it changes instruction selection
(S135).

### Solution

Branch the flag list on the backend, the same `torch.version.hip` split as S139:

```python
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# hipcc is clang-based and rejects nvcc-only flags. torch routes HIP device
# flags through the same 'nvcc' key on both backends, so the key stays put and
# only its contents change.
if torch.version.hip is not None:
    extra_cuda_args = {"nvcc": ["-O3"]}
else:
    extra_cuda_args = {"nvcc": [
        "--threads=8", "-O3", "--ftz=true", "--fmad=true",
        "--prec-div=false", "--prec-sqrt=false", "--generate-line-info",
    ]}
```

Keep the NVIDIA list byte-for-byte identical so the change cannot alter the CUDA
build — the same principle as S134's "do not weaken the NVIDIA bar".

### Why This Keeps Happening

A project can carry `.hip` sources, `USE_ROCM` guards and `--offload-arch` and
still fail here, because the flag list is usually written once next to the
`CUDAExtension` constructor and never revisited when HIP support is added later.
Observed in cuRobo `78fd485` (2026-09-10), whose `setup.py` has an otherwise
complete HIP backend and no ROCm guard on these seven flags.

**Getting past this is necessary, not sufficient.** It unblocks the compiler,
which then reports the project's real porting defects — in that same cuRobo
tree, 32-bit warp masks hitting HIP's
`static assertion failed: ... The mask must be a 64-bit integer` (see S133 on why
a 32-bit mask is *correct* on wave32 and the header is the thing to check)
and ambiguous operator overloads on `HIP_vector_type` (S40's helper-math family).
Budget for those separately.

---

## S162: Driving a Torch Extension's Kernels Without Torch

**The situation.** You want a benchmark or unit test for the kernels in a PyTorch
extension. The kernels live in an anonymous namespace inside a `.hip` translation unit, so
the harness must `#include` the whole TU to reach them — which drags in
`<torch/extension.h>`.

**Why that blocks a CPU build.** On ROCm, torch's headers reach rocThrust, which under
`g++` cannot tell it is on ROCm, falls back to its CUDA backend and pulls rocPRIM — which
needs `__builtin_amdgcn_wavefrontsize` and `HIP_vector_type`. Those are device intrinsics
only `hipcc` provides, so a host compiler cannot build the chain at any flag setting.

**The observation that unlocks it.** Check what the *kernels* actually use:

```bash
# per-kernel parameter types
grep -oE '__global__[^(]*\(' *.hip
# where torch really appears: the host wrappers after the device namespace closes
sed -n '/^}  \/\/ namespace$/,$p' foo.hip | grep -c 'torch::\|at::'
```

In `nerfacc` the answer was: **zero torch in any kernel.** Six take raw pointers; four take
`PackedRaySegmentsSpec`, which is a POD of raw pointers whose *constructor* happens to take
torch tensors. All torch usage sat in ~70–200 lines of host wrapper per TU — and a harness
never calls those. **They only have to compile.**

So a stub satisfies the compiler and the real torch is never needed:

- `torch::Tensor` — make this one genuinely functional (owning buffer, `data_ptr<T>()`,
  `numel`, `size`, `defined`, `from_blob`, a real `clone`), because the harness does pass
  buffers through it. On a CPU backend device memory *is* host memory.
- Everything else may return a default: `at::cuda::getCurrentCUDAStream` (must convert to
  the runtime's stream type), `OptionalCUDAGuard`, `PhiloxCudaState`, generators,
  `TORCH_CHECK`, and the `ATen/*`, `c10/*` headers the TU includes.
- RNG headers (`hiprand`/`curand`) if a kernel references them under a branch the harness
  does not take.

Roughly 150 lines. Keep it on a benchmark-only include path, never on the GPU build's.

**Traps.**

- `thrust::complex` must be a **distinct type**, not an alias for `std::complex`:
  `c10::complex` declares conversions for both, and aliasing them makes every such pair a
  redefinition.
- `sizes()` returns `IntArrayRef`, not `std::vector` — host wrappers call `.slice()`/`.vec()`
  on it.
- Shape arguments arrive as `initializer_list`, `std::vector` *and* `IntArrayRef`; template
  the allocators on the shape type.

**On the GPU side you still need real torch**, but only to compile and link — no tensor
plumbing is required to drive the kernels. Build it with `-DUSE_ROCM=1 -DUSE_HIP`;
without them ATen takes the CUDA branch and fails on `cusolver_common.h` /
`hipsolverDnHandle_t`, neither of which exists in a ROCm torch.

**Do not record "needs a libtorch-linked harness" without checking the kernel signatures.**
That was the recorded reason `nerfacc` was considered unbenchmarkable, and it was wrong:
8 of its 10 kernels run on CPU with no torch, no ROCm and no GPU.

---

## Cross-References

| Topic | See |
|---|---|
| Container basics, GPU passthrough, permission errors | `reference/docker-setup.md`, setup checklist |
| Matching the torch wheel to the image's ROCm (consumer side) | S119 |
| Warp masks on wave32 vs what HIP headers assume | S133 |
| `HSA_OVERRIDE_GFX_VERSION` for new GPUs | S66 |
| PyTorch/MIOpen deployment (running models, not building kernels) | S63–S66 |
| rocWMMA fragment layouts, types and `hfloat16_t` | S128–S133 |
| Compile-out switches the flag escape hatch enables | S127 |
| Reference implementations built with `load_inline` | S136 |
| Running the same kernels on CPU once torch is out of the way | S161 |
