<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Advanced Build Patterns for CUDA-to-HIP Porting

Specialized build patterns (S117-S120) extending core patterns (S102-S116) in `makefile-template.md`.

---

## S117: Docker Daemon Autostart

Ensure Docker daemon is running before builds.

```makefile
docker-check: ## Ensure Docker daemon is running
    @if ! docker info >/dev/null 2>&1; then \
        echo "Starting Docker daemon..."; \
        sudo systemctl start docker 2>/dev/null || \
        sudo service docker start 2>/dev/null || \
        { echo "ERROR: Cannot start Docker. Run: sudo systemctl start docker"; exit 1; }; \
        sleep 2; \
    fi

build: docker-check pull ## Build (auto-starts Docker)
    ...
```

---

## S118: ONNX Runtime ROCm Setup

Pattern for setting up ONNX Runtime with ROCm/MIGraphX EP.

### The Version Mismatch Problem

pip wheels provide runtime library but NOT C++ headers. Headers must be downloaded separately, and versions may not match exactly.

```makefile
build:
    $(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
        # Install pip wheel (provides runtime)
        pip3 install onnxruntime-migraphx -f $(ROCM_WHEEL_URL) -q --break-system-packages && \
        \
        # Get installed version
        ONNX_VER=$$(python3 -c "import onnxruntime; print(onnxruntime.__version__)") && \
        ONNX_LIB=$$(python3 -c "import onnxruntime, os; print(os.path.dirname(onnxruntime.__file__))")/capi/libonnxruntime.so.* && \
        \
        # Download headers (may need different version if exact not available)
        ONNX_HEADER_VER="1.22.0" && \
        wget -q "https://github.com/microsoft/onnxruntime/releases/download/v$$ONNX_HEADER_VER/onnxruntime-linux-x64-$$ONNX_HEADER_VER.tgz" && \
        tar xzf onnxruntime-linux-x64-$$ONNX_HEADER_VER.tgz && \
        ONNX_INCLUDE="/tmp/onnxruntime-linux-x64-$$ONNX_HEADER_VER/include" && \
        \
        # Create required symlinks
        ONNX_DIR=$$(dirname $$ONNX_LIB) && \
        ln -sf libonnxruntime.so.1.22.2 $$ONNX_DIR/libonnxruntime.so.1 && \
        ln -sf libonnxruntime.so.1 $$ONNX_DIR/libonnxruntime.so && \
        \
        # CMake configuration
        cmake .. -DONNXRUNTIME_INCLUDE_DIRS=$$ONNX_INCLUDE -DONNXRUNTIME_LIBRARIES=$$ONNX_LIB'
```

### Version Compatibility Table

| pip wheel version | Header version | Notes |
|-------------------|----------------|-------|
| 1.22.2 | 1.22.0 | Headers compatible |
| 1.21.x | 1.21.1 | Use matching headers |
| 1.20.x | 1.20.1 | Use matching headers |

---

## S119: PyTorch ROCm + Warp Build (with Persistent Storage)

Pattern for cuRobo or similar libraries requiring PyTorch ROCm and NVIDIA Warp.

> **Upstream status, checked 2026-09-21 against cuRobo `78fd485`.** The Warp half
> of this pattern still works as written. cuRobo itself no longer has a usable
> kernel backend on ROCm: the default path requires `cuda-core[cu12]`, which is
> CUDA-only, and the `CUROBO_USE_PYBIND=1` fallback fails because `setup.py`
> passes nvcc-only flags to `hipcc` (S146) — and once those are fixed, cuRobo's
> in-tree HIP backend has further defects (32-bit warp masks against a header
> that demands 64-bit, ambiguous `HIP_vector_type` operator overloads). Without a
> backend, `curobo` imports and its pure-Python/torch tests pass, but every test
> that needs a kernel raises `RuntimeError: No curobo kernel backend available!`
> Treat the cuRobo specifics here as a record of a working configuration at the
> time, not as a recipe that reproduces today.

**Critical**: Warp takes 45-60 minutes to build. Save it to persistent storage to avoid rebuilding on every container restart.

### Anti-pattern (rebuilds every time)

```makefile
# BAD: Warp built to /tmp inside container - lost when container exits!
build:
    $(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
        git clone ... /tmp/warp && \
        cd /tmp/warp && python3 build_lib.py ...'
```

### Correct Pattern (persistent storage)

```makefile
# Project directory mounted as /workspace
DOCKER_RUN := docker run --rm \
    --device=/dev/kfd --device=/dev/dri \
    --group-add $(HOST_VIDEO_GID) --group-add $(HOST_RENDER_GID) \
    -v /tmp/curobo:/workspace -w /workspace

build-warp: ## Build Warp once to persistent storage (~60 min)
    $(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
        pip3 install numpy wheel -q --break-system-packages && \
        \
        # Build Warp INSIDE the mounted volume (persistent!)
        if [ ! -d "/workspace/warp_build/warp/bin/warp.so" ]; then \
            git clone --depth 1 --branch amd-integration \
                https://github.com/ROCm/warp.git /workspace/warp_build && \
            cd /workspace/warp_build && \
            python3 build_lib.py --rocm-path=/opt/rocm --hip-arch=$(GPU_ARCH); \
        else \
            echo "Warp already built - skipping"; \
        fi'

build: build-warp ## Build cuRobo (uses pre-built Warp)
    $(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
        pip3 install torch --index-url https://download.pytorch.org/whl/rocm -q --break-system-packages && \
        pip3 install numpy setuptools setuptools_scm -q --break-system-packages && \
        \
        # Install pre-built Warp from persistent storage
        pip3 install -e /workspace/warp_build --no-deps --no-build-isolation --break-system-packages && \
        \
        # Build cuRobo
        cd /workspace && \
        export SETUPTOOLS_SCM_PRETEND_VERSION=0.7.8 && \
        pip3 install -e . --no-build-isolation --no-deps --break-system-packages'
```

### Match the Wheel to the Image — Then No Library Path Fix Is Needed

**Prefer a torch wheel built for the image's ROCm.** A `+rocmx` wheel in a
current ROCm.x image links against `libamdhip64.so.6`, which the image does not ship,
and the resulting loader failure is what the symlink below papers over. Matching
the wheel removes the problem rather than hiding it:

```bash
# current ROCm image -> current ROCm wheel
pip3 install torch --index-url https://download.pytorch.org/whl/rocm
```

**Measured on the AMD target, the ROCm release under test image, a torch build matching your installed ROCm** —
with no symlink and no `LD_LIBRARY_PATH` override, everything resolves:

```
warp.so  ->  libamdhip64.so.N => /opt/rocm-<ver>/lib/libamdhip64.so.N
torch    ->  libamdhip64.so   => <site-packages>/torch/lib/libamdhip64.so
```

No unresolved libraries; `torch.cuda.is_available()` is `True` and GPU compute
runs. `ldd` on every built artifact is the check — see S144 for the same rule
stated from the kernel-compilation side.

### Fallback: When You Are Pinned to a Mismatched Wheel

If a dependency forces an older wheel and you cannot match it, the SONAME
symlink and library path are the escape hatch:

```bash
export LD_LIBRARY_PATH=/opt/rocm/lib:/usr/local/lib/python3.12/dist-packages/torch/lib:$LD_LIBRARY_PATH
ln -sf /opt/rocm/lib/libamdhip64.so.7 /opt/rocm/lib/libamdhip64.so.6
```

This asserts the two ROCm releases are ABI-compatible for the symbols the wheel
uses. That held for a prebuilt-wheel consumer like cuRobo, which does not compile
against ROCm headers. **Do not** carry it into a project that compiles its own
kernels — there the headers and libraries participate in the build and the
version skew is real, not cosmetic (S144).

### Build Times

| Component | Time | Notes |
|-----------|------|-------|
| PyTorch install | 2-3 min | Pre-built wheel |
| Warp build | 45-60 min | reduce.cu is slowest; **build once, reuse** |
| cuRobo build | 5-10 min | After Warp ready |

---

## S120: Exclude Upstream Broken Files

Exclude known upstream-broken files from builds.

### Pattern

```makefile
build:
    $(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
        # Exclude files with known upstream issues:
        # - cast_image_rgb_test.cpp: stale, uses old 5-arg API not in current version
        # - homography_decomp.cpp: declaration mismatch in upstream headers
        rm -f libs/cuda_modules/test/cast_image_rgb_test.cpp && \
        rm -f libs/epipolar/homography_decomp.cpp && \
        \
        # Build remaining files
        hipcc -std=c++17 --offload-arch=$(GPU_ARCH) -w \
            libs/cuda_modules/*.cpp \
            libs/epipolar/*.cpp \
            -o test_binary'
```

### Documentation Pattern

Always document why files are excluded in the Makefile:

```makefile
# Exclude files with known upstream issues:
# - cast_image_rgb_test.cpp: stale test file, not in upstream CMake SOURCES,
#   references old 5-arg cast() API that no longer exists
# - homography_decomp.cpp: pre-existing declaration mismatch
#   (ROTATIONAL_THRESHOLD / decomposeHomography absent from header);
#   fails on nvcc too, not a HIP porting issue
```

### Alternative: find with Exclusions

```bash
find libs -name "*.cpp" \
    ! -name "cast_image_rgb_test.cpp" \
    ! -name "homography_decomp.cpp" | \
    xargs hipcc -std=c++17 --offload-arch=$GPU_ARCH -c
```

---

## Summary: Pattern Selection Guide

| Situation | Pattern |
|-----------|---------|
| Docker GPU access / NFS / setpriv | S114 (in makefile-template.md) |
| Serial test execution | S115 (in makefile-template.md) |
| Custom Docker images | S116 (in makefile-template.md) |
| Docker not running | S117: docker-check target |
| ONNX Runtime needed | S118: Version mismatch handling |
| PyTorch/Warp needed | S119: Build order matters |
| Upstream code broken | S120: Document and exclude |
