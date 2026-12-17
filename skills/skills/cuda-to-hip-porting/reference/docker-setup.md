<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Docker Setup

Complete container setup for CUDA to HIP conversion with auto GPU detection.

---

## Images

| Purpose | Image | Size |
|---------|-------|------|
| CUDA compile | `nvidia/cuda:13.2.1-devel-ubuntu22.04` | ~7GB |
| ROCm general | `rocm/rocm-terminal:latest` | ~5GB |
| **current ROCm (newest target support)** | `rocm/dev-ubuntu-24.04:latest` | ~15GB |

---

## Pull Image (with check)

```bash
if ! docker images rocm/dev-ubuntu-24.04:latest -q | grep -q .; then
    echo "Pulling current ROCm image..."
    docker pull rocm/dev-ubuntu-24.04:latest
else
    echo "Image already exists"
fi
```

---

## Permission Management

**CRITICAL**: Always use `--user $(id -u):$(id -g)` in Docker commands that create files.

**Why this matters**:
- Docker containers run as root by default
- Files created in mounted volumes become owned by root
- This causes "Permission denied" errors when accessing files outside Docker
- Using `--user` flag matches container UID/GID to your host user

**When to use**:
- ✅ Always use for commands that create/modify files (hipify, hipcc -o)
- ❌ Optional for read-only operations (arch detection, docker images)

**Example**:
```bash
# WRONG - creates root-owned files
docker run --rm -v $(pwd):/workspace -w /workspace \
    rocm/dev-ubuntu-24.04:latest \
    bash -c 'export PATH=/opt/rocm/bin:$PATH; hipify-perl input.cu' > output.hip

# CORRECT - files owned by you
docker run --rm --user $(id -u):$(id -g) \
    -v $(pwd):/workspace -w /workspace \
    rocm/dev-ubuntu-24.04:latest \
    bash -c 'export PATH=/opt/rocm/bin:$PATH; hipify-perl input.cu' > output.hip
```

### Check the Bind Mount Is Writable Before Building Into It

A container build can fail to write its output even though the directory looks
writable from the host. Network filesystems are commonly exported with
`root_squash`, which maps the container's root to an unprivileged uid, so a
container running as root cannot write to the mount at all.

The symptom points at the wrong layer — the compiler reports a link failure:

```
ld.lld: error: cannot open output file /build/kernel: Permission denied
clang++: error: linker command failed with exit code 1
```

Two independent things decide whether the write succeeds: the container user
(`--user` or root) and the export's squash policy. Establish both before
building rather than inferring them from a link error:

```bash
stat -f -c %T /path/to/output        # nfs, cifs, fuseblk, ext2/ext3, xfs, ...
docker run --rm --user $(id -u):$(id -g) -v /path/to/output:/out \
    <image> touch /out/.probe && echo writable
```

Prefer an output directory the container user can write directly. Which paths
those are is site-specific — a home directory may be networked and a scratch
path local, or the reverse — so probe rather than assume. Where the output must
land on a squashed export, `setpriv` with explicit host gids is the escape hatch
(S114).

Scratch directories have the same problem for a different reason. Toolchains
that compile at run time — `torch.compile`/Inductor, Triton, HIP's code-object
cache — create a temp directory per kernel and delete it. On a network
filesystem a file removed while still open is silly-renamed rather than
unlinked, so the cleanup fails:

```
torch._inductor.exc.InductorError: LoweringException:
OSError: [Errno 39] Directory not empty: '/.../tmpXXXXXXXX'
```

Keep `TMPDIR` (and `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` if set) on
local storage — a container `--tmpfs` works. The error names the compiler and
the operation being lowered, so it reads like a toolchain bug rather than a
mount problem.

### GPU Device Access Needs the `render` Group, by Numeric GID

`--user` and GPU access interact. Once you drop from root, the container user
must be in the group that owns the device nodes — and on Ubuntu 24.04 that is
**`render`**, not `video`:

```
crw-rw---- root video   /dev/dri/card0
crw-rw---- root render  /dev/dri/renderD128
crw-rw---- root render  /dev/kfd          <- the one that matters
```

**One system's measurement** (the AMD target / the ROCm release under test, `--user $(id -u):$(id -g)`
throughout). The gids below are that host's; yours will differ — which is the
point of the third row:

| `--group-add` | groups in container | `/dev/kfd` | `rocminfo` |
|---|---|---|---|
| `video` only | `1000 44` | **Permission denied** | fails |
| `video` + `render` **by name** | `1000 44 109` | **Permission denied** | fails |
| numeric video + render gids | `1000 44 993` | OK | `the AMD target` |

Two separate traps. `video` alone does not grant `/dev/kfd`. And
`--group-add render` **by name resolves inside the container**, where `render`
was gid `109` while the host's was `993` — so the name form silently adds the
wrong group and still fails. Always resolve the gid on the **host**:

```bash
docker run --rm --user $(id -u):$(id -g) \
    --device=/dev/kfd --device=/dev/dri \
    --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
    -v $(pwd):/workspace -w /workspace \
    rocm/dev-ubuntu-24.04:latest your-command
```

If you cannot add groups (or `sudo -u` is sanitizing them), `setpriv` is the
other route — see S114.

### `/opt/rocm/bin` Is Not on `PATH` in the `-complete` Images

The `:latest` image puts `/opt/rocm/bin` on `PATH`; the pinned `-complete`
images do **not**. Measured:

| image tag | `/opt/rocm/bin` on `PATH` | `hipcc` | `hipify-perl` | `rocminfo` |
|---|---|---|---|---|
| `:latest` | yes | ✓ | ✓ | ✓ |
| `:<version>-complete` | **no** | `/usr/bin` ✓ | **not found** | `/usr/bin` ✓ |

`hipcc` and `rocminfo` have `/usr/bin` symlinks, so they work either way.
**`hipify-perl` does not** — it exists only at `/opt/rocm/bin/hipify-perl`.

This fails *silently* in the usual idiom: `hipify-perl in.cu > out.hip` creates
`out.hip` by redirection before the shell discovers the command is missing, so
you get an **empty** `.hip` file and a `command not found` on stderr that is easy
to miss. The next error is `undefined symbol: main` from the linker, which points
nowhere near the real cause.

Export the path in any container command that uses ROCm tooling:

```bash
docker run --rm ... rocm/dev-ubuntu-24.04:latest bash -c '
    export PATH=/opt/rocm/bin:$PATH
    hipify-perl input.cu > output.hip
'
```

(This is the same convention `reference/makefile-template.md` already uses.)

### Arch Detection: `amdgpu-arch` Is Not on `PATH`, and It Lies

Two problems with `amdgpu-arch` inside the ROCm images:

1. **It is not on `PATH`.** In the `rocm/dev-ubuntu-*` images — `:latest` and
   the `:<version>-complete` tags alike — it exists only at
   `/opt/rocm/llvm/bin/amdgpu-arch`;
   a bare `amdgpu-arch` gives `executable file not found in $PATH`.
2. **It reports an arch even when the GPU is unusable.** In the `video`-only row
   above — where `/dev/kfd` could not be opened at all — `amdgpu-arch` still
   printed `the AMD target`. A detection step that passes here gives false confidence,
   and the real failure surfaces much later.

Prefer `rocminfo`, which is on `PATH` (`/usr/bin/rocminfo`) and fails honestly
when the device cannot be opened:

```bash
GPU=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
[ -n "$GPU" ] || { echo "no usable GPU (check --group-add render)" >&2; exit 1; }
```

Where you must use `amdgpu-arch`, call it by full path and treat a bare success
as "a GPU exists", not "a GPU is usable":

```bash
GPU=$(/opt/rocm/llvm/bin/amdgpu-arch 2>/dev/null | head -1)
```

---

## GPU Detection

```bash
# Detect GPU architecture in Docker
docker run --rm --device=/dev/kfd --device=/dev/dri \
    --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
    rocm/dev-ubuntu-24.04:latest \
    bash -c 'rocminfo | grep -m1 -oE "gfx[0-9a-f]+"'
# Returns the target name for the installed GPU, e.g. gfx<nnnn>

# amdgpu-arch is NOT on PATH in these images and reports an arch even when the
# device cannot be opened -- see "Arch Detection" below.
/opt/rocm/llvm/bin/amdgpu-arch
rocm-smi --showproductname
```

---

## Auto-Detect, Compile, Run

```bash
docker run --rm --user $(id -u):$(id -g) \
    --device=/dev/kfd --device=/dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
    -v $(pwd):/workspace -w /workspace \
    rocm/dev-ubuntu-24.04:latest bash -c '
        GPU=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
        if [ -n "$GPU" ]; then
            echo "Detected GPU: $GPU"
            hipcc -I. --offload-arch=$GPU -w -o output output.hip && ./output
        else
            echo "No GPU detected, compile-only mode"
            hipcc -I. -c -w -o output.o output.hip
        fi
    '
```

---

## Smart Recompile (check binary arch)

```bash
docker run --rm --user $(id -u):$(id -g) \
    --device=/dev/kfd --device=/dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
    -v $(pwd):/workspace -w /workspace \
    rocm/dev-ubuntu-24.04:latest bash -c '
        GPU=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
        BIN="output_hip"
        SRC="output.hip"

        if [ -z "$GPU" ]; then
            echo "No GPU, compile-only"
            hipcc -I. -c -w -o output.o "$SRC"
            exit 0
        fi

        # Check if recompile needed
        BIN_ARCH=$(strings "$BIN" 2>/dev/null | grep -oE "gfx[0-9]+" | head -1)
        if [ ! -f "$BIN" ] || [ "$BIN_ARCH" != "$GPU" ]; then
            echo "Compiling for $GPU (was: ${BIN_ARCH:-none})..."
            hipcc -I. --offload-arch=$GPU -w -o "$BIN" "$SRC"
        else
            echo "Binary already matches $GPU"
        fi
        ./"$BIN"
    '
```

---

## Compile Only (No GPU Required)

```bash
docker run --rm --user $(id -u):$(id -g) \
    -v $(pwd):/workspace -w /workspace \
    rocm/dev-ubuntu-24.04:latest \
    hipcc -I. -c -w -o output.o output.hip
```

---

## Multi-Arch Build

```bash
docker run --rm --user $(id -u):$(id -g) \
    -v $(pwd):/workspace -w /workspace \
    rocm/dev-ubuntu-24.04:latest bash -c '
        hipcc -I. \
            --offload-arch=$GPU_ARCH \
            --offload-arch=$GPU_ARCH \
            --offload-arch=$GPU_ARCH \
            -w -o output output.hip
    '
```

---

## Batch Test All Files

```bash
docker run --rm --user $(id -u):$(id -g) \
    --device=/dev/kfd --device=/dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
    -v $(pwd):/workspace -w /workspace \
    rocm/dev-ubuntu-24.04:latest bash -c '
        GPU=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
        [ -z "$GPU" ] && { echo "No GPU"; exit 1; }

        PASS=0; FAIL=0
        for f in *.hip; do
            [ -f "$f" ] || continue
            echo -n "Testing $f... "
            if hipcc -I. --offload-arch=$GPU -w -o /tmp/test "$f" 2>/dev/null; then
                if timeout 30 /tmp/test >/dev/null 2>&1; then
                    echo "PASS"; ((PASS++))
                else
                    echo "RUN_FAIL"; ((FAIL++))
                fi
            else
                echo "COMPILE_FAIL"; ((FAIL++))
            fi
        done
        echo "Results: $PASS passed, $FAIL failed"
    '
```

---

## Interactive Container

```bash
docker run -it --rm --user $(id -u):$(id -g) \
    --device=/dev/kfd \
    --device=/dev/dri \
    --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
    -v $(pwd):/workspace \
    -w /workspace \
    rocm/dev-ubuntu-24.04:latest

# Inside container:
hipcc --version
rocminfo | grep -m1 -oE "gfx[0-9a-f]+"
rocm-smi
```

---

## ROCm Version Compatibility

| GPU | Min ROCm | Notes |
|-----|----------|-------|
| The AMD target | **7.2** | Earlier versions crash at runtime |
| wave32 discrete | a recent ROCm | |
| wave64 data-center | long-supported | |
| wave32 integrated / APU | the newest ROCm — support lands last here | |

---

## current ROCm.x vs 7.x ABI Incompatibility

**CRITICAL:** current ROCm.x has ABI breaks from 6.x. Libraries and pip packages are NOT cross-compatible.

### Symptoms

```bash
# Error when using current ROCm.x packages with 7.x runtime:
ImportError: libhipblas.so.2: cannot open shared object file
# current ROCm.x has libhipblas.so.2, current ROCm.x has libhipblas.so.3

# Or runtime crashes like:
hipErrorNoBinaryForGpu: Unable to find code object for all current devices!
```

### Rules

| Package Source | Works With | Does NOT Work With |
|----------------|------------|-------------------|
| `pip install onnxruntime-rocm` (6.x build) | current ROCm.x | current ROCm.x ❌ |
| current ROCm.x container packages | current ROCm.x | current ROCm.x ❌ |
| Source builds in container | Same ROCm version | Different versions ❌ |

### Best Practices

1. **Always check ROCm version before installing packages:**
   ```bash
   cat /opt/rocm/.info/version
   # Example: 7.2.0-39
   ```

2. **Use version-matched pip repositories:**
   ```bash
   # For current ROCm.x
   pip install onnxruntime-rocm --index-url https://download.pytorch.org/whl/rocm

   # For current ROCm.x
   pip install onnxruntime-rocm --index-url https://download.pytorch.org/whl/rocm
   ```

3. **Rebuild from source when switching ROCm versions:**
   - Delete old build artifacts
   - Re-run cmake with clean cache
   - Full rebuild required

---

## Ubuntu 24.04 Specific Issues

Ubuntu 24.04 introduced PEP 668 which restricts pip installations outside virtual environments.

### Issue 1: PEP 668 pip Installation Restrictions

**Error:**
```
error: externally-managed-environment

× This environment is externally managed
╰─> To install Python packages system-wide, try apt install
    python3-xyz, where xyz is the package you are trying to
    install.
```

**Root Cause:** PEP 668 prevents pip from modifying system Python to avoid conflicts with apt packages.

**Solution A: Use `--break-system-packages` flag (Recommended for containers)**

```bash
pip install --break-system-packages onnxruntime-migraphx numpy torch
```

**Solution B: Set environment variable permanently**

```dockerfile
# In Dockerfile
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Now pip works normally
RUN pip install onnxruntime-migraphx
```

**Solution C: Use virtual environment (not recommended for containers)**

```bash
python3 -m venv /opt/venv
source /opt/venv/bin/activate
pip install onnxruntime-migraphx
```

### Issue 2: Build Directory Permissions in Docker Volumes

**Error:**
```
colcon build
...
Permission denied: cannot create directory '/workspace/build/isaac_ros_ess'
```

**Root Cause:** Docker volume mounts may be read-only or owned by different user.

**Solution: Use `/tmp` for build artifacts**

```bash
# Inside container
colcon build \
  --build-base /tmp/build \
  --install-base /tmp/install

# Source the install space
source /tmp/install/setup.bash

# Run your node
ros2 run isaac_ros_ess ess_node
```

**Permanent fix in Dockerfile:**

```dockerfile
# Set default colcon directories
ENV COLCON_BUILD_BASE=/tmp/build
ENV COLCON_INSTALL_BASE=/tmp/install

# Alias for convenience
RUN echo 'alias colcon="colcon build --build-base /tmp/build --install-base /tmp/install"' >> ~/.bashrc
```

### Issue 3: Missing System Libraries

Ubuntu 24.04 ships with newer library versions that may conflict.

**Common missing dependencies:**

```bash
# HIP development
apt-get install -y hip-dev rocm-dev hipcc

# ROS2 Jazzy dependencies
apt-get install -y \
  ros-jazzy-cv-bridge \
  ros-jazzy-image-transport \
  ros-jazzy-stereo-msgs

# Python development
apt-get install -y python3-dev python3-pip

# Build tools
apt-get install -y cmake ninja-build
```

### Complete Ubuntu 24.04 Dockerfile

```dockerfile
FROM rocm/dev-ubuntu-24.04:latest

# Fix PEP 668
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Fix colcon build directories
ENV COLCON_BUILD_BASE=/tmp/build
ENV COLCON_INSTALL_BASE=/tmp/install

# Install ROS2 Jazzy
RUN apt-get update && apt-get install -y \
  software-properties-common \
  && add-apt-repository universe \
  && apt-get update && apt-get install -y curl \
  && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
     -o /usr/share/keyrings/ros-archive-keyring.gpg \
  && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
     http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
     | tee /etc/apt/sources.list.d/ros2.list > /dev/null \
  && apt-get update && apt-get install -y \
     ros-jazzy-ros-base \
     ros-jazzy-cv-bridge \
     ros-jazzy-image-transport \
  && rm -rf /var/lib/apt/lists/*

# Install Python packages (PEP 668 no longer blocks)
RUN pip install \
  onnxruntime-migraphx \
  torch --index-url https://download.pytorch.org/whl/rocm \
  numpy opencv-python

# Set up ROCm environment
ENV ROCM_PATH=/opt/rocm
ENV HIP_PATH=/opt/rocm/hip
ENV LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH
ENV PATH=/opt/rocm/bin:$PATH

# Convenience aliases
RUN echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc && \
    echo 'source /tmp/install/setup.bash 2>/dev/null || true' >> ~/.bashrc

WORKDIR /workspace
CMD ["/bin/bash"]
```

### Docker Compose for Ubuntu 24.04

```yaml
version: '3'
services:
  dev:
    image: rocm/dev-ubuntu-24.04:latest
    devices:
      - /dev/kfd
      - /dev/dri
    group_add:
      - video
    environment:
      - PIP_BREAK_SYSTEM_PACKAGES=1
      - COLCON_BUILD_BASE=/tmp/build
      - COLCON_INSTALL_BASE=/tmp/install
      - HSA_OVERRIDE_GFX_VERSION=<major.minor.step>  # only if your target needs it
      - GPU_TARGETS=${GPU_ARCH}
    volumes:
      - .:/workspace
    working_dir: /workspace
    user: "${UID}:${GID}"  # Set from host: UID=$(id -u) GID=$(id -g) docker compose up
```

---

## hipcc Directory Structure Fix

**Problem:** hipcc in some containers expects files in `/opt/rocm/hip/` but the ROCm installation uses versioned paths like `/opt/rocm-<ver>/`.

### Symptoms

```bash
hipcc: error: cannot find HIP runtime headers
hipcc: error: cannot open '/opt/rocm/hip/include/hip/hip_runtime.h'
```

### Fix with Symlinks

```bash
# Create expected directory structure
mkdir -p /opt/rocm/hip/share/hip

# Link include and lib directories
ln -sf /opt/rocm-<ver>/include /opt/rocm/hip/include
ln -sf /opt/rocm-<ver>/lib /opt/rocm/hip/lib

# For share directory (contains cmake configs)
ln -sf /opt/rocm-<ver>/share/hip/* /opt/rocm/hip/share/hip/
```

### Alternative: Set Environment Variables

```bash
export HIP_PATH=/opt/rocm-<ver>
export ROCM_PATH=/opt/rocm-<ver>
export HIP_CLANG_PATH=/opt/rocm-<ver>/llvm/bin
```

### Dockerfile Pattern

```dockerfile
FROM rocm/dev-ubuntu-24.04:latest

# Fix hipcc path expectations
RUN mkdir -p /opt/rocm/hip/share/hip && \
    ln -sf /opt/rocm-<ver>/include /opt/rocm/hip/include && \
    ln -sf /opt/rocm-<ver>/lib /opt/rocm/hip/lib && \
    ln -sf /opt/rocm-<ver>/share/hip/* /opt/rocm/hip/share/hip/
```

---

## Common Issues

| Issue | Fix |
|-------|-----|
| `nvcc: not found` | Use `-devel-` tag, not `-runtime-` |
| `hipcc: not found` | Use `bash -lc` not `bash -c` |
| Permission denied | Output to `/tmp` or use `--user $(id -u):$(id -g)` |
| arch detection empty | No GPU access — check `--group-add render` (numeric gid) before assuming compile-only mode |
| The AMD target runtime crash | Upgrade to the current ROCm release |
| `rocm-terminal` UID issues | Runs as UID 1000, may differ from host |
