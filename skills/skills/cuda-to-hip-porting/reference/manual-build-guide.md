# HIP/ROCm Projects — Docker-based Build System

## Copyright and license statement

Copyright (C) 2026 Advanced Micro Devices, Inc.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License. You may obtain a copy of the License at
[http://www.apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0).

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.

---

Generic Docker-based build system for HIP/ROCm projects. The Makefile generator creates project-specific Makefiles that handle all dependencies, Docker setup, and NFS/setgid filesystem permissions automatically.

---

## Quick Start

```bash
# Build and test (recommended)
make all
```

The `all` target automatically:
- Checks and installs Docker if needed
- Verifies GPU access and user permissions
- Pulls the ROCm Docker image
- Installs all dependencies (ROCm, MIGraphX, ONNX Runtime)
- Builds the project as your user (handles NFS/setgid filesystems)
- Runs all tests

---

## Prerequisites

### Hardware
- An AMD GPU with ROCm support — discrete or integrated, wave32 or wave64.
  Confirm yours is supported and learn its target name with:
  `rocminfo | grep -m1 -oE 'gfx[0-9a-f]+'`
- 8+ GB system RAM
- 4+ GB GPU memory

### Software
- Ubuntu 22.04 or 24.04
- Internet connection (for Docker image pull)

All other dependencies are installed automatically by `make all`.

---

## Make Targets

| Target | Description |
|--------|-------------|
| `make all` | Build and test (default) - runs full setup, build, and tests |
| `make build` | Build only (requires prior setup) |
| `make test` | Run tests only (requires prior build) |
| `make shell` | Interactive Docker shell for debugging |
| `make clean` | Remove build artifacts |
| `make help` | Show help and current configuration |

---

## Configuration

### GPU Architecture

Defaults to the target `rocminfo` reports. Override for a different GPU:

```bash
make all GPU_ARCH=$(detect_gpu_arch)    # or an explicit gfx target
make all GPU_ARCH=$(detect_gpu_arch)     # or pass an explicit gfx target
make all GPU_ARCH=$(detect_gpu_arch)     # or pass an explicit gfx target
```

### GPU Architecture Reference

`GPU_ARCH` takes the target name the driver reports. The build does not need to
know which product that is — only its **wavefront width**, which decides whether
S67 applies as written or whether S133's wave32 carve-out does:

| Target class | Wavefront | Consequence for the port |
|---|---|---|
| Integrated / APU | 32 | `warpSize == 32`; see S133 before applying S67. Shares bandwidth with the CPU (S156) |
| Discrete consumer | 32 | `warpSize == 32`; see S133 before applying S67 |
| Data-center | 64 | `warpSize == 64`; S67 applies as written |

```bash
rocminfo | grep -m1 -oE 'gfx[0-9a-f]+'     # the value to pass as GPU_ARCH
```

---

## What Gets Installed Automatically

### On Host (if missing)
- Docker
- User added to video/render groups

### Inside Docker Container
- current ROCm (included in base image)
- MIGraphX (GPU-accelerated inference)
- cmake, wget, sudo (build tools)
- ONNX Runtime with MIGraphX Execution Provider (if --with-onnx)

---

## Generating a Makefile

If your project doesn't have a Makefile, generate one:

```bash
# From the cuda-to-hip-porting skills directory
./scripts/generate_makefile.sh /path/to/project

# With options
./scripts/generate_makefile.sh /path/to/project --name mylib --with-cmake --with-onnx
```

Options:
- `--name NAME` - Project name (default: directory name)
- `--src-dir DIR` - Source directory (default: hip_src, src, or .)
- `--with-cmake` - Include CMake integration (auto-detected if CMakeLists.txt exists)
- `--with-onnx` - Include ONNX Runtime with MIGraphX support
- `--force` - Overwrite existing Makefile

---

## Makefile Template

Minimal template for projects with ONNX Runtime support:

```makefile
PROJECT_NAME := my_project
PROJECT_DIR := $(shell pwd)
SRC_DIR := hip_src
BUILD_DIR := $(PROJECT_DIR)/$(SRC_DIR)/build

GPU_ARCH ?= $(shell rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
DOCKER_IMAGE ?= rocm/dev-ubuntu-24.04:latest
HOST_UID := $(shell id -u)
HOST_GID := $(shell id -g)
# /dev/kfd and /dev/dri/renderD* are owned by 'render'; 'video' alone is not
# enough. Resolve on the HOST -- the container's render gid usually differs.
HOST_VIDEO_GID := $(shell getent group video | cut -d: -f3)
HOST_RENDER_GID := $(shell getent group render | cut -d: -f3)
DOCKER_WORKDIR := /workspace
DOCKER_SRC := $(DOCKER_WORKDIR)/$(SRC_DIR)
DOCKER_BUILD := $(DOCKER_SRC)/build

DOCKER_RUN := docker run --rm \
    --device=/dev/kfd --device=/dev/dri \
    --group-add $(HOST_VIDEO_GID) --group-add $(HOST_RENDER_GID) \
    -v $(PROJECT_DIR):$(DOCKER_WORKDIR) -w $(DOCKER_WORKDIR)

.PHONY: all build test clean shell help

all:
    @# Check Docker, GPU, user groups...
    @rm -rf $(BUILD_DIR) && mkdir -p $(BUILD_DIR)
    @$(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
        set -e && \
        export PATH=/opt/rocm/bin:$$PATH && \
        export HSA_OVERRIDE_GFX_VERSION=11.5.1 && \
        # Install dependencies, build as user, run tests...'

shell:
    @$(DOCKER_RUN) -it -e HSA_OVERRIDE_GFX_VERSION=11.5.1 $(DOCKER_IMAGE) bash

clean:
    @rm -rf $(BUILD_DIR) 2>/dev/null || true
```

See `generate_makefile.sh` for the complete template with all features.

---

## Environment Variables

These are set automatically by generated Makefiles for the AMD target compatibility:

| Variable | Value | Purpose |
|----------|-------|---------|
| `HSA_OVERRIDE_GFX_VERSION` | `11.5.1` | The AMD target GPU compatibility |
| `MIGRAPHX_DISABLE_MIOPEN_FUSION` | `1` | MIGraphX stability |
| `ORT_MIGRAPHX_FP16_ENABLE` | `0` | Disable FP16 (stability) |
| `ORT_MIGRAPHX_SAVE_COMPILED_MODEL` | `0` | Disable cache writes |
| `ORT_MIGRAPHX_LOAD_COMPILED_MODEL` | `0` | Disable cache reads |
| `ORT_MIGRAPHX_MODEL_CACHE_PATH` | `/tmp/mxr_cache` | Cache location |
| `HOME` | `/tmp` | Writable home for containers |

---

## NFS/Setgid Filesystem Handling

The generated Makefiles handle NFS filesystems with setgid bits:

1. **Build directory created on host** (not inside Docker as root)
2. **Build runs as your user** inside Docker using `sudo -u builduser`
3. **Clean runs on host** (not inside Docker)

This prevents "Permission denied" errors on shared filesystems.

---

## Troubleshooting

### Docker: "toomanyrequests" or rate limit error

Docker Hub limits unauthenticated pulls. Solutions:

```bash
# Option 1: Login to Docker Hub (recommended)
docker login
make all

# Option 2: Wait 6 hours for rate limit reset

# Option 3: Export/import from another machine
# On machine with image:
docker save rocm/dev-ubuntu-24.04:latest | gzip > rocm-image.tar.gz
# On target machine:
gunzip -c rocm-image.tar.gz | docker load
```

### Docker: "permission denied" to docker.sock

```bash
# Add user to docker group
sudo usermod -aG docker $USER

# Apply immediately (or logout/login)
newgrp docker

# If still failing, restart Docker
sudo systemctl restart docker
```

### Docker: "Permission denied /dev/kfd"

```bash
# Add user to video and render groups
sudo usermod -aG video,render $USER

# Logout and login
groups  # Should show: video render
```

### Docker: "device not found" (/dev/kfd)

```bash
# Check if AMD GPU driver is loaded
lsmod | grep amdgpu

# If not, load the driver
sudo modprobe amdgpu
```

### Build: "Permission denied" on build directory

The Makefile creates the build directory on the host before running Docker, and runs the build as your user inside Docker. If you still get permission errors:

```bash
# Clean from host
rm -rf hip_src/build
make all
```

### Build: "gfx* not supported"

```bash
# Check actual GPU architecture inside Docker
docker run --rm --device=/dev/kfd --device=/dev/dri \
    rocm/dev-ubuntu-24.04:latest /opt/rocm/bin/rocminfo | grep gfx

# Use correct architecture
make all GPU_ARCH=YOUR_ARCH
```

### Runtime: Slow first run (10-30 seconds)

Normal - MIGraphX compiles ONNX models on first run. Subsequent runs are fast.
The Makefile disables caching to avoid permission issues in containers.

### Runtime: Segfault on exit after PASSED

Known issue with ONNX Runtime + MIGraphX cleanup. **The actual inference works correctly.** The crash happens after `return 0` in destructors. If you see "PASSED" in the output, the test succeeded.

---

## Build Output

After successful build, binaries are in `<src_dir>/build/`:

```
project/
├── Makefile
├── hip_src/                    # or src/
│   ├── build/
│   │   ├── *_test             # Test executables
│   │   ├── test_*             # Test executables
│   │   └── lib*.a             # Static libraries
│   └── CMakeLists.txt
└── docs/
```

---

## Docker Image Details

The build uses `rocm/dev-ubuntu-24.04:latest` which includes:
- the ROCm release under test (HIP, hipcc, ROCm libraries)
- MIGraphX (GPU-accelerated ONNX inference)
- Development tools (cmake, make, gcc)

ONNX Runtime with MIGraphX EP is installed at runtime from AMD's wheel repository:
`https://repo.radeon.com/rocm/manylinux/rocm-rel-<ver>/`

### Available Docker Image Tags

| Tag | Contents | Use Case |
|-----|----------|----------|
| `7.2.1-complete` | Full ROCm + MIGraphX | ONNX Runtime with GPU (recommended) |
| `7.2.1` | Minimal ROCm | Basic HIP development only |
| `6.3-complete` | current ROCm MIGraphX | Older compatibility |

Check available tags: https://hub.docker.com/r/rocm/dev-ubuntu-24.04/tags
