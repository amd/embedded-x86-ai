# Makefile Template for HIP/ROCm Projects (Docker-based)

This document provides a reusable Docker-based Makefile template for HIP/ROCm projects.

## Quick Start

```bash
# Build and test (default)
make

# See all targets
make help

# Build only
make build

# Interactive shell
make shell
```

---

## Basic Makefile Template

```makefile
##########################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
###########################################################################

SHELL := /bin/bash
.DEFAULT_GOAL := all

# =============================================================================
# Configuration
# =============================================================================

PROJECT_NAME := my_hip_project
PROJECT_DIR := $(shell pwd)
SRC_DIR := hip_src
BUILD_DIR := $(PROJECT_DIR)/$(SRC_DIR)/build

# GPU Architecture (override: make GPU_ARCH=$(detect_gpu_arch))
GPU_ARCH ?= $(shell rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")

# Docker configuration
DOCKER_IMAGE ?= rocm/dev-ubuntu-24.04:latest
HOST_UID := $(shell id -u)
DOCKER_WORKDIR := /workspace
DOCKER_BUILD := $(DOCKER_WORKDIR)/$(SRC_DIR)/build

# Get host GIDs for video and render groups (CRITICAL for GPU access inside Docker)
# The container's video/render group IDs often don't match host GIDs
HOST_VIDEO_GID := $(shell stat -c '%g' /dev/dri/card0 2>/dev/null || echo 44)
HOST_RENDER_GID := $(shell stat -c '%g' /dev/kfd 2>/dev/null || echo 109)

DOCKER_RUN := docker run --rm \
	--device=/dev/kfd --device=/dev/dri \
	--group-add $(HOST_VIDEO_GID) --group-add $(HOST_RENDER_GID) \
	--security-opt seccomp=unconfined \
	-v $(PROJECT_DIR):$(DOCKER_WORKDIR) -w $(DOCKER_WORKDIR)

# =============================================================================
# Targets
# =============================================================================

.PHONY: all build test shell pull check_deps clean help

all: check_deps pull ## Build and test (default)
	@echo ""
	@echo -e "\033[95m**************************************************\033[0m"
	@echo -e "\033[95m* Building and Testing in Docker...              *\033[0m"
	@echo -e "\033[95m**************************************************\033[0m"
	@rm -rf $(BUILD_DIR) 2>/dev/null || true
	@mkdir -p $(BUILD_DIR)
	@$(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
		set -e && \
		export PATH=/opt/rocm/bin:$$PATH && \
		export HSA_OVERRIDE_GFX_VERSION=11.5.1 && \
		export HOME=/tmp && \
		apt-get update -qq && apt-get install -y -qq cmake sudo > /dev/null 2>&1 && \
		useradd -u $(HOST_UID) -o -M -d /tmp builduser 2>/dev/null || true && \
		setpriv --reuid=$(HOST_UID) --regid=$(HOST_UID) --groups=$(HOST_VIDEO_GID),$(HOST_RENDER_GID) \
			bash -c "cd $(DOCKER_BUILD) && \
				cmake .. -DGPU_TARGETS=$(GPU_ARCH) && \
				make -j\$$(nproc)" && \
		cd $(DOCKER_BUILD) && \
		for test in ./*_test ./test_*; do \
			if [ -x "$$test" ]; then \
				echo -e "\033[36m* Running: $$test\033[0m" && \
				setpriv --reuid=$(HOST_UID) --regid=$(HOST_UID) --groups=$(HOST_VIDEO_GID),$(HOST_RENDER_GID) $$test; \
			fi; \
		done'
	@echo ""
	@echo -e "\033[92m**************************************************\033[0m"
	@echo -e "\033[92m* Build complete! All tests passed!              *\033[0m"
	@echo -e "\033[92m**************************************************\033[0m"

build: check_deps pull ## Build only (no tests)
	@echo -e "\033[95m* Building in Docker...\033[0m"
	@rm -rf $(BUILD_DIR) 2>/dev/null || true
	@mkdir -p $(BUILD_DIR)
	@$(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
		set -e && \
		export PATH=/opt/rocm/bin:$$PATH && \
		apt-get update -qq && apt-get install -y -qq cmake sudo > /dev/null 2>&1 && \
		useradd -u $(HOST_UID) -o -M -d /tmp builduser 2>/dev/null || true && \
		setpriv --reuid=$(HOST_UID) --regid=$(HOST_UID) --groups=$(HOST_VIDEO_GID),$(HOST_RENDER_GID) \
			bash -c "cd $(DOCKER_BUILD) && \
				cmake .. -DGPU_TARGETS=$(GPU_ARCH) && \
				make -j\$$(nproc)"'
	@echo -e "\033[92m* Build complete!\033[0m"

test: pull ## Run tests only (requires prior build)
	@echo -e "\033[95m* Running tests in Docker...\033[0m"
	@$(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
		export PATH=/opt/rocm/bin:$$PATH && \
		export HSA_OVERRIDE_GFX_VERSION=11.5.1 && \
		export HOME=/tmp && \
		cd $(DOCKER_BUILD) && \
		for test in ./*_test ./test_*; do \
			if [ -x "$$test" ]; then \
				echo -e "\033[36m* Running: $$test\033[0m" && \
				$$test; \
			fi; \
		done'

shell: pull ## Interactive Docker shell for debugging
	@echo -e "\033[95m* Opening Docker shell...\033[0m"
	@$(DOCKER_RUN) -it \
		-e HSA_OVERRIDE_GFX_VERSION=11.5.1 \
		-e HOME=/tmp \
		$(DOCKER_IMAGE) bash

pull: ## Pull Docker image if not present
	@if [ -z "$$(docker images -q $(DOCKER_IMAGE) 2>/dev/null)" ]; then \
		echo -e "\033[95m* Pulling $(DOCKER_IMAGE)...\033[0m"; \
		docker pull $(DOCKER_IMAGE); \
	fi

check_deps: ## Check system dependencies
	@echo -e "\033[95m* Checking dependencies...\033[0m"
	@command -v docker >/dev/null 2>&1 || { \
		echo -e "\033[93m* Installing Docker...\033[0m"; \
		sudo apt-get update -qq && sudo apt-get install -y docker.io && \
		sudo usermod -aG docker $$USER && \
		echo -e "\033[93m* Docker installed. Please logout/login and run again.\033[0m"; \
		exit 1; \
	}
	@docker info >/dev/null 2>&1 || { \
		echo -e "\033[91m* ERROR: Docker not accessible.\033[0m"; \
		exit 1; \
	}
	@echo -e "\033[92m* Docker: OK\033[0m"
	@if [ ! -e /dev/kfd ]; then \
		echo -e "\033[91m* ERROR: /dev/kfd not found.\033[0m"; \
		exit 1; \
	fi
	@echo -e "\033[92m* GPU device: OK\033[0m"

clean: ## Clean build artifacts
	@echo -e "\033[95m* Cleaning...\033[0m"
	@rm -rf $(BUILD_DIR) 2>/dev/null || true
	@echo -e "\033[92m* Clean complete.\033[0m"

help: ## Show this help message
	@echo ""
	@echo -e "\033[36mDESCRIPTION:\033[0m Makefile for building $(PROJECT_NAME) with HIP/ROCm."
	@echo ""
	@echo -e "\033[36mUSAGE:\033[0m make [target] [GPU_ARCH=gfxXXXX]"
	@echo ""
	@echo -e "\033[36mGPU OPTIONS:\033[0m"
	@echo -e "  Detected: \033[93m$(GPU_ARCH)\033[0m"
	@echo -e "  Override with GPU_ARCH=<target>; list yours with:"
	@echo -e "    rocminfo | grep -oE 'gfx[0-9a-f]+' | sort -u"
	@echo ""
	@echo -e "\033[36mTARGETS:\033[0m"
	@grep -E '^[a-zA-Z0-9_-]+:.*## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*## "}; {printf "  \033[93m%-20s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo -e "\033[36mCONFIGURATION:\033[0m"
	@echo -e "  \033[93mProject\033[0m      $(PROJECT_NAME)"
	@echo -e "  \033[93mGPU Arch\033[0m     $(GPU_ARCH)"
	@echo -e "  \033[93mDocker\033[0m       $(DOCKER_IMAGE)"
	@echo ""
```

---

## Extended Template with ONNX Runtime

For projects needing ONNX Runtime with MIGraphX EP:

```makefile
# Add to Configuration section:
ROCM_WHEEL_URL := https://repo.radeon.com/rocm/manylinux/rocm-rel-$(ROCM_VERSION)/

# Replace the all target Docker command:
all: check_deps pull
	@$(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
		set -e && \
		export PATH=/opt/rocm/bin:$$PATH && \
		export HSA_OVERRIDE_GFX_VERSION=11.5.1 && \
		export MIGRAPHX_DISABLE_MIOPEN_FUSION=1 && \
		export ORT_MIGRAPHX_FP16_ENABLE=0 && \
		export ORT_MIGRAPHX_SAVE_COMPILED_MODEL=0 && \
		export ORT_MIGRAPHX_LOAD_COMPILED_MODEL=0 && \
		export HOME=/tmp && \
		\
		ROCM_VER=$$(cat /opt/rocm/.info/version 2>/dev/null | cut -d. -f1,2 || echo "6.3") && \
		apt-get update -qq && apt-get install -y -qq cmake wget sudo > /dev/null 2>&1 && \
		pip3 install onnxruntime-migraphx -f "$(ROCM_WHEEL_URL)" -q --break-system-packages && \
		\
		ONNX_VER=$$(python3 -c "import onnxruntime; print(onnxruntime.__version__)") && \
		ONNX_PIP_DIR=$$(python3 -c "import onnxruntime, os; print(os.path.dirname(onnxruntime.__file__))") && \
		ONNX_LIB=$$(ls $$ONNX_PIP_DIR/capi/libonnxruntime.so.* 2>/dev/null | head -1) && \
		cd /tmp && wget -q "https://github.com/microsoft/onnxruntime/releases/download/v$$ONNX_VER/onnxruntime-linux-x64-$$ONNX_VER.tgz" && \
		tar xzf onnxruntime-linux-x64-$$ONNX_VER.tgz && \
		ONNX_INCLUDE="/tmp/onnxruntime-linux-x64-$$ONNX_VER/include" && \
		\
		useradd -u $(HOST_UID) -o -M -d /tmp builduser 2>/dev/null || true && \
		sudo -u builduser env PATH="$$PATH" \
			bash -c "cd $(DOCKER_BUILD) && \
				cmake .. -DGPU_TARGETS=$(GPU_ARCH) \
					-DONNXRUNTIME_INCLUDE_DIRS=$$ONNX_INCLUDE \
					-DONNXRUNTIME_LIBRARIES=$$ONNX_LIB && \
				make -j\$$(nproc)"'
```

---

## Usage Examples

```bash
# Build and test (default)
make

# Build for specific GPU
make GPU_ARCH=$(detect_gpu_arch)

# Build only
make build

# Run tests only
make test

# Interactive shell
make shell

# Clean and rebuild
make clean && make

# Show configuration
make help
```

---

## Key Features

### Docker-based Builds
- Uses `rocm/dev-ubuntu-24.04:latest` image
- No local ROCm installation required
- MIGraphX pre-installed

### NFS/Setgid Filesystem Handling
- Build directory created on host (not inside Docker)
- Build runs as your user inside Docker
- Prevents "Permission denied" errors

### Colored Console Output
- ANSI colors for clear progress indication
- Requires `SHELL := /bin/bash` in Makefile

### Automatic Dependency Installation
- Checks Docker, GPU device, user groups
- Pulls Docker image if needed
- Installs build tools inside container

---

## Advanced Patterns

### S114: Complete Docker GPU and NFS Environment Setup

Complete Docker environment setup for HIP/ROCm projects with GPU access and NFS compatibility.

#### GPU Group Permissions

When running as non-root inside Docker, `sudo -u builduser` does NOT inherit the GPU group permissions from Docker's `--group-add`. Use `setpriv` instead:

```makefile
# Get host GIDs (container IDs often don't match)
HOST_VIDEO_GID := $(shell stat -c '%g' /dev/dri/card0 2>/dev/null || echo 44)
HOST_RENDER_GID := $(shell stat -c '%g' /dev/kfd 2>/dev/null || echo 109)

# In DOCKER_RUN:
--group-add $(HOST_VIDEO_GID) --group-add $(HOST_RENDER_GID)

# Inside container - use setpriv, NOT sudo -u:
setpriv --reuid=$(HOST_UID) --regid=$(HOST_UID) --groups=$(HOST_VIDEO_GID),$(HOST_RENDER_GID) command
```

**Problem**: `sudo -u builduser rocminfo` returns "Permission denied" even with `--group-add video`.  
**Root cause**: Docker's `--group-add` only applies to PID 1, not to processes spawned by `sudo`.  
**Solution**: Use `setpriv` which explicitly sets the supplementary groups.

#### Environment Variable Passing with setpriv

When using `setpriv`, environment variables must be passed explicitly:

```makefile
@$(DOCKER_RUN) -e HSA_OVERRIDE_GFX_VERSION=11.5.1 -e HOME=/tmp $(DOCKER_IMAGE) bash -c '\
    source /opt/venv/bin/activate && \
    export PATH=/opt/rocm/bin:$$PATH && \
    export CMAKE_PREFIX_PATH=/opt/rocm:/opt/venv/lib/python3.12/site-packages/torch/share/cmake && \
    useradd -u $(HOST_UID) -o -M -d /tmp builduser 2>/dev/null || true && \
    setpriv --reuid=$(HOST_UID) --regid=$(HOST_UID) --groups=$(HOST_VIDEO_GID),$(HOST_RENDER_GID) \
        cmake ... && \
    setpriv --reuid=$(HOST_UID) --regid=$(HOST_UID) --groups=$(HOST_VIDEO_GID),$(HOST_RENDER_GID) \
        make -j$$(nproc)'
```

Note: `setpriv` inherits the current environment, unlike `sudo` which often sanitizes it.

#### NFS and setgid Handling

For NFS-mounted project directories with setgid bits:

```makefile
# Create build dir on host first (NFS compatibility)
mkdir -p $(BUILD_DIR)

# Use setpriv (NOT sudo -u) for NFS filesystems
useradd -u $(HOST_UID) -o -M -d /tmp builduser 2>/dev/null || true && \
setpriv --reuid=$(HOST_UID) --regid=$(HOST_UID) \
    --groups=$(HOST_VIDEO_GID),$(HOST_RENDER_GID) \
    bash -c "cd /workspace && cmake .. && make -j\$$(nproc)"
```

**When to use**: NFS-mounted directories, setgid-enabled directories, when `sudo -u` gives "Permission denied".

#### Comparison: sudo vs setpriv on NFS

| Method | NFS setgid | GPU access | Groups |
|--------|-----------|------------|--------|
| `sudo -u builduser` | May fail | Lost | Sanitized |
| `setpriv --reuid --regid --groups` | Works | Preserved | Explicit |

#### HSA Architecture Override

For newer GPUs not fully recognized by ROCm:

```makefile
DOCKER_RUN := docker run --rm \
    -e HSA_OVERRIDE_GFX_VERSION=11.5.1 \
    ...
```

#### Recommended Docker Images

| Image | Size | Best For |
|-------|------|----------|
| `rocm/dev-ubuntu-24.04:latest` | ~20GB | General development, and the newest targets |
| `rocm/dev-ubuntu-22.04:latest` | ~18GB | Older host systems |

Prefer `:latest`. Support for a newly released target lands in the newest ROCm
first, so pinning an older tag is the usual reason a target is "unsupported".

### S115: Serial Test Execution for GPU Tests

GPU tests MUST run serially - parallel execution causes resource contention failures:

```makefile
test: ## Run tests serially (GPU tests fail in parallel)
	@$(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
		useradd -u $(HOST_UID) -o -M -d /tmp builduser 2>/dev/null || true && \
		cd $(DOCKER_BUILD) && \
		setpriv --reuid=$(HOST_UID) --regid=$(HOST_UID) --groups=$(HOST_VIDEO_GID),$(HOST_RENDER_GID) \
			ctest -j1 --output-on-failure --timeout 120'
```

**CRITICAL**: Never use `ctest -j$(nproc)` for GPU tests!

Example from nvblox: parallel execution → 549/990 failures; serial → 989/990 passed.

### S116: Custom Docker Images with Dependencies

For projects requiring PyTorch, Vulkan, or other dependencies:

```makefile
DOCKER_IMAGE_FULL ?= my-project:rocm-$(ROCM_VERSION)

docker-build: ## Build custom Docker image
	@echo -e "\033[95m* Building Docker image...\033[0m"
	docker build -f docker/Dockerfile -t $(DOCKER_IMAGE_FULL) docker/
```

Example Dockerfile for PyTorch + Vulkan:
```dockerfile
FROM rocm/dev-ubuntu-24.04:latest

# Vulkan for renderer
RUN apt-get update && apt-get install -y --no-install-recommends \
    libvulkan-dev glslang-tools mesa-vulkan-drivers

# PyTorch for ROCm
ARG ROCM_VERSION
ARG ROCM_WHEEL_INDEX=https://repo.radeon.com/rocm/manylinux/rocm-rel-${ROCM_VERSION}/
RUN python3 -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-deps -f ${ROCM_WHEEL_INDEX} torch==2.9.1

ENV CMAKE_PREFIX_PATH=/opt/rocm:/opt/venv/lib/python3.12/site-packages/torch/share/cmake
```

### S105–S112: Test and Build Hygiene

The smaller build-environment patterns, each one a habit that keeps a ported
tree testable without a framework.

| ID | Pattern | Description |
|----|---------|-------------|
| S105 | Standalone test executables | No gtest/ROS2; use `exit(1)` in HIP_CHECK; `(void)` cast for nodiscard; simple pass/fail return |
| S106 | GPU diagnostics in tests | Use `hipGetDeviceProperties` for device info; warmup + timed iterations with `hipStreamSynchronize` |
| S107 | Header-only CPU functions | Keep preprocessing in headers for easy testing without GPU |
| S108 | Test data management | Download via curl from GitHub media URLs; SHA256 verify with `sha256sum`; cache in `test_data/` |
| S109 | Model pipeline testing | Include ONNX inference in `make all`; output disparity images to `test_data/output/` |
| S110 | Clean build pattern | Always `rm -rf $(BUILD_DIR)` before `mkdir -p $(BUILD_DIR)` |
| S111 | Build output summary | Print all executable and output paths at end of build for engineer reference |
| S112 | Dynamic version detection | Use `cat /opt/rocm/.info/version` for wheel URL; detect ONNX version for header download |
| S113 | NFS/setgid handling | Create build dir on host; run as user via `setpriv`; never chown in containers |
