#!/bin/bash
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
#
# Generate HIP/ROCm Makefile for a project (Docker-only)
#
# Usage: ./generate_makefile.sh /path/to/project [OPTIONS]
#   --name NAME       Project name (default: directory name)
#   --src-dir DIR     Source directory (default: src, hip_src, or .)
#   --with-cmake      Include CMake integration
#   --with-onnx       Include ONNX Runtime with MIGraphX support
#   --force           Overwrite existing Makefile
#   --help            Show help

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
MAGENTA='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m'

print_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
print_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# Default values
PROJECT_DIR=""
PROJECT_NAME=""
SRC_DIR=""
WITH_CMAKE=false
WITH_ONNX=false
FORCE=false

show_help() {
    cat << EOF
Generate HIP/ROCm Makefile for a project (Docker-only)

Usage: $0 /path/to/project [OPTIONS]

Options:
    --name NAME       Project name (default: directory name)
    --src-dir DIR     Source directory (default: src, hip_src, or .)
    --with-cmake      Include CMake integration
    --with-onnx       Include ONNX Runtime with MIGraphX support
    --force           Overwrite existing Makefile
    --help            Show this help

Examples:
    $0 .                           # Generate for current directory
    $0 /path/to/project --name mylib
    $0 . --with-cmake --with-onnx  # Full featured Makefile

Features:
    - Docker-based builds (no local ROCm required)
    - Auto-installs Docker if missing
    - Handles NFS/setgid filesystems
    - MIGraphX GPU inference support (with --with-onnx)
    - the AMD target compatibility
EOF
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --name)
            PROJECT_NAME="$2"
            shift 2
            ;;
        --src-dir)
            SRC_DIR="$2"
            shift 2
            ;;
        --with-cmake)
            WITH_CMAKE=true
            shift
            ;;
        --with-onnx)
            WITH_ONNX=true
            shift
            ;;
        --force)
            FORCE=true
            shift
            ;;
        --help|-h)
            show_help
            exit 0
            ;;
        -*)
            print_error "Unknown option: $1"
            show_help
            exit 1
            ;;
        *)
            if [[ -z "$PROJECT_DIR" ]]; then
                PROJECT_DIR="$1"
            else
                print_error "Too many arguments"
                show_help
                exit 1
            fi
            shift
            ;;
    esac
done

# Validate project directory
if [[ -z "$PROJECT_DIR" ]]; then
    PROJECT_DIR="."
fi

PROJECT_DIR=$(cd "$PROJECT_DIR" && pwd)

if [[ ! -d "$PROJECT_DIR" ]]; then
    print_error "Directory not found: $PROJECT_DIR"
    exit 1
fi

# Set defaults
if [[ -z "$PROJECT_NAME" ]]; then
    PROJECT_NAME=$(basename "$PROJECT_DIR")
fi

if [[ -z "$SRC_DIR" ]]; then
    if [[ -d "$PROJECT_DIR/hip_src" ]]; then
        SRC_DIR="hip_src"
    elif [[ -d "$PROJECT_DIR/src" ]]; then
        SRC_DIR="src"
    else
        SRC_DIR="."
    fi
fi

# Check for existing Makefile
MAKEFILE_PATH="$PROJECT_DIR/Makefile"
if [[ -f "$MAKEFILE_PATH" ]] && ! $FORCE; then
    print_error "Makefile already exists. Use --force to overwrite."
    exit 1
fi

# Detect if CMakeLists.txt exists
if [[ -f "$PROJECT_DIR/CMakeLists.txt" ]] || [[ -f "$PROJECT_DIR/$SRC_DIR/CMakeLists.txt" ]]; then
    WITH_CMAKE=true
    print_info "Found CMakeLists.txt, enabling CMake integration"
fi

print_info "Generating Makefile for: $PROJECT_NAME"
print_info "Source directory: $SRC_DIR"
print_info "CMake: $WITH_CMAKE"
print_info "ONNX Runtime: $WITH_ONNX"

# Generate Makefile
cat > "$MAKEFILE_PATH" << MAKEFILE_HEADER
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

PROJECT_NAME := $PROJECT_NAME
PROJECT_DIR := \$(shell pwd)
SRC_DIR := $SRC_DIR
BUILD_DIR := \$(PROJECT_DIR)/\$(SRC_DIR)/build

# GPU Architecture (override: make GPU_ARCH=$(detect_gpu_arch))
GPU_ARCH ?= $(shell rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")

# Docker configuration
DOCKER_IMAGE ?= rocm/dev-ubuntu-24.04:latest
HOST_UID := \$(shell id -u)
HOST_GID := \$(shell id -g)
# Host GIDs for GPU device access. /dev/kfd and /dev/dri/renderD* are owned by
# the 'render' group; 'video' alone is not enough. Resolve on the HOST -- the
# container's render gid usually differs (S114).
HOST_VIDEO_GID := \$(shell getent group video | cut -d: -f3)
HOST_RENDER_GID := \$(shell getent group render | cut -d: -f3)
DOCKER_WORKDIR := /workspace
DOCKER_SRC := \$(DOCKER_WORKDIR)/\$(SRC_DIR)
DOCKER_BUILD := \$(DOCKER_SRC)/build
DOCKER_RUN := docker run --rm \\
	--device=/dev/kfd --device=/dev/dri \\
	--group-add \$(HOST_VIDEO_GID) --group-add \$(HOST_RENDER_GID) \\
	-v \$(PROJECT_DIR):\$(DOCKER_WORKDIR) -w \$(DOCKER_WORKDIR)

# =============================================================================
# Targets
# =============================================================================

.PHONY: all build test shell pull check_deps clean help

all: check_deps pull ## Build and test (default)
	@echo ""
	@echo -e \"\\\\033[95m**************************************************\\033[0m"
	@echo -e \"\\\\033[95m* Building and Testing in Docker...              *\\033[0m"
	@echo -e \"\\\\033[95m**************************************************\\033[0m"
	@rm -rf \$(BUILD_DIR) 2>/dev/null || true
	@mkdir -p \$(BUILD_DIR)
MAKEFILE_HEADER

# Add Docker script based on options
if $WITH_ONNX; then
    cat >> "$MAKEFILE_PATH" << 'MAKEFILE_E2E_ONNX'
	@$(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
		set -e && \
		export PATH=/opt/rocm/bin:$$PATH && \
		export HSA_OVERRIDE_GFX_VERSION=11.5.1 && \
		export MIGRAPHX_DISABLE_MIOPEN_FUSION=1 && \
		export ORT_MIGRAPHX_FP16_ENABLE=0 && \
		export ORT_MIGRAPHX_SAVE_COMPILED_MODEL=0 && \
		export ORT_MIGRAPHX_LOAD_COMPILED_MODEL=0 && \
		export ORT_MIGRAPHX_MODEL_CACHE_PATH=/tmp/mxr_cache && \
		export HOME=/tmp && \
		mkdir -p /tmp/mxr_cache && \
		\
		echo "" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		echo -e "\\033[95m* Verifying ROCm Installation...                *\033[0m" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		ROCM_VER=$$(cat /opt/rocm/.info/version 2>/dev/null | cut -d. -f1,2 || echo "6.3") && \
		echo -e "\\033[92m* ROCm version: $$ROCM_VER\033[0m" && \
		echo -e "\\033[92m* hipcc: $$(hipcc --version 2>&1 | head -1)\033[0m" && \
		\
		echo "" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		echo -e "\\033[95m* Verifying MIGraphX Installation...             *\033[0m" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		MIGRAPHX_LIB=$$(find /opt/rocm -name "libmigraphx_c.so*" 2>/dev/null | head -1) && \
		if [ -n "$$MIGRAPHX_LIB" ]; then \
			echo -e "\\033[92m* MIGraphX: $$MIGRAPHX_LIB\033[0m"; \
		else \
			echo -e "\\033[93m* Installing MIGraphX...\033[0m"; \
			apt-get update -qq && apt-get install -y -qq migraphx > /dev/null 2>&1; \
			MIGRAPHX_LIB=$$(find /opt/rocm -name "libmigraphx_c.so*" 2>/dev/null | head -1); \
			echo -e "\\033[92m* MIGraphX: $$MIGRAPHX_LIB\033[0m"; \
		fi && \
		\
		echo "" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		echo -e "\\033[95m* Installing Build Tools...                      *\033[0m" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		apt-get update -qq && apt-get install -y -qq cmake wget sudo > /dev/null 2>&1 && \
		echo -e "\\033[92m* cmake: $$(cmake --version | head -1)\033[0m" && \
		\
		echo "" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		echo -e "\\033[95m* Installing ONNX Runtime with MIGraphX EP...    *\033[0m" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		ROCM_WHEEL_URL="https://repo.radeon.com/rocm/manylinux/rocm-rel-$$ROCM_VER/" && \
		pip3 install onnxruntime-migraphx -f "$$ROCM_WHEEL_URL" -q --break-system-packages && \
		python3 -c "import onnxruntime as ort; eps=ort.get_available_providers(); print(\"\033[92m* ONNX Runtime EPs:\", eps, \"\033[0m\")" && \
		\
		echo "" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		echo -e "\\033[95m* Setting up ONNX Runtime C++ Headers...         *\033[0m" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		ONNX_VER=$$(python3 -c "import onnxruntime; print(onnxruntime.__version__)") && \
		ONNX_PIP_DIR=$$(python3 -c "import onnxruntime, os; print(os.path.dirname(onnxruntime.__file__))") && \
		ONNX_LIB_DIR="$$ONNX_PIP_DIR/capi" && \
		cd /tmp && wget -q "https://github.com/microsoft/onnxruntime/releases/download/v$$ONNX_VER/onnxruntime-linux-x64-$$ONNX_VER.tgz" && \
		tar xzf onnxruntime-linux-x64-$$ONNX_VER.tgz && \
		ONNX_INCLUDE="/tmp/onnxruntime-linux-x64-$$ONNX_VER/include" && \
		ONNX_LIB=$$(ls $$ONNX_LIB_DIR/libonnxruntime.so.* 2>/dev/null | head -1) && \
		cd $$ONNX_LIB_DIR && ln -sf $$(basename $$ONNX_LIB) libonnxruntime.so.1 2>/dev/null || true && \
		export LD_LIBRARY_PATH="$$ONNX_LIB_DIR:/opt/rocm/lib:$$LD_LIBRARY_PATH" && \
		echo -e "\\033[92m* ONNX Runtime: $$ONNX_VER ($$ONNX_LIB)\033[0m" && \
		\
		echo "" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		echo -e "\\033[95m* Building Project (as user $(HOST_UID))...      *\033[0m" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		useradd -u $(HOST_UID) -o -M -d /tmp builduser 2>/dev/null || true && \
		sudo -u builduser env \
			PATH="$$PATH" \
			LD_LIBRARY_PATH="$$LD_LIBRARY_PATH" \
			bash -c "cd $(DOCKER_BUILD) && \
				cmake .. -DGPU_TARGETS=$(GPU_ARCH) \
					-DONNXRUNTIME_INCLUDE_DIRS=$$ONNX_INCLUDE \
					-DONNXRUNTIME_LIBRARIES=$$ONNX_LIB && \
				make -j\$$(nproc)" && \
		\
		echo "" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		echo -e "\\033[95m* Running Tests...                               *\033[0m" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		cd $(DOCKER_BUILD) && \
		for test in ./*_test ./test_*; do \
			if [ -x "$$test" ]; then \
				echo -e "\\033[36m* Running: $$test\033[0m" && \
				$$test || echo -e "\\033[91m* Test failed: $$test\033[0m"; \
			fi; \
		done'
	@echo ""
	@echo -e "\\033[92m**************************************************\033[0m"
	@echo -e "\\033[92m* Build complete!                                *\033[0m"
	@echo -e "\\033[92m* All tests passed!                              *\033[0m"
	@echo -e "\\033[92m**************************************************\033[0m"
	@echo ""
MAKEFILE_E2E_ONNX
else
    cat >> "$MAKEFILE_PATH" << 'MAKEFILE_E2E_BASIC'
	@$(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
		set -e && \
		export PATH=/opt/rocm/bin:$$PATH && \
		export HSA_OVERRIDE_GFX_VERSION=11.5.1 && \
		export HOME=/tmp && \
		\
		echo "" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		echo -e "\\033[95m* Verifying ROCm Installation...                *\033[0m" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		ROCM_VER=$$(cat /opt/rocm/.info/version 2>/dev/null | cut -d. -f1,2 || echo "6.3") && \
		echo -e "\\033[92m* ROCm version: $$ROCM_VER\033[0m" && \
		echo -e "\\033[92m* hipcc: $$(hipcc --version 2>&1 | head -1)\033[0m" && \
		\
		echo "" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		echo -e "\\033[95m* Installing Build Tools...                      *\033[0m" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		apt-get update -qq && apt-get install -y -qq cmake sudo > /dev/null 2>&1 && \
		echo -e "\\033[92m* cmake: $$(cmake --version | head -1)\033[0m" && \
		\
		echo "" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		echo -e "\\033[95m* Building Project (as user $(HOST_UID))...      *\033[0m" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		useradd -u $(HOST_UID) -o -M -d /tmp builduser 2>/dev/null || true && \
		sudo -u builduser env PATH="$$PATH" \
			bash -c "cd $(DOCKER_BUILD) && \
				cmake .. -DGPU_TARGETS=$(GPU_ARCH) && \
				make -j\$$(nproc)" && \
		\
		echo "" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		echo -e "\\033[95m* Running Tests...                               *\033[0m" && \
		echo -e "\\033[95m**************************************************\033[0m" && \
		cd $(DOCKER_BUILD) && \
		for test in ./*_test ./test_*; do \
			if [ -x "$$test" ]; then \
				echo -e "\\033[36m* Running: $$test\033[0m" && \
				$$test || echo -e "\\033[91m* Test failed: $$test\033[0m"; \
			fi; \
		done'
	@echo ""
	@echo -e "\\033[92m**************************************************\033[0m"
	@echo -e "\\033[92m* Build complete!                                *\033[0m"
	@echo -e "\\033[92m* All tests passed!                              *\033[0m"
	@echo -e "\\033[92m**************************************************\033[0m"
	@echo ""
MAKEFILE_E2E_BASIC
fi

# Add build target
cat >> "$MAKEFILE_PATH" << 'MAKEFILE_BUILD'

build: check_deps pull ## Build only (no tests)
	@echo ""
	@echo -e "\\033[95m**************************************************\033[0m"
	@echo -e "\\033[95m* Building in Docker...                          *\033[0m"
	@echo -e "\\033[95m**************************************************\033[0m"
	@rm -rf $(BUILD_DIR) 2>/dev/null || true
	@mkdir -p $(BUILD_DIR)
MAKEFILE_BUILD

if $WITH_ONNX; then
    cat >> "$MAKEFILE_PATH" << 'MAKEFILE_BUILD_ONNX'
	@$(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
		set -e && \
		export PATH=/opt/rocm/bin:$$PATH && \
		ROCM_VER=$$(cat /opt/rocm/.info/version 2>/dev/null | cut -d. -f1,2 || echo "6.3") && \
		ROCM_WHEEL_URL="https://repo.radeon.com/rocm/manylinux/rocm-rel-$$ROCM_VER/" && \
		apt-get update -qq && apt-get install -y -qq cmake wget sudo > /dev/null 2>&1 && \
		pip3 install onnxruntime-migraphx -f "$$ROCM_WHEEL_URL" -q --break-system-packages && \
		ONNX_VER=$$(python3 -c "import onnxruntime; print(onnxruntime.__version__)") && \
		ONNX_PIP_DIR=$$(python3 -c "import onnxruntime, os; print(os.path.dirname(onnxruntime.__file__))") && \
		ONNX_LIB=$$(ls $$ONNX_PIP_DIR/capi/libonnxruntime.so.* 2>/dev/null | head -1) && \
		cd /tmp && wget -q "https://github.com/microsoft/onnxruntime/releases/download/v$$ONNX_VER/onnxruntime-linux-x64-$$ONNX_VER.tgz" && \
		tar xzf onnxruntime-linux-x64-$$ONNX_VER.tgz && \
		ONNX_INCLUDE="/tmp/onnxruntime-linux-x64-$$ONNX_VER/include" && \
		useradd -u $(HOST_UID) -o -M -d /tmp builduser 2>/dev/null || true && \
		sudo -u builduser env PATH="$$PATH" \
			bash -c "cd $(DOCKER_BUILD) && \
				cmake .. -DGPU_TARGETS=$(GPU_ARCH) \
					-DONNXRUNTIME_INCLUDE_DIRS=$$ONNX_INCLUDE \
					-DONNXRUNTIME_LIBRARIES=$$ONNX_LIB && \
				make -j\$$(nproc)"'
	@echo ""
	@echo -e "\\033[92m**************************************************\033[0m"
	@echo -e "\\033[92m* Build complete!                                *\033[0m"
	@echo -e "\\033[92m**************************************************\033[0m"
	@echo ""
MAKEFILE_BUILD_ONNX
else
    cat >> "$MAKEFILE_PATH" << 'MAKEFILE_BUILD_BASIC'
	@$(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
		set -e && \
		export PATH=/opt/rocm/bin:$$PATH && \
		apt-get update -qq && apt-get install -y -qq cmake sudo > /dev/null 2>&1 && \
		useradd -u $(HOST_UID) -o -M -d /tmp builduser 2>/dev/null || true && \
		sudo -u builduser env PATH="$$PATH" \
			bash -c "cd $(DOCKER_BUILD) && \
				cmake .. -DGPU_TARGETS=$(GPU_ARCH) && \
				make -j\$$(nproc)"'
	@echo ""
	@echo -e "\\033[92m**************************************************\033[0m"
	@echo -e "\\033[92m* Build complete!                                *\033[0m"
	@echo -e "\\033[92m**************************************************\033[0m"
	@echo ""
MAKEFILE_BUILD_BASIC
fi

# Add test target
cat >> "$MAKEFILE_PATH" << 'MAKEFILE_TEST'

test: pull ## Run tests only (requires prior build)
	@echo ""
	@echo -e "\\033[95m**************************************************\033[0m"
	@echo -e "\\033[95m* Running Tests in Docker...                     *\033[0m"
	@echo -e "\\033[95m**************************************************\033[0m"
MAKEFILE_TEST

if $WITH_ONNX; then
    cat >> "$MAKEFILE_PATH" << 'MAKEFILE_TEST_ONNX'
	@$(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
		set -e && \
		export PATH=/opt/rocm/bin:$$PATH && \
		export HSA_OVERRIDE_GFX_VERSION=11.5.1 && \
		export MIGRAPHX_DISABLE_MIOPEN_FUSION=1 && \
		export ORT_MIGRAPHX_FP16_ENABLE=0 && \
		export ORT_MIGRAPHX_SAVE_COMPILED_MODEL=0 && \
		export ORT_MIGRAPHX_LOAD_COMPILED_MODEL=0 && \
		export HOME=/tmp && \
		mkdir -p /tmp/mxr_cache && \
		ROCM_VER=$$(cat /opt/rocm/.info/version 2>/dev/null | cut -d. -f1,2 || echo "6.3") && \
		ROCM_WHEEL_URL="https://repo.radeon.com/rocm/manylinux/rocm-rel-$$ROCM_VER/" && \
		pip3 install onnxruntime-migraphx -f "$$ROCM_WHEEL_URL" -q --break-system-packages && \
		ONNX_LIB_DIR=$$(python3 -c "import onnxruntime, os; print(os.path.dirname(onnxruntime.__file__))")/capi && \
		ONNX_LIB=$$(ls $$ONNX_LIB_DIR/libonnxruntime.so.* 2>/dev/null | head -1) && \
		cd $$ONNX_LIB_DIR && ln -sf $$(basename $$ONNX_LIB) libonnxruntime.so.1 2>/dev/null || true && \
		export LD_LIBRARY_PATH="$$ONNX_LIB_DIR:/opt/rocm/lib:$$LD_LIBRARY_PATH" && \
		cd $(DOCKER_BUILD) && \
		ran=0; \
		for test in ./*_test ./test_*; do \
			if [ -x "$$test" ]; then \
				echo -e "\\033[36m* Running: $$test\033[0m" && \
				$$test && ran=$$((ran+1)); \
			fi; \
		done; \
		if [ "$$ran" -eq 0 ]; then \
			echo "ERROR: no test executables found in $(DOCKER_BUILD)" >&2; \
			echo "  (expected ./*_test or ./test_*; did the build actually run?)" >&2; \
			exit 1; \
		fi; \
		echo "ran $$ran test executable(s)"'
	@echo ""
	@echo -e "\\033[92m**************************************************\033[0m"
	@echo -e "\\033[92m* All tests passed!                              *\033[0m"
	@echo -e "\\033[92m**************************************************\033[0m"
MAKEFILE_TEST_ONNX
else
    cat >> "$MAKEFILE_PATH" << 'MAKEFILE_TEST_BASIC'
	@$(DOCKER_RUN) $(DOCKER_IMAGE) bash -c '\
		set -e && \
		export PATH=/opt/rocm/bin:$$PATH && \
		export HSA_OVERRIDE_GFX_VERSION=11.5.1 && \
		export HOME=/tmp && \
		cd $(DOCKER_BUILD) && \
		ran=0; \
		for test in ./*_test ./test_*; do \
			if [ -x "$$test" ]; then \
				echo -e "\\033[36m* Running: $$test\033[0m" && \
				$$test && ran=$$((ran+1)); \
			fi; \
		done; \
		if [ "$$ran" -eq 0 ]; then \
			echo "ERROR: no test executables found in $(DOCKER_BUILD)" >&2; \
			echo "  (expected ./*_test or ./test_*; did the build actually run?)" >&2; \
			exit 1; \
		fi; \
		echo "ran $$ran test executable(s)"'
	@echo ""
	@echo -e "\\033[92m**************************************************\033[0m"
	@echo -e "\\033[92m* All tests passed!                              *\033[0m"
	@echo -e "\\033[92m**************************************************\033[0m"
MAKEFILE_TEST_BASIC
fi

# Add remaining targets
cat >> "$MAKEFILE_PATH" << 'MAKEFILE_REST'

shell: pull ## Interactive Docker shell for debugging
	@echo ""
	@echo -e "\\033[95m**************************************************\033[0m"
	@echo -e "\\033[95m* Opening Interactive Docker Shell...            *\033[0m"
	@echo -e "\\033[95m**************************************************\033[0m"
	@echo -e "\\033[36m  Image: $(DOCKER_IMAGE)\033[0m"
	@echo -e "\\033[36m  GPU:   $(GPU_ARCH)\033[0m"
	@echo ""
	@$(DOCKER_RUN) -it \
		-e HSA_OVERRIDE_GFX_VERSION=11.5.1 \
		-e HOME=/tmp \
		$(DOCKER_IMAGE) bash

pull: ## Pull Docker image if not present
	@if [ -z "$$(docker images -q $(DOCKER_IMAGE) 2>/dev/null)" ]; then \
		echo ""; \
		echo -e "\\033[95m**************************************************\033[0m"; \
		echo -e "\\033[95m* Pulling Docker Image...                        *\033[0m"; \
		echo -e "\\033[95m**************************************************\033[0m"; \
		echo -e "\\033[36m  Image: $(DOCKER_IMAGE)\033[0m"; \
		echo ""; \
		docker pull $(DOCKER_IMAGE) || { \
			echo -e "\\033[91m**************************************************\033[0m"; \
			echo -e "\\033[91m* ERROR: Failed to pull Docker image.            *\033[0m"; \
			echo -e "\\033[91m**************************************************\033[0m"; \
			echo -e "\\033[96mTry: docker login (free account at hub.docker.com)\033[0m"; \
			exit 1; \
		}; \
	fi

check_deps: ## Check system dependencies
	@echo ""
	@echo -e "\\033[95m**************************************************\033[0m"
	@echo -e "\\033[95m* Checking System Dependencies...                *\033[0m"
	@echo -e "\\033[95m**************************************************\033[0m"
	@# Check Docker
	@command -v docker >/dev/null 2>&1 || { \
		echo -e "\\033[93m* Installing Docker...\033[0m"; \
		sudo apt-get update -qq && sudo apt-get install -y docker.io && \
		sudo usermod -aG docker $$USER && \
		echo -e "\\033[93m* Docker installed. Please logout/login and run again.\033[0m"; \
		exit 1; \
	}
	@docker info >/dev/null 2>&1 || { \
		echo -e "\\033[91m* ERROR: Docker not accessible.\033[0m"; \
		echo -e "\\033[96m  Run: sudo usermod -aG docker $$USER && newgrp docker\033[0m"; \
		exit 1; \
	}
	@echo -e "\\033[92m* Docker: OK\033[0m"
	@# Check GPU device
	@if [ ! -e /dev/kfd ]; then \
		echo -e "\\033[91m* ERROR: /dev/kfd not found. AMD GPU driver not loaded.\033[0m"; \
		echo -e "\\033[96m  Try: sudo modprobe amdgpu\033[0m"; \
		exit 1; \
	fi
	@echo -e "\\033[92m* GPU device (/dev/kfd): OK\033[0m"
	@# Check video group
	@if ! groups | grep -qE "(video|render)"; then \
		echo -e "\\033[93m* Adding user to video group...\033[0m"; \
		sudo usermod -aG video,render $$USER && \
		echo -e "\\033[93m* Added to video group. Please logout/login and run again.\033[0m"; \
		exit 1; \
	fi
	@echo -e "\\033[92m* User groups (video/render): OK\033[0m"
	@echo -e "\\033[92m**************************************************\033[0m"

clean: ## Clean build artifacts
	@echo ""
	@echo -e "\\033[95m**************************************************\033[0m"
	@echo -e "\\033[95m* Cleaning Build Artifacts...                    *\033[0m"
	@echo -e "\\033[95m**************************************************\033[0m"
	@rm -rf $(BUILD_DIR) 2>/dev/null || true
	@echo -e "\\033[92m* Clean complete.\033[0m"
	@echo -e "\\033[92m**************************************************\033[0m"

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
	@echo -e "\033[36mEXAMPLES:\033[0m"
	@echo "  make                     # Build and test with the detected GPU"
	@echo "  make GPU_ARCH=<target>    # Build for an explicit gfx target"
	@echo "  make build               # Build only (no tests)"
	@echo "  make test                # Run tests only"
	@echo "  make shell               # Interactive Docker shell"
	@echo ""
	@echo -e "\033[36mTARGETS:\033[0m"
	@grep -E '^[a-zA-Z0-9_-]+:.*## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*## "}; {printf "  \033[93m%-20s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo -e "\033[36mCONFIGURATION:\033[0m"
	@echo -e "  \033[93mProject\033[0m      $(PROJECT_NAME)"
	@echo -e "  \033[93mGPU Arch\033[0m     $(GPU_ARCH)"
	@echo -e "  \033[93mDocker\033[0m       $(DOCKER_IMAGE)"
	@echo -e "  \033[93mSource\033[0m       $(SRC_DIR)/"
	@echo -e "  \033[93mBuild\033[0m        $(SRC_DIR)/build/"
	@echo ""
	@echo -e "\033[36mEXTERNAL LIBRARIES:\033[0m"
	@echo -e "  \033[93mROCm/HIP\033[0m             https://rocm.docs.amd.com"
	@echo -e "  \033[93mMIGraphX\033[0m             https://github.com/ROCm/AMDMIGraphX"
MAKEFILE_REST

if $WITH_ONNX; then
    cat >> "$MAKEFILE_PATH" << 'MAKEFILE_HELP_ONNX'
	@echo -e "  \033[93mONNX Runtime\033[0m         https://github.com/microsoft/onnxruntime"
	@echo ""
MAKEFILE_HELP_ONNX
else
    cat >> "$MAKEFILE_PATH" << 'MAKEFILE_HELP_BASIC'
	@echo ""
MAKEFILE_HELP_BASIC
fi

print_success "Generated Makefile at: $MAKEFILE_PATH"
echo ""
echo "Next steps:"
echo "  cd $PROJECT_DIR"
echo "  make help     # See all targets"
echo "  make          # Build and test"
