#!/bin/bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# HIP Build Environment Setup Script
# Creates a complete build environment for HIP/ROCm projects
#
# Usage: ./setup_hip_build.sh /path/to/project [OPTIONS]

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
PROJECT_DIR=""
GPU_ARCH=""
DEPS_DIR=""
USE_DOCKER=false
NO_BUILD=false
VERBOSE=false

# Print colored output
print_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
print_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# Show help
show_help() {
    cat << EOF
HIP Build Environment Setup Script

Usage: $0 /path/to/project [OPTIONS]

Creates a complete CMake build environment for HIP/ROCm projects.

Options:
    --arch ARCH       GPU architecture (default: auto-detect)
    --docker          Use Docker container for build
    --deps-dir DIR    Directory for dependencies (default: project/deps)
    --no-build        Setup only, don't run cmake/build
    --verbose         Show detailed output
    --help            Show this help message

Examples:
    $0 ./my_hip_project
    $0 ./my_hip_project --arch <gpu-arch>
    $0 ./my_hip_project --docker
    $0 ./my_hip_project --deps-dir /opt/deps --no-build

Environment Variables:
    ROCM_PATH         Path to ROCm installation (default: /opt/rocm)
    HIP_PATH          Path to HIP (default: \$ROCM_PATH)
EOF
}

# Parse command line arguments
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --arch)
                GPU_ARCH="$2"
                shift 2
                ;;
            --docker)
                USE_DOCKER=true
                shift
                ;;
            --deps-dir)
                DEPS_DIR="$2"
                shift 2
                ;;
            --no-build)
                NO_BUILD=true
                shift
                ;;
            --verbose)
                VERBOSE=true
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
                    print_error "Multiple project directories specified"
                    exit 1
                fi
                shift
                ;;
        esac
    done

    if [[ -z "$PROJECT_DIR" ]]; then
        print_error "Project directory is required"
        show_help
        exit 1
    fi

    # Set defaults
    [[ -z "$DEPS_DIR" ]] && DEPS_DIR="$PROJECT_DIR/deps"
    [[ -z "$GPU_ARCH" ]] && GPU_ARCH=$(detect_gpu_arch)
}

# Detect GPU architecture
detect_gpu_arch() {
    # Prefer rocminfo: it is on PATH in the ROCm images and fails when the device
    # cannot be opened. amdgpu-arch is at /opt/rocm/llvm/bin (not on PATH) and
    # prints an arch even when /dev/kfd is unreadable, so it cannot gate on access.
    local arch
    arch=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
    if [[ -n "$arch" ]]; then
        echo "$arch"
        return
    fi
    local amdgpu_arch
    for amdgpu_arch in amdgpu-arch /opt/rocm/llvm/bin/amdgpu-arch; do
        if command -v "$amdgpu_arch" &> /dev/null; then
            arch=$("$amdgpu_arch" 2>/dev/null | head -1)
            if [[ -n "$arch" ]]; then
                echo "$arch"
                return
            fi
        fi
    done

    # Default fallback. Note there is deliberately no second rocminfo attempt
    # here: the check above already covers it, and the older 'gfx\d+' pattern
    # this replaced truncated target names (a trailing letter was dropped, leaving
# a string that is not a valid arch).
    echo "${GPU_ARCH:?set GPU_ARCH or install rocminfo}"
}

# Check prerequisites
check_prerequisites() {
    print_info "Checking prerequisites..."

    local missing=()

    # Check for required tools
    command -v cmake &> /dev/null || missing+=("cmake")
    command -v make &> /dev/null || missing+=("make")
    command -v g++ &> /dev/null || missing+=("g++")

    if ! $USE_DOCKER; then
        command -v hipcc &> /dev/null || missing+=("hipcc (ROCm)")
    fi

    if [[ ${#missing[@]} -gt 0 ]]; then
        print_error "Missing required tools: ${missing[*]}"
        if $USE_DOCKER; then
            print_info "Using Docker will provide missing tools"
        else
            print_info "Install missing tools or use --docker flag"
            exit 1
        fi
    fi

    print_success "Prerequisites check passed"
}

# Create dependencies directory structure
create_deps_structure() {
    print_info "Creating dependencies directory: $DEPS_DIR"

    mkdir -p "$DEPS_DIR/include"
    mkdir -p "$DEPS_DIR/include/ATen/core"
    mkdir -p "$DEPS_DIR/include/ATen/hip"
    mkdir -p "$DEPS_DIR/include/ATen/hip/impl"
    mkdir -p "$DEPS_DIR/include/c10/cuda"
    mkdir -p "$DEPS_DIR/include/torch"
    mkdir -p "$DEPS_DIR/include/cooperative_groups"
    mkdir -p "$DEPS_DIR/lib"
    mkdir -p "$DEPS_DIR/cmake"

    print_success "Dependencies directory created"
}

# Create stub headers for missing dependencies
create_stub_headers() {
    print_info "Creating stub headers..."

    # ATen/core/Tensor.h stub
    cat > "$DEPS_DIR/include/ATen/core/Tensor.h" << 'HEADER_EOF'
#pragma once
// ATen Tensor stub for HIP compilation testing

#include <hip/hip_runtime.h>
#include <cstdint>
#include <vector>
#include <stdexcept>

namespace c10 {
    using ScalarType = int;
    constexpr ScalarType kFloat = 0;
    constexpr ScalarType kDouble = 1;
    constexpr ScalarType kHalf = 2;
    constexpr ScalarType kInt = 3;
    constexpr ScalarType kLong = 4;
    constexpr ScalarType kBFloat16 = 5;

    struct Device {
        int type() const { return 0; }
        int index() const { return 0; }
    };

    struct TensorOptions {
        TensorOptions& dtype(ScalarType) { return *this; }
        TensorOptions& device(Device) { return *this; }
    };
}

namespace at {
    enum class ScalarType {
        Float = 0, Double = 1, Half = 2, Int = 3, Long = 4, BFloat16 = 5
    };

    class Tensor {
    public:
        Tensor() = default;

        template<typename T>
        T* data_ptr() const { return nullptr; }

        void* data_ptr() const { return nullptr; }

        int64_t size(int dim) const { return 0; }
        int64_t stride(int dim) const { return 0; }
        int dim() const { return 0; }
        int64_t numel() const { return 0; }

        ScalarType scalar_type() const { return ScalarType::Float; }
        c10::Device device() const { return c10::Device(); }

        bool is_contiguous() const { return true; }
        bool is_cuda() const { return true; }

        Tensor contiguous() const { return *this; }
        Tensor to(c10::Device) const { return *this; }
        Tensor view(std::vector<int64_t>) const { return *this; }
        Tensor reshape(std::vector<int64_t>) const { return *this; }

        Tensor operator[](int64_t) const { return *this; }

        void fill_(int) {}
        void fill_(float) {}
        void zero_() {}
        void set_(const Tensor&) {}
    };

    inline Tensor empty(std::vector<int64_t>, c10::TensorOptions) { return Tensor(); }
    inline Tensor zeros(std::vector<int64_t>, c10::TensorOptions) { return Tensor(); }
    inline Tensor ones(std::vector<int64_t>, c10::TensorOptions) { return Tensor(); }
}

// ATen macros
#ifndef AT_ERROR
#define AT_ERROR(...) throw std::runtime_error("AT_ERROR")
#endif

#ifndef TORCH_CHECK
#define TORCH_CHECK(cond, ...) \
    do { if (!(cond)) { throw std::runtime_error("TORCH_CHECK failed"); } } while(0)
#endif

#ifndef C10_CUDA_KERNEL_LAUNCH_CHECK
#define C10_CUDA_KERNEL_LAUNCH_CHECK() (void)hipGetLastError()
#endif

#ifndef gpuAtomicAdd
#define gpuAtomicAdd atomicAdd
#endif
HEADER_EOF

    # ATen/Dispatch.h stub
    cat > "$DEPS_DIR/include/ATen/Dispatch.h" << 'HEADER_EOF'
#pragma once
// ATen Dispatch stub for HIP compilation testing

#include <hip/hip_runtime.h>

#define AT_DISPATCH_FLOATING_TYPES(TYPE, NAME, ...) \
    [&] { using scalar_t = float; return __VA_ARGS__(); }()

#define AT_DISPATCH_FLOATING_TYPES_AND_HALF(TYPE, NAME, ...) \
    [&] { using scalar_t = float; return __VA_ARGS__(); }()

#define AT_DISPATCH_ALL_TYPES(TYPE, NAME, ...) \
    [&] { using scalar_t = float; return __VA_ARGS__(); }()

#define AT_DISPATCH_ALL_TYPES_AND(SCALARTYPE, TYPE, NAME, ...) \
    [&] { using scalar_t = float; return __VA_ARGS__(); }()

#define AT_DISPATCH_INDEX_TYPES(TYPE, NAME, ...) \
    [&] { using index_t = int64_t; return __VA_ARGS__(); }()

#define AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2(SCALARTYPE1, SCALARTYPE2, TYPE, NAME, ...) \
    [&] { using scalar_t = float; return __VA_ARGS__(); }()
HEADER_EOF

    # torch/extension.h stub
    cat > "$DEPS_DIR/include/torch/extension.h" << 'HEADER_EOF'
#pragma once
// Torch extension stub for HIP compilation testing

#include <ATen/core/Tensor.h>
#include <ATen/Dispatch.h>
#include <vector>
#include <stdexcept>

namespace torch {
    using Tensor = at::Tensor;

    inline Tensor empty(std::vector<int64_t> sizes, c10::TensorOptions opts = {}) {
        return at::empty(sizes, opts);
    }

    inline Tensor zeros(std::vector<int64_t> sizes, c10::TensorOptions opts = {}) {
        return at::zeros(sizes, opts);
    }

    struct CustomClassHolder {
        virtual ~CustomClassHolder() = default;
    };
}

#define TORCH_LIBRARY(name, m) static void _torch_lib_##name()
#define TORCH_LIBRARY_IMPL(name, key, m) static void _torch_lib_impl_##name()

namespace pybind11 {
    class module_ {};
}

namespace c10 {
    template<typename T>
    using intrusive_ptr = std::shared_ptr<T>;
}

#define PYBIND11_MODULE(name, m) void pybind11_init_##name(pybind11::module_& m)
HEADER_EOF

    # c10/cuda/CUDAStream.h stub
    cat > "$DEPS_DIR/include/c10/cuda/CUDAStream.h" << 'HEADER_EOF'
#pragma once
// c10 CUDA Stream stub for HIP compilation testing

#include <hip/hip_runtime.h>

namespace at {
namespace cuda {
    inline hipStream_t getCurrentCUDAStream() {
        return 0;
    }
}
}
HEADER_EOF

    # cooperative_groups/reduce.h stub
    cat > "$DEPS_DIR/include/cooperative_groups/reduce.h" << 'HEADER_EOF'
#pragma once
// HIP cooperative groups reduce stub

#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>

namespace cg = cooperative_groups;

namespace cooperative_groups {

template<typename T>
struct plus {
    __device__ T operator()(T a, T b) const { return a + b; }
};

template<typename T>
struct greater {
    __device__ T operator()(T a, T b) const { return a > b ? a : b; }
};

template<typename T, typename Group, typename Op>
__device__ T reduce(Group g, T val, Op op) {
    for (unsigned i = g.size() / 2; i > 0; i /= 2) {
        T other = g.shfl_down(val, i);
        val = op(val, other);
    }
    return val;
}

} // namespace cooperative_groups
HEADER_EOF

    print_success "Stub headers created"
}

# Generate CMakeLists.txt if not exists
generate_cmake() {
    local cmake_file="$PROJECT_DIR/CMakeLists.txt"

    if [[ -f "$cmake_file" ]]; then
        print_warning "CMakeLists.txt already exists, skipping generation"
        return
    fi

    print_info "Generating CMakeLists.txt..."

    # Count .hip files
    local hip_files=$(find "$PROJECT_DIR" -name "*.hip" -type f 2>/dev/null | wc -l)

    cat > "$cmake_file" << CMAKE_EOF
# Generated by setup_hip_build.sh
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)
project(HIPProject LANGUAGES CXX HIP)

# GPU Architecture
set(GPU_TARGETS "${GPU_ARCH}" CACHE STRING "GPU architectures to compile for")

# Find HIP
find_package(hip REQUIRED)

# Optional: Find ROCm libraries
find_package(rocprim QUIET)
find_package(hipcub QUIET)
find_package(rocthrust QUIET)

# Include directories
include_directories(
    \${PROJECT_SOURCE_DIR}
    \${PROJECT_SOURCE_DIR}/deps/include
    /opt/rocm/include
    /usr/include/eigen3
)

# Compile definitions
add_compile_definitions(
    __HIP_PLATFORM_AMD__
)

# Collect HIP source files
file(GLOB_RECURSE HIP_SOURCES "\${PROJECT_SOURCE_DIR}/*.hip")

# Exclude files in deps/ and build/
list(FILTER HIP_SOURCES EXCLUDE REGEX ".*/deps/.*")
list(FILTER HIP_SOURCES EXCLUDE REGEX ".*/build/.*")

# Create object library for all HIP files
if(HIP_SOURCES)
    add_library(hip_objects OBJECT \${HIP_SOURCES})

    target_link_libraries(hip_objects PUBLIC hip::device)

    if(rocprim_FOUND)
        target_link_libraries(hip_objects PUBLIC roc::rocprim)
    endif()

    if(hipcub_FOUND)
        target_link_libraries(hip_objects PUBLIC hip::hipcub)
    endif()

    if(rocthrust_FOUND)
        target_link_libraries(hip_objects PUBLIC roc::rocthrust)
        target_compile_definitions(hip_objects PRIVATE
            THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_HIP)
    endif()

    target_compile_options(hip_objects PRIVATE
        \$<\$<COMPILE_LANGUAGE:HIP>:--offload-arch=\${GPU_TARGETS}>
        \$<\$<COMPILE_LANGUAGE:HIP>:-w>
    )
endif()

# Print configuration summary
message(STATUS "=== HIP Build Configuration ===")
message(STATUS "GPU Architecture: \${GPU_TARGETS}")
message(STATUS "HIP Sources: \${HIP_SOURCES}")
message(STATUS "rocprim found: \${rocprim_FOUND}")
message(STATUS "hipcub found: \${hipcub_FOUND}")
message(STATUS "rocthrust found: \${rocthrust_FOUND}")
CMAKE_EOF

    print_success "CMakeLists.txt generated"
}

# Configure with CMake
configure_cmake() {
    print_info "Configuring with CMake..."

    local build_dir="$PROJECT_DIR/build"
    mkdir -p "$build_dir"

    local cmake_args=(
        -B "$build_dir"
        -S "$PROJECT_DIR"
        -DCMAKE_CXX_COMPILER=hipcc
        -DCMAKE_HIP_ARCHITECTURES="$GPU_ARCH"
        -DCMAKE_BUILD_TYPE=Release
    )

    if $VERBOSE; then
        cmake_args+=(-DCMAKE_VERBOSE_MAKEFILE=ON)
    fi

    cmake "${cmake_args[@]}"

    print_success "CMake configuration complete"
}

# Build the project
build_project() {
    print_info "Building project..."

    local build_dir="$PROJECT_DIR/build"

    cmake --build "$build_dir" -j$(nproc)

    print_success "Build complete"
}

# Run with Docker
run_with_docker() {
    print_info "Running with Docker..."

    local docker_cmd="docker run --rm \
        --device=/dev/kfd --device=/dev/dri \
        --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
        -v $(realpath "$PROJECT_DIR"):/workspace \
        -w /workspace \
        rocm/dev-ubuntu-24.04:latest \
        bash -c '"

    docker_cmd+="GPU_ARCH=$GPU_ARCH "
    docker_cmd+="./deps/scripts/docker_build.sh"
    docker_cmd+="'"

    eval "$docker_cmd"
}

# Create Docker build script
create_docker_script() {
    mkdir -p "$DEPS_DIR/scripts"

    cat > "$DEPS_DIR/scripts/docker_build.sh" << 'DOCKER_EOF'
#!/bin/bash
# Docker build script for HIP projects
set -e

GPU_ARCH=${GPU_ARCH:-$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")}

echo "=== Building in Docker ==="
echo "GPU Architecture: $GPU_ARCH"

# Configure
cmake -B build \
    -DCMAKE_CXX_COMPILER=hipcc \
    -DCMAKE_HIP_ARCHITECTURES="$GPU_ARCH" \
    -DCMAKE_BUILD_TYPE=Release

# Build
cmake --build build -j$(nproc)

echo "=== Build Complete ==="
DOCKER_EOF

    chmod +x "$DEPS_DIR/scripts/docker_build.sh"
}

# Main function
main() {
    echo "========================================"
    echo "  HIP Build Environment Setup Script"
    echo "========================================"
    echo ""

    parse_args "$@"

    print_info "Project directory: $PROJECT_DIR"
    print_info "GPU architecture: $GPU_ARCH"
    print_info "Dependencies directory: $DEPS_DIR"

    # Validate project directory
    if [[ ! -d "$PROJECT_DIR" ]]; then
        print_error "Project directory does not exist: $PROJECT_DIR"
        exit 1
    fi

    check_prerequisites
    create_deps_structure
    create_stub_headers
    create_docker_script
    generate_cmake

    if ! $NO_BUILD; then
        if $USE_DOCKER; then
            run_with_docker
        else
            configure_cmake
            build_project
        fi
    else
        print_info "Setup complete. Run 'cmake -B build && cmake --build build' to build."
    fi

    echo ""
    print_success "HIP build environment setup complete!"
    echo ""
    echo "Next steps:"
    echo "  1. cd $PROJECT_DIR"
    echo "  2. cmake -B build && cmake --build build"
    echo "  or with Docker:"
    echo "  docker run --rm -v \$(pwd):/workspace rocm/dev-ubuntu-24.04:latest ./deps/scripts/docker_build.sh"
}

main "$@"
