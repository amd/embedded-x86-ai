<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Build Commands

hipcc and nvcc compilation with auto GPU detection.

---

## Auto-Detect GPU and Build

```bash
# Detect current GPU
GPU=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")

# Build with detected GPU (or compile-only if none)
if [ -n "$GPU" ]; then
    echo "Building for $GPU"
    hipcc -I. --offload-arch=$GPU -w -o output output.hip
else
    echo "No GPU, compile-only"
    hipcc -I. -c -w -o output.o output.hip
fi
```

---

## Smart Recompile (check binary arch)

```bash
check_and_build() {
    local src="$1" bin="${1%.hip}_hip"
    local current=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
    
    [ -z "$current" ] && { hipcc -I. -c -w -o "${src%.hip}.o" "$src"; return; }
    
    local bin_arch=$(strings "$bin" 2>/dev/null | grep -oE 'gfx[0-9]+' | head -1)
    if [ ! -f "$bin" ] || [ "$bin_arch" != "$current" ]; then
        echo "Compiling for $current (was: ${bin_arch:-none})"
        hipcc -I. --offload-arch=$current -w -o "$bin" "$src"
    fi
    ./"$bin"
}

check_and_build myapp.hip
```

---

## hipcc Commands

```bash
# Basic with auto-detect
GPU=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+")
hipcc -O2 --offload-arch=$GPU -o output output.hip

# Compile-only (no GPU needed)
hipcc -O2 -c -o output.o output.hip

# Specific architectures
hipcc -O2 --offload-arch=$GPU_ARCH -o output output.hip   # the AMD target
hipcc -O2 --offload-arch=$GPU_ARCH  -o output output.hip   # a wave64 data-center target
hipcc -O2 --offload-arch=$GPU_ARCH  -o output output.hip   # a wave64 data-center target
hipcc -O2 --offload-arch=$GPU_ARCH -o output output.hip   # a discrete AMD GPU

# Multi-arch (runs on any listed GPU)
hipcc -O2 \
    --offload-arch=$GPU_ARCH \
    --offload-arch=$GPU_ARCH \
    --offload-arch=$GPU_ARCH \
    -o output output.hip

# With libraries
hipcc -O2 --offload-arch=$GPU -lhipblas -o output output.hip
hipcc -O2 --offload-arch=$GPU -lhipfft -o output output.hip
hipcc -O2 --offload-arch=$GPU -lhiprand -o output output.hip

# OpenMP support
hipcc -O2 --offload-arch=$GPU -fopenmp -o output output.hip

# Suppress warnings
hipcc -O2 --offload-arch=$GPU -w -o output output.hip
```

---

## nvcc Commands

```bash
# Basic
nvcc -O2 -std=c++17 -o output output.cu

# Specific architecture -- read the real value from the card, do not guess:
#   nvidia-smi --query-gpu=compute_cap --format=csv,noheader   ->  e.g. 8.7
CUDA_ARCH=sm_XX                                   # compute_cap N.M maps to sm_NM
nvcc -O2 -arch=$CUDA_ARCH -o output output.cu

# Multi-arch fat binary -- one -gencode per capability you ship for
nvcc -O2 \
    -gencode arch=compute_XX,code=sm_XX \
    -gencode arch=compute_YY,code=sm_YY \
    -o output output.cu

# With libraries
nvcc -O2 -lcublas -lcublasLt -o output output.cu
nvcc -O2 -lcufft -o output output.cu
nvcc -O2 -lcurand -o output output.cu
```

---

## Architecture Mapping

Map by **capability**, not by part number. The properties below are what a port
actually depends on; the specific `sm_*` and `gfx*` values are whatever the two
machines in front of you report.

| Source GPU class | Comparable AMD class | What the port must get right |
|---|---|---|
| Data-center, wave-synchronous, fp64-capable | wave64 data-center | `warpSize` is 64 — S67 applies in full |
| Consumer / workstation discrete | wave32 discrete | `warpSize` is 32 — see S133 before applying S67 |
| Embedded / integrated SoC | wave32 integrated (APU) | wave32, plus shared memory bandwidth with the CPU (S156) |
| Matrix-unit generation with TMA / async copy | no direct equivalent | rewrite rather than translate — S121 |

**Discover both sides rather than assuming:**

```bash
rocminfo | grep -m1 -oE 'gfx[0-9a-f]+'              # AMD target
nvidia-smi --query-gpu=compute_cap --format=csv,noheader  # NVIDIA source
```

---

## Library Link Flags

| CUDA | HIP | Link |
|------|-----|------|
| `-lcublas` | `-lhipblas` | BLAS |
| `-lcublasLt` | `-lhipblaslt` | BLAS Lt |
| `-lcusparse` | `-lhipsparse` | Sparse |
| `-lcufft` | `-lhipfft` | FFT |
| `-lcurand` | `-lhiprand` | Random |
| `-lcudnn` | `-lMIOpen` | DNN |
| Thrust | rocThrust | header-only |
| CUB | hipCUB | header-only |
| WMMA | rocWMMA | header-only |

---

## Flag Mapping

| nvcc | hipcc |
|------|-------|
| `--use_fast_math` | `-ffast-math` |
| `-Xcompiler -fopenmp` | `-fopenmp` |
| `-G` (debug) | `-ggdb` |
| `--threads=0` | (parallel by default) |
| `-lineinfo` | `-gline-tables-only` |

---

## Query GPU

```bash
# Get current GPU arch
rocminfo | grep -m1 -oE "gfx[0-9a-f]+"   # Returns: the AMD target
# (amdgpu-arch is NOT on PATH in the ROCm images -- /opt/rocm/llvm/bin/amdgpu-arch --
#  and it prints an arch even when /dev/kfd cannot be opened. See docker-setup.md.)
rocminfo | grep -m1 gfx  # Alternative

# System info
rocm-smi
hipcc --version
rocminfo | grep "Marketing Name"
```

---

## CMake Gotchas

### Avoid find_package(HIP) - Use find_package(hip)

**Problem:** `find_package(HIP)` (uppercase) causes `-x hip` flag pollution across your entire build, breaking non-HIP source files.

```cmake
# BAD - causes -x hip flag pollution
find_package(HIP REQUIRED)
hip_add_executable(myapp main.cpp kernel.hip)

# GOOD - clean separation
find_package(hip REQUIRED)

# For pure HIP executables
add_executable(myapp main.cpp kernel.hip)
target_link_libraries(myapp hip::device)

# For mixed C++/HIP projects
set_source_files_properties(kernel.hip PROPERTIES LANGUAGE HIP)
add_executable(myapp main.cpp kernel.hip)
target_link_libraries(myapp hip::device)
```

**Symptoms of flag pollution:**
- C++ files getting compiled with `-x hip`
- Template errors in standard library headers
- Errors like "unknown CUDA architecture"

---

### LANGUAGE HIP Subdirectory Bug

**Problem:** `set_source_files_properties(... LANGUAGE HIP)` doesn't propagate to files in subdirectories when set in the parent CMakeLists.txt.

```cmake
# BAD - LANGUAGE HIP won't apply to subdirectory files
set_source_files_properties(
    subdir/kernel.hip
    PROPERTIES LANGUAGE HIP
)
add_subdirectory(subdir)

# GOOD - Set LANGUAGE HIP in the subdirectory's CMakeLists.txt
# In subdir/CMakeLists.txt:
set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel.hip
    PROPERTIES LANGUAGE HIP
)

# OR - Use absolute paths AFTER add_subdirectory
add_subdirectory(subdir)
get_target_property(SOURCES mylib SOURCES)
foreach(src ${SOURCES})
    if(src MATCHES "\\.hip$")
        set_source_files_properties(${src} PROPERTIES LANGUAGE HIP)
    endif()
endforeach()
```

**Root cause:** CMake file properties are scoped to the directory where they're set.

---

### Complete CMake Template for HIP Projects

```cmake
cmake_minimum_required(VERSION 3.21)
project(my_hip_project LANGUAGES CXX HIP)

# Find HIP (lowercase!)
find_package(hip REQUIRED)

# Detect GPU architecture
execute_process(
    COMMAND bash -c "rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+""
    OUTPUT_VARIABLE GPU_ARCH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)

if(NOT GPU_ARCH)
    set(GPU_ARCH "$ENV{GPU_ARCH}")  # Default fallback
endif()

message(STATUS "Building for GPU: ${GPU_ARCH}")

# Set architecture
set(CMAKE_HIP_ARCHITECTURES ${GPU_ARCH})

# Create executable
add_executable(myapp
    main.cpp
    kernels.hip
)

# Mark HIP files explicitly (recommended for mixed projects)
set_source_files_properties(kernels.hip PROPERTIES LANGUAGE HIP)

# Link HIP runtime
target_link_libraries(myapp hip::device)

# Optional: HIP libraries
# target_link_libraries(myapp hipblas hiprand)
```

---

## Multi-Architecture Compilation

Build HIP binaries that run on multiple GPU architectures in a single executable (fat binaries).

### CMake Multi-Arch Pattern

**From Isaac ROS Bi3D/ESS real-world ports:**

```cmake
# Define target GPU architectures
set(GPU_TARGETS "$ENV{GPU_TARGETS}" 
    CACHE STRING "Target GPU architectures")

# Build offload arch flags
set(OFFLOAD_ARCH_FLAGS)
foreach(arch ${GPU_TARGETS})
    list(APPEND OFFLOAD_ARCH_FLAGS "--offload-arch=${arch}")
endforeach()

# Apply to HIP kernel compilation
set_property(SOURCE kernels.hip 
    PROPERTY COMPILE_OPTIONS ${OFFLOAD_ARCH_FLAGS})

# Or apply globally for all HIP files
add_compile_options($<$<COMPILE_LANGUAGE:HIP>:${OFFLOAD_ARCH_FLAGS}>)
```

**Result:** a single binary runs on every architecture listed in `GPU_TARGETS` without recompilation.

---

### HIP Kernel Object Files

Some projects compile HIP kernels to `.o` object files separately:

```cmake
# Compile HIP kernels to object file
add_library(kernels_hip OBJECT kernels.hip)
set_property(TARGET kernels_hip 
    PROPERTY COMPILE_OPTIONS ${OFFLOAD_ARCH_FLAGS})

# Link into main executable
add_executable(myapp main.cpp)
target_link_libraries(myapp kernels_hip hip::device)
```

**Advantages:**
- Faster incremental builds (main.cpp changes don't recompile kernels)
- Explicit separation of host and device code

---

### Conditional HIP Compilation

Build with or without HIP support based on hipcc availability:

```cmake
# Check for hipcc
find_program(HIPCC_EXECUTABLE hipcc)

if(HIPCC_EXECUTABLE)
    message(STATUS "Found hipcc: ${HIPCC_EXECUTABLE}")
    set(USE_HIP ON)
    
    # HIP-enabled build
    find_package(hip REQUIRED)
    add_executable(myapp main.cpp kernels.hip)
    target_link_libraries(myapp hip::device)
    target_compile_definitions(myapp PRIVATE USE_HIP=1)
else()
    message(WARNING "hipcc not found, building CPU-only version")
    
    # CPU-only fallback
    add_executable(myapp main.cpp)
    target_compile_definitions(myapp PRIVATE USE_HIP=0)
endif()
```

---

### Environment Variables for Multi-Arch

Override GPU targets at configure time without editing CMakeLists.txt:

```bash
# Build for specific GPUs
export GPU_TARGETS="$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-f]+' | sort -u | paste -sd';')"
cmake -B build -S .
cmake --build build

# Or pass directly to CMake
cmake -B build -S . -DGPU_TARGETS="$GPU_TARGETS"
```

**Real-world example from cuRobo:**
```bash
# Support all consumer + datacenter GPUs
export GPU_TARGETS="$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-f]+' | sort -u | paste -sd';')"
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
```

---

### Verify Multi-Arch Binary

Check which architectures are embedded:

```bash
# Extract embedded GPU archs from binary
strings myapp | grep -oE 'gfx[0-9]+' | sort -u

# Example output: one gfx line per architecture you built for
# gfx<a>
# gfx<b>
```

**Expected:** All architectures from `GPU_TARGETS` should appear.

---

## Shared HIP Kernel Library Pattern

For HIP kernels used by multiple packages (e.g., ROS2 pipelines with shared preprocessing kernels), create a standalone library package.

**Pattern from isaac_ros_depth_generation:**

### Library Package Structure

```
gxf_isaac_video_buffer_utils/
├── gxf/extensions/video_buffer_utils/gems/
│   └── video_buffer_thresholder.hip.cpp  # Kernel implementation
├── CMakeLists.txt                         # Build config
└── package.xml                            # ROS2 package metadata
```

### Library Package CMakeLists.txt

```cmake
cmake_minimum_required(VERSION 3.8)
project(gxf_isaac_video_buffer_utils)

find_package(ament_cmake REQUIRED)

# Find hipcc compiler
find_program(HIPCC_EXECUTABLE NAMES hipcc
             PATHS /opt/rocm/bin /opt/rocm-<ver>/bin
             NO_DEFAULT_PATH)

if(NOT HIPCC_EXECUTABLE)
  message(FATAL_ERROR "hipcc not found")
endif()

# Define multi-architecture targets
set(GPU_TARGETS "$ENV{GPU_TARGETS}" 
    CACHE STRING "Target GPU architectures")

# Build offload-arch flags
set(OFFLOAD_ARCH_FLAGS)
foreach(arch ${GPU_TARGETS})
  list(APPEND OFFLOAD_ARCH_FLAGS "--offload-arch=${arch}")
endforeach()

# Compile HIP kernel to object file
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/video_buffer_thresholder.hip.o
  COMMAND ${HIPCC_EXECUTABLE}
    --rocm-path=/opt/rocm
    -c -fPIC -O3
    ${OFFLOAD_ARCH_FLAGS}
    -D__HIP_PLATFORM_AMD__=1
    -I${CMAKE_CURRENT_SOURCE_DIR}/gxf/extensions/video_buffer_utils/gems
    ${CMAKE_CURRENT_SOURCE_DIR}/gxf/extensions/video_buffer_utils/gems/video_buffer_thresholder.hip.cpp
    -o ${CMAKE_CURRENT_BINARY_DIR}/video_buffer_thresholder.hip.o
  DEPENDS gxf/extensions/video_buffer_utils/gems/video_buffer_thresholder.hip.cpp
  COMMENT "Compiling HIP kernel for multiple architectures"
)

# Create STATIC library (not SHARED - for kernel reuse)
add_library(${PROJECT_NAME} STATIC
  ${CMAKE_CURRENT_BINARY_DIR}/video_buffer_thresholder.hip.o
)

# No source files, just object file
set_target_properties(${PROJECT_NAME} PROPERTIES
  LINKER_LANGUAGE CXX
  POSITION_INDEPENDENT_CODE ON
)

# Install library
install(TARGETS ${PROJECT_NAME}
  EXPORT ${PROJECT_NAME}Targets
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

# Export targets for find_package()
install(EXPORT ${PROJECT_NAME}Targets
  FILE ${PROJECT_NAME}Targets.cmake
  NAMESPACE ${PROJECT_NAME}::
  DESTINATION share/${PROJECT_NAME}/cmake
)

# Export ament target
ament_export_targets(${PROJECT_NAME}Targets HAS_LIBRARY_TARGET)
ament_package()
```

### Consumer Package CMakeLists.txt

```cmake
cmake_minimum_required(VERSION 3.8)
project(isaac_ros_ess)

find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()

# Find shared kernel library
find_package(gxf_isaac_video_buffer_utils REQUIRED)

# Build your package's HIP kernels
find_program(HIPCC_EXECUTABLE hipcc)
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/filter_disparity.hip.o
  COMMAND ${HIPCC_EXECUTABLE}
    --offload-arch=$GPU_ARCH
    -c -fPIC -O3
    ${CMAKE_CURRENT_SOURCE_DIR}/src/filter_disparity.hip.cpp
    -o ${CMAKE_CURRENT_BINARY_DIR}/filter_disparity.hip.o
  DEPENDS src/filter_disparity.hip.cpp
)

# Create library linking shared kernels
ament_auto_add_library(${PROJECT_NAME} SHARED
  src/ess_node.cpp
  ${CMAKE_CURRENT_BINARY_DIR}/filter_disparity.hip.o
)

# Link shared kernel library
target_link_libraries(${PROJECT_NAME}
  gxf_isaac_video_buffer_utils::gxf_isaac_video_buffer_utils
)

set_target_properties(${PROJECT_NAME} PROPERTIES LINKER_LANGUAGE CXX)

ament_auto_package()
```

### Build Order

```bash
# 1. Build shared kernel library first
cd workspace/src/gxf_isaac_video_buffer_utils
colcon build --packages-select gxf_isaac_video_buffer_utils

# 2. Build consumer packages
source install/setup.bash
colcon build --packages-select isaac_ros_ess isaac_ros_foundationstereo
```

### Why STATIC Library?

**Use STATIC library for HIP kernels:**
- ✅ Object code embedded in final binary (no runtime dependencies)
- ✅ Simpler deployment (no .so to ship)
- ✅ Better for kernel code (inlined at link time)

**SHARED library issues:**
- ❌ Must ensure library in LD_LIBRARY_PATH at runtime
- ❌ Symbol resolution overhead
- ❌ Complicates Docker deployment

### Verify Multi-Arch Support

```bash
# Check compiled kernel object
strings install/lib/libgxf_isaac_video_buffer_utils.a | grep -oE 'gfx[0-9]+' | sort -u

# Expected output: one gfx line per architecture you built for
# gfx<a>
# gfx<b>
```

### ROS2 package.xml

```xml
<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" 
            schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>gxf_isaac_video_buffer_utils</name>
  <version>1.0.0</version>
  <description>Shared HIP video buffer utilities</description>
  
  <buildtool_depend>ament_cmake</buildtool_depend>
  
  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
```

### Consumer package.xml

```xml
<package format="3">
  <name>isaac_ros_ess</name>
  
  <depend>gxf_isaac_video_buffer_utils</depend>  <!-- Dependency -->
  
  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
```

---

## Third-Party Library Strategy

### Pre-built Packages vs Source Builds

**Strongly prefer pre-built packages** when available:

| Library | Source Build Time | Package Solution |
|---------|-------------------|------------------|
| stdgpu | 15+ hours debugging | `apt install libstdgpu-hip-dev` (Debian trixie) |
| ONNX Runtime | 2-4 hours | `pip install onnxruntime-rocm` |
| PyTorch | 4-8 hours | `pip install torch --index-url .../rocm<ver>` |

**When to build from source:**
- Package not available for your ROCm version
- Need specific compile-time options
- Debugging library internals

### stdgpu HIP Backend Fix

stdgpu (GPU hash tables) is commonly used by nvblox and similar libraries. Building with HIP backend requires CMake patches:

**The Problem:**
```
Building HIP object src/stdgpu/impl/device.cpp.o      ✅
Building CXX object src/stdgpu/hip/impl/device.cpp.o  ❌  # Should be HIP!
```

**Root Cause:** `set_source_files_properties(LANGUAGE HIP)` doesn't propagate from subdirectories.

**The Fix:**

```cmake
# In PARENT CMakeLists.txt (not in hip/ subdirectory):

# Add subdirectory first
add_subdirectory(src/stdgpu/hip)

# Then set LANGUAGE HIP with ABSOLUTE paths
set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/src/stdgpu/hip/impl/device.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/stdgpu/hip/impl/memory.cpp
    PROPERTIES LANGUAGE HIP
)
```

**Alternative:** Use `target_sources()` with absolute paths in the subdirectory:

```cmake
# In hip/CMakeLists.txt:
target_sources(stdgpu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/impl/device.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/impl/memory.cpp
)
```

### RAFT Dependency Strategy

Many ML libraries (cuML, cuGraph) depend on RAFT. **Build RAFT first:**

```bash
# 1. Clone and build RAFT with HIP
git clone https://github.com/rapidsai/raft
cd raft
# Apply HIP patches, build with hipcc

# 2. Then build dependent library
export RAFT_ROOT=/path/to/raft/install
cmake .. -DRAFT_ROOT=$RAFT_ROOT
```

**Blocking Pattern:**
```
fatal error: 'raft/core/handle.hpp' file not found
```

This means RAFT must be ported to HIP before the dependent library.

---

## ROCm CMake Workarounds

### CRITICAL: hip-config.cmake Bug (current ROCm)

**Problem:** current ROCm's `hip-config.cmake` incorrectly uses `$<COMPILE_LANGUAGE:CXX>` instead of `$<COMPILE_LANGUAGE:HIP>` in the `hip::device` target, causing HIP compiler flags to leak into pure C++ files.

**Error Symptom:**
```
error: argument unused during compilation: '--offload-arch=$GPU_ARCH' [-Werror,-Wunused-command-line-argument]
```

**Impact:** Breaks builds of projects with mixed HIP and C++ source files.

**Workaround:** Add this immediately after `find_package(hip REQUIRED)` in root CMakeLists.txt:

```cmake
# Workaround for current ROCm hip-config.cmake bug
# Bug: Uses $<COMPILE_LANGUAGE:CXX> instead of $<COMPILE_LANGUAGE:HIP>
if(TARGET hip::device)
  get_target_property(_hip_device_opts hip::device INTERFACE_COMPILE_OPTIONS)
  if(_hip_device_opts)
    # Clear existing options
    set_target_properties(hip::device PROPERTIES INTERFACE_COMPILE_OPTIONS "")
    
    # Re-add each option with corrected generator expression
    foreach(_opt ${_hip_device_opts})
      string(REPLACE "$<$<COMPILE_LANGUAGE:CXX>:" "$<$<COMPILE_LANGUAGE:HIP>:" 
             _opt_fixed "${_opt}")
      set_property(TARGET hip::device APPEND PROPERTY 
                   INTERFACE_COMPILE_OPTIONS "${_opt_fixed}")
    endforeach()
  endif()
endif()
```

**When to Apply:**
- **Always** for projects with both `.hip` and `.cpp` files
- Specifically for current ROCm.x (may be fixed in future versions)
- After `find_package(hip REQUIRED)`, before adding any targets

**Source:** nvblox 3D mapping library (its test suite passes with this workaround).

---

## Complete OBJECT Library Pattern for Mixed HIP/C++ Builds

**Problem:** HIP and C++ files need different compiler flags, but CMake propagates flags through target dependencies.

**Solution:** Separate HIP and C++ sources into different OBJECT libraries, use INTERFACE library to strip compile options while preserving includes.

**nvblox Production Implementation:**

```cmake
# Helper function for mixed HIP/C++ targets
function(add_mixed_hip_library TARGET_NAME)
  cmake_parse_arguments(arg "" "" "SOURCE_FILES;INCLUDE_DIRECTORIES_PUBLIC;LINK_LIBRARIES_PUBLIC" ${ARGN})
  
  # Step 1: Separate sources by extension
  set(_hip_sources)
  set(_cxx_sources)
  foreach(source ${arg_SOURCE_FILES})
    get_filename_component(ext ${source} LAST_EXT)
    if(ext STREQUAL ".hip")
      list(APPEND _hip_sources ${source})
    else()
      list(APPEND _cxx_sources ${source})
    endif()
  endforeach()
  
  # Step 2: Create HIP OBJECT library
  if(_hip_sources)
    add_library(${TARGET_NAME}_hip_objs OBJECT ${_hip_sources})
    set_target_properties(${TARGET_NAME}_hip_objs PROPERTIES 
      LINKER_LANGUAGE HIP
      POSITION_INDEPENDENT_CODE ON)
    set_property(TARGET ${TARGET_NAME}_hip_objs PROPERTY 
                 HIP_ARCHITECTURES ${CMAKE_HIP_ARCHITECTURES})
    
    # HIP objects get full library linkage (includes + compile options)
    target_include_directories(${TARGET_NAME}_hip_objs PUBLIC 
      ${arg_INCLUDE_DIRECTORIES_PUBLIC})
    target_link_libraries(${TARGET_NAME}_hip_objs PUBLIC 
      ${arg_LINK_LIBRARIES_PUBLIC})
  endif()
  
  # Step 3: Create C++ OBJECT library
  if(_cxx_sources)
    add_library(${TARGET_NAME}_cxx_objs OBJECT ${_cxx_sources})
    set_target_properties(${TARGET_NAME}_cxx_objs PROPERTIES 
      LINKER_LANGUAGE CXX
      POSITION_INDEPENDENT_CODE ON)
    
    # C++ objects need __HIP_PLATFORM_AMD__ for header compatibility
    target_compile_definitions(${TARGET_NAME}_cxx_objs PRIVATE 
      __HIP_PLATFORM_AMD__=1)
    
    # Step 4: INTERFACE library strips compile options, keeps includes
    add_library(${TARGET_NAME}_cxx_deps INTERFACE)
    foreach(_lib ${arg_LINK_LIBRARIES_PUBLIC})
      if(TARGET ${_lib})
        # Extract only include directories, NOT compile options
        target_include_directories(${TARGET_NAME}_cxx_deps INTERFACE
          $<TARGET_PROPERTY:${_lib},INTERFACE_INCLUDE_DIRECTORIES>)
      endif()
    endforeach()
    
    target_include_directories(${TARGET_NAME}_cxx_objs PUBLIC 
      ${arg_INCLUDE_DIRECTORIES_PUBLIC})
    target_link_libraries(${TARGET_NAME}_cxx_objs PRIVATE 
      ${TARGET_NAME}_cxx_deps)
  endif()
  
  # Step 5: Final shared library combines both object libraries
  add_library(${TARGET_NAME} SHARED
    $<$<BOOL:${_hip_sources}>:$<TARGET_OBJECTS:${TARGET_NAME}_hip_objs>>
    $<$<BOOL:${_cxx_sources}>:$<TARGET_OBJECTS:${TARGET_NAME}_cxx_objs>>)
  
  set_target_properties(${TARGET_NAME} PROPERTIES LINKER_LANGUAGE HIP)
  
  # Final target links public libraries
  target_link_libraries(${TARGET_NAME} PUBLIC ${arg_LINK_LIBRARIES_PUBLIC})
  target_include_directories(${TARGET_NAME} PUBLIC ${arg_INCLUDE_DIRECTORIES_PUBLIC})
endfunction()
```

**Usage:**

```cmake
add_mixed_hip_library(nvblox_lib
  SOURCE_FILES
    src/tsdf_integrator.hip
    src/esdf_integrator.hip
    src/mesh_integrator.cpp      # Pure C++
    src/layer_manager.cpp         # Pure C++
  INCLUDE_DIRECTORIES_PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  LINK_LIBRARIES_PUBLIC
    hip::device
    Eigen3::Eigen
)
```

**Key Innovations:**
1. **Automatic source separation** - No manual lists
2. **INTERFACE library trick** - Strips `-x hip` and `--offload-arch` from C++ compilation
3. **Platform definition** - C++ code gets `__HIP_PLATFORM_AMD__` for header compatibility
4. **Generator expressions** - Handles cases with no HIP or no C++ files

**Benefits:**
- ✅ No HIP flags leak into C++ compilation
- ✅ Works with any mix of HIP and C++ sources
- ✅ Preserves all include paths and link libraries
- ✅ Production-tested (nvblox's suite passes)

---

## Batch hipify-perl Post-Processing

**nvblox Complete Conversion Script** - Processes 200+ files in <5 minutes.

**Full Script:**

```bash
#!/bin/bash
# convert_to_hip.sh - Complete CUDA to HIP conversion
# Usage: ./convert_to_hip.sh <source_dir> <output_dir>

SOURCE_DIR="${1:-.}"
OUTPUT_DIR="${2:-${SOURCE_DIR}_hip}"

echo "Converting $SOURCE_DIR → $OUTPUT_DIR"

# Step 1: Copy source tree
rm -rf "$OUTPUT_DIR"
cp -r "$SOURCE_DIR" "$OUTPUT_DIR"
cd "$OUTPUT_DIR"

# Step 2: Parallel hipify (4 processes for speed)
echo "[1/6] Running hipify-perl on all CUDA files..."
find . -type f \( -name "*.cu" -o -name "*.cuh" -o -name "*.h" -o -name "*.hpp" \) \
  -not -path "*/build/*" -not -path "*/.git/*" | \
  xargs -P 4 -I {} hipify-perl {} -inplace 2>&1 | tee hipify.log

# Step 3: Rename .cu → .hip
echo "[2/6] Renaming .cu files to .hip..."
find . -name "*.cu" -type f | while read f; do 
  mv "$f" "${f%.cu}.hip"
done

# Step 4: Update CMakeLists.txt files
echo "[3/6] Updating CMakeLists.txt files..."
find . -name "CMakeLists.txt" -exec sed -i \
  -e 's/LANGUAGES CXX C CUDA/LANGUAGES CXX C HIP/g' \
  -e 's/CMAKE_CUDA_/CMAKE_HIP_/g' \
  -e 's/\.cu/.hip/g' \
  -e 's/CUDA_ARCHITECTURES/HIP_ARCHITECTURES/g' {} \;

# Step 5: Remove unavailable NVIDIA libraries
echo "[4/6] Commenting out unavailable libraries..."

# NPP (NVIDIA Performance Primitives) - no HIP equivalent
find . -type f \( -name "*.h" -o -name "*.hpp" -o -name "*.hip" \) -exec sed -i \
  's|#include <npp\.h>|// #include <npp.h> // NPP not available on HIP - use custom kernels|g' {} \;

# stdgpu (GPU hash tables) - no HIP port yet
find . -type f \( -name "*.h" -o -name "*.hpp" \) -exec sed -i \
  's|#include <stdgpu/|// #include <stdgpu/ // stdgpu not ported to HIP - use CPU fallback|g' {} \;

# NVTX (profiling) - use rocTX instead
find . -type f \( -name "*.h" -o -name "*.hpp" \) -exec sed -i \
  's|#include <nvtx3/|// #include <nvtx3/ // Use rocTX for profiling on HIP|g' {} \;

# Step 6: Fix hipify rename artifacts
echo "[5/6] Fixing hipify rename artifacts..."

# hipify-perl sometimes incorrectly renames internal headers
find . -type f \( -name "*.h" -o -name "*.hip" \) -exec sed -i \
  's|nvblox/core/hip_stream\.h|nvblox/core/cuda_stream.h|g' {} \;

# Step 7: Summary
echo "[6/6] Conversion complete!"
echo "Converted files:"
echo "  HIP kernels: $(find . -name "*.hip" | wc -l)"
echo "  Headers: $(find . -name "*.h" -o -name "*.hpp" | wc -l)"
echo ""
echo "Next steps:"
echo "  1. Review hipify.log for warnings"
echo "  2. Manually implement NPP replacements (see api-rewrites.md S43)"
echo "  3. Address stdgpu usage (see gpu-library-workarounds.md)"
echo "  4. Build with: cmake -B build -DCMAKE_HIP_ARCHITECTURES=$GPU_ARCH"
```

**Key Features:**
- **Parallel processing** - `xargs -P 4` to parallelise
- **Comprehensive file types** - Handles .cu, .cuh, .h, .hpp
- **Automatic cleanup** - Removes unavailable library includes
- **Artifact fixes** - Corrects hipify-perl mistakes
- **Progress reporting** - Shows step-by-step status

**Typical Timing (nvblox example):**
- 200+ files processed in <5 minutes
- Parallel hipify: ~2 minutes
- Renaming + cleanup: ~1 minute

**Post-Conversion Checklist:**
- [ ] Review `hipify.log` for warnings
- [ ] Implement NPP replacements (see production kernels above)
- [ ] Handle stdgpu (see gpu-library-workarounds.md)
- [ ] Test build: `cmake -B build && cmake --build build`
- [ ] Run tests: `ctest --test-dir build`
