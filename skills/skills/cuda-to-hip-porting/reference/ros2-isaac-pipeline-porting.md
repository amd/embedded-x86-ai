<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# ROS2 Isaac Pipeline Porting to HIP/ROCm

Comprehensive guide for porting complex NVIDIA Isaac ROS pipelines (GXF/NITROS-based) to AMD ROCm with ROS2.

**Source:** Real-world ports of ESS, FoundationStereo, Bi3D, and nvblox.

---

## When to Use This Guide

Use this guide when porting:
- NVIDIA Isaac ROS packages (isaac_ros_*)
- GXF (Graph Execution Framework) based pipelines
- NITROS (NVIDIA Isaac Transport for ROS) message types
- Multi-stage pipelines (preprocessing → inference → postprocessing)
- Computer vision pipelines with decoder/encoder nodes

**Skip this guide** for simple standalone CUDA kernels - use basic hipify workflow instead.

---

## TL;DR - Pipeline Porting Checklist

```bash
# 1. Map complete pipeline (don't miss hidden components)
find . -name "*.cu" -o -name "*.cu.cpp"  # Find ALL CUDA code
# Check: preprocessing, inference, postprocessing, decoders, calibration

# 2. Decide: hipify vs direct HIP
#    1-5 files   → Direct HIP (.hip.cpp)
#    50+ files   → hipify-perl (.cu.hip)

# 3. Port kernels (see sections below for each approach)

# 4. Fix ROS2 Jazzy-specific issues
sed -i 's|cv_bridge\.h|cv_bridge.hpp|g' *.cpp  # .hpp not .h
# Add namespace qualifications

# 5. Build with colcon
colcon build --build-base /tmp/build  # Avoid permission issues

# 6. Validate pipeline
# Check: message fields, camera params, filtering stages, profiling
```

---

## Pipeline Component Discovery

### Problem: Hidden CUDA Kernels

Isaac ROS pipelines often have CUDA code scattered across multiple packages:
- **Main package**: Inference node (e.g., `isaac_ros_ess`)
- **Decoder package**: Postprocessing kernels (e.g., `isaac_ros_dnn_stereo_decoder`)
- **Utility packages**: Preprocessing kernels (e.g., `gxf_isaac_video_buffer_utils`)
- **Encoder packages**: Input formatters

**Don't assume you've found everything after checking the main package!**

### Discovery Workflow

**Step 1: Find ALL `.cu` files in the repository**

```bash
cd <isaac_ros_workspace>

# Comprehensive search
find . -type f \( -name "*.cu" -o -name "*.cu.cpp" -o -name "*.cuh" \) 2>/dev/null

# Example output (ESS ecosystem):
# ./isaac_ros_ess/src/ess_node.cpp        # CPU-only (no kernels)
# ./gxf_isaac_video_buffer_utils/gxf/extensions/video_buffer_utils/gems/video_buffer_thresholder.cu  # ← FOUND
```

**Step 2: Check for decoder/encoder packages**

```bash
# Search for packages with "decoder" or "encoder" in name
find . -type d -name "*decoder*" -o -name "*encoder*"

# Example:
# ./isaac_ros_dnn_stereo_decoder  # ← Contains postprocessing kernels
```

**Step 3: Identify package dependencies**

```bash
# Read package.xml to find dependencies
grep "<depend>" */package.xml | grep -E "isaac|gxf|nitros"
```

**Step 4: Map pipeline stages**

For each Isaac ROS package, identify:

| Stage | Component | Check For |
|-------|-----------|-----------|
| **Preprocessing** | Resize, normalize, color convert | NPP calls, OpenCV GPU, custom kernels |
| **Inference** | Model execution | TensorRT → MIGraphX/ONNX Runtime |
| **Postprocessing** | Filtering, decoding | Disparity filters, confidence thresholds |
| **Message Construction** | ROS message building | Camera calibration integration |
| **Visualization** | Debug outputs | Image encoding, overlay rendering |

**Example: ESS Full Pipeline**

```
isaac_ros_ess (main package)
├── Preprocessing: OpenCV CPU (resize, normalize)
├── Inference: ONNX Runtime + MIGraphX EP
├── Postprocessing:
│   ├── filter_disparity.hip.cpp (confidence + range filtering) ← Custom HIP kernel
│   └── message builder (DisparityImage construction)
└── Decoder package: NONE (filtering in main package)

gxf_isaac_video_buffer_utils (shared library)
└── video_buffer_thresholder.hip.cpp (threshold kernel) ← Shared across packages
```

---

## Direct HIP vs hipify Decision Matrix

### When to Write Direct HIP Code

**Use direct HIP implementation** (.hip.cpp) when:
- ✅ Small codebase (1-5 kernel files)
- ✅ Starting from scratch or heavy refactor needed
- ✅ Want idiomatic, maintainable HIP code
- ✅ Performance-critical kernels needing manual optimization

**Advantages:**
- Cleaner, more readable code
- Proper C++ namespace usage
- Explicit error handling
- Better integration with modern CMake

**File naming convention:**
- `filter_disparity.hip.cpp` - Implementation
- `filter_disparity.hip.hpp` - Header

### When to Use hipify-perl

**Use automated hipify-perl** (.cu.hip) when:
- ✅ Large codebase (50+ files)
- ✅ Complex existing CUDA code
- ✅ Time-constrained porting effort
- ✅ Need to maintain similarity to original CUDA

**See proactive-fixes.md (S67-S71)** for post-hipify automation patterns.

---

## Direct HIP Implementation Pattern

### Complete Example: filter_disparity.hip.cpp (ESS)

**Header file** (`include/isaac_ros_ess/filter_disparity.hip.hpp`):

```cpp
#ifndef ISAAC_ROS_ESS__FILTER_DISPARITY_HIP_HPP_
#define ISAAC_ROS_ESS__FILTER_DISPARITY_HIP_HPP_

#include <hip/hip_runtime.h>
#include <cstdint>

namespace nvidia {
namespace isaac_ros {
namespace ess {

// Host function declaration
hipError_t FilterDisparity(
  float * disparity,
  const uint32_t width,
  const uint32_t height,
  const float min_disparity,
  const float max_disparity,
  hipStream_t stream);

}  // namespace ess
}  // namespace isaac_ros
}  // namespace nvidia

#endif  // ISAAC_ROS_ESS__FILTER_DISPARITY_HIP_HPP_
```

**Implementation file** (`src/filter_disparity.hip.cpp`):

```cpp
#include "isaac_ros_ess/filter_disparity.hip.hpp"

namespace nvidia {
namespace isaac_ros {
namespace ess {
namespace {  // Anonymous namespace for kernel

__global__ void FilterDisparityKernel(
  float * disparity,
  const uint32_t width,
  const uint32_t height,
  const float min_disp,
  const float max_disp)
{
  // 2D thread indexing
  const uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t v = blockIdx.y * blockDim.y + threadIdx.y;
  
  if (u >= width || v >= height) {
    return;  // Out of bounds
  }
  
  const uint32_t idx = v * width + u;
  float d = disparity[idx];
  
  // Filter invalid disparities
  if (!isfinite(d) || d < min_disp || d > max_disp) {
    disparity[idx] = 0.0f;
  }
}

}  // anonymous namespace

// Host function implementation
hipError_t FilterDisparity(
  float * disparity,
  const uint32_t width,
  const uint32_t height,
  const float min_disparity,
  const float max_disparity,
  const hipStream_t stream)
{
  // Define grid/block dimensions
  dim3 threads_per_block{32, 32, 1};
  dim3 blocks{
    (width + threads_per_block.x - 1) / threads_per_block.x,
    (height + threads_per_block.y - 1) / threads_per_block.y,
    1};
  
  // Clear stale errors
  (void)hipGetLastError();
  
  // Launch kernel using hipLaunchKernelGGL (not <<<>>>)
  hipLaunchKernelGGL(
    FilterDisparityKernel,
    blocks,
    threads_per_block,
    0,  // shared memory size
    stream,
    disparity,
    width,
    height,
    min_disparity,
    max_disparity);
  
  return hipGetLastError();
}

}  // namespace ess
}  // namespace isaac_ros
}  // namespace nvidia
```

### Key Direct HIP Patterns

1. **Use `hipLaunchKernelGGL()`** instead of CUDA's `<<<>>>` syntax
2. **Anonymous namespace** for kernels (hides from global scope)
3. **Explicit error checking** with `hipGetLastError()`
4. **Proper C++ namespaces** (not C-style prefixes)
5. **Header/implementation separation** (.hip.hpp / .hip.cpp)
6. **`dim3` for grid/block** (explicit 3D structure)

---

## CMake Build Integration

### Pattern 1: Compile HIP Kernel to Object File

```cmake
# Find hipcc compiler
find_program(HIPCC_EXECUTABLE NAMES hipcc
             PATHS /opt/rocm/bin /opt/rocm-<ver>/bin
             NO_DEFAULT_PATH)

if(NOT HIPCC_EXECUTABLE)
  message(FATAL_ERROR "hipcc not found")
endif()

# Define HIP kernel source
set(HIP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/filter_disparity.hip.cpp)

# Compile kernel to object file (multi-architecture)
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/filter_disparity.hip.o
  COMMAND ${HIPCC_EXECUTABLE}
    --rocm-path=/opt/rocm
    -c -fPIC -O3
    --offload-arch=$GPU_ARCH  # the AMD target
    --offload-arch=$GPU_ARCH  # Phoenix
    --offload-arch=$GPU_ARCH
    --offload-arch=$GPU_ARCH   # MI50
    --offload-arch=$GPU_ARCH   # a wave64 data-center target
    --offload-arch=$GPU_ARCH   # a wave64 data-center target/a wave64 data-center target
    -D__HIP_PLATFORM_AMD__=1
    -I${CMAKE_CURRENT_SOURCE_DIR}/include
    ${HIP_KERNEL_SRC}
    -o ${CMAKE_CURRENT_BINARY_DIR}/filter_disparity.hip.o
  DEPENDS ${HIP_KERNEL_SRC}
  COMMENT "Compiling HIP kernel: filter_disparity"
)

# Create library with HIP object
ament_auto_add_library(${PROJECT_NAME} SHARED
  src/ess_node.cpp
  ${CMAKE_CURRENT_BINARY_DIR}/filter_disparity.hip.o
)

# Force CXX linker (not HIP)
set_target_properties(${PROJECT_NAME} PROPERTIES LINKER_LANGUAGE CXX)
```

### Pattern 2: Shared HIP Kernel Library

For kernels used by multiple packages:

**Library package** (`gxf_isaac_video_buffer_utils/CMakeLists.txt`):

```cmake
cmake_minimum_required(VERSION 3.8)
project(gxf_isaac_video_buffer_utils)

find_package(ament_cmake REQUIRED)
find_program(HIPCC_EXECUTABLE hipcc)

# Compile HIP kernel
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/video_buffer_thresholder.hip.o
  COMMAND ${HIPCC_EXECUTABLE}
    --offload-arch=$GPU_ARCH --offload-arch=$GPU_ARCH --offload-arch=$GPU_ARCH
    -c -fPIC -O3
    ${CMAKE_CURRENT_SOURCE_DIR}/gxf/extensions/video_buffer_utils/gems/video_buffer_thresholder.hip.cpp
    -o ${CMAKE_CURRENT_BINARY_DIR}/video_buffer_thresholder.hip.o
  DEPENDS gxf/extensions/video_buffer_utils/gems/video_buffer_thresholder.hip.cpp
)

# Create STATIC library (shared across packages)
add_library(${PROJECT_NAME} STATIC
  ${CMAKE_CURRENT_BINARY_DIR}/video_buffer_thresholder.hip.o
)

# Export targets for other packages
install(TARGETS ${PROJECT_NAME}
  EXPORT ${PROJECT_NAME}Targets
  ARCHIVE DESTINATION lib
)

ament_export_targets(${PROJECT_NAME}Targets HAS_LIBRARY_TARGET)
ament_package()
```

**Consumer package** (`isaac_ros_ess/CMakeLists.txt`):

```cmake
find_package(gxf_isaac_video_buffer_utils REQUIRED)

ament_auto_add_library(${PROJECT_NAME} SHARED
  src/ess_node.cpp
  ${CMAKE_CURRENT_BINARY_DIR}/filter_disparity.hip.o
)

# Link shared kernel library
target_link_libraries(${PROJECT_NAME}
  gxf_isaac_video_buffer_utils::gxf_isaac_video_buffer_utils
)
```

---

## ROS2 Jazzy-Specific Build Issues

### Issue 1: cv_bridge Header Extension

**Error:**
```
fatal error: cv_bridge/cv_bridge.h: No such file or directory
```

**Root Cause:** ROS2 Jazzy uses `.hpp` extension, not `.h`

**Fix:**
```cpp
// WRONG (ROS2 Foxy/Galactic)
#include <cv_bridge/cv_bridge.h>

// CORRECT (ROS2 Jazzy)
#include <cv_bridge/cv_bridge.hpp>
```

**Automated fix:**
```bash
find . -name "*.cpp" -exec sed -i 's|cv_bridge/cv_bridge\.h|cv_bridge/cv_bridge.hpp|g' {} \;
```

---

### Issue 2: Namespace Qualification

**Error:**
```
error: 'StageProfiler' was not declared in this scope
```

**Root Cause:** Unqualified type names in newer GCC/Clang

**Fix:**
```cpp
// WRONG
StageProfiler profiler_;

// CORRECT
profiling::StageProfiler profiler_;
```

**Other common examples:**
```cpp
// WRONG → CORRECT
DisparityImage msg → stereo_msgs::DisparityImage msg
CameraInfo info → sensor_msgs::CameraInfo info
```

---

### Issue 3: Build Directory Permissions

**Error:**
```
Permission denied: cannot create directory '/workspace/build'
```

**Root Cause:** Docker volume mounts may be read-only or owned by root

**Fix - Use `/tmp` for build artifacts:**
```bash
colcon build \
  --build-base /tmp/build \
  --install-base /tmp/install

source /tmp/install/setup.bash
```

---

### Issue 4: Missing ROS2 Packages

**Error:**
```
Could not find a package configuration file provided by "cv_bridge"
```

**Fix:**
```bash
apt-get update && apt-get install -y \
  ros-jazzy-cv-bridge \
  ros-jazzy-image-transport \
  ros-jazzy-stereo-msgs
```

---

## Pipeline Validation Checklist

After porting, verify:

### 1. Output Message Structure

```cpp
// Check: DisparityImage has all required fields
stereo_msgs::DisparityImage msg;

msg.image.encoding = "32FC1";  // ✅ 32-bit float, single channel
msg.image.height = height_;     // ✅ Populated
msg.image.width = width_;       // ✅ Populated

msg.f = focal_length_;          // ✅ From camera calibration
msg.t = baseline_;              // ✅ From camera calibration
msg.min_disparity = min_disp_;  // ✅ Set
msg.max_disparity = max_disp_;  // ✅ Set
```

### 2. Camera Calibration Integration

```cpp
// Verify camera_info extraction
void ProcessCameraInfo(const sensor_msgs::CameraInfo& info) {
  // Extract focal length from calibration matrix K
  focal_length_ = info.k[0];  // K[0,0]
  
  // Extract baseline from right camera P matrix
  baseline_ = -info.p[3] / info.p[0];  // -P[0,3] / P[0,0]
  
  // Verify non-zero
  assert(focal_length_ > 0.0);
  assert(baseline_ > 0.0);
}
```

### 3. Filtering Stages Present

**ESS Example:**
- ✅ **Confidence filtering**: Removes low-confidence pixels
- ✅ **Range filtering**: Clamps disparities to [min, max]
- ✅ **NaN/Inf filtering**: Replaces invalid values with 0

**Validation:**
```cpp
// Count valid pixels
int valid_pixels = 0;
for (int i = 0; i < total_pixels; i++) {
  if (isfinite(disparity[i]) && disparity[i] > 0.0f) {
    valid_pixels++;
  }
}

// Verify reasonable validity ratio (e.g., >50% for indoor scenes)
float validity_ratio = (float)valid_pixels / total_pixels;
assert(validity_ratio > 0.5);
```

### 4. GPU Memory Management

```cpp
// Check for leaks
hipError_t err;

// Allocate
float* d_disparity = nullptr;
err = hipMalloc(&d_disparity, width * height * sizeof(float));
assert(err == hipSuccess);

// Use
FilterDisparity(d_disparity, width, height, min, max, stream);

// Free
err = hipFree(d_disparity);
assert(err == hipSuccess);
```

### 5. Performance Profiling

**Verify stage breakdown:**

```cpp
// Use ROS2 profiling (or manual timing)
auto start = std::chrono::high_resolution_clock::now();

preprocess();    // Should be a small fraction of the frame budget
auto t1 = std::chrono::high_resolution_clock::now();

inference();     // Model-dependent, and the dominant term for a transformer
auto t2 = std::chrono::high_resolution_clock::now();

postprocess();   // Should be near-negligible
auto t3 = std::chrono::high_resolution_clock::now();

// Log breakdown
RCLCPP_INFO(get_logger(), "Preprocess: %ldms", 
  std::chrono::duration_cast<std::chrono::milliseconds>(t1 - start).count());
RCLCPP_INFO(get_logger(), "Inference: %ldms", 
  std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count());
RCLCPP_INFO(get_logger(), "Postprocess: %ldms", 
  std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count());
```

**Record the breakdown per stage** — the point is the *shape*, not the
absolute numbers, which are yours to measure:

| Pipeline | Preprocess | Inference | Postprocess | Total | FPS |
|----------|-----------|-----------|-------------|-------|-----|
| *(a CNN model, full resolution)* | | | | | |
| *(the same model, reduced resolution)* | | | | | |
| *(a transformer model)* | | | | | |

For a CNN pipeline, inference dominates but preprocess is a real share. For a
transformer, inference dominates so completely that nothing else is worth
measuring — which is itself the finding.

---

## Performance Expectations by Model Architecture

### Convolutional Models (Real-Time Capable)

**ESS, Bi3D, lightweight CNNs**

- **Inference:** single-digit to low-tens of milliseconds, resolution-dependent
- **Total pipeline:** dominated by inference, with preprocess a real share
- **Real-time:** ✅ YES on AMD integrated GPUs

**When NOT real-time:**
- Very high resolution (>1920×1080)
- Complex multi-model ensembles
- Missing MIGraphX optimizations (see ml-inference-porting.md)

### Transformer Models (NOT Real-Time on APUs)

**FoundationStereo, large vision transformers**

- **Inference:** **seconds** — three orders of magnitude above the CNN band
- **Total pipeline:** the same, because inference is everything
- **Real-time:** ❌ NO on integrated GPUs

**Alternatives for real-time:**
- Use CNN-based models (ESS, Bi3D)
- Offload to a discrete or data-center GPU
- Reduce resolution/model size

---

## Troubleshooting

### Build Fails with "Unknown CUDA Architecture"

**Cause:** CMake using `-x hip` flag incorrectly

**Fix:** Use lowercase `find_package(hip)` not `find_package(HIP)`

See build-commands.md "CMake Gotchas" section.

---

### "hip_runtime.h: No such file or directory"

**Cause:** Missing HIP development headers

**Fix:**
```bash
apt-get install -y hip-dev rocm-dev
```

---

### hipStreamSynchronize Hangs

**Cause:** Kernel launch failed silently

**Fix:** Check for errors after every kernel launch
```cpp
hipLaunchKernelGGL(kernel, ...);
hipError_t err = hipGetLastError();
if (err != hipSuccess) {
  fprintf(stderr, "Kernel launch failed: %s\n", hipGetErrorString(err));
}
```

---

### Disparity Output All Zeros

**Possible causes:**
1. ❌ Confidence threshold too high → Lower threshold
2. ❌ Range filter too narrow → Widen [min, max]
3. ❌ Camera calibration incorrect → Verify focal_length and baseline
4. ❌ Kernel not launched → Check `hipGetLastError()`

**Debug:**
```cpp
// Before filtering
float max_disp = *std::max_element(disparity, disparity + size);
printf("Max disparity before filter: %f\n", max_disp);

// After filtering
int valid = std::count_if(disparity, disparity + size, [](float d) { return d > 0.0f; });
printf("Valid pixels after filter: %d / %d\n", valid, size);
```

---

## Source Attribution

Content derived from the depth-generation pipeline porting guides:
- **isaac_ros_dnn_stereo_depth** - Overall methodology
- **isaac_ros_ess** - Direct HIP implementation patterns
- **isaac_ros_foundationstereo** - Performance expectations
- **gxf_isaac_video_buffer_utils** - Shared kernel library pattern

## See Also

- **proactive-fixes.md** (S67-S71) - Post-hipify automation for large codebases
- **ml-inference-porting.md** - ONNX/MIGraphX setup and MIGraphX c76451b build
- **build-commands.md** - Multi-architecture compilation
- **docker-setup.md** - Ubuntu 24.04 and the ROCm release under test environment fixes
