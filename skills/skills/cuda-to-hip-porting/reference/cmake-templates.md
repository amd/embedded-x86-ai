# CMake Templates for HIP Projects

Ready-to-use CMake configurations for various HIP project types.

## Basic Standalone Application

```cmake
cmake_minimum_required(VERSION 3.21)
project(MyApp LANGUAGES CXX HIP)

find_package(hip REQUIRED)

set(GPU_TARGETS "$ENV{GPU_TARGETS}" CACHE STRING "GPU architectures")

add_executable(myapp main.hip)
target_link_libraries(myapp hip::device)
target_compile_options(myapp PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${GPU_TARGETS}>
)
```

## Shared Library

```cmake
cmake_minimum_required(VERSION 3.21)
project(MyLib LANGUAGES CXX HIP)

find_package(hip REQUIRED)

set(GPU_TARGETS "$ENV{GPU_TARGETS}" CACHE STRING "GPU architectures")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(mylib SHARED
    src/kernel1.hip
    src/kernel2.hip
    src/utils.cpp
)

target_link_libraries(mylib PUBLIC hip::device)
target_include_directories(mylib PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_options(mylib PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${GPU_TARGETS}>
)

# Install
install(TARGETS mylib LIBRARY DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
```

## With rocPRIM, hipCUB, and rocThrust

```cmake
cmake_minimum_required(VERSION 3.21)
project(MyProject LANGUAGES CXX HIP)

find_package(hip REQUIRED)
find_package(rocprim REQUIRED)
find_package(hipcub REQUIRED)
find_package(rocthrust REQUIRED)

set(GPU_TARGETS "$ENV{GPU_TARGETS}" CACHE STRING "GPU architectures")

add_executable(myapp main.hip)

target_link_libraries(myapp
    hip::device
    roc::rocprim
    hip::hipcub
    roc::rocthrust
)

target_compile_definitions(myapp PRIVATE
    THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_HIP
)

target_compile_options(myapp PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${GPU_TARGETS}>
)
```

## With Math Libraries (hipBLAS, hipFFT)

```cmake
cmake_minimum_required(VERSION 3.21)
project(MathApp LANGUAGES CXX HIP)

find_package(hip REQUIRED)
find_package(hipblas REQUIRED)
find_package(hipfft REQUIRED)
find_package(hiprand REQUIRED)

set(GPU_TARGETS "$ENV{GPU_TARGETS}" CACHE STRING "GPU architectures")

add_executable(mathapp main.hip)

target_link_libraries(mathapp
    hip::device
    roc::hipblas
    hip::hipfft
    hip::hiprand
)

target_compile_options(mathapp PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${GPU_TARGETS}>
)
```

## PyTorch C++ Extension

```cmake
cmake_minimum_required(VERSION 3.21)
project(TorchHIPExtension LANGUAGES CXX HIP)

find_package(hip REQUIRED)
find_package(Torch REQUIRED)

set(GPU_TARGETS "$ENV{GPU_TARGETS}" CACHE STRING "GPU architectures")

add_library(torch_hip_ext SHARED
    csrc/extension.hip
    csrc/kernels.hip
)

target_link_libraries(torch_hip_ext
    hip::device
    ${TORCH_LIBRARIES}
)

target_include_directories(torch_hip_ext PRIVATE
    ${TORCH_INCLUDE_DIRS}
)

target_compile_definitions(torch_hip_ext PRIVATE
    __HIP_PLATFORM_AMD__
)

target_compile_options(torch_hip_ext PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${GPU_TARGETS}>
    $<$<COMPILE_LANGUAGE:HIP>:-w>
)

# Python extension naming
set_target_properties(torch_hip_ext PROPERTIES
    PREFIX ""
    OUTPUT_NAME "torch_hip_ext"
)
```

## With Stub Headers for Missing Dependencies

```cmake
cmake_minimum_required(VERSION 3.21)
project(StubProject LANGUAGES CXX HIP)

find_package(hip REQUIRED)

set(GPU_TARGETS "$ENV{GPU_TARGETS}" CACHE STRING "GPU architectures")

# Include stub headers before system headers
include_directories(BEFORE
    ${PROJECT_SOURCE_DIR}/deps/include
)

include_directories(
    ${PROJECT_SOURCE_DIR}
    /opt/rocm/include
    /usr/include/eigen3
)

add_compile_definitions(
    __HIP_PLATFORM_AMD__
)

file(GLOB_RECURSE HIP_SOURCES "${PROJECT_SOURCE_DIR}/src/*.hip")

add_library(hip_lib OBJECT ${HIP_SOURCES})
target_link_libraries(hip_lib PUBLIC hip::device)
target_compile_options(hip_lib PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${GPU_TARGETS}>
    $<$<COMPILE_LANGUAGE:HIP>:-w>
)
```

## Multi-Architecture Build

```cmake
cmake_minimum_required(VERSION 3.21)
project(MultiArchApp LANGUAGES CXX HIP)

find_package(hip REQUIRED)

# Build for multiple architectures
set(GPU_TARGETS "$ENV{GPU_TARGETS}" CACHE STRING "GPU architectures")

add_executable(multiarch_app main.hip)
target_link_libraries(multiarch_app hip::device)

# Create compile flags for each architecture
foreach(ARCH ${GPU_TARGETS})
    target_compile_options(multiarch_app PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${ARCH}>
    )
endforeach()
```

## Testing with CTest

```cmake
cmake_minimum_required(VERSION 3.21)
project(TestedProject LANGUAGES CXX HIP)

find_package(hip REQUIRED)
enable_testing()

set(GPU_TARGETS "$ENV{GPU_TARGETS}" CACHE STRING "GPU architectures")

# Main library
add_library(mylib src/kernels.hip)
target_link_libraries(mylib hip::device)

# Test executable
add_executable(test_kernels tests/test_kernels.hip)
target_link_libraries(test_kernels mylib hip::device)

# Register tests
add_test(NAME kernel_test COMMAND test_kernels)
set_tests_properties(kernel_test PROPERTIES
    ENVIRONMENT "HSA_OVERRIDE_GFX_VERSION=11.5.1"
)
```

## Hybrid C++/HIP Project

```cmake
cmake_minimum_required(VERSION 3.21)
project(HybridProject LANGUAGES CXX HIP)

find_package(hip REQUIRED)

set(GPU_TARGETS "$ENV{GPU_TARGETS}" CACHE STRING "GPU architectures")

# CPU-only library
add_library(cpu_lib
    src/cpu_utils.cpp
    src/data_processing.cpp
)

# GPU library
add_library(gpu_lib
    src/gpu_kernels.hip
    src/gpu_memory.hip
)
target_link_libraries(gpu_lib hip::device)
target_compile_options(gpu_lib PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${GPU_TARGETS}>
)

# Main executable links both
add_executable(hybrid_app src/main.cpp)
target_link_libraries(hybrid_app cpu_lib gpu_lib)
```

## Cross-Platform (CUDA/HIP)

```cmake
cmake_minimum_required(VERSION 3.21)
project(CrossPlatform LANGUAGES CXX)

option(USE_HIP "Use HIP instead of CUDA" ON)

if(USE_HIP)
    enable_language(HIP)
    find_package(hip REQUIRED)
    set(GPU_RUNTIME hip::device)
    set(GPU_ARCH "$ENV{GPU_ARCH}")
    add_compile_definitions(__HIP_PLATFORM_AMD__)
else()
    enable_language(CUDA)
    set(GPU_RUNTIME CUDA::cudart)
    set(GPU_ARCH "80")
endif()

# Source files (use .cu for CUDA, .hip for HIP)
if(USE_HIP)
    set(GPU_SOURCES src/kernels.hip)
else()
    set(GPU_SOURCES src/kernels.cu)
endif()

add_executable(crossplatform_app ${GPU_SOURCES} src/main.cpp)
target_link_libraries(crossplatform_app ${GPU_RUNTIME})

if(USE_HIP)
    target_compile_options(crossplatform_app PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${GPU_ARCH}>
    )
else()
    set_target_properties(crossplatform_app PROPERTIES
        CUDA_ARCHITECTURES ${GPU_ARCH}
    )
endif()
```

## S103–S104: CMake Integration Patterns

The two patterns the templates above are built from, named so they can be cited
from a port review.

| ID | Pattern | Description |
|----|---------|-------------|
| S103 | HIP kernel compilation | Use hipcc with `add_custom_command`; create static `.a` library with `LINKER_LANGUAGE CXX` |
| S104 | OpenCV integration | Install `libopencv-dev`; use `pkg-config --cflags/--libs opencv4` or `find_package(OpenCV REQUIRED)` |
