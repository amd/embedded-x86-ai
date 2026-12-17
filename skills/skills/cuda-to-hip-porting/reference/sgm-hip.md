<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# S92: SGM (Semi-Global Matching) HIP Stub

Stereo vision projects (e.g. plvs, libSGM-based pipelines) include `sgm.hpp` or `libsgm.h` for
disparity computation. This stub provides HIP-compatible template classes and SIMD intrinsics
so the project compiles under ROCm without the full libSGM build dependency.

## Deployment

```bash
cp sgm-hip.h /your/project/include/sgm.hpp
# or, if the project uses libsgm.h:
cp sgm-hip.h /your/project/include/libsgm.h
hipcc -I/your/project/include --offload-arch=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+") your_file.cpp -o out
```

## Supported types

| Type | Description |
|---|---|
| `sgm::getWaveSize()` | Runtime wave size query for host code |
| `sgm::getWaveSizeDevice()` | Device helper returning `warpSize` (32 on wave32 targets, 64 on wave64) |
| `sgm::DeviceBuffer<T>` | GPU memory buffer with move semantics |
| `sgm::CensusTransform<T>` | Census feature extraction stub |
| `sgm::PathAggregation<MAX_DISP>` | 8-path cost aggregation stub |
| `sgm::WinnerTakesAll<MAX_DISP>` | Disparity extraction stub |
| `sgm::SemiGlobalMatching<T, MAX_DISP>` | Main SGM pipeline class |
| `sgm::DynamicProgramming<BLOCK, SUBGROUP>` | DP cost aggregation template |
| `sgm::__vminu2/4`, `__vmaxu2/4`, `__vcmpgtu2/4` | SIMD intrinsics for cost comparison |

## Header source

```cpp
#pragma once
// Semi-Global Matching HIP-compatible stubs
// Provides SIMD intrinsics and SGM templates for stereo matching

#include <hip/hip_runtime.h>
#include <cstdint>

namespace sgm {

// Type definitions
using feature_type = uint64_t;
using cost_type = uint8_t;
using cost_sum_type = uint16_t;
using output_type = uint16_t;

// Constants
constexpr int MAX_DISPARITY = 256;
constexpr int PATHS = 8;  // 8-path SGM
constexpr int BLOCK_SIZE = 256;

// Wave size handling for portability across wave32 and wave64 targets
// - Device code: use built-in warpSize (runtime value, always correct)
// - Host code: use getWaveSize() to query the device

// Helper to get wave size at runtime (for host code)
inline int getWaveSize() {
    int waveSize = 32;
#if defined(__HIP_PLATFORM_AMD__)
    hipDeviceGetAttribute(&waveSize, hipDeviceAttributeWarpSize, 0);
#endif
    return waveSize;
}

// Device helper that returns warpSize (use this in kernels)
__device__ __forceinline__ int getWaveSizeDevice() {
    return warpSize;  // Built-in: 32 on wave32 targets, 64 on wave64
}

// 2-element uint16 SIMD intrinsics
__device__ inline uint32_t __vcmpgtu2(uint32_t x, uint32_t y) {
    uint16_t x0 = x & 0xFFFF;
    uint16_t y0 = y & 0xFFFF;
    uint16_t x1 = (x >> 16) & 0xFFFF;
    uint16_t y1 = (y >> 16) & 0xFFFF;
    uint32_t result = 0;
    if (x0 > y0) result |= 0xFFFF;
    if (x1 > y1) result |= 0xFFFF0000;
    return result;
}

__device__ inline uint32_t __vminu2(uint32_t x, uint32_t y) {
    uint16_t x0 = x & 0xFFFF;
    uint16_t y0 = y & 0xFFFF;
    uint16_t x1 = (x >> 16) & 0xFFFF;
    uint16_t y1 = (y >> 16) & 0xFFFF;
    return (min(x0, y0)) | ((uint32_t)min(x1, y1) << 16);
}

__device__ inline uint32_t __vmaxu2(uint32_t x, uint32_t y) {
    uint16_t x0 = x & 0xFFFF;
    uint16_t y0 = y & 0xFFFF;
    uint16_t x1 = (x >> 16) & 0xFFFF;
    uint16_t y1 = (y >> 16) & 0xFFFF;
    return (max(x0, y0)) | ((uint32_t)max(x1, y1) << 16);
}

// 4-element uint8 SIMD intrinsics
__device__ inline uint32_t __vcmpgtu4(uint32_t x, uint32_t y) {
    uint8_t x0 = x & 0xFF, y0 = y & 0xFF;
    uint8_t x1 = (x >> 8) & 0xFF, y1 = (y >> 8) & 0xFF;
    uint8_t x2 = (x >> 16) & 0xFF, y2 = (y >> 16) & 0xFF;
    uint8_t x3 = (x >> 24) & 0xFF, y3 = (y >> 24) & 0xFF;
    uint32_t r = 0;
    if (x0 > y0) r |= 0xFF;
    if (x1 > y1) r |= 0xFF00;
    if (x2 > y2) r |= 0xFF0000;
    if (x3 > y3) r |= 0xFF000000;
    return r;
}

__device__ inline uint32_t __vminu4(uint32_t x, uint32_t y) {
    uint8_t x0 = x & 0xFF, y0 = y & 0xFF;
    uint8_t x1 = (x >> 8) & 0xFF, y1 = (y >> 8) & 0xFF;
    uint8_t x2 = (x >> 16) & 0xFF, y2 = (y >> 16) & 0xFF;
    uint8_t x3 = (x >> 24) & 0xFF, y3 = (y >> 24) & 0xFF;
    return min(x0,y0) | ((uint32_t)min(x1,y1)<<8) | ((uint32_t)min(x2,y2)<<16) | ((uint32_t)min(x3,y3)<<24);
}

__device__ inline uint32_t __vmaxu4(uint32_t x, uint32_t y) {
    uint8_t x0 = x & 0xFF, y0 = y & 0xFF;
    uint8_t x1 = (x >> 8) & 0xFF, y1 = (y >> 8) & 0xFF;
    uint8_t x2 = (x >> 16) & 0xFF, y2 = (y >> 16) & 0xFF;
    uint8_t x3 = (x >> 24) & 0xFF, y3 = (y >> 24) & 0xFF;
    return max(x0,y0) | ((uint32_t)max(x1,y1)<<8) | ((uint32_t)max(x2,y2)<<16) | ((uint32_t)max(x3,y3)<<24);
}

// Dynamic programming template for path aggregation
template<int BLOCK_SIZE_, int SUBGROUP_SIZE_>
class DynamicProgramming {
public:
    cost_type costs[MAX_DISPARITY / BLOCK_SIZE_];
    cost_type min_cost;

    __device__ void init() { min_cost = 255; }
    __device__ void update(int d, cost_type cost, cost_type penalty) {
        costs[d] = cost;
        if (cost < min_cost) min_cost = cost;
    }
    __device__ cost_type get_cost(int d) const { return costs[d]; }
};

// Store/load functions
template<int N>
__device__ void store_uint8_vector(uint8_t* dst, int offset, const uint8_t* src) {
    for (int i = 0; i < N; i++) {
        dst[offset + i] = src[i];
    }
}

template<int N>
__device__ void store_uint16_vector(uint16_t* dst, int offset, const uint16_t* src) {
    for (int i = 0; i < N; i++) {
        dst[offset + i] = src[i];
    }
}

template<int N>
__device__ void load_uint8_vector(uint8_t* dst, const uint8_t* src, int offset) {
    for (int i = 0; i < N; i++) {
        dst[i] = src[offset + i];
    }
}

template<int N>
__device__ void load_uint8_vector(uint8_t* dst, const uint8_t* src) {
    for (int i = 0; i < N; i++) {
        dst[i] = src[i];
    }
}

// GPU memory buffer
template<typename T>
class DeviceBuffer {
public:
    T* data_ = nullptr;
    size_t size_ = 0;

    DeviceBuffer() = default;

    explicit DeviceBuffer(size_t n) : size_(n) {
        hipMalloc(&data_, n * sizeof(T));
        hipMemset(data_, 0, n * sizeof(T));
    }

    ~DeviceBuffer() {
        if (data_) hipFree(data_);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept {
        data_ = other.data_; size_ = other.size_;
        other.data_ = nullptr; other.size_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (data_) hipFree(data_);
            data_ = other.data_; size_ = other.size_;
            other.data_ = nullptr; other.size_ = 0;
        }
        return *this;
    }

    T* data() { return data_; }
    const T* data() const { return data_; }
    size_t size() const { return size_; }

    void resize(size_t n) {
        if (n != size_) {
            if (data_) hipFree(data_);
            size_ = n;
            hipMalloc(&data_, n * sizeof(T));
            hipMemset(data_, 0, n * sizeof(T));
        }
    }
};

// Census Transform
template<typename T>
class CensusTransform {
public:
    DeviceBuffer<feature_type> feature_buffer_;
    int width_ = 0, height_ = 0;

    CensusTransform() = default;

    void enqueue(const T* src, feature_type* dst, int width, int height, hipStream_t stream = 0) {
        width_ = width; height_ = height;
    }
};

// Path Aggregation
template<int MAX_DISP>
class PathAggregation {
public:
    DeviceBuffer<cost_sum_type> cost_buffer_;

    void enqueue(const feature_type* left, const feature_type* right,
                 cost_sum_type* costs, int width, int height,
                 int path, hipStream_t stream = 0) {
    }
};

// Winner Takes All
template<int MAX_DISP>
class WinnerTakesAll {
public:
    void enqueue(const cost_sum_type* costs, output_type* disparity,
                 int width, int height, float uniqueness = 0.95f,
                 hipStream_t stream = 0) {
    }
};

// Main SGM class
template<typename T, int MAX_DISP = 256>
class SemiGlobalMatching {
public:
    class Impl {
    public:
        DeviceBuffer<T> input_left_;
        DeviceBuffer<T> input_right_;
        DeviceBuffer<feature_type> feature_left_;
        DeviceBuffer<feature_type> feature_right_;
        DeviceBuffer<cost_sum_type> costs_;

        CensusTransform<T> census_;
        PathAggregation<MAX_DISP> path_[PATHS];
        WinnerTakesAll<MAX_DISP> wta_;

        int width_ = 0, height_ = 0;

        void compute(output_type* disparity, const T* left, const T* right,
                     int width, int height, hipStream_t stream = 0) {
            width_ = width; height_ = height;
        }
    };

    Impl impl_;

    SemiGlobalMatching() = default;

    void execute(output_type* disparity, const T* left, const T* right,
                 int width, int height) {
        impl_.compute(disparity, left, right, width, height);
    }
};

} // namespace sgm
```

## Known limitations

- All `enqueue`/`compute` methods are stubs — actual SGM kernel logic is not implemented.
- This stub enables compilation only; correct disparity output requires the full libSGM build.
- `MAX_DISP` template parameter defaults to 256; match the value used in your project.
- SIMD intrinsics (`__vminu4`, etc.) emulate CUDA's packed-byte operations via scalar code.
- **Wave size:** Use `warpSize` or `getWaveSizeDevice()` in kernels, `getWaveSize()` on host. Auto-detects: 32 on a wave32 target, 64 on wave64.
