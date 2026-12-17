<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# S90: Eigen Tensor HIP Stub

Projects that use `unsupported/Eigen/CXX11/Tensor` for N-dimensional tensor operations fail to
compile under HIP because upstream Eigen uses CUDA device intrinsics. Copy this stub header to
your project's include path so it shadows the upstream header.

## Deployment

Copy the header source from the **Header source** section below into your project's include tree:

```bash
mkdir -p /your/project/include/unsupported/Eigen/CXX11
# Paste the header source block below into this file:
vim /your/project/include/unsupported/Eigen/CXX11/Tensor
hipcc -I/your/project/include --offload-arch=$(rocminfo 2>/dev/null | grep -m1 -oE "gfx[0-9a-f]+") your_file.cpp -o out
```

## Supported types

| Type | Description |
|---|---|
| `Eigen::Tensor<T, N>` | N-dimensional tensor (heap-allocated) |
| `Eigen::TensorMap<T>` | View into existing memory (no ownership) |
| `Eigen::DSizes<N>` | Fixed-rank dimension array |
| `Eigen::GpuDevice` | HIP stream wrapper for device execution |
| `Eigen::DefaultDevice` | CPU execution tag |

## Header source

```cpp
#pragma once
// Eigen Tensor HIP-compatible stubs

#include <hip/hip_runtime.h>
#include <cstdint>
#include <array>

namespace Eigen {

enum { ColMajor = 0, RowMajor = 1 };

using Index = std::ptrdiff_t;

struct DefaultDevice {};

struct GpuDevice {
    hipStream_t stream_ = 0;
    GpuDevice() = default;
    GpuDevice(hipStream_t s) : stream_(s) {}
    hipStream_t stream() const { return stream_; }
};

template<Index... Dims>
struct Sizes {
    static constexpr Index count = sizeof...(Dims);
};

template<int N>
struct DSizes {
    Index dims[N];

    __device__ __host__ DSizes() { for (int i = 0; i < N; i++) dims[i] = 0; }
    __device__ __host__ DSizes(Index d0) {
        static_assert(N >= 1, ""); dims[0] = d0;
        for (int i = 1; i < N; i++) dims[i] = 1;
    }
    __device__ __host__ DSizes(Index d0, Index d1) {
        static_assert(N >= 2, ""); dims[0] = d0; dims[1] = d1;
        for (int i = 2; i < N; i++) dims[i] = 1;
    }
    __device__ __host__ DSizes(Index d0, Index d1, Index d2) {
        static_assert(N >= 3, ""); dims[0] = d0; dims[1] = d1; dims[2] = d2;
        for (int i = 3; i < N; i++) dims[i] = 1;
    }
    __device__ __host__ DSizes(Index d0, Index d1, Index d2, Index d3) {
        static_assert(N >= 4, ""); dims[0] = d0; dims[1] = d1; dims[2] = d2; dims[3] = d3;
        for (int i = 4; i < N; i++) dims[i] = 1;
    }
    __device__ __host__ Index operator[](int i) const { return dims[i]; }
    __device__ __host__ Index& operator[](int i) { return dims[i]; }
    __device__ __host__ Index TotalSize() const {
        Index total = 1;
        for (int i = 0; i < N; i++) total *= dims[i];
        return total;
    }
};

template<typename Scalar, int NumDims, int Options = ColMajor, typename IndexType = Index>
class Tensor {
public:
    Scalar* data_ = nullptr;
    DSizes<NumDims> dims_;
    bool owns_data_ = false;

    __device__ __host__ Tensor() {}
    explicit Tensor(Index d0) : dims_(d0) { allocate(); }
    Tensor(Index d0, Index d1) : dims_(d0, d1) { allocate(); }
    Tensor(Index d0, Index d1, Index d2) : dims_(d0, d1, d2) { allocate(); }
    Tensor(Index d0, Index d1, Index d2, Index d3) : dims_(d0, d1, d2, d3) { allocate(); }

    ~Tensor() { if (owns_data_ && data_) delete[] data_; }

    void allocate() {
        Index sz = dims_.TotalSize();
        if (sz > 0) { data_ = new Scalar[sz](); owns_data_ = true; }
    }

    __device__ __host__ Scalar* data() { return data_; }
    __device__ __host__ const Scalar* data() const { return data_; }
    __device__ __host__ Index dimension(int i) const { return dims_[i]; }
    __device__ __host__ const DSizes<NumDims>& dimensions() const { return dims_; }
    __device__ __host__ Index size() const { return dims_.TotalSize(); }
    __device__ __host__ Scalar& operator()(Index i) { return data_[i]; }
    __device__ __host__ const Scalar& operator()(Index i) const { return data_[i]; }
    __device__ __host__ Scalar& operator()(Index i, Index j) { return data_[i + j * dims_[0]]; }
    __device__ __host__ const Scalar& operator()(Index i, Index j) const { return data_[i + j * dims_[0]]; }

    Tensor& setConstant(Scalar v) { Index n = size(); for (Index i = 0; i < n; i++) data_[i] = v; return *this; }
    Tensor& setZero() { return setConstant(Scalar(0)); }

    void resize(const DSizes<NumDims>& d) {
        if (owns_data_ && data_) delete[] data_;
        dims_ = d; allocate();
    }

    template<typename Device>
    Tensor& device(const Device&) { return *this; }
};

template<typename PlainObjectType, int Options = 0>
class TensorMap {
public:
    using Scalar = typename PlainObjectType::Scalar;
    static constexpr int NumDims = PlainObjectType::NumDimensions;
    Scalar* data_;
    DSizes<NumDims> dims_;

    TensorMap(Scalar* data, const DSizes<NumDims>& dims) : data_(data), dims_(dims) {}
    template<typename... Dims>
    TensorMap(Scalar* data, Dims... dims) : data_(data), dims_(dims...) {}

    __device__ __host__ Scalar* data() { return data_; }
    __device__ __host__ const Scalar* data() const { return data_; }
    __device__ __host__ Index dimension(int i) const { return dims_[i]; }
    __device__ __host__ Index size() const { return dims_.TotalSize(); }
    __device__ __host__ Scalar& operator()(Index i) { return data_[i]; }
    __device__ __host__ const Scalar& operator()(Index i) const { return data_[i]; }
};

} // namespace Eigen
```

## Known limitations

- `device()` method is a no-op stub; GPU kernel dispatch is not implemented.
- Contraction and reduction operations are not implemented — only element access and shape queries.
- Targets Eigen 3.4.x ABI; earlier versions may differ in `DSizes` layout.
