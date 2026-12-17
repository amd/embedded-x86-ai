# Dependency Matrix: CUDA to ROCm

This document maps CUDA libraries and dependencies to their ROCm equivalents.

## Core Libraries

| CUDA Library | ROCm Equivalent | Package Name | CMake Target |
|--------------|-----------------|--------------|--------------|
| CUDA Runtime | HIP Runtime | hip-runtime-amd | `hip::device` |
| CUDA Driver | HIP Driver | hip-runtime-amd | `hip::host` |
| cuBLAS | hipBLAS | hipblas-dev | `roc::hipblas` |
| cuFFT | hipFFT | hipfft-dev | `hip::hipfft` |
| cuRAND | hipRAND | hiprand-dev | `hip::hiprand` |
| cuSPARSE | hipSPARSE | hipsparse-dev | `roc::hipsparse` |
| cuSOLVER | hipSOLVER | hipsolver-dev | `roc::hipsolver` |
| cuDNN | MIOpen | miopen-hip-dev | `MIOpen` |
| NCCL | RCCL | rccl-dev | `rccl` |

## Primitive Libraries

| CUDA Library | ROCm Equivalent | Package Name | CMake Target |
|--------------|-----------------|--------------|--------------|
| CUB | hipCUB | hipcub-dev | `hip::hipcub` |
| Thrust | rocThrust | rocthrust-dev | `roc::rocthrust` |
| - | rocPRIM | rocprim-dev | `roc::rocprim` |

## Header Mappings

| CUDA Header | HIP Header |
|-------------|------------|
| `<cuda_runtime.h>` | `<hip/hip_runtime.h>` |
| `<cuda.h>` | `<hip/hip_runtime_api.h>` |
| `<cuda_fp16.h>` | `<hip/hip_fp16.h>` |
| `<cublas_v2.h>` | `<hipblas/hipblas.h>` |
| `<cufft.h>` | `<hipfft/hipfft.h>` |
| `<curand.h>` | `<hiprand/hiprand.h>` |
| `<curand_kernel.h>` | `<hiprand/hiprand_kernel.h>` |
| `<cooperative_groups.h>` | `<hip/hip_cooperative_groups.h>` |
| `<cuda_texture_types.h>` | `<hip/hip_texture_types.h>` |

## Third-Party Library Compatibility

| Library | CUDA Support | HIP Support | Notes |
|---------|-------------|-------------|-------|
| Eigen | Yes | Yes | Add `-DEIGEN_NO_CUDA` for HIP |
| GLM | Yes | Yes | Works unchanged |
| OpenCV CUDA | Yes | Partial | Use cv::cuda:: modules carefully |
| TensorRT | Yes | No | Use MIGraphX or ONNX Runtime |
| CUTLASS | Yes | No | Use rocWMMA |

## Compiler Flag Mappings

| nvcc Flag | hipcc Equivalent |
|-----------|------------------|
| `-arch=a pre-TMA NVIDIA GPU` | `--offload-arch=$GPU_ARCH` |
| `-gencode` | `--offload-arch=` |
| `-Xcompiler` | Direct pass (no wrapper needed) |
| `-use_fast_math` | `-ffast-math` |
| `-G` (debug) | `-g -O0` |
| `-lineinfo` | `-gline-tables-only` |

## Architecture Mappings

Map by capability. The specific target names are whatever `rocminfo` and
`nvidia-smi --query-gpu=compute_cap` report on the two machines you have.

| Source GPU class | Comparable AMD class | Wavefront | Notes |
|---|---|---|---|
| Early tensor-core data-center | wave64 data-center | 64 | fp64 available on both |
| Modern data-center, fp8 / wide matrix | wave64 data-center | 64 | S67 applies as written |
| Consumer / workstation discrete | wave32 discrete | 32 | see S133 before applying S67 |
| Embedded / integrated SoC | wave32 integrated (APU) | 32 | add the S156 control measurement |
| TMA / async-copy generation | no direct equivalent | — | rewrite, do not translate (S121) |

## CMake Variable Mappings

| CUDA CMake Variable | HIP Equivalent |
|---------------------|----------------|
| `CMAKE_CUDA_COMPILER` | `CMAKE_HIP_COMPILER` or use `hipcc` as CXX |
| `CMAKE_CUDA_ARCHITECTURES` | `CMAKE_HIP_ARCHITECTURES` |
| `CUDA_NVCC_FLAGS` | HIP compile options via target |
| `find_package(CUDA)` | `find_package(hip)` |
| `cuda_add_executable` | `add_executable` (with HIP language) |

## Install Commands

### Ubuntu/Debian

```bash
# Core ROCm
sudo apt install -y rocm-dev hip-runtime-amd

# Math libraries
sudo apt install -y hipblas-dev hipfft-dev hiprand-dev hipsparse-dev hipsolver-dev

# Primitive libraries
sudo apt install -y rocprim-dev hipcub-dev rocthrust-dev

# ML libraries
sudo apt install -y miopen-hip-dev rccl-dev
```

### Docker

All libraries are pre-installed in:
```bash
rocm/dev-ubuntu-24.04:latest
```

Pin a version tag rather than `:latest` — the AMD target requires a current ROCm release,
and a floating tag silently changes the ROCm your extension links against between
builds (S144).
