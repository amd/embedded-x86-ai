<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# TensorRT to MIGraphX Migration Guide

Guide for migrating NVIDIA TensorRT inference code to AMD MIGraphX or ONNX Runtime with MIGraphX Execution Provider.

**Source:** Real-world migration from NVIDIA Isaac ROS Bi3D library.

---

## Migration Path Options

### Option 1: ONNX Runtime + MIGraphX EP (Recommended)

**Advantages:**
- Cross-platform compatibility (CPU, CUDA, MIGraphX)
- Simpler API than TensorRT
- ONNX model format is hardware-agnostic

**Build requirements:**
```cmake
find_package(onnxruntime REQUIRED)
target_link_libraries(your_target onnxruntime)
```

**Runtime dependencies:**
- ONNX Runtime 1.25.0 or later
- MIGraphX Execution Provider enabled

### Option 2: Direct MIGraphX API

Use when you need low-level control over graph optimization and execution.

---

## Component Mapping

| TensorRT Component | ONNX Runtime Equivalent | Notes |
|-------------------|------------------------|-------|
| `IRuntime` | `Ort::Env` | Environment initialization |
| `ICudaEngine` | `Ort::Session` | Model inference session |
| `IExecutionContext` | `Ort::Session` | Same object handles execution |
| `enqueueV2()` | `Run()` | Synchronous by default |
| Engine file (.engine) | ONNX model (.onnx) | Model serialization format |
| Builder + NetworkDefinition | ONNX export from PyTorch/TF | Model creation |

---

## API Migration Patterns

### 1. Initialization

**TensorRT:**
```cpp
#include <NvInfer.h>
using namespace nvinfer1;

IRuntime* runtime = createInferRuntime(gLogger);
ICudaEngine* engine = runtime->deserializeCudaEngine(modelData, modelSize);
IExecutionContext* context = engine->createExecutionContext();
```

**ONNX Runtime + MIGraphX:**
```cpp
#include <onnxruntime/core/session/onnxruntime_cxx_api.h>

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "inference");
Ort::SessionOptions session_options;
session_options.AppendExecutionProvider_MIGraphX(0);  // Device 0
Ort::Session session(env, model_path, session_options);
```

---

### 2. Input/Output Binding

**TensorRT:**
```cpp
void* buffers[2];  // Input and output
cudaMalloc(&buffers[0], input_size);
cudaMalloc(&buffers[1], output_size);

context->enqueueV2(buffers, stream, nullptr);
```

**ONNX Runtime:**
```cpp
// Create input tensor
std::vector<int64_t> input_shape = {1, 3, 224, 224};
Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(
    OrtArenaAllocator, OrtMemTypeDefault);
Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
    mem_info, input_data, input_size, input_shape.data(), input_shape.size());

// Run inference
auto output_tensors = session.Run(
    Ort::RunOptions{nullptr},
    input_names.data(), &input_tensor, 1,
    output_names.data(), output_names.size()
);
```

---

### 3. HIP Device Memory (Optional)

**Use HIP memory directly with ONNX Runtime:**
```cpp
#include <hip/hip_runtime.h>

// Allocate HIP memory
float* d_input;
hipMalloc(&d_input, input_size * sizeof(float));
hipMemcpyAsync(d_input, h_input, input_size * sizeof(float), 
               hipMemcpyHostToDevice, stream);

// Create tensor on HIP device
Ort::MemoryInfo mem_info("Hip", OrtDeviceAllocator, 0, OrtMemTypeDefault);
Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
    mem_info, d_input, input_size, input_shape.data(), input_shape.size());
```

---

### 4. Async Execution

**TensorRT:**
```cpp
context->enqueueV2(buffers, stream, nullptr);  // Async
```

**ONNX Runtime (async via HIP stream):**
```cpp
// ONNX Runtime Run() is synchronous, but HIP copies can be async
hipMemcpyAsync(d_input, h_input, size, hipMemcpyHostToDevice, stream);
auto output = session.Run(...);  // Blocks until complete
hipMemcpyAsync(h_output, d_output, size, hipMemcpyDeviceToHost, stream);
hipStreamSynchronize(stream);
```

---

## Full Migration Example (Bi3D)

**Before (TensorRT):**
```cpp
class TensorRTInferencer {
    IRuntime* runtime_;
    ICudaEngine* engine_;
    IExecutionContext* context_;
    
    void infer(void** buffers, cudaStream_t stream) {
        context_->enqueueV2(buffers, stream, nullptr);
    }
};
```

**After (ONNX Runtime):**
```cpp
class OnnxRuntimeInferencer {
    Ort::Env env_;
    Ort::Session session_;
    
    void infer(float* input, float* output, hipStream_t stream) {
        // Create input tensor from HIP memory
        Ort::MemoryInfo mem_info("Hip", OrtDeviceAllocator, 0, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, input, input_size_, input_shape_.data(), input_shape_.size());
        
        // Run inference
        std::vector<const char*> input_names = {"input"};
        std::vector<const char*> output_names = {"output"};
        auto output_tensors = session_.Run(
            Ort::RunOptions{nullptr},
            input_names.data(), &input_tensor, 1,
            output_names.data(), 1
        );
        
        // Output is already in device memory if input was on device
        float* output_data = output_tensors[0].GetTensorMutableData<float>();
        hipMemcpyAsync(output, output_data, output_size_ * sizeof(float),
                       hipMemcpyDeviceToDevice, stream);
    }
};
```

---

## Known Issues

### 1. Destructor Segfault (Non-Critical)

**Symptom:** Segmentation fault in `Ort::Session` destructor on program exit.

**Impact:** Does not affect inference correctness or runtime behavior. Only occurs during cleanup.

**Workaround:** None needed - inference works correctly despite exit-time crash.

**Status:** Under investigation with ONNX Runtime team.

---

### 2. Model Optimization

**TensorRT automatically optimizes models.** With ONNX Runtime:

```cpp
session_options.SetGraphOptimizationLevel(
    GraphOptimizationLevel::ORT_ENABLE_ALL);  // Enable all optimizations
```

---

### 3. Precision Control

**TensorRT (FP16):**
```cpp
config->setFlag(BuilderFlag::kFP16);
```

**ONNX Runtime (FP16):**
```cpp
// MIGraphX EP automatically uses FP16 when beneficial
// Or force via model quantization before loading
```

---

## Performance Comparison

**Bi3D inference (AMD target vs NVIDIA baseline):**

| Platform | TensorRT/MIGraphX | Latency | Throughput |
|----------|------------------|---------|------------|
| NVIDIA baseline | TensorRT | | |
| AMD target | ONNX RT + MIGraphX | | |

**Measure both.** In the originating case the ONNX Runtime + MIGraphX path came
out ahead, but that is a property of the model and the two runtimes, not a
general claim — see `cuda-hip-benchmarking`.

---

## Build Integration

**CMakeLists.txt changes:**

```cmake
# Remove TensorRT
# find_package(TensorRT REQUIRED)

# Add ONNX Runtime
find_package(onnxruntime REQUIRED)

target_link_libraries(your_target
    # TensorRT::nvinfer           # Remove
    onnxruntime                    # Add
)

# Optional: Enable MIGraphX backend
target_compile_definitions(your_target PRIVATE
    USE_MIGRAPHX_BACKEND=1
)
```

---

## Testing Checklist

- [ ] Model loads without errors
- [ ] Input/output shapes match expected dimensions
- [ ] Numerical outputs match TensorRT results (±0.1% tolerance)
- [ ] Inference latency meets requirements
- [ ] Memory usage is acceptable
- [ ] Multi-batch inference works (if applicable)
- [ ] GPU utilization is high (>80% for compute-bound models)

---

## Additional Resources

- [ONNX Runtime MIGraphX EP docs](https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html)
- [MIGraphX documentation](https://rocm.docs.amd.com/projects/AMDMIGraphX/en/latest/)
- [ONNX model zoo](https://github.com/onnx/models) - Pre-trained models

---

## Source Attribution

Content derived from NVIDIA Isaac ROS Bi3D porting to AMD ROCm/HIP.
Project: `isaac_ros_depth_segmentation` (Bi3D)
