#ifndef NVTX_STUB_H
#define NVTX_STUB_H

// Stub for NVTX profiling API - provides no-op implementations for HIP
// NVTX is NVIDIA's profiling API, not critical for sample functionality

#ifdef __HIP_PLATFORM_AMD__

// Define NVTX structures and functions as no-ops
typedef struct nvtxRangeId { int unused; } nvtxRangeId_t;

// Range push/pop functions (no-op)
inline int nvtxRangePushA(const char* message) { return 0; }
inline int nvtxRangePop(void) { return 0; }

// Start/End range functions (no-op)
inline nvtxRangeId_t nvtxRangeStartA(const char* message) {
    nvtxRangeId_t id = {0};
    return id;
}
inline void nvtxRangeEnd(nvtxRangeId_t id) { (void)id; }

// Mark function (no-op)
inline void nvtxMarkA(const char* message) { (void)message; }

#else
// On CUDA, use real NVTX
#include <nvtx3/nvToolsExt.h>
#endif

#endif // NVTX_STUB_H
