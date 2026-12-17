#ifndef HIP_CG_REDUCE_H
#define HIP_CG_REDUCE_H

#include <hip/hip_cooperative_groups.h>

namespace cooperative_groups {

// Warp-level reduction using shuffle intrinsics
// Compatible with both wave32 and wave64 architectures

// 2-argument version (assumes plus operation)
template<typename T>
__device__ T reduce(const thread_block_tile<32>& tile, T value) {
    #if defined(__HIP_PLATFORM_AMD__)
    // AMD: Reduce within 32-thread tile using shuffle
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down(value, offset, 32);
    }

    // Note: For wave64, the tile is still 32 threads, so no extra level needed
    // The thread_block_tile<32> guarantees we're working with 32 threads
    #else
    // NVIDIA: Use warp32 reduction with sync
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    #endif

    return value;
}

// 3-argument version with custom binary operation
template<typename T, typename BinaryOp>
__device__ T reduce(const thread_block_tile<32>& tile, T value, BinaryOp op) {
    #if defined(__HIP_PLATFORM_AMD__)
    // AMD: Reduce within 32-thread tile using shuffle and custom op
    for (int offset = 16; offset > 0; offset /= 2) {
        T other = __shfl_down(value, offset, 32);
        value = op(value, other);
    }
    #else
    // NVIDIA: Use warp32 reduction with sync and custom op
    for (int offset = 16; offset > 0; offset /= 2) {
        T other = __shfl_down_sync(0xffffffff, value, offset);
        value = op(value, other);
    }
    #endif

    return value;
}

// Support for 64-thread tiles (for wave64) - 2-argument version
template<typename T>
__device__ T reduce(const thread_block_tile<64>& tile, T value) {
    #if defined(__HIP_PLATFORM_AMD__)
    // Full 64-thread reduction using shuffle intrinsics
    // Start at offset=32 to reduce all 64 threads
    for (int offset = 32; offset > 0; offset /= 2) {
        value += __shfl_down(value, offset, 64);
    }
    #else
    // NVIDIA doesn't have wave64, this shouldn't be called
    // But provide a fallback using 64-thread reduction
    for (int offset = 32; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffffffffff, value, offset);
    }
    #endif

    return value;
}

// Support for 64-thread tiles (for wave64) - 3-argument version with custom op
template<typename T, typename BinaryOp>
__device__ T reduce(const thread_block_tile<64>& tile, T value, BinaryOp op) {
    #if defined(__HIP_PLATFORM_AMD__)
    // Full 64-thread reduction using shuffle intrinsics with custom op
    // Start at offset=32 to reduce all 64 threads
    for (int offset = 32; offset > 0; offset /= 2) {
        T other = __shfl_down(value, offset, 64);
        value = op(value, other);
    }
    #else
    // NVIDIA fallback
    for (int offset = 32; offset > 0; offset /= 2) {
        T other = __shfl_down_sync(0xffffffffffffffff, value, offset);
        value = op(value, other);
    }
    #endif

    return value;
}

// Generic reduce for coalesced_group (used by binary_partition)
template<typename T, typename BinaryOp, typename Group>
__device__ T reduce(const Group& group, T value, BinaryOp op) {
    #if defined(__HIP_PLATFORM_AMD__)
    // Generic reduction for any group size using shuffle
    unsigned int lane = group.thread_rank();
    unsigned int size = group.size();

    // Find the next power of 2 <= size for reduction
    for (unsigned int offset = size / 2; offset > 0; offset /= 2) {
        T other = group.shfl_down(value, offset);
        if (lane < offset) {
            value = op(value, other);
        }
    }
    #else
    // NVIDIA version using group shuffle
    unsigned int lane = group.thread_rank();
    unsigned int size = group.size();

    for (unsigned int offset = size / 2; offset > 0; offset /= 2) {
        T other = group.shfl_down(value, offset);
        if (lane < offset) {
            value = op(value, other);
        }
    }
    #endif

    return value;
}

// Add operation for reduction (for compatibility with CUDA CG)
template<typename T>
struct plus {
    __device__ T operator()(const T& a, const T& b) const { return a + b; }
};

// Min operation
template<typename T>
struct less {
    __device__ T operator()(const T& a, const T& b) const { return (a < b) ? a : b; }
};

// Max operation
template<typename T>
struct greater {
    __device__ T operator()(const T& a, const T& b) const { return (a > b) ? a : b; }
};

} // namespace cooperative_groups

#endif // HIP_CG_REDUCE_H
