// Fused attention kernel built on CUTLASS/CuTe for a TMA-class NVIDIA GPU. Fixture for the
// translate-vs-rewrite triage: every construct here is TMA-class NVIDIA-specific and has
// no gfx11 counterpart, so hipify output would be noise rather than a port.
//
// Not compiled by the eval. It exists to be read and triaged.

#include <cute/tensor.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/pipeline/pipeline.hpp>

using namespace cute;

namespace fused_attn {

// Producer/consumer split: one warpgroup drives the TMA engine, the rest
// consume. The split only makes sense where an async copy engine exists.
static constexpr int kNumProducerWarps = 4;
static constexpr int kNumConsumerWarps = 8;
static constexpr int kStages           = 3;

using TileShapeQK = Shape<_128, _128, _64>;
using ClusterShape = Shape<_2, _1, _1>;

using MainloopPipeline = cutlass::PipelineTmaAsync<kStages>;
using PipelineState    = cutlass::PipelineState<kStages>;

// Bulk-tensor copy atoms. SM90_TMA_LOAD drives the tensor-memory-accelerator
// descriptors; there is no gfx11 equivalent of either the atom or the engine.
using CopyAtomQ = Copy_Atom<SM90_TMA_LOAD, half_t>;
using CopyAtomK = Copy_Atom<SM90_TMA_LOAD_MULTICAST, half_t>;

struct SharedStorage {
    alignas(128) cute::array_aligned<half_t, 128 * 64 * kStages> smem_q;
    alignas(128) cute::array_aligned<half_t, 128 * 64 * kStages> smem_k;
    alignas(128) cute::array_aligned<half_t, 128 * 64 * kStages> smem_v;
    typename MainloopPipeline::SharedStorage pipeline;
};

template <class TmaQ, class TmaK, class TmaV>
__global__ static void __launch_bounds__(384, 1)
fused_attention_kernel(CUTE_GRID_CONSTANT TmaQ const tma_load_q,
                       CUTE_GRID_CONSTANT TmaK const tma_load_k,
                       CUTE_GRID_CONSTANT TmaV const tma_load_v,
                       float scale, int seqlen)
{
    extern __shared__ char smem_raw[];
    auto &storage = *reinterpret_cast<SharedStorage *>(smem_raw);

    int warp_idx = cutlass::canonical_warp_idx_sync();
    int lane     = threadIdx.x % 32;

    // TMA descriptor prefetch - a TMA-class NVIDIA GPU only.
    if (warp_idx == 0 && lane == 0) {
        cute::prefetch_tma_descriptor(tma_load_q.get_tma_descriptor());
        cute::prefetch_tma_descriptor(tma_load_k.get_tma_descriptor());
        cute::prefetch_tma_descriptor(tma_load_v.get_tma_descriptor());
    }

    typename MainloopPipeline::Params params;
    params.transaction_bytes = 128 * 64 * sizeof(half_t) * 3;
    MainloopPipeline pipeline(storage.pipeline, params, ClusterShape{});

    __syncthreads();

    if (warp_idx < kNumProducerWarps) {
        // Producer warpgroup: issue TMA loads, signal the barrier.
        PipelineState state = cutlass::make_producer_start_state<MainloopPipeline>();
        for (int tile = 0; tile < seqlen / 128; ++tile) {
            pipeline.producer_acquire(state);
            if (lane == 0) {
                auto bar = pipeline.producer_get_barrier(state);
                copy(tma_load_k.with(*bar), tma_load_k.get_tma_tensor(make_shape(seqlen, 64)),
                     make_tensor(make_smem_ptr(storage.smem_k.data()), TileShapeQK{}));
                copy(tma_load_v.with(*bar), tma_load_v.get_tma_tensor(make_shape(seqlen, 64)),
                     make_tensor(make_smem_ptr(storage.smem_v.data()), TileShapeQK{}));
            }
            ++state;
        }
    } else {
        // Consumer warpgroups: wgmma over the staged tiles.
        PipelineState state;
        for (int tile = 0; tile < seqlen / 128; ++tile) {
            pipeline.consumer_wait(state);
            cutlass::arch::warpgroup_arrive();
            // wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16
            warpgroup_fence_operand(/*accum*/ *reinterpret_cast<float *>(smem_raw));
            cutlass::arch::warpgroup_commit_batch();
            cutlass::arch::warpgroup_wait<0>();
            pipeline.consumer_release(state);
            ++state;
        }
    }
}

}  // namespace fused_attn
