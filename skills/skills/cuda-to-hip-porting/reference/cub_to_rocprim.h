#ifndef CUB_TO_ROCPRIM_H
#define CUB_TO_ROCPRIM_H

// CUB to rocPRIM compatibility layer for HIP
// Maps CUB device class API to rocPRIM free function API

#ifdef __HIP_PLATFORM_AMD__

#include <rocprim/rocprim.hpp>

namespace cub {
    // Wrapper for DeviceScan operations
    struct DeviceScan {
        template<typename InputIteratorT, typename OutputIteratorT>
        static hipError_t ExclusiveSum(
            void* d_temp_storage,
            size_t& temp_storage_bytes,
            InputIteratorT d_in,
            OutputIteratorT d_out,
            int num_items,
            hipStream_t stream = 0) {
            return rocprim::exclusive_scan(
                d_temp_storage, temp_storage_bytes,
                d_in, d_out, 0, num_items,
                rocprim::plus<>(), stream);
        }

        template<typename InputIteratorT, typename OutputIteratorT, typename ScanOpT, typename InitValueT>
        static hipError_t ExclusiveScan(
            void* d_temp_storage,
            size_t& temp_storage_bytes,
            InputIteratorT d_in,
            OutputIteratorT d_out,
            ScanOpT scan_op,
            InitValueT init_value,
            int num_items,
            hipStream_t stream = 0) {
            return rocprim::exclusive_scan(
                d_temp_storage, temp_storage_bytes,
                d_in, d_out, init_value, num_items,
                scan_op, stream);
        }

        template<typename InputIteratorT, typename OutputIteratorT>
        static hipError_t InclusiveSum(
            void* d_temp_storage,
            size_t& temp_storage_bytes,
            InputIteratorT d_in,
            OutputIteratorT d_out,
            int num_items,
            hipStream_t stream = 0) {
            return rocprim::inclusive_scan(
                d_temp_storage, temp_storage_bytes,
                d_in, d_out, num_items,
                rocprim::plus<>(), stream);
        }
    };

    // Wrapper for DeviceReduce operations
    struct DeviceReduce {
        template<typename InputIteratorT, typename OutputIteratorT>
        static hipError_t Sum(
            void* d_temp_storage,
            size_t& temp_storage_bytes,
            InputIteratorT d_in,
            OutputIteratorT d_out,
            int num_items,
            hipStream_t stream = 0) {
            return rocprim::reduce(
                d_temp_storage, temp_storage_bytes,
                d_in, d_out, 0, num_items,
                rocprim::plus<>(), stream);
        }

        template<typename InputIteratorT, typename OutputIteratorT, typename ReductionOpT, typename T>
        static hipError_t Reduce(
            void* d_temp_storage,
            size_t& temp_storage_bytes,
            InputIteratorT d_in,
            OutputIteratorT d_out,
            int num_items,
            ReductionOpT reduction_op,
            T init,
            hipStream_t stream = 0) {
            return rocprim::reduce(
                d_temp_storage, temp_storage_bytes,
                d_in, d_out, init, num_items,
                reduction_op, stream);
        }
    };

    // Wrapper for DeviceSelect operations
    struct DeviceSelect {
        template<typename InputIteratorT, typename FlagIterator, typename OutputIteratorT, typename NumSelectedIteratorT>
        static hipError_t Flagged(
            void* d_temp_storage,
            size_t& temp_storage_bytes,
            InputIteratorT d_in,
            FlagIterator d_flags,
            OutputIteratorT d_out,
            NumSelectedIteratorT d_num_selected_out,
            int num_items,
            hipStream_t stream = 0) {
            return rocprim::select(
                d_temp_storage, temp_storage_bytes,
                d_in, d_flags, d_out, d_num_selected_out,
                num_items, stream);
        }
    };

    // Import rocPRIM types and operations directly into cub namespace
    using rocprim::plus;
    using rocprim::minus;
    using rocprim::multiplies;
    using rocprim::maximum;
    using rocprim::minimum;
}

#else

// On CUDA/NVIDIA platforms, use native CUB
#include <cub/cub.cuh>

#endif

#endif // CUB_TO_ROCPRIM_H
