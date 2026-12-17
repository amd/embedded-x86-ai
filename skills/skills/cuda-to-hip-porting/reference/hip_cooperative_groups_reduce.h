#ifndef HIP_COOPERATIVE_GROUPS_REDUCE_H
#define HIP_COOPERATIVE_GROUPS_REDUCE_H

// Simple cooperative groups reduce - wraps hip_cg_reduce.h
// Use this for basic cg::reduce(group, value, cg::plus<T>()) patterns
// For full functionality (tile32/tile64 specializations), use hip_cg_reduce.h instead

#include "hip_cg_reduce.h"

// This header simply includes the full implementation from hip_cg_reduce.h
// No additional definitions needed - everything is in hip_cg_reduce.h

#endif // HIP_COOPERATIVE_GROUPS_REDUCE_H
