<!--
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# S160: OpenCL-Dialect Ports (shim-header projects)

Some "CUDA" projects are not CUDA. They are written in **OpenCL C**, kept in `.cl` files,
and compiled as CUDA by a shim-header layer that `#define`s the OpenCL spelling onto the
CUDA one. `ohm` (CSIRO occupancy mapping) is the worked example: 3,403 lines of `.cl`
kernel bodies plus a `gputil` shim (`cutil_importcl.h`, `gpu_ext.h`, `cutil_math.h`,
`cutil_atomic.h`, `cutil_decl.h`) that redefines the dialect per backend.

**hipify does not apply.** There is no `.cu` to convert; the kernels are already
backend-neutral. The port is a matter of teaching the *shim* about HIP. Running hipify
over such a tree produces nothing useful and can corrupt the shim.

## Recognising one

```bash
ls **/*.cl 2>/dev/null                      # kernel bodies not in .cu/.cuh
grep -rl '__kernel\|__global \|get_global_id' .     # OpenCL spelling
grep -rn '#define __kernel\|#define __global' .     # ...and a header that redefines it
```

If `__kernel`/`get_global_id` appear *and* a header maps them to `__global__`/`blockIdx`,
this is a shim project.

## The four traps

**1. `__local` collides with HIP's own definition.** HIP's
`hip/amd_detail/device_library_decls.h` defines `__local` as
`__attribute__((address_space(3)))`. OpenCL code uses `__local` as an argument qualifier
that CUDA/HIP simply drop. Undefine HIP's meaning before taking the project's:

```cpp
#if defined(__HIPCC__)
#undef __local
#endif
#define __local            // the project's meaning: nothing
```

**2. nvcc injects the CUDA builtins; hipcc does not.** Shim projects typically never
include a runtime header, because nvcc makes `gridDim`, `blockIdx`, `threadIdx`,
`blockDim` and the vector types visible implicitly. Under hipcc every use is an
undeclared identifier. Add the include *inside the shim*, so every consumer inherits it:

```cpp
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif
```

**3. `math_constants.h` has no guaranteed HIP equivalent.** Probe rather than assume —
`hip/hip_math_constants.h` exists in a ROCm install but not in every HIP-compatible
runtime (notably HIP-CPU, S161):

```cpp
#if defined(__has_include)
#  if __has_include(<hip/hip_math_constants.h>)
#    include <hip/hip_math_constants.h>
#  endif
#endif
```

**4. Dynamic shared memory is spelled through the shim.** OpenCL passes `__local` buffers
as kernel arguments; the CUDA shim re-expresses that as one `extern __shared__` block
carved up by an offset counter:

```cpp
#define LOCAL_MEM_ENABLE()       \
  size_t shared_mem_offset_ = 0; \
  extern __shared__ char shared_mem_[]
#define LOCAL_VAR(TYPE, VAR, SIZE)                   \
  TYPE VAR = (TYPE)&shared_mem_[shared_mem_offset_]; \
  shared_mem_offset_ += (SIZE)
```

The caller must then size the allocation at launch. **Size it from what the kernel
actually indexes, not from the block dimensions** — a kernel that caches a halo writes
`(block + 2)³` elements, not `block³`. Under-allocating is invisible on GPU (the overrun
lands in spare LDS and the result is still correct) and segfaults immediately under
HIP-CPU. See S161; this is exactly the class of bug a CPU backend is good at.

## Also check

- **A shadowing stub directory.** `ohm` carried a `hip_src/gputil/` tree holding 5- and
  19-line stubs of headers whose real versions (437, 523, 203, 214, 56 lines) sat at the
  top level. Whichever the include path reaches first wins, and the stubs reached first.
  Compare file sizes against the upstream snapshot before concluding a shim is "minimal".
- **Vector operator ambiguity** — shim projects always carry a helper-math header. See S157.
- **Half-hipified shim headers** — see S158.

## Cross-references

| Need | See |
|---|---|
| Vector operators duplicating `HIP_vector_type` | S157 |
| Surviving `cuda*` symbols in a converted header | S158 |
| Proving the kernels emit device code | S62 |
| Running the same `.cl` bodies on CPU | S161 |
| Proving a harness would notice an empty kernel | `cuda-hip-unit-testing` UT5 |
