#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""
wmma_layout_probe.py

Validate the rocWMMA 16x16x16 fragment configurations a kernel depends on,
against torch.matmul, before wiring them into the kernel (S132).

A misread fragment layout does not crash - it produces plausible-looking wrong
numbers, discovered later as a whole-kernel output diff with dozens of candidate
causes. Four small matmuls here localize it immediately.

Usage:
    python3 wmma_layout_probe.py                 # all cases, padded ld=24
    python3 wmma_layout_probe.py --ld 136        # use YOUR kernel's padded ld
    python3 wmma_layout_probe.py --case arow_bcol
    python3 wmma_layout_probe.py --verbose       # show the build log

Requires: an AMD GPU, a ROCm build of torch, and rocWMMA headers (ships with
ROCm). Compiles an inline HIP extension at run time - first run takes ~30 s.

Scope: a wave32 target, rocWMMA 16x16x16. Not validated for wave64 MFMA.

Exit codes:
    0  all requested cases passed
    1  at least one case failed
    2  environment not usable (no ROCm torch / no GPU), or a usage error from
       argparse (e.g. --ld below 16)
"""
from __future__ import annotations

import argparse
import sys

CASES = {
    "arow_bcol": "A row_major x B col_major  (the free-transpose case, S129)",
    "arow_brow": "A row_major x B row_major  (the plain case)",
    "acol_brow": "A col_major x B row_major  (transposed-A products, S129)",
    "fp16":      "fp16 in / fp16 accumulate  (preserved precision, S131)",
}

# This is HIP-native source, but it goes to load_inline(cuda_sources=...): on a
# ROCm torch that key is the device-source key, and torch runs it through hipify
# first. Hipify is a no-op on already-HIP source, so this is the supported path.
HIP_SRC = r"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

using namespace rocwmma;
using rb = rocwmma::bfloat16_t;
using rh = rocwmma::float16_t;

// Leading dimensions are deliberately PADDED, matching an LDS tile layout
// (S125). A dense ld == 16 is a degenerate case that hides indexing errors.
#ifndef PROBE_LD
#define PROBE_LD 24
#endif
#define LDA PROBE_LD
#define LDB PROBE_LD
#define LDC PROBE_LD

// C[m][n] = sum_k A[m][k] * B[k][n]
//   A stored row-major  [16][LDA]            -> matrix_a, row_major
//   B stored col-major, i.e. Bt[n][k]        -> matrix_b, col_major
__global__ void case_arow_bcol(const rb* a, const rb* bt, float* c) {
    fragment<matrix_a, 16, 16, 16, rb, row_major> fa;
    fragment<matrix_b, 16, 16, 16, rb, col_major> fb;
    fragment<accumulator, 16, 16, 16, float> fc;
    fill_fragment(fc, 0.0f);
    load_matrix_sync(fa, a, LDA);
    load_matrix_sync(fb, bt, LDB);
    mma_sync(fc, fa, fb, fc);
    store_matrix_sync(c, fc, LDC, mem_row_major);
}

__global__ void case_arow_brow(const rb* a, const rb* b, float* c) {
    fragment<matrix_a, 16, 16, 16, rb, row_major> fa;
    fragment<matrix_b, 16, 16, 16, rb, row_major> fb;
    fragment<accumulator, 16, 16, 16, float> fc;
    fill_fragment(fc, 0.0f);
    load_matrix_sync(fa, a, LDA);
    load_matrix_sync(fb, b, LDB);
    mma_sync(fc, fa, fb, fc);
    store_matrix_sync(c, fc, LDC, mem_row_major);
}

//   A col-major, i.e. At[k][m] at [16][LDA]; B row-major
__global__ void case_acol_brow(const rb* at, const rb* b, float* c) {
    fragment<matrix_a, 16, 16, 16, rb, col_major> fa;
    fragment<matrix_b, 16, 16, 16, rb, row_major> fb;
    fragment<accumulator, 16, 16, 16, float> fc;
    fill_fragment(fc, 0.0f);
    load_matrix_sync(fa, at, LDA);
    load_matrix_sync(fb, b, LDB);
    mma_sync(fc, fa, fb, fc);
    store_matrix_sync(c, fc, LDC, mem_row_major);
}

//   fp16 in, fp16 accumulate
__global__ void case_fp16(const rh* a, const rh* b, rh* c) {
    fragment<matrix_a, 16, 16, 16, rh, row_major> fa;
    fragment<matrix_b, 16, 16, 16, rh, row_major> fb;
    fragment<accumulator, 16, 16, 16, rh> fc;
    fill_fragment(fc, static_cast<rh>(0.0f));
    load_matrix_sync(fa, a, LDA);
    load_matrix_sync(fb, b, LDB);
    mma_sync(fc, fa, fb, fc);
    store_matrix_sync(c, fc, LDC, mem_row_major);
}

#define BF(t) reinterpret_cast<const rb*>((t).data_ptr<at::BFloat16>())
#define HF(t) reinterpret_cast<const rh*>((t).data_ptr<at::Half>())

torch::Tensor arow_bcol(torch::Tensor a, torch::Tensor bt) {
    auto c = torch::zeros({16, LDC}, a.options().dtype(torch::kFloat32));
    case_arow_bcol<<<1, 32>>>(BF(a), BF(bt), c.data_ptr<float>());
    return c.slice(1, 0, 16).contiguous();
}
torch::Tensor arow_brow(torch::Tensor a, torch::Tensor b) {
    auto c = torch::zeros({16, LDC}, a.options().dtype(torch::kFloat32));
    case_arow_brow<<<1, 32>>>(BF(a), BF(b), c.data_ptr<float>());
    return c.slice(1, 0, 16).contiguous();
}
torch::Tensor acol_brow(torch::Tensor at, torch::Tensor b) {
    auto c = torch::zeros({16, LDC}, at.options().dtype(torch::kFloat32));
    case_acol_brow<<<1, 32>>>(BF(at), BF(b), c.data_ptr<float>());
    return c.slice(1, 0, 16).contiguous();
}
torch::Tensor fp16mm(torch::Tensor a, torch::Tensor b) {
    auto c = torch::zeros({16, LDC}, a.options());
    case_fp16<<<1, 32>>>(HF(a), HF(b), reinterpret_cast<rh*>(c.data_ptr<at::Half>()));
    return c.slice(1, 0, 16).contiguous();
}
"""

CPP_DECLS = (
    "torch::Tensor arow_bcol(torch::Tensor a, torch::Tensor bt);\n"
    "torch::Tensor arow_brow(torch::Tensor a, torch::Tensor b);\n"
    "torch::Tensor acol_brow(torch::Tensor at, torch::Tensor b);\n"
    "torch::Tensor fp16mm(torch::Tensor a, torch::Tensor b);\n"
)


def padded_ld(value: str) -> int:
    """argparse type for --ld: a 16x16x16 fragment needs at least 16 columns."""
    ld = int(value)
    if ld < 16:
        raise argparse.ArgumentTypeError(
            f"--ld must be >= 16 for a 16x16x16 fragment (got {ld})")
    return ld


def build(ld: int, verbose: bool):
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name=f"wmma_layout_probe_ld{ld}",
        cpp_sources=CPP_DECLS,
        cuda_sources=HIP_SRC,
        functions=["arow_bcol", "arow_brow", "acol_brow", "fp16mm"],
        extra_cuda_cflags=[
            "-O2",
            f"-DPROBE_LD={ld}",
            # rocWMMA's hfloat16_t needs the operators torch suppresses (S140).
            "-U__HIP_NO_HALF_OPERATORS__",
            "-U__HIP_NO_HALF_CONVERSIONS__",
        ],
        verbose=verbose,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ld", type=padded_ld, default=24,
                    help="padded leading dimension to test with (default 24; "
                         "use your kernel's, e.g. 136 for a 128-wide tile)")
    ap.add_argument("--case", choices=sorted(CASES), action="append",
                    help="run only this case (repeatable; default all)")
    ap.add_argument("--verbose", action="store_true", help="show the build log")
    args = ap.parse_args()

    try:
        import torch
    except ImportError:
        print("FAIL: torch is not installed", file=sys.stderr)
        return 2

    if torch.version.hip is None:
        print(f"SKIP: this is a CUDA build of torch (version {torch.__version__}); "
              f"the probe targets rocWMMA on ROCm", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("FAIL: no AMD GPU visible to torch", file=sys.stderr)
        return 2

    if args.ld == 16:
        print("NOTE: ld == 16 is dense. Padded leading dimensions expose "
              "indexing errors that a dense one hides (S125/S132).")

    arch = torch.cuda.get_device_properties(0).gcnArchName
    print(f"device: {torch.cuda.get_device_name(0)} ({arch})")
    print(f"torch:  {torch.__version__}  (hip {torch.version.hip})")
    print(f"ld:     {args.ld}")
    print()

    try:
        ext = build(args.ld, args.verbose)
    except Exception as exc:
        print(f"FAIL: could not build the probe extension: {exc}", file=sys.stderr)
        print("Hint: rocWMMA headers ship with ROCm; check ROCM_PATH and that "
              "PYTORCH_ROCM_ARCH is set if no GPU was visible at build time (S141).",
              file=sys.stderr)
        return 2

    ld = args.ld

    def pad(x):
        out = torch.zeros(16, ld, dtype=x.dtype, device=x.device)
        out[:, :16] = x
        return out.contiguous()

    def rand(dtype, seed):
        torch.manual_seed(seed)
        return (torch.randn(16, 16, device="cuda") / 4).to(dtype)

    def check(name, got, want, tol):
        err = (got.float() - want.float()).abs().max().item()
        scale = want.float().abs().max().item() + 1e-8
        rel = err / scale
        ok = rel <= tol
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<10} {CASES[name]}")
        print(f"         max rel err {rel:.3e} (tol {tol:.1e})")
        if not ok:
            print(f"         got:\n{got}\n         want:\n{want}")
        return ok

    selected = args.case or sorted(CASES)
    results = []

    if "arow_bcol" in selected:
        a, b = rand(torch.bfloat16, 7), rand(torch.bfloat16, 11)
        # B supplied transposed in memory: bt[n][k] == B[k][n]
        got = ext.arow_bcol(pad(a), pad(b.t().contiguous()))
        results.append(check("arow_bcol", got, a.float() @ b.float(), 2e-2))

    if "arow_brow" in selected:
        a, b = rand(torch.bfloat16, 7), rand(torch.bfloat16, 13)
        got = ext.arow_brow(pad(a), pad(b))
        results.append(check("arow_brow", got, a.float() @ b.float(), 2e-2))

    if "acol_brow" in selected:
        a, b = rand(torch.bfloat16, 7), rand(torch.bfloat16, 17)
        # A supplied transposed in memory: at[k][m] == A[m][k]
        got = ext.acol_brow(pad(a.t().contiguous()), pad(b))
        results.append(check("acol_brow", got, a.float() @ b.float(), 2e-2))

    if "fp16" in selected:
        # Looser tolerance: fp16 accumulation is the point of this path, so the
        # result is expected to differ from an fp32 matmul by more than rounding.
        a, b = rand(torch.float16, 7), rand(torch.float16, 19)
        got = ext.fp16mm(pad(a), pad(b))
        results.append(check("fp16", got, a.float() @ b.float(), 5e-2))

    print()
    passed = sum(results)
    print(f"{passed}/{len(results)} cases passed")
    if passed != len(results):
        print("A failing case means the (matrix, layout, ld) combination does not "
              "mean what the kernel assumes. Re-derive the pointer from the S129 "
              "addressing table before changing kernel code.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
