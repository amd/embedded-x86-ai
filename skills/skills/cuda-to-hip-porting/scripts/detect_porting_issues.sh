#!/bin/bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Automated issue detection for HIP ports
# Scans converted .hip files for common porting issues (S33-S45)

# Usage: detect_porting_issues.sh [project_dir]   (default: current directory)
TARGET="${1:-.}"
if [ ! -d "$TARGET" ]; then
    echo "error: not a directory: $TARGET" >&2
    echo "usage: $(basename "$0") [project_dir]" >&2
    exit 2
fi

echo "=== HIP Porting Issue Detection ==="
echo "Scanning: $TARGET"
echo "Scanning for S33-S45 issues..."
echo ""

# S33: Deprecated Profiler APIs
echo "[S33] Deprecated Profiler APIs (current ROCm):"
PROFILER_HITS=$(grep -rn "hipProfilerStart\|hipProfilerStop\|cudaProfilerStart\|cudaProfilerStop" "$TARGET" --include="*.hip" --include="*.cu" 2>/dev/null)
if [ -n "$PROFILER_HITS" ]; then
    echo "$PROFILER_HITS"
    echo "FIX: Comment out these calls - deprecated in current ROCm"
else
    echo "  None found ✓"
fi
echo ""

# S35: System-Wide Atomics (APU hang risk)
echo "[S35] System-Wide Atomics (APU hang risk):"
ATOMICS_HITS=$(grep -rn "atomic.*_system\s*(" "$TARGET" --include="*.hip" --include="*.cu" 2>/dev/null)
if [ -n "$ATOMICS_HITS" ]; then
    echo "$ATOMICS_HITS"
    echo "FIX: Replace atomicXXX_system() with atomicXXX() + __threadfence_system()"
else
    echo "  None found ✓"
fi
echo ""

# S36: Cubemap Textures
echo "[S36] Cubemap Textures (not supported):"
CUBEMAP_HITS=$(grep -rn "ArrayCubemap\|hipArrayCubemap\|cudaArrayCubemap" "$TARGET" --include="*.hip" --include="*.cu" 2>/dev/null)
if [ -n "$CUBEMAP_HITS" ]; then
    echo "$CUBEMAP_HITS"
    echo "FIX: Convert to hipArrayLayered with 6 layers"
else
    echo "  None found ✓"
fi
echo ""

# S37: Placement New (device-side)
echo "[S37] Device Placement New (memory aperture violations):"
PLACEMENT_NEW=$(grep -rn "new\s*(" "$TARGET" --include="*.hip" --include="*.cu" 2>/dev/null | grep -v "// " | head -10)
if [ -n "$PLACEMENT_NEW" ]; then
    echo "$PLACEMENT_NEW"
    echo "FIX: Use static shared memory instead"
else
    echo "  None found ✓"
fi
echo ""

# S39: Hardcoded Wave Size (32 instead of warpSize)
echo "[S39] Hardcoded Wave Size (silently wrong reduction results):"
WAVE_SIZE_HITS=$(grep -rnE "for[^\n]*offset[^\n]*=[[:space:]]*32[[:space:]]*/"\
    -e "__shfl[^\n]*,[[:space:]]*32\)" \
    -e "(threadIdx\.[xyz]|tid|lane)[[:space:]]*%[[:space:]]*32" \
    -e "(threadIdx\.[xyz]|tid|lane)[[:space:]]*&[[:space:]]*31" \
    -e "/[[:space:]]*32[[:space:]]*\)?[[:space:]]*;?[[:space:]]*//[^\n]*warp" \
    "$TARGET" --include="*.hip" --include="*.cu" 2>/dev/null | head -20)
if [ -n "$WAVE_SIZE_HITS" ]; then
    echo "$WAVE_SIZE_HITS"
    echo "FIX: Replace hardcoded 32 with warpSize"
else
    echo "  None found ✓"
fi
echo ""

# S40: Missing hip_helper.h (51% of build failures)
echo "[S40] Missing hip_helper.h include (51% of build failures):"
MISSING_HELPER=$(grep -rL "hip_helper.h" "$TARGET" --include="*.hip" 2>/dev/null | head -10)
if [ -n "$MISSING_HELPER" ]; then
    echo "Files without hip_helper.h:"
    echo "$MISSING_HELPER"
    echo "FIX: Add #include <hip_helper.h> after other includes"
else
    echo "  All files have hip_helper.h ✓"
fi
echo ""

# S41: Graphics Interop (NOT PORTABLE to Linux ROCm)
echo "[S41] Graphics Interop (NOT PORTABLE to Linux ROCm):"
GRAPHICS_HITS=$(grep -rn "#include\s*<GL/\|#include\s*<EGL/\|#include\s*.*[Vv]ulkan\|#include\s*<d3d" "$TARGET" --include="*.hip" --include="*.cu" 2>/dev/null | head -10)
if [ -n "$GRAPHICS_HITS" ]; then
    echo "$GRAPHICS_HITS"
    echo "WARNING: Graphics interop (17 samples, 8%) cannot be ported to Linux ROCm"
else
    echo "  None found ✓"
fi
echo ""

# S42: NVRTC Runtime Compilation
echo "[S42] NVRTC Runtime Compilation:"
NVRTC_HITS=$(grep -rn "#include\s*<nvrtc\|nvrtcCompile\|nvrtcCreate" "$TARGET" --include="*.hip" --include="*.cu" 2>/dev/null)
if [ -n "$NVRTC_HITS" ]; then
    echo "$NVRTC_HITS"
    echo "FIX: Port to HIPRTC (nvrtcXXX → hiprtcXXX, 2-4 hours effort)"
else
    echo "  None found ✓"
fi
echo ""

# S43: NPP Library Usage
echo "[S43] NPP Library Usage (NVIDIA Performance Primitives):"
NPP_HITS=$(grep -rn "npp[A-Z]\|#include.*npp\.h\|#include.*nppi" "$TARGET" --include="*.hip" --include="*.cu" 2>/dev/null | grep -v "cpp/" | head -10)
if [ -n "$NPP_HITS" ]; then
    echo "$NPP_HITS"
    echo "FIX: Use MIVisionX, rocAL, or OpenCV with HIP (4-8 hours effort)"
else
    echo "  None found ✓"
fi
echo ""

# S44: WMMA/Tensor Cores (EXPERT REWRITE)
echo "[S44] WMMA/Tensor Cores (EXPERT REWRITE - 1-2 weeks):"
WMMA_HITS=$(grep -rn "wmma::\|nvcuda::wmma\|#include.*mma\.h" "$TARGET" --include="*.hip" --include="*.cu" 2>/dev/null)
if [ -n "$WMMA_HITS" ]; then
    echo "$WMMA_HITS"
    echo "WARNING: Expert rewrite required - port to rocWMMA (5 samples, 2-3%)"
else
    echo "  None found ✓"
fi
echo ""

# S45: CUDA Tile API (NO HIP EQUIVALENT)
echo "[S45] CUDA Tile API (NO HIP EQUIVALENT):"
TILE_HITS=$(grep -rn "#include.*cuda/tile\|cuda::cooperative_groups::tile" "$TARGET" --include="*.hip" --include="*.cu" 2>/dev/null)
if [ -n "$TILE_HITS" ]; then
    echo "$TILE_HITS"
    echo "FIX: Manual implementation using warp shuffles (8 samples, 4-5%, 4-8 hours)"
else
    echo "  None found ✓"
fi
echo ""

# S189: fp64 inside a float shim (POST-PORT check)
# A missing float intrinsic reconstructed in double precision is 15 fp64 ops on
# a consumer wave32 part standing in for one NVIDIA instruction. Instruction count
# does not show it (72 -> 69); fp64 op count does (15 -> 0).
echo "[S189] fp64 inside a float shim (post-port review prompt):"
SHIM_FILES=$(find "$TARGET" \( -name "*.hip" -o -name "*shim*" -o -name "*compat*" \) \
    -type f \( -name "*.hip" -o -name "*.h" -o -name "*.hpp" -o -name "*.cuh" \) 2>/dev/null)
if [ -n "$SHIM_FILES" ]; then
    FP64_SHIM_HITS=$(echo "$SHIM_FILES" | tr '\n' '\0' \
        | xargs -0 -r grep -nE '\(double\)|^[[:space:]]*double[[:space:]]+[A-Za-z_]+[[:space:]]*=|1\.0[[:space:]]*/' 2>/dev/null | head -20)
else
    FP64_SHIM_HITS=""
fi
if [ -n "$FP64_SHIM_HITS" ]; then
    echo "$FP64_SHIM_HITS"
    echo "REVIEW: if any of these sits in a shim for a *float* intrinsic, rebuild it"
    echo "        at the same width -- __frcp_rn + fmaf residual + nextafterf (S189),"
    echo "        then verify exhaustively over all 2^32 inputs (UT9)."
    echo "NOTE:   this check is a prompt, not a verdict. fp64 in host code, in an"
    echo "        fp64 oracle (S137), or outside a hot path is fine."
else
    echo "  None found ✓"
fi
echo ""

# Summary
echo "=== Detection Summary ==="
echo "This script scans for 14 common porting issues (S33-S45, S189)"
echo "Run this in your CUDA project directory BEFORE starting conversion"
echo "S40 and S189 read the PORTED output, so re-run it after conversion too"
echo ""
echo "Priority fixes:"
echo "  1. S40: Add hip_helper.h (fixes 51% of build failures)"
echo "  2. S39: Fix wave size (prevents silently wrong reduction results)"
echo "  3. S35: Fix APU atomics (prevents infinite hangs)"
echo "  4. S33: Comment deprecated profiler APIs"
echo "  5. S41-S45: Identify non-portable features early"
echo ""
echo "See skill/cuda-hip-porting/SKILL.md for detailed fix patterns"
