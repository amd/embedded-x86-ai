#ifndef HIP_SDK_STUBS_H
#define HIP_SDK_STUBS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Stub for missing SDK functions that may not be available in HIP
// These are utility functions that are helpful but not critical for sample execution

// Simple file dump implementation (if not available in helper_functions.h)
#ifndef sdkDumpBin
inline void sdkDumpBin(void* data, unsigned int bytes, const char* filename) {
    FILE* fp = fopen(filename, "wb");
    if (fp) {
        fwrite(data, 1, bytes, fp);
        fclose(fp);
        printf("Dumped %u bytes to %s\n", bytes, filename);
    } else {
        fprintf(stderr, "Error: Could not open %s for writing\n", filename);
    }
}
#endif

// Find file in path (if not available)
// IMPORTANT: Caller must free() the returned pointer when non-NULL
#ifndef sdkFindFilePath
inline char* sdkFindFilePath(const char* filename, const char* exec_path) {
    // Try current directory first
    FILE* fp = fopen(filename, "r");
    if (fp) {
        fclose(fp);
        return strdup(filename);  // Caller must free()
    }

    // Try ../data directory (common for samples)
    char path[1024];
    snprintf(path, sizeof(path), "../data/%s", filename);
    fp = fopen(path, "r");
    if (fp) {
        fclose(fp);
        return strdup(path);  // Caller must free()
    }

    // Try ./data directory
    snprintf(path, sizeof(path), "./data/%s", filename);
    fp = fopen(path, "r");
    if (fp) {
        fclose(fp);
        return strdup(path);  // Caller must free()
    }

    // Not found
    return NULL;
}
#endif

// Compare files (if not available)
//
// This MUST actually compare. An earlier version of this stub printed a message
// and returned true unconditionally, which made every golden-data check in a
// ported sample report "Test PASSED" no matter what the GPU produced -- the exact
// failure a port is supposed to catch. See S96.
//
// Semantics follow NVIDIA's helper_image.h: `len` elements of float are read from
// each file, an element counts as an error when |ref - src| >= max(epsilon, 1e-3),
// and the comparison passes when the error count is below `threshold` (a fraction
// of len). threshold == 0.0f means no errors are tolerated. Verdicts were
// differential-tested against the real implementation over 270 cases.
//
// One intentional difference: reference-path resolution here is a superset. NVIDIA
// resolves arg 2 through sdkFindFilePath only, which cannot open an absolute path;
// this version tries the literal path first and falls back to sdkFindFilePath.
//
// WARNING: these are the semantics, not a recommendation. Do not use this on image
// data. Reading 8-bit RGBA as float32 puts the alpha byte in the exponent field, so
// the outcome is decided by alpha rather than by image similarity: with alpha 0 the
// comparison can never fail, and with alpha 255 it fails regardless of correctness.
// It gives false passes AND false failures. See S96; use sdkCompareRGBA below.
#ifndef sdkCompareBin2BinFloat
inline bool sdkCompareBin2BinFloat(const char* fname1, const char* fname2,
                                    unsigned int len, float epsilon, float threshold,
                                    const char* exec_path) {
    FILE* f1 = fopen(fname1, "rb");
    if (!f1) {
        printf("sdkCompareBin2BinFloat: cannot open %s\n", fname1);
        return false;
    }

    // NVIDIA resolves the reference argument through sdkFindFilePath rather than
    // opening it directly, so a caller may pass a bare name that lives in ./data/.
    // Try the literal path first (which also accepts absolute paths, where
    // sdkFindFilePath's relative-prefix search would fail), then fall back.
    FILE* f2 = fopen(fname2, "rb");
    if (!f2) {
        char* resolved = sdkFindFilePath(fname2, exec_path);
        if (resolved) {
            f2 = fopen(resolved, "rb");
            free(resolved);
        }
    }
    if (!f2) {
        printf("sdkCompareBin2BinFloat: cannot open %s\n", fname2);
        fclose(f1);
        return false;
    }

    float* b1 = (float*)malloc(len * sizeof(float));
    float* b2 = (float*)malloc(len * sizeof(float));

    size_t n1 = fread(b1, sizeof(float), len, f1);
    size_t n2 = fread(b2, sizeof(float), len, f2);
    fclose(f1);
    fclose(f2);

    bool ok = true;

    if (n1 != len || n2 != len) {
        printf("sdkCompareBin2BinFloat: short read (%zu, %zu of %u elements)\n", n1, n2, len);
        ok = false;
    } else {
        // NVIDIA's __MIN_EPSILON_ERROR floor (helper_image.h). Must be 1e-3f:
        // a smaller floor makes this stricter than the function it replaces and
        // produces spurious failures for epsilon below 1e-3.
        const float MIN_EPSILON_ERROR = 1e-3f;
        float max_error = (epsilon > MIN_EPSILON_ERROR) ? epsilon : MIN_EPSILON_ERROR;
        unsigned int errors = 0;

        for (unsigned int i = 0; i < len; i++) {
            float diff = b1[i] - b2[i];
            if (diff < 0.0f) diff = -diff;
            // NaN-safe: a NaN difference is never < max_error, so it counts as an error
            if (!(diff < max_error)) errors++;
        }

        if (errors) {
            printf("sdkCompareBin2BinFloat: %u of %u elements differ (%.2f%%)\n",
                   errors, len, 100.0f * (float)errors / (float)len);
        }

        ok = (threshold == 0.0f) ? (errors == 0)
                                 : ((float)errors < (float)len * threshold);
    }

    free(b1);
    free(b2);
    return ok;
}
#endif

// Compare 8-bit RGBA images channel by channel (S96).
//
// Use this, not sdkCompareBin2BinFloat, whenever the data being checked is an
// image. `tolerance` is the largest per-channel difference accepted; 2 is a
// reasonable default when a port reimplements filtering that NVIDIA does in
// fixed-function hardware, since AMD and NVIDIA texture units round differently.
// Pass 0 to require an exact match.
#ifndef sdkCompareRGBA
inline bool sdkCompareRGBA(const void* data, const char* ref_file,
                           size_t bytes, int tolerance) {
    FILE* fp = fopen(ref_file, "rb");
    if (!fp) {
        printf("sdkCompareRGBA: cannot open %s\n", ref_file);
        return false;
    }

    unsigned char* ref = (unsigned char*)malloc(bytes);
    size_t read = fread(ref, 1, bytes, fp);
    fclose(fp);

    if (read != bytes) {
        printf("sdkCompareRGBA: %s is %zu bytes, expected %zu\n", ref_file, read, bytes);
        free(ref);
        return false;
    }

    const unsigned char* src = (const unsigned char*)data;
    unsigned int maxDelta = 0;
    size_t exact = 0, beyond = 0;
    double total = 0.0;

    for (size_t i = 0; i < bytes; i++) {
        int d = (int)src[i] - (int)ref[i];
        unsigned int delta = (unsigned int)(d < 0 ? -d : d);
        total += delta;
        if (delta == 0) exact++;
        if (delta > maxDelta) maxDelta = delta;
        if (delta > (unsigned int)tolerance) beyond++;
    }

    free(ref);

    printf("sdkCompareRGBA: channels=%zu tolerance=%d exact=%.3f%% "
           "mean=%.4f max=%u beyond=%zu\n",
           bytes, tolerance, 100.0 * (double)exact / (double)bytes,
           total / (double)bytes, maxDelta, beyond);

    return beyond == 0;
}
#endif

// Delete file (if not available)
#ifndef sdkDeleteFile
inline bool sdkDeleteFile(const char* filename) {
    return (remove(filename) == 0);
}
#endif

// Other common stubs can be added here as needed

#endif // HIP_SDK_STUBS_H
