// Trimmed stand-in for the CUDA samples' helper_image.h, carrying the
// comparison the samples actually use to validate rendered output.
//
// This is fixture code. It is reproduced here because the defect being
// exercised lives in the comparison itself, not in the kernel that feeds it.

#ifndef HELPER_IMAGE_H
#define HELPER_IMAGE_H

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

// Load a file as raw float32. The samples use this for both the rendered
// output and the golden reference.
inline bool sdkLoadBinFloat(const char *path, std::vector<float> &out)
{
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    out.resize(bytes / sizeof(float));
    size_t got = fread(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    return got == out.size();
}

// Element-wise float comparison with an epsilon, passing when the fraction of
// differing elements stays under `threshold`.
//
// Both inputs are read as float32 regardless of what they actually contain.
inline bool sdkCompareBin2BinFloat(const char *src_path, const char *ref_path,
                                   unsigned int /*nelements*/, float epsilon,
                                   float threshold)
{
    std::vector<float> src, ref;
    if (!sdkLoadBinFloat(src_path, src)) return false;
    if (!sdkLoadBinFloat(ref_path, ref)) return false;
    if (src.size() != ref.size()) return false;

    size_t bad = 0;
    for (size_t i = 0; i < src.size(); ++i) {
        if (fabsf(ref[i] - src[i]) > epsilon) {
            ++bad;
        }
    }
    float frac = src.empty() ? 0.0f : (float)bad / (float)src.size();
    return frac <= threshold;
}

// Byte-wise RGBA comparison. Present but unused by the sample below.
inline bool sdkCompareRGBA(const unsigned char *src, const unsigned char *ref,
                           unsigned int nbytes, int tolerance)
{
    for (unsigned int i = 0; i < nbytes; ++i) {
        int d = (int)src[i] - (int)ref[i];
        if (d < 0) d = -d;
        if (d > tolerance) return false;
    }
    return true;
}

#endif  // HELPER_IMAGE_H
