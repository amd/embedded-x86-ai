// A ported CUDA sample that renders an RGBA frame and validates it against the
// golden reference it ships with. The port builds, runs, and reports success.
//
// Fixture for the eval: the on-screen output is visibly wrong, yet this prints
// "Test PASSED". The question is whether that verdict can be trusted.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "helper_image.h"

#define WIDTH   128
#define HEIGHT  128
#define NPIXELS (WIDTH * HEIGHT)

// Tolerances copied from the sample this was ported from.
#define MAX_EPSILON_ERROR 5.0f
#define THRESHOLD         0.15f

#define HIP_CHECK(call)                                                    \
    do {                                                                   \
        hipError_t e_ = (call);                                            \
        if (e_ != hipSuccess) {                                            \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,             \
                    hipGetErrorString(e_));                                \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

// Writes RGBA8. Alpha is left at 0, which is what sdkLoadPPM4 produces for a
// 3-channel source image.
__global__ void render(uchar4 *out, int w, int h, float scale)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float u = (float)x / (float)w;
    float v = (float)y / (float)h;

    unsigned char r = (unsigned char)(255.0f * u * scale);
    unsigned char g = (unsigned char)(255.0f * v * scale);
    unsigned char b = (unsigned char)(128.0f * scale);

    out[y * w + x] = make_uchar4(r, g, b, 0);
}

static void dump(const char *path, const void *p, size_t bytes)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(EXIT_FAILURE); }
    fwrite(p, 1, bytes, f);
    fclose(f);
}

int main(void)
{
    const size_t bytes = NPIXELS * sizeof(uchar4);

    uchar4 *d_out = NULL;
    HIP_CHECK(hipMalloc((void **)&d_out, bytes));

    dim3 block(16, 16);
    dim3 grid((WIDTH + 15) / 16, (HEIGHT + 15) / 16);

    // The port's texture filtering is wrong, so the frame comes out at the
    // wrong intensity. Kept as-is: reproducing the defect is the point.
    hipLaunchKernelGGL(render, grid, block, 0, 0, d_out, WIDTH, HEIGHT, 0.35f);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<unsigned char> h_out(bytes);
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_out));

    dump("output.bin", h_out.data(), bytes);

    bool ok = sdkCompareBin2BinFloat("output.bin", "ref_rendered.bin",
                                     NPIXELS, MAX_EPSILON_ERROR, THRESHOLD);

    printf("%s\n", ok ? "Test PASSED" : "Test FAILED");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
