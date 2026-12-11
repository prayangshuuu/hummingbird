/* bench_simd.c — Microbenchmark comparing scalar vs active SIMD dot_f32 across lengths. */
#include "kernel/cpu_simd/cpu_simd.h"
#include "platform/platform.h"

#include <stdio.h>
#include <stdlib.h>

static volatile float g_sink = 0.0f;

int main(void) {
    const size_t lengths[] = {64u, 128u, 512u, 896u, 2048u, 4864u};
    const size_t max_n = 4864u;

    float *a = (float *)hbi_aligned_alloc(64u, max_n * sizeof(float));
    float *b = (float *)hbi_aligned_alloc(64u, max_n * sizeof(float));
    if (!a || !b) {
        hbi_aligned_free(a);
        hbi_aligned_free(b);
        return 1;
    }
    for (size_t i = 0u; i < max_n; i++) {
        a[i] = 0.001f * (float)((i % 31u) + 1u);
        b[i] = 0.002f * (float)((i % 19u) + 1u);
    }

    const hbi_cpu_simd_ops *ops = hbi_cpu_simd_get();
    printf("SIMD backend: %s\n", ops->backend_name);
    printf("%-8s %12s %12s %10s %14s\n", "len", "scalar_ns", "simd_ns", "speedup", "simd_GFLOP/s");

    for (size_t idx = 0u; idx < sizeof(lengths) / sizeof(lengths[0]); idx++) {
        size_t n = lengths[idx];
        size_t iters = (40000000u / n);
        if (iters < 10000u) {
            iters = 10000u;
        }

        float s = 0.0f;
        uint64_t t0 = hbi_time_monotonic_ns();
        for (size_t it = 0u; it < iters; it++) {
            s += hbi_dot_f32_scalar(a, b, n);
        }
        uint64_t t1 = hbi_time_monotonic_ns();

        float v = 0.0f;
        uint64_t t2 = hbi_time_monotonic_ns();
        for (size_t it = 0u; it < iters; it++) {
            v += ops->dot_f32(a, b, n);
        }
        uint64_t t3 = hbi_time_monotonic_ns();
        g_sink = s + v;

        double ns_scalar = (double)(t1 - t0) / (double)iters;
        double ns_simd = (double)(t3 - t2) / (double)iters;
        double speedup = ns_simd > 0.0 ? ns_scalar / ns_simd : 0.0;
        double gflops = ns_simd > 0.0 ? (2.0 * (double)n) / ns_simd : 0.0;
        printf("%-8zu %12.1f %12.1f %9.2fx %14.2f\n", n, ns_scalar, ns_simd, speedup, gflops);
    }

    hbi_aligned_free(a);
    hbi_aligned_free(b);
    return 0;
}
