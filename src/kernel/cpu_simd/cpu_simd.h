/* cpu_simd.h — SIMD vector kernels (NEON, AVX2/FMA, scalar fallback) with runtime dispatch.
 *
 * Core-public header for the `kernel` module (layer 4). Chooses the fastest
 * vector table once from `hbi_cpu_query().features` (overridable via
 * `HB_CPU_FEATURES=scalar|neon|avx2`).
 *
 * Correctness policy:
 *   SIMD dot products accumulate across 4 vector accumulators before horizontal
 *   reduction, so results differ slightly in summation order from left-to-right
 *   scalar accumulation (within ~1e-5 relative error per dot). Golden reference
 *   tests may force the scalar path with `HB_CPU_FEATURES=scalar`.
 */
#ifndef HB_KERNEL_CPU_SIMD_H
#define HB_KERNEL_CPU_SIMD_H

#include "common/common.h"
#include "tensor/tensor.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HBI_CPU_SIMD_DOT_REL_TOL 1e-5f

typedef struct hbi_cpu_parallel hbi_cpu_parallel;

typedef float (*hbi_dot_f32_fn)(const float *a, const float *b, size_t n);
typedef float (*hbi_dot_u16_f32_fn)(const uint16_t *w, const float *x, size_t n);
typedef void (*hbi_axpy_f32_fn)(float *dst, const float *src, float alpha, size_t n);
typedef void (*hbi_scale_f32_fn)(float *dst, float scale, size_t n);

typedef struct hbi_cpu_simd_ops {
    const char *backend_name; /* "scalar", "neon", "avx2" */
    uint32_t active_features; /* HBI_CPU_FEAT_* active for this dispatch table */
    hbi_dot_f32_fn dot_f32;
    hbi_dot_u16_f32_fn dot_bf16_f32;
    hbi_dot_u16_f32_fn dot_f16_f32;
    hbi_axpy_f32_fn axpy_f32;
    hbi_scale_f32_fn scale_f32;
} hbi_cpu_simd_ops;

/* Return the active runtime-dispatched ops table (thread-safe lazy init). */
const hbi_cpu_simd_ops *hbi_cpu_simd_get(void);

/* Re-evaluate hardware features and HB_CPU_FEATURES (primarily for unit tests). */
const hbi_cpu_simd_ops *hbi_cpu_simd_reinit(void);

/* Scalar reference kernels (always available for comparison and golden tests). */
float hbi_dot_f32_scalar(const float *a, const float *b, size_t n);
float hbi_dot_bf16_f32_scalar(const uint16_t *w, const float *x, size_t n);
float hbi_dot_f16_f32_scalar(const uint16_t *w, const float *x, size_t n);
void hbi_axpy_f32_scalar(float *dst, const float *src, float alpha, size_t n);
void hbi_scale_f32_scalar(float *dst, float scale, size_t n);

/* Compute y[M] = W[M, K] * x[K], dispatching on W->dtype (FP32, BF16, FP16)
 * and executing across `par` when non-NULL and multi-threaded. `simd` may be
 * NULL (uses hbi_cpu_simd_get()). */
hbi_status hbi_cpu_matvec(hbi_cpu_parallel *par, const hbi_cpu_simd_ops *simd, const hbi_tensor *W,
                          const float *x, float *y);

/* Compute Y[T, M] = X[T, K] * W[M, K]^T using cache-blocked GEMM over W
 * (FP32, BF16, FP16) and row-parallel execution across `par`. */
hbi_status hbi_cpu_gemm(hbi_cpu_parallel *par, const hbi_cpu_simd_ops *simd, const hbi_tensor *W,
                        const float *X, float *Y, size_t T);

#ifdef __cplusplus
}
#endif

#endif /* HB_KERNEL_CPU_SIMD_H */
