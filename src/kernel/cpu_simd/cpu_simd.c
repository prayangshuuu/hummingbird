/* cpu_simd.c — Scalar, NEON, and AVX2/FMA kernels with runtime dispatch. */
#include "kernel/cpu_simd/cpu_simd.h"

#include "platform/platform.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(__ARM_NEON) || defined(_M_ARM64)
#include <arm_neon.h>
#define HB_HAVE_NEON 1
#else
#define HB_HAVE_NEON 0
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define HB_HAVE_X86_64 1
#if defined(__GNUC__) || defined(__clang__)
#define HB_TARGET_AVX2_FMA __attribute__((target("avx2,fma")))
#else
#define HB_TARGET_AVX2_FMA
#endif
#else
#define HB_HAVE_X86_64 0
#endif

/* ── Scalar reference kernels ────────────────────────────────────────────── */

float hbi_dot_f32_scalar(const float *a, const float *b, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}

void hbi_axpy_f32_scalar(float *dst, const float *src, float alpha, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        dst[i] += alpha * src[i];
    }
}

void hbi_scale_f32_scalar(float *dst, float scale, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        dst[i] *= scale;
    }
}

/* ── ARM64 / NEON kernels ────────────────────────────────────────────────── */
#if HB_HAVE_NEON
static float dot_f32_neon(const float *a, const float *b, size_t n) {
    size_t i = 0u;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    for (; i + 16u <= n; i += 16u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8u), vld1q_f32(b + i + 8u));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12u), vld1q_f32(b + i + 12u));
    }

    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));

    for (; i + 4u <= n; i += 4u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }

#if defined(__aarch64__) || defined(_M_ARM64)
    float sum = vaddvq_f32(acc0);
#else
    float32x2_t pair = vadd_f32(vget_low_f32(acc0), vget_high_f32(acc0));
    pair = vpadd_f32(pair, pair);
    float sum = vget_lane_f32(pair, 0);
#endif

    for (; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

static void axpy_f32_neon(float *dst, const float *src, float alpha, size_t n) {
    size_t i = 0u;
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), va));
        vst1q_f32(dst + i + 4u, vfmaq_f32(vld1q_f32(dst + i + 4u), vld1q_f32(src + i + 4u), va));
        vst1q_f32(dst + i + 8u, vfmaq_f32(vld1q_f32(dst + i + 8u), vld1q_f32(src + i + 8u), va));
        vst1q_f32(dst + i + 12u, vfmaq_f32(vld1q_f32(dst + i + 12u), vld1q_f32(src + i + 12u), va));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), va));
    }
    for (; i < n; i++) {
        dst[i] += alpha * src[i];
    }
}

static void scale_f32_neon(float *dst, float scale, size_t n) {
    size_t i = 0u;
    float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));
    }
    for (; i < n; i++) {
        dst[i] *= scale;
    }
}
#endif

/* ── x86-64 AVX2 + FMA kernels ───────────────────────────────────────────── */
#if HB_HAVE_X86_64
HB_TARGET_AVX2_FMA
static float dot_f32_avx2(const float *a, const float *b, size_t n) {
    size_t i = 0u;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (; i + 32u <= n; i += 32u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16u), _mm256_loadu_ps(b + i + 16u), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24u), _mm256_loadu_ps(b + i + 24u), acc3);
    }

    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));

    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }

    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 v = _mm_add_ps(lo, hi);
    v = _mm_hadd_ps(v, v);
    v = _mm_hadd_ps(v, v);
    float sum = _mm_cvtss_f32(v);

    for (; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

HB_TARGET_AVX2_FMA
static void axpy_f32_avx2(float *dst, const float *src, float alpha, size_t n) {
    size_t i = 0u;
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 16u <= n; i += 16u) {
        _mm256_storeu_ps(dst + i,
                         _mm256_fmadd_ps(_mm256_loadu_ps(src + i), va, _mm256_loadu_ps(dst + i)));
        _mm256_storeu_ps(dst + i + 8u, _mm256_fmadd_ps(_mm256_loadu_ps(src + i + 8u), va,
                                                       _mm256_loadu_ps(dst + i + 8u)));
    }
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i,
                         _mm256_fmadd_ps(_mm256_loadu_ps(src + i), va, _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; i++) {
        dst[i] += alpha * src[i];
    }
}

HB_TARGET_AVX2_FMA
static void scale_f32_avx2(float *dst, float scale, size_t n) {
    size_t i = 0u;
    __m256 vs = _mm256_set1_ps(scale);
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), vs));
    }
    for (; i < n; i++) {
        dst[i] *= scale;
    }
}
#endif

/* ── Runtime dispatch table ──────────────────────────────────────────────── */

static hbi_cpu_simd_ops g_simd_ops;
static atomic_int g_simd_state = 0; /* 0 = uninit, 1 = initing, 2 = ready */

static void select_ops(hbi_cpu_simd_ops *out) {
    out->backend_name = "scalar";
    out->active_features = HBI_CPU_FEAT_NONE;
    out->dot_f32 = hbi_dot_f32_scalar;
    out->axpy_f32 = hbi_axpy_f32_scalar;
    out->scale_f32 = hbi_scale_f32_scalar;

    const char *env = getenv("HB_CPU_FEATURES");
    if (env && strcmp(env, "scalar") == 0) {
        return;
    }

    hbi_cpu_info info;
    uint32_t hw = HBI_CPU_FEAT_NONE;
    if (hbi_cpu_query(&info) == HBI_OK) {
        hw = info.features;
    }

#if HB_HAVE_NEON
    if ((hw & HBI_CPU_FEAT_NEON) != 0u &&
        (!env || env[0] == '\0' || strcmp(env, "auto") == 0 || strcmp(env, "neon") == 0)) {
        out->backend_name = "neon";
        out->active_features = hw;
        out->dot_f32 = dot_f32_neon;
        out->axpy_f32 = axpy_f32_neon;
        out->scale_f32 = scale_f32_neon;
        return;
    }
#endif

#if HB_HAVE_X86_64
    if ((hw & (HBI_CPU_FEAT_AVX2 | HBI_CPU_FEAT_FMA)) == (HBI_CPU_FEAT_AVX2 | HBI_CPU_FEAT_FMA) &&
        (!env || env[0] == '\0' || strcmp(env, "auto") == 0 || strcmp(env, "avx2") == 0)) {
        out->backend_name = "avx2";
        out->active_features = hw;
        out->dot_f32 = dot_f32_avx2;
        out->axpy_f32 = axpy_f32_avx2;
        out->scale_f32 = scale_f32_avx2;
        return;
    }
#endif
}

const hbi_cpu_simd_ops *hbi_cpu_simd_get(void) {
    if (atomic_load_explicit(&g_simd_state, memory_order_acquire) == 2) {
        return &g_simd_ops;
    }
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&g_simd_state, &expected, 1, memory_order_acq_rel,
                                                memory_order_acquire)) {
        select_ops(&g_simd_ops);
        atomic_store_explicit(&g_simd_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_simd_state, memory_order_acquire) != 2) {
            hbi_cpu_relax();
        }
    }
    return &g_simd_ops;
}

const hbi_cpu_simd_ops *hbi_cpu_simd_reinit(void) {
    atomic_store_explicit(&g_simd_state, 1, memory_order_seq_cst);
    select_ops(&g_simd_ops);
    atomic_store_explicit(&g_simd_state, 2, memory_order_release);
    return &g_simd_ops;
}
