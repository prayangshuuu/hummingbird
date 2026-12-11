/* cpu_simd.c — Scalar, NEON, and AVX2/FMA/F16C kernels with runtime dispatch. */
#include "kernel/cpu_simd/cpu_simd.h"

#include "kernel/cpu_parallel.h"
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
#define HB_TARGET_AVX2_FMA_F16C __attribute__((target("avx2,fma,f16c")))
#else
#define HB_TARGET_AVX2_FMA
#define HB_TARGET_AVX2_FMA_F16C
#endif
#else
#define HB_HAVE_X86_64 0
#endif

/* ── Scalar reference kernels ────────────────────────────────────────────── */

static inline float bf16_to_f32_scalar(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float fp16_to_f32_scalar(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 15u + 1u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        exp = exp - 15u + 127u;
        bits = sign | (exp << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

float hbi_dot_f32_scalar(const float *a, const float *b, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}

float hbi_dot_bf16_f32_scalar(const uint16_t *w, const float *x, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        acc += bf16_to_f32_scalar(w[i]) * x[i];
    }
    return acc;
}

float hbi_dot_f16_f32_scalar(const uint16_t *w, const float *x, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        acc += fp16_to_f32_scalar(w[i]) * x[i];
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
static inline float neon_hsum_f32(float32x4_t v) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return vaddvq_f32(v);
#else
    float32x2_t pair = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    pair = vpadd_f32(pair, pair);
    return vget_lane_f32(pair, 0);
#endif
}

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

    float sum = neon_hsum_f32(acc0);
    for (; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

static float dot_bf16_f32_neon(const uint16_t *w, const float *x, size_t n) {
    size_t i = 0u;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
#if defined(__aarch64__) || defined(_M_ARM64)
    uint16x8_t zero16 = vdupq_n_u16(0u);
    for (; i + 16u <= n; i += 16u) {
        uint16x8_t bw0 = vld1q_u16(w + i);
        uint16x8_t bw1 = vld1q_u16(w + i + 8u);
        float32x4_t wf0 = vreinterpretq_f32_u16(vzip1q_u16(zero16, bw0));
        float32x4_t wf1 = vreinterpretq_f32_u16(vzip2q_u16(zero16, bw0));
        float32x4_t wf2 = vreinterpretq_f32_u16(vzip1q_u16(zero16, bw1));
        float32x4_t wf3 = vreinterpretq_f32_u16(vzip2q_u16(zero16, bw1));
        acc0 = vfmaq_f32(acc0, wf0, vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, wf1, vld1q_f32(x + i + 4u));
        acc2 = vfmaq_f32(acc2, wf2, vld1q_f32(x + i + 8u));
        acc3 = vfmaq_f32(acc3, wf3, vld1q_f32(x + i + 12u));
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; i + 4u <= n; i += 4u) {
        uint16x4_t bw = vld1_u16(w + i);
        uint32x4_t wf_u = vshlq_n_u32(vmovl_u16(bw), 16);
        acc0 = vfmaq_f32(acc0, vreinterpretq_f32_u32(wf_u), vld1q_f32(x + i));
    }
#else
    for (; i + 16u <= n; i += 16u) {
        uint16x8_t bw0 = vld1q_u16(w + i);
        uint16x8_t bw1 = vld1q_u16(w + i + 8u);
        float32x4_t wf0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(bw0)), 16));
        float32x4_t wf1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(bw0)), 16));
        float32x4_t wf2 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(bw1)), 16));
        float32x4_t wf3 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(bw1)), 16));
        acc0 = vfmaq_f32(acc0, wf0, vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, wf1, vld1q_f32(x + i + 4u));
        acc2 = vfmaq_f32(acc2, wf2, vld1q_f32(x + i + 8u));
        acc3 = vfmaq_f32(acc3, wf3, vld1q_f32(x + i + 12u));
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; i + 4u <= n; i += 4u) {
        uint16x4_t bw = vld1_u16(w + i);
        float32x4_t wf = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(bw), 16));
        acc0 = vfmaq_f32(acc0, wf, vld1q_f32(x + i));
    }
#endif

    float sum = neon_hsum_f32(acc0);
    for (; i < n; i++) {
        sum += bf16_to_f32_scalar(w[i]) * x[i];
    }
    return sum;
}

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FP16_FORMAT_IEEE)
static float dot_f16_f32_neon(const uint16_t *w, const float *x, size_t n) {
    size_t i = 0u;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    for (; i + 16u <= n; i += 16u) {
        uint16x8_t hw0 = vld1q_u16(w + i);
        uint16x8_t hw1 = vld1q_u16(w + i + 8u);
        float32x4_t wf0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw0)));
        float32x4_t wf1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw0)));
        float32x4_t wf2 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw1)));
        float32x4_t wf3 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw1)));
        acc0 = vfmaq_f32(acc0, wf0, vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, wf1, vld1q_f32(x + i + 4u));
        acc2 = vfmaq_f32(acc2, wf2, vld1q_f32(x + i + 8u));
        acc3 = vfmaq_f32(acc3, wf3, vld1q_f32(x + i + 12u));
    }

    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));

    for (; i + 4u <= n; i += 4u) {
        float32x4_t wf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w + i)));
        acc0 = vfmaq_f32(acc0, wf, vld1q_f32(x + i));
    }

    float sum = neon_hsum_f32(acc0);
    for (; i < n; i++) {
        sum += fp16_to_f32_scalar(w[i]) * x[i];
    }
    return sum;
}
#endif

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

/* ── x86-64 AVX2 + FMA + F16C kernels ────────────────────────────────────── */
#if HB_HAVE_X86_64
HB_TARGET_AVX2_FMA
static inline float avx2_hsum_f32(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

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

    float sum = avx2_hsum_f32(acc0);
    for (; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

HB_TARGET_AVX2_FMA
static float dot_bf16_f32_avx2(const uint16_t *w, const float *x, size_t n) {
    size_t i = 0u;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (; i + 32u <= n; i += 32u) {
        __m256 wf0 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(w + i))), 16));
        __m256 wf1 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(w + i + 8u))),
            16));
        __m256 wf2 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(w + i + 16u))),
            16));
        __m256 wf3 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(w + i + 24u))),
            16));
        acc0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x + i), acc0);
        acc1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x + i + 8u), acc1);
        acc2 = _mm256_fmadd_ps(wf2, _mm256_loadu_ps(x + i + 16u), acc2);
        acc3 = _mm256_fmadd_ps(wf3, _mm256_loadu_ps(x + i + 24u), acc3);
    }

    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));

    for (; i + 8u <= n; i += 8u) {
        __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(w + i))), 16));
        acc0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), acc0);
    }

    float sum = avx2_hsum_f32(acc0);
    for (; i < n; i++) {
        sum += bf16_to_f32_scalar(w[i]) * x[i];
    }
    return sum;
}

HB_TARGET_AVX2_FMA_F16C
static float dot_f16_f32_avx2_f16c(const uint16_t *w, const float *x, size_t n) {
    size_t i = 0u;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (; i + 32u <= n; i += 32u) {
        __m256 wf0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(w + i)));
        __m256 wf1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(w + i + 8u)));
        __m256 wf2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(w + i + 16u)));
        __m256 wf3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(w + i + 24u)));
        acc0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x + i), acc0);
        acc1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x + i + 8u), acc1);
        acc2 = _mm256_fmadd_ps(wf2, _mm256_loadu_ps(x + i + 16u), acc2);
        acc3 = _mm256_fmadd_ps(wf3, _mm256_loadu_ps(x + i + 24u), acc3);
    }

    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));

    for (; i + 8u <= n; i += 8u) {
        __m256 wf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(w + i)));
        acc0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), acc0);
    }

    float sum = avx2_hsum_f32(acc0);
    for (; i < n; i++) {
        sum += fp16_to_f32_scalar(w[i]) * x[i];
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
    out->dot_bf16_f32 = hbi_dot_bf16_f32_scalar;
    out->dot_f16_f32 = hbi_dot_f16_f32_scalar;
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
        out->dot_bf16_f32 = dot_bf16_f32_neon;
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FP16_FORMAT_IEEE)
        out->dot_f16_f32 = dot_f16_f32_neon;
#else
        out->dot_f16_f32 = hbi_dot_f16_f32_scalar;
#endif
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
        out->dot_bf16_f32 = dot_bf16_f32_avx2;
        out->dot_f16_f32 =
            ((hw & HBI_CPU_FEAT_F16C) != 0u) ? dot_f16_f32_avx2_f16c : hbi_dot_f16_f32_scalar;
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

/* ── Generic dtype-dispatched matvec ─────────────────────────────────────── */

typedef struct matvec_task_ctx {
    const hbi_cpu_simd_ops *simd;
    const void *w_data;
    hbi_dtype dtype;
    const float *x;
    float *y;
    size_t K;
} matvec_task_ctx;

static void matvec_worker(void *user, size_t start, size_t end, int worker_id) {
    HB_UNUSED(worker_id);
    const matvec_task_ctx *c = (const matvec_task_ctx *)user;
    const float *x = c->x;
    float *y = c->y;
    size_t K = c->K;

    switch (c->dtype) {
    case HBI_DTYPE_FP32: {
        const float *W = (const float *)c->w_data;
        hbi_dot_f32_fn dot = c->simd->dot_f32;
        for (size_t m = start; m < end; m++) {
            y[m] = dot(x, W + m * K, K);
        }
        break;
    }
    case HBI_DTYPE_BF16: {
        const uint16_t *W = (const uint16_t *)c->w_data;
        hbi_dot_u16_f32_fn dot = c->simd->dot_bf16_f32;
        for (size_t m = start; m < end; m++) {
            y[m] = dot(W + m * K, x, K);
        }
        break;
    }
    case HBI_DTYPE_FP16: {
        const uint16_t *W = (const uint16_t *)c->w_data;
        hbi_dot_u16_f32_fn dot = c->simd->dot_f16_f32;
        for (size_t m = start; m < end; m++) {
            y[m] = dot(W + m * K, x, K);
        }
        break;
    }
    default:
        break;
    }
}

hbi_status hbi_cpu_matvec(hbi_cpu_parallel *par, const hbi_cpu_simd_ops *simd, const hbi_tensor *W,
                          const float *x, float *y) {
    if (!W || !x || !y) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "cpu_matvec: NULL arg");
    }
    const void *w_data = hbi_tensor_cdata(W);
    if (!w_data) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "cpu_matvec: unbound weight tensor");
    }
    if (W->shape.rank != 2u || W->shape.dims[0] <= 0 || W->shape.dims[1] <= 0) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "cpu_matvec: W must be 2D with positive dims");
    }
    if (W->dtype != HBI_DTYPE_FP32 && W->dtype != HBI_DTYPE_BF16 && W->dtype != HBI_DTYPE_FP16) {
        return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0, "cpu_matvec: unsupported weight dtype '%s'",
                            hbi_dtype_str(W->dtype));
    }

    if (!simd) {
        simd = hbi_cpu_simd_get();
    }
    size_t M = (size_t)W->shape.dims[0];
    size_t K = (size_t)W->shape.dims[1];
    matvec_task_ctx args = {
        .simd = simd,
        .w_data = w_data,
        .dtype = W->dtype,
        .x = x,
        .y = y,
        .K = K,
    };

    if (!par || hbi_cpu_parallel_threads(par) <= 1) {
        matvec_worker(&args, 0u, M, 0);
        return HBI_OK;
    }

    size_t align = hbi_cpu_parallel_cacheline_bytes(par) / sizeof(float);
    hbi_cpu_parallel_for(par, M, align, matvec_worker, &args);
    return HBI_OK;
}
