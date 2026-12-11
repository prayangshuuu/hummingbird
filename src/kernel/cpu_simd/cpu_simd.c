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

/* ── Cache-blocked GEMM: Y[T, M] = X[T, K] * W[M, K]^T ────────────────────── */

#if HB_HAVE_NEON && (defined(__aarch64__) || defined(_M_ARM64))
static void gemm_4x4_f32_neon(const float *W, const float *X, float *Y, size_t M, size_t K,
                              size_t m, size_t t) {
    const float *w0 = W + m * K;
    const float *w1 = w0 + K;
    const float *w2 = w1 + K;
    const float *w3 = w2 + K;
    const float *x0 = X + t * K;
    const float *x1 = x0 + K;
    const float *x2 = x1 + K;
    const float *x3 = x2 + K;

    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f),
                c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f),
                c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f),
                c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f),
                c33 = vdupq_n_f32(0.0f);

    size_t k = 0u;
    for (; k + 4u <= K; k += 4u) {
        float32x4_t vw0 = vld1q_f32(w0 + k);
        float32x4_t vw1 = vld1q_f32(w1 + k);
        float32x4_t vw2 = vld1q_f32(w2 + k);
        float32x4_t vw3 = vld1q_f32(w3 + k);

        float32x4_t vx0 = vld1q_f32(x0 + k);
        c00 = vfmaq_f32(c00, vw0, vx0);
        c01 = vfmaq_f32(c01, vw1, vx0);
        c02 = vfmaq_f32(c02, vw2, vx0);
        c03 = vfmaq_f32(c03, vw3, vx0);

        float32x4_t vx1 = vld1q_f32(x1 + k);
        c10 = vfmaq_f32(c10, vw0, vx1);
        c11 = vfmaq_f32(c11, vw1, vx1);
        c12 = vfmaq_f32(c12, vw2, vx1);
        c13 = vfmaq_f32(c13, vw3, vx1);

        float32x4_t vx2 = vld1q_f32(x2 + k);
        c20 = vfmaq_f32(c20, vw0, vx2);
        c21 = vfmaq_f32(c21, vw1, vx2);
        c22 = vfmaq_f32(c22, vw2, vx2);
        c23 = vfmaq_f32(c23, vw3, vx2);

        float32x4_t vx3 = vld1q_f32(x3 + k);
        c30 = vfmaq_f32(c30, vw0, vx3);
        c31 = vfmaq_f32(c31, vw1, vx3);
        c32 = vfmaq_f32(c32, vw2, vx3);
        c33 = vfmaq_f32(c33, vw3, vx3);
    }

    float32x4_t s0 = vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03));
    float32x4_t s1 = vpaddq_f32(vpaddq_f32(c10, c11), vpaddq_f32(c12, c13));
    float32x4_t s2 = vpaddq_f32(vpaddq_f32(c20, c21), vpaddq_f32(c22, c23));
    float32x4_t s3 = vpaddq_f32(vpaddq_f32(c30, c31), vpaddq_f32(c32, c33));

    vst1q_f32(Y + t * M + m, s0);
    vst1q_f32(Y + (t + 1u) * M + m, s1);
    vst1q_f32(Y + (t + 2u) * M + m, s2);
    vst1q_f32(Y + (t + 3u) * M + m, s3);

    for (; k < K; k++) {
        float fw0 = w0[k], fw1 = w1[k], fw2 = w2[k], fw3 = w3[k];
        for (size_t r = 0u; r < 4u; r++) {
            float fx = X[(t + r) * K + k];
            float *yr = Y + (t + r) * M + m;
            yr[0] += fw0 * fx;
            yr[1] += fw1 * fx;
            yr[2] += fw2 * fx;
            yr[3] += fw3 * fx;
        }
    }
}

static void gemm_4x4_bf16_neon(const uint16_t *W, const float *X, float *Y, size_t M, size_t K,
                               size_t m, size_t t) {
    const uint16_t *w0 = W + m * K;
    const uint16_t *w1 = w0 + K;
    const uint16_t *w2 = w1 + K;
    const uint16_t *w3 = w2 + K;
    const float *x0 = X + t * K;
    const float *x1 = x0 + K;
    const float *x2 = x1 + K;
    const float *x3 = x2 + K;

    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f),
                c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f),
                c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f),
                c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f),
                c33 = vdupq_n_f32(0.0f);

    uint16x8_t z16 = vdupq_n_u16(0u);
    size_t k = 0u;
    for (; k + 8u <= K; k += 8u) {
        uint16x8_t bw0 = vld1q_u16(w0 + k);
        uint16x8_t bw1 = vld1q_u16(w1 + k);
        uint16x8_t bw2 = vld1q_u16(w2 + k);
        uint16x8_t bw3 = vld1q_u16(w3 + k);

        float32x4_t w0_lo = vreinterpretq_f32_u16(vzip1q_u16(z16, bw0));
        float32x4_t w0_hi = vreinterpretq_f32_u16(vzip2q_u16(z16, bw0));
        float32x4_t w1_lo = vreinterpretq_f32_u16(vzip1q_u16(z16, bw1));
        float32x4_t w1_hi = vreinterpretq_f32_u16(vzip2q_u16(z16, bw1));
        float32x4_t w2_lo = vreinterpretq_f32_u16(vzip1q_u16(z16, bw2));
        float32x4_t w2_hi = vreinterpretq_f32_u16(vzip2q_u16(z16, bw2));
        float32x4_t w3_lo = vreinterpretq_f32_u16(vzip1q_u16(z16, bw3));
        float32x4_t w3_hi = vreinterpretq_f32_u16(vzip2q_u16(z16, bw3));

        float32x4_t x0_lo = vld1q_f32(x0 + k);
        float32x4_t x0_hi = vld1q_f32(x0 + k + 4u);
        c00 = vfmaq_f32(c00, w0_lo, x0_lo);
        c01 = vfmaq_f32(c01, w1_lo, x0_lo);
        c02 = vfmaq_f32(c02, w2_lo, x0_lo);
        c03 = vfmaq_f32(c03, w3_lo, x0_lo);
        c00 = vfmaq_f32(c00, w0_hi, x0_hi);
        c01 = vfmaq_f32(c01, w1_hi, x0_hi);
        c02 = vfmaq_f32(c02, w2_hi, x0_hi);
        c03 = vfmaq_f32(c03, w3_hi, x0_hi);

        float32x4_t x1_lo = vld1q_f32(x1 + k);
        float32x4_t x1_hi = vld1q_f32(x1 + k + 4u);
        c10 = vfmaq_f32(c10, w0_lo, x1_lo);
        c11 = vfmaq_f32(c11, w1_lo, x1_lo);
        c12 = vfmaq_f32(c12, w2_lo, x1_lo);
        c13 = vfmaq_f32(c13, w3_lo, x1_lo);
        c10 = vfmaq_f32(c10, w0_hi, x1_hi);
        c11 = vfmaq_f32(c11, w1_hi, x1_hi);
        c12 = vfmaq_f32(c12, w2_hi, x1_hi);
        c13 = vfmaq_f32(c13, w3_hi, x1_hi);

        float32x4_t x2_lo = vld1q_f32(x2 + k);
        float32x4_t x2_hi = vld1q_f32(x2 + k + 4u);
        c20 = vfmaq_f32(c20, w0_lo, x2_lo);
        c21 = vfmaq_f32(c21, w1_lo, x2_lo);
        c22 = vfmaq_f32(c22, w2_lo, x2_lo);
        c23 = vfmaq_f32(c23, w3_lo, x2_lo);
        c20 = vfmaq_f32(c20, w0_hi, x2_hi);
        c21 = vfmaq_f32(c21, w1_hi, x2_hi);
        c22 = vfmaq_f32(c22, w2_hi, x2_hi);
        c23 = vfmaq_f32(c23, w3_hi, x2_hi);

        float32x4_t x3_lo = vld1q_f32(x3 + k);
        float32x4_t x3_hi = vld1q_f32(x3 + k + 4u);
        c30 = vfmaq_f32(c30, w0_lo, x3_lo);
        c31 = vfmaq_f32(c31, w1_lo, x3_lo);
        c32 = vfmaq_f32(c32, w2_lo, x3_lo);
        c33 = vfmaq_f32(c33, w3_lo, x3_lo);
        c30 = vfmaq_f32(c30, w0_hi, x3_hi);
        c31 = vfmaq_f32(c31, w1_hi, x3_hi);
        c32 = vfmaq_f32(c32, w2_hi, x3_hi);
        c33 = vfmaq_f32(c33, w3_hi, x3_hi);
    }

    float32x4_t s0 = vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03));
    float32x4_t s1 = vpaddq_f32(vpaddq_f32(c10, c11), vpaddq_f32(c12, c13));
    float32x4_t s2 = vpaddq_f32(vpaddq_f32(c20, c21), vpaddq_f32(c22, c23));
    float32x4_t s3 = vpaddq_f32(vpaddq_f32(c30, c31), vpaddq_f32(c32, c33));

    vst1q_f32(Y + t * M + m, s0);
    vst1q_f32(Y + (t + 1u) * M + m, s1);
    vst1q_f32(Y + (t + 2u) * M + m, s2);
    vst1q_f32(Y + (t + 3u) * M + m, s3);

    for (; k < K; k++) {
        float fw0 = bf16_to_f32_scalar(w0[k]), fw1 = bf16_to_f32_scalar(w1[k]),
              fw2 = bf16_to_f32_scalar(w2[k]), fw3 = bf16_to_f32_scalar(w3[k]);
        for (size_t r = 0u; r < 4u; r++) {
            float fx = X[(t + r) * K + k];
            float *yr = Y + (t + r) * M + m;
            yr[0] += fw0 * fx;
            yr[1] += fw1 * fx;
            yr[2] += fw2 * fx;
            yr[3] += fw3 * fx;
        }
    }
}

#if defined(__ARM_FP16_FORMAT_IEEE)
static void gemm_4x4_f16_neon(const uint16_t *W, const float *X, float *Y, size_t M, size_t K,
                              size_t m, size_t t) {
    const uint16_t *w0 = W + m * K;
    const uint16_t *w1 = w0 + K;
    const uint16_t *w2 = w1 + K;
    const uint16_t *w3 = w2 + K;
    const float *x0 = X + t * K;
    const float *x1 = x0 + K;
    const float *x2 = x1 + K;
    const float *x3 = x2 + K;

    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f),
                c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f),
                c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f),
                c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f),
                c33 = vdupq_n_f32(0.0f);

    size_t k = 0u;
    for (; k + 8u <= K; k += 8u) {
        uint16x8_t hw0 = vld1q_u16(w0 + k);
        uint16x8_t hw1 = vld1q_u16(w1 + k);
        uint16x8_t hw2 = vld1q_u16(w2 + k);
        uint16x8_t hw3 = vld1q_u16(w3 + k);

        float32x4_t w0_lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw0)));
        float32x4_t w0_hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw0)));
        float32x4_t w1_lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw1)));
        float32x4_t w1_hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw1)));
        float32x4_t w2_lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw2)));
        float32x4_t w2_hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw2)));
        float32x4_t w3_lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hw3)));
        float32x4_t w3_hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hw3)));

        float32x4_t x0_lo = vld1q_f32(x0 + k);
        float32x4_t x0_hi = vld1q_f32(x0 + k + 4u);
        c00 = vfmaq_f32(c00, w0_lo, x0_lo);
        c01 = vfmaq_f32(c01, w1_lo, x0_lo);
        c02 = vfmaq_f32(c02, w2_lo, x0_lo);
        c03 = vfmaq_f32(c03, w3_lo, x0_lo);
        c00 = vfmaq_f32(c00, w0_hi, x0_hi);
        c01 = vfmaq_f32(c01, w1_hi, x0_hi);
        c02 = vfmaq_f32(c02, w2_hi, x0_hi);
        c03 = vfmaq_f32(c03, w3_hi, x0_hi);

        float32x4_t x1_lo = vld1q_f32(x1 + k);
        float32x4_t x1_hi = vld1q_f32(x1 + k + 4u);
        c10 = vfmaq_f32(c10, w0_lo, x1_lo);
        c11 = vfmaq_f32(c11, w1_lo, x1_lo);
        c12 = vfmaq_f32(c12, w2_lo, x1_lo);
        c13 = vfmaq_f32(c13, w3_lo, x1_lo);
        c10 = vfmaq_f32(c10, w0_hi, x1_hi);
        c11 = vfmaq_f32(c11, w1_hi, x1_hi);
        c12 = vfmaq_f32(c12, w2_hi, x1_hi);
        c13 = vfmaq_f32(c13, w3_hi, x1_hi);

        float32x4_t x2_lo = vld1q_f32(x2 + k);
        float32x4_t x2_hi = vld1q_f32(x2 + k + 4u);
        c20 = vfmaq_f32(c20, w0_lo, x2_lo);
        c21 = vfmaq_f32(c21, w1_lo, x2_lo);
        c22 = vfmaq_f32(c22, w2_lo, x2_lo);
        c23 = vfmaq_f32(c23, w3_lo, x2_lo);
        c20 = vfmaq_f32(c20, w0_hi, x2_hi);
        c21 = vfmaq_f32(c21, w1_hi, x2_hi);
        c22 = vfmaq_f32(c22, w2_hi, x2_hi);
        c23 = vfmaq_f32(c23, w3_hi, x2_hi);

        float32x4_t x3_lo = vld1q_f32(x3 + k);
        float32x4_t x3_hi = vld1q_f32(x3 + k + 4u);
        c30 = vfmaq_f32(c30, w0_lo, x3_lo);
        c31 = vfmaq_f32(c31, w1_lo, x3_lo);
        c32 = vfmaq_f32(c32, w2_lo, x3_lo);
        c33 = vfmaq_f32(c33, w3_lo, x3_lo);
        c30 = vfmaq_f32(c30, w0_hi, x3_hi);
        c31 = vfmaq_f32(c31, w1_hi, x3_hi);
        c32 = vfmaq_f32(c32, w2_hi, x3_hi);
        c33 = vfmaq_f32(c33, w3_hi, x3_hi);
    }

    float32x4_t s0 = vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03));
    float32x4_t s1 = vpaddq_f32(vpaddq_f32(c10, c11), vpaddq_f32(c12, c13));
    float32x4_t s2 = vpaddq_f32(vpaddq_f32(c20, c21), vpaddq_f32(c22, c23));
    float32x4_t s3 = vpaddq_f32(vpaddq_f32(c30, c31), vpaddq_f32(c32, c33));

    vst1q_f32(Y + t * M + m, s0);
    vst1q_f32(Y + (t + 1u) * M + m, s1);
    vst1q_f32(Y + (t + 2u) * M + m, s2);
    vst1q_f32(Y + (t + 3u) * M + m, s3);

    for (; k < K; k++) {
        float fw0 = fp16_to_f32_scalar(w0[k]), fw1 = fp16_to_f32_scalar(w1[k]),
              fw2 = fp16_to_f32_scalar(w2[k]), fw3 = fp16_to_f32_scalar(w3[k]);
        for (size_t r = 0u; r < 4u; r++) {
            float fx = X[(t + r) * K + k];
            float *yr = Y + (t + r) * M + m;
            yr[0] += fw0 * fx;
            yr[1] += fw1 * fx;
            yr[2] += fw2 * fx;
            yr[3] += fw3 * fx;
        }
    }
}
#endif
#endif /* HB_HAVE_NEON && aarch64 */

#if HB_HAVE_X86_64
HB_TARGET_AVX2_FMA
static void gemm_2x4_f32_avx2(const float *W, const float *X, float *Y, size_t M, size_t K,
                              size_t m, size_t t) {
    const float *w0 = W + m * K;
    const float *w1 = w0 + K;
    const float *x0 = X + t * K;
    const float *x1 = x0 + K;
    const float *x2 = x1 + K;
    const float *x3 = x2 + K;

    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

    size_t k = 0u;
    for (; k + 8u <= K; k += 8u) {
        __m256 vw0 = _mm256_loadu_ps(w0 + k);
        __m256 vw1 = _mm256_loadu_ps(w1 + k);
        __m256 vx0 = _mm256_loadu_ps(x0 + k);
        __m256 vx1 = _mm256_loadu_ps(x1 + k);
        __m256 vx2 = _mm256_loadu_ps(x2 + k);
        __m256 vx3 = _mm256_loadu_ps(x3 + k);
        c00 = _mm256_fmadd_ps(vw0, vx0, c00);
        c01 = _mm256_fmadd_ps(vw1, vx0, c01);
        c10 = _mm256_fmadd_ps(vw0, vx1, c10);
        c11 = _mm256_fmadd_ps(vw1, vx1, c11);
        c20 = _mm256_fmadd_ps(vw0, vx2, c20);
        c21 = _mm256_fmadd_ps(vw1, vx2, c21);
        c30 = _mm256_fmadd_ps(vw0, vx3, c30);
        c31 = _mm256_fmadd_ps(vw1, vx3, c31);
    }

    float s00 = avx2_hsum_f32(c00), s01 = avx2_hsum_f32(c01);
    float s10 = avx2_hsum_f32(c10), s11 = avx2_hsum_f32(c11);
    float s20 = avx2_hsum_f32(c20), s21 = avx2_hsum_f32(c21);
    float s30 = avx2_hsum_f32(c30), s31 = avx2_hsum_f32(c31);
    for (; k < K; k++) {
        float fw0 = w0[k], fw1 = w1[k];
        float fx0 = x0[k], fx1 = x1[k], fx2 = x2[k], fx3 = x3[k];
        s00 += fw0 * fx0;
        s01 += fw1 * fx0;
        s10 += fw0 * fx1;
        s11 += fw1 * fx1;
        s20 += fw0 * fx2;
        s21 += fw1 * fx2;
        s30 += fw0 * fx3;
        s31 += fw1 * fx3;
    }
    Y[t * M + m] = s00;
    Y[t * M + m + 1u] = s01;
    Y[(t + 1u) * M + m] = s10;
    Y[(t + 1u) * M + m + 1u] = s11;
    Y[(t + 2u) * M + m] = s20;
    Y[(t + 2u) * M + m + 1u] = s21;
    Y[(t + 3u) * M + m] = s30;
    Y[(t + 3u) * M + m + 1u] = s31;
}

HB_TARGET_AVX2_FMA
static void gemm_2x4_bf16_avx2(const uint16_t *W, const float *X, float *Y, size_t M, size_t K,
                               size_t m, size_t t) {
    const uint16_t *w0 = W + m * K;
    const uint16_t *w1 = w0 + K;
    const float *x0 = X + t * K;
    const float *x1 = x0 + K;
    const float *x2 = x1 + K;
    const float *x3 = x2 + K;

    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

    size_t k = 0u;
    for (; k + 8u <= K; k += 8u) {
        __m256 vw0 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(w0 + k))), 16));
        __m256 vw1 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(w1 + k))), 16));
        __m256 vx0 = _mm256_loadu_ps(x0 + k);
        __m256 vx1 = _mm256_loadu_ps(x1 + k);
        __m256 vx2 = _mm256_loadu_ps(x2 + k);
        __m256 vx3 = _mm256_loadu_ps(x3 + k);
        c00 = _mm256_fmadd_ps(vw0, vx0, c00);
        c01 = _mm256_fmadd_ps(vw1, vx0, c01);
        c10 = _mm256_fmadd_ps(vw0, vx1, c10);
        c11 = _mm256_fmadd_ps(vw1, vx1, c11);
        c20 = _mm256_fmadd_ps(vw0, vx2, c20);
        c21 = _mm256_fmadd_ps(vw1, vx2, c21);
        c30 = _mm256_fmadd_ps(vw0, vx3, c30);
        c31 = _mm256_fmadd_ps(vw1, vx3, c31);
    }

    float s00 = avx2_hsum_f32(c00), s01 = avx2_hsum_f32(c01);
    float s10 = avx2_hsum_f32(c10), s11 = avx2_hsum_f32(c11);
    float s20 = avx2_hsum_f32(c20), s21 = avx2_hsum_f32(c21);
    float s30 = avx2_hsum_f32(c30), s31 = avx2_hsum_f32(c31);
    for (; k < K; k++) {
        float fw0 = bf16_to_f32_scalar(w0[k]), fw1 = bf16_to_f32_scalar(w1[k]);
        float fx0 = x0[k], fx1 = x1[k], fx2 = x2[k], fx3 = x3[k];
        s00 += fw0 * fx0;
        s01 += fw1 * fx0;
        s10 += fw0 * fx1;
        s11 += fw1 * fx1;
        s20 += fw0 * fx2;
        s21 += fw1 * fx2;
        s30 += fw0 * fx3;
        s31 += fw1 * fx3;
    }
    Y[t * M + m] = s00;
    Y[t * M + m + 1u] = s01;
    Y[(t + 1u) * M + m] = s10;
    Y[(t + 1u) * M + m + 1u] = s11;
    Y[(t + 2u) * M + m] = s20;
    Y[(t + 2u) * M + m + 1u] = s21;
    Y[(t + 3u) * M + m] = s30;
    Y[(t + 3u) * M + m + 1u] = s31;
}

HB_TARGET_AVX2_FMA_F16C
static void gemm_2x4_f16_avx2_f16c(const uint16_t *W, const float *X, float *Y, size_t M, size_t K,
                                   size_t m, size_t t) {
    const uint16_t *w0 = W + m * K;
    const uint16_t *w1 = w0 + K;
    const float *x0 = X + t * K;
    const float *x1 = x0 + K;
    const float *x2 = x1 + K;
    const float *x3 = x2 + K;

    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

    size_t k = 0u;
    for (; k + 8u <= K; k += 8u) {
        __m256 vw0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(w0 + k)));
        __m256 vw1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(w1 + k)));
        __m256 vx0 = _mm256_loadu_ps(x0 + k);
        __m256 vx1 = _mm256_loadu_ps(x1 + k);
        __m256 vx2 = _mm256_loadu_ps(x2 + k);
        __m256 vx3 = _mm256_loadu_ps(x3 + k);
        c00 = _mm256_fmadd_ps(vw0, vx0, c00);
        c01 = _mm256_fmadd_ps(vw1, vx0, c01);
        c10 = _mm256_fmadd_ps(vw0, vx1, c10);
        c11 = _mm256_fmadd_ps(vw1, vx1, c11);
        c20 = _mm256_fmadd_ps(vw0, vx2, c20);
        c21 = _mm256_fmadd_ps(vw1, vx2, c21);
        c30 = _mm256_fmadd_ps(vw0, vx3, c30);
        c31 = _mm256_fmadd_ps(vw1, vx3, c31);
    }

    float s00 = avx2_hsum_f32(c00), s01 = avx2_hsum_f32(c01);
    float s10 = avx2_hsum_f32(c10), s11 = avx2_hsum_f32(c11);
    float s20 = avx2_hsum_f32(c20), s21 = avx2_hsum_f32(c21);
    float s30 = avx2_hsum_f32(c30), s31 = avx2_hsum_f32(c31);
    for (; k < K; k++) {
        float fw0 = fp16_to_f32_scalar(w0[k]), fw1 = fp16_to_f32_scalar(w1[k]);
        float fx0 = x0[k], fx1 = x1[k], fx2 = x2[k], fx3 = x3[k];
        s00 += fw0 * fx0;
        s01 += fw1 * fx0;
        s10 += fw0 * fx1;
        s11 += fw1 * fx1;
        s20 += fw0 * fx2;
        s21 += fw1 * fx2;
        s30 += fw0 * fx3;
        s31 += fw1 * fx3;
    }
    Y[t * M + m] = s00;
    Y[t * M + m + 1u] = s01;
    Y[(t + 1u) * M + m] = s10;
    Y[(t + 1u) * M + m + 1u] = s11;
    Y[(t + 2u) * M + m] = s20;
    Y[(t + 2u) * M + m + 1u] = s21;
    Y[(t + 3u) * M + m] = s30;
    Y[(t + 3u) * M + m + 1u] = s31;
}
#endif

typedef struct gemm_task_ctx {
    const hbi_cpu_simd_ops *simd;
    const void *w_data;
    hbi_dtype dtype;
    const float *X;
    float *Y;
    size_t T;
    size_t M;
    size_t K;
} gemm_task_ctx;

static void gemm_worker(void *user, size_t start, size_t end, int worker_id) {
    HB_UNUSED(worker_id);
    const gemm_task_ctx *c = (const gemm_task_ctx *)user;
    const hbi_cpu_simd_ops *simd = c->simd;
    const float *X = c->X;
    float *Y = c->Y;
    size_t T = c->T;
    size_t M = c->M;
    size_t K = c->K;
    bool use_scalar = (strcmp(simd->backend_name, "scalar") == 0);

    for (size_t t0 = 0u; t0 < T; t0 += 32u) {
        size_t t1 = t0 + 32u;
        if (t1 > T) {
            t1 = T;
        }
        size_t m = start;

#if HB_HAVE_NEON && (defined(__aarch64__) || defined(_M_ARM64))
        if (!use_scalar && strcmp(simd->backend_name, "neon") == 0) {
            for (; m + 4u <= end; m += 4u) {
                size_t t = t0;
                for (; t + 4u <= t1; t += 4u) {
                    if (c->dtype == HBI_DTYPE_FP32) {
                        gemm_4x4_f32_neon((const float *)c->w_data, X, Y, M, K, m, t);
                    } else if (c->dtype == HBI_DTYPE_BF16) {
                        gemm_4x4_bf16_neon((const uint16_t *)c->w_data, X, Y, M, K, m, t);
                    } else {
#if defined(__ARM_FP16_FORMAT_IEEE)
                        gemm_4x4_f16_neon((const uint16_t *)c->w_data, X, Y, M, K, m, t);
#else
                        for (size_t rr = 0u; rr < 4u; rr++) {
                            for (size_t cc = 0u; cc < 4u; cc++) {
                                Y[(t + rr) * M + (m + cc)] =
                                    simd->dot_f16_f32((const uint16_t *)c->w_data + (m + cc) * K,
                                                      X + (t + rr) * K, K);
                            }
                        }
#endif
                    }
                }
                for (; t < t1; t++) {
                    const float *xt = X + t * K;
                    for (size_t cc = 0u; cc < 4u; cc++) {
                        if (c->dtype == HBI_DTYPE_FP32) {
                            Y[t * M + (m + cc)] =
                                simd->dot_f32(xt, (const float *)c->w_data + (m + cc) * K, K);
                        } else if (c->dtype == HBI_DTYPE_BF16) {
                            Y[t * M + (m + cc)] = simd->dot_bf16_f32(
                                (const uint16_t *)c->w_data + (m + cc) * K, xt, K);
                        } else {
                            Y[t * M + (m + cc)] = simd->dot_f16_f32(
                                (const uint16_t *)c->w_data + (m + cc) * K, xt, K);
                        }
                    }
                }
            }
        }
#elif HB_HAVE_X86_64
        if (!use_scalar && strcmp(simd->backend_name, "avx2") == 0) {
            for (; m + 2u <= end; m += 2u) {
                size_t t = t0;
                for (; t + 4u <= t1; t += 4u) {
                    if (c->dtype == HBI_DTYPE_FP32) {
                        gemm_2x4_f32_avx2((const float *)c->w_data, X, Y, M, K, m, t);
                    } else if (c->dtype == HBI_DTYPE_BF16) {
                        gemm_2x4_bf16_avx2((const uint16_t *)c->w_data, X, Y, M, K, m, t);
                    } else if ((simd->active_features & HBI_CPU_FEAT_F16C) != 0u) {
                        gemm_2x4_f16_avx2_f16c((const uint16_t *)c->w_data, X, Y, M, K, m, t);
                    } else {
                        for (size_t rr = 0u; rr < 4u; rr++) {
                            for (size_t cc = 0u; cc < 2u; cc++) {
                                Y[(t + rr) * M + (m + cc)] =
                                    simd->dot_f16_f32((const uint16_t *)c->w_data + (m + cc) * K,
                                                      X + (t + rr) * K, K);
                            }
                        }
                    }
                }
                for (; t < t1; t++) {
                    const float *xt = X + t * K;
                    for (size_t cc = 0u; cc < 2u; cc++) {
                        if (c->dtype == HBI_DTYPE_FP32) {
                            Y[t * M + (m + cc)] =
                                simd->dot_f32(xt, (const float *)c->w_data + (m + cc) * K, K);
                        } else if (c->dtype == HBI_DTYPE_BF16) {
                            Y[t * M + (m + cc)] = simd->dot_bf16_f32(
                                (const uint16_t *)c->w_data + (m + cc) * K, xt, K);
                        } else {
                            Y[t * M + (m + cc)] = simd->dot_f16_f32(
                                (const uint16_t *)c->w_data + (m + cc) * K, xt, K);
                        }
                    }
                }
            }
        }
#else
        (void)use_scalar;
#endif

        for (; m < end; m++) {
            if (c->dtype == HBI_DTYPE_FP32) {
                const float *wm = (const float *)c->w_data + m * K;
                hbi_dot_f32_fn dot = simd->dot_f32;
                for (size_t t = t0; t < t1; t++) {
                    Y[t * M + m] = dot(X + t * K, wm, K);
                }
            } else if (c->dtype == HBI_DTYPE_BF16) {
                const uint16_t *wm = (const uint16_t *)c->w_data + m * K;
                hbi_dot_u16_f32_fn dot = simd->dot_bf16_f32;
                for (size_t t = t0; t < t1; t++) {
                    Y[t * M + m] = dot(wm, X + t * K, K);
                }
            } else {
                const uint16_t *wm = (const uint16_t *)c->w_data + m * K;
                hbi_dot_u16_f32_fn dot = simd->dot_f16_f32;
                for (size_t t = t0; t < t1; t++) {
                    Y[t * M + m] = dot(wm, X + t * K, K);
                }
            }
        }
    }
}

hbi_status hbi_cpu_gemm(hbi_cpu_parallel *par, const hbi_cpu_simd_ops *simd, const hbi_tensor *W,
                        const float *X, float *Y, size_t T) {
    if (!W || !X || !Y) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "cpu_gemm: NULL arg");
    }
    if (T == 0u) {
        return HBI_OK;
    }
    if (T == 1u) {
        return hbi_cpu_matvec(par, simd, W, X, Y);
    }
    const void *w_data = hbi_tensor_cdata(W);
    if (!w_data) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "cpu_gemm: unbound weight tensor");
    }
    if (W->shape.rank != 2u || W->shape.dims[0] <= 0 || W->shape.dims[1] <= 0) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "cpu_gemm: W must be 2D with positive dims");
    }
    if (W->dtype != HBI_DTYPE_FP32 && W->dtype != HBI_DTYPE_BF16 && W->dtype != HBI_DTYPE_FP16) {
        return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0, "cpu_gemm: unsupported weight dtype '%s'",
                            hbi_dtype_str(W->dtype));
    }
    if (!simd) {
        simd = hbi_cpu_simd_get();
    }

    size_t M = (size_t)W->shape.dims[0];
    size_t K = (size_t)W->shape.dims[1];
    gemm_task_ctx args = {
        .simd = simd,
        .w_data = w_data,
        .dtype = W->dtype,
        .X = X,
        .Y = Y,
        .T = T,
        .M = M,
        .K = K,
    };

    if (!par || hbi_cpu_parallel_threads(par) <= 1) {
        gemm_worker(&args, 0u, M, 0);
        return HBI_OK;
    }

    size_t align = hbi_cpu_parallel_cacheline_bytes(par) / sizeof(float);
    hbi_cpu_parallel_for(par, M, align, gemm_worker, &args);
    return HBI_OK;
}
