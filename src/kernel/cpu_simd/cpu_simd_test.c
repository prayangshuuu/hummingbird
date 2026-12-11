/* cpu_simd_test.c — Unit tests for SIMD dot/axpy/scale kernels and runtime dispatch. */
#include "kernel/cpu_simd/cpu_simd.h"

#include "hbi_test.h"
#include "kernel/cpu_parallel.h"
#include "platform/platform.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t f32_to_bf16_trunc(float f) {
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    return (uint16_t)(bits >> 16);
}

static uint16_t f32_to_fp16_rne(float f) {
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t)sign;
        }
        mant = (mant | 0x800000u) >> (uint32_t)(1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if ((mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && (h & 1u) != 0u)) {
        h++;
    }
    return (uint16_t)h;
}

static uint32_t lcg_next(uint32_t *state) {
    *state = (*state * 1664525u) + 1013904223u;
    return *state;
}

static float rand_sym(uint32_t *state) {
    return ((float)(lcg_next(state) & 0xFFFFu) / 32768.0f) - 1.0f;
}

static float rand_pos(uint32_t *state) {
    return ((float)(lcg_next(state) & 0xFFFFu) / 65536.0f) + 0.05f;
}

static void set_env_var(const char *name, const char *val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static void test_dispatch_and_scalar_override(void) {
    hbi_cpu_info info;
    HBI_CHECK_EQ_INT(hbi_cpu_query(&info), HBI_OK);
#if defined(__aarch64__) || defined(__ARM_NEON) || defined(_M_ARM64)
    HBI_CHECK((info.features & HBI_CPU_FEAT_NEON) != 0u);
#endif

    set_env_var("HB_CPU_FEATURES", "scalar");
    const hbi_cpu_simd_ops *sc = hbi_cpu_simd_reinit();
    HBI_CHECK(sc != NULL);
    HBI_CHECK_STR_EQ(sc->backend_name, "scalar");
    HBI_CHECK(sc->dot_f32 == hbi_dot_f32_scalar);

    set_env_var("HB_CPU_FEATURES", NULL);
    const hbi_cpu_simd_ops *ops = hbi_cpu_simd_reinit();
    HBI_CHECK(ops != NULL);
#if defined(__aarch64__) || defined(__ARM_NEON) || defined(_M_ARM64)
    HBI_CHECK_STR_EQ(ops->backend_name, "neon");
#elif defined(__x86_64__) || defined(_M_X64)
    if ((info.features & (HBI_CPU_FEAT_AVX2 | HBI_CPU_FEAT_FMA)) ==
        (HBI_CPU_FEAT_AVX2 | HBI_CPU_FEAT_FMA)) {
        HBI_CHECK_STR_EQ(ops->backend_name, "avx2");
    }
#endif
}

static void test_dot_axpy_scale_lengths_and_unaligned(void) {
    set_env_var("HB_CPU_FEATURES", NULL);
    const hbi_cpu_simd_ops *ops = hbi_cpu_simd_reinit();
    HBI_CHECK(ops != NULL);

    const size_t max_len = 1025u;
    float *a_buf = (float *)malloc((max_len + 8u) * sizeof(float));
    float *b_buf = (float *)malloc((max_len + 8u) * sizeof(float));
    float *dst_ref = (float *)malloc((max_len + 8u) * sizeof(float));
    float *dst_got = (float *)malloc((max_len + 8u) * sizeof(float));
    HBI_CHECK(a_buf && b_buf && dst_ref && dst_got);

    uint32_t rng = 0x12345678u;
    /* Exercise lengths 0..1025 across alignment offsets 0..3 floats (4-byte aligned). */
    for (size_t off = 0u; off < 4u; off++) {
        for (size_t i = 0u; i < max_len + 4u; i++) {
            a_buf[i] = rand_sym(&rng);
            b_buf[i] = rand_sym(&rng);
        }
        const float *a = a_buf + off;
        const float *b = b_buf + ((off + 1u) & 3u);

        for (size_t len = 0u; len <= max_len; len++) {
            float ref = hbi_dot_f32_scalar(a, b, len);
            float got = ops->dot_f32(a, b, len);

            float abs_sum = 0.0f;
            for (size_t k = 0u; k < len; k++) {
                abs_sum += fabsf(a[k] * b[k]);
            }
            float tol = HBI_CPU_SIMD_DOT_REL_TOL * fmaxf(1.0f, abs_sum);
            HBI_CHECK(fabsf(got - ref) <= tol);
        }

        /* Positive vectors: check strict relative tolerance <= 1e-5 per dot. */
        for (size_t i = 0u; i < max_len + 4u; i++) {
            a_buf[i] = rand_pos(&rng);
            b_buf[i] = rand_pos(&rng);
        }
        for (size_t len = 1u; len <= max_len; len += (len < 64u ? 1u : 17u)) {
            float ref = hbi_dot_f32_scalar(a, b, len);
            float got = ops->dot_f32(a, b, len);
            float rel_err = fabsf(got - ref) / fmaxf(1e-12f, fabsf(ref));
            HBI_CHECK(rel_err <= HBI_CPU_SIMD_DOT_REL_TOL);
        }

        /* axpy_f32 and scale_f32 across lengths 1..1025 (including tails and offsets). */
        for (size_t len = 1u; len <= max_len; len += (len < 64u ? 1u : 19u)) {
            for (size_t i = 0u; i < len + 4u; i++) {
                dst_ref[i] = (float)(i % 13u) * 0.25f - 1.0f;
                dst_got[i] = dst_ref[i];
            }
            float *dr = dst_ref + off;
            float *dg = dst_got + off;
            hbi_axpy_f32_scalar(dr, a, 0.375f, len);
            ops->axpy_f32(dg, a, 0.375f, len);
            for (size_t i = 0u; i < len; i++) {
                HBI_CHECK(fabsf(dg[i] - dr[i]) <= 1e-5f);
            }
            hbi_scale_f32_scalar(dr, 0.75f, len);
            ops->scale_f32(dg, 0.75f, len);
            for (size_t i = 0u; i < len; i++) {
                HBI_CHECK(fabsf(dg[i] - dr[i]) <= 1e-5f);
            }
        }
    }

    free(a_buf);
    free(b_buf);
    free(dst_ref);
    free(dst_got);
}

static void test_bf16_f16_dots_and_matvec(void) {
    set_env_var("HB_CPU_FEATURES", NULL);
    const hbi_cpu_simd_ops *ops = hbi_cpu_simd_reinit();
    HBI_CHECK(ops != NULL);

    const size_t max_len = 1025u;
    uint16_t *w_bf16 = (uint16_t *)malloc((max_len + 8u) * sizeof(uint16_t));
    uint16_t *w_f16 = (uint16_t *)malloc((max_len + 8u) * sizeof(uint16_t));
    float *x_buf = (float *)malloc((max_len + 8u) * sizeof(float));
    HBI_CHECK(w_bf16 && w_f16 && x_buf);

    uint32_t rng = 0xCAFEBABEu;
    for (size_t off = 0u; off < 4u; off++) {
        for (size_t i = 0u; i < max_len + 4u; i++) {
            float wf = rand_sym(&rng);
            w_bf16[i] = f32_to_bf16_trunc(wf);
            w_f16[i] = f32_to_fp16_rne(wf);
            x_buf[i] = rand_sym(&rng);
        }
        const uint16_t *wb = w_bf16 + off;
        const uint16_t *wh = w_f16 + ((off + 1u) & 3u);
        const float *x = x_buf + ((off + 2u) & 3u);

        for (size_t len = 0u; len <= max_len; len++) {
            float ref_b = hbi_dot_bf16_f32_scalar(wb, x, len);
            float got_b = ops->dot_bf16_f32(wb, x, len);
            float ref_h = hbi_dot_f16_f32_scalar(wh, x, len);
            float got_h = ops->dot_f16_f32(wh, x, len);

            float abs_sum = 0.0f;
            for (size_t k = 0u; k < len; k++) {
                abs_sum += fabsf(x[k]);
            }
            float tol = HBI_CPU_SIMD_DOT_REL_TOL * fmaxf(1.0f, abs_sum);
            HBI_CHECK(fabsf(got_b - ref_b) <= tol);
            HBI_CHECK(fabsf(got_h - ref_h) <= tol);
        }
    }

    /* Exercise hbi_cpu_matvec across FP32, BF16, and FP16 with and without thread pool. */
    const int64_t M = 67;
    const int64_t K = 99;
    hbi_shape wshape = {.rank = 2, .dims = {M, K}};
    hbi_tensor t_f32, t_bf16, t_f16;
    HBI_CHECK_EQ_INT(hbi_tensor_alloc(&t_f32, HBI_DTYPE_FP32, &wshape), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_tensor_alloc(&t_bf16, HBI_DTYPE_BF16, &wshape), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_tensor_alloc(&t_f16, HBI_DTYPE_FP16, &wshape), HBI_OK);

    float *x = (float *)malloc((size_t)K * sizeof(float));
    float *y_ref = (float *)malloc((size_t)M * sizeof(float));
    float *y_par = (float *)malloc((size_t)M * sizeof(float));
    HBI_CHECK(x && y_ref && y_par);

    for (int64_t k = 0; k < K; k++) {
        x[k] = rand_sym(&rng);
    }
    float *pf32 = (float *)t_f32.data;
    uint16_t *pbf16 = (uint16_t *)t_bf16.data;
    uint16_t *pf16 = (uint16_t *)t_f16.data;
    for (int64_t i = 0; i < M * K; i++) {
        float v = rand_sym(&rng);
        pf32[i] = v;
        pbf16[i] = f32_to_bf16_trunc(v);
        pf16[i] = f32_to_fp16_rne(v);
    }

    hbi_cpu_parallel *par = NULL;
    HBI_CHECK_EQ_INT(hbi_cpu_parallel_create(&par, 4), HBI_OK);

    const hbi_tensor *mats[] = {&t_f32, &t_bf16, &t_f16};
    for (size_t i = 0; i < 3u; i++) {
        HBI_CHECK_EQ_INT(hbi_cpu_matvec(NULL, ops, mats[i], x, y_ref), HBI_OK);
        HBI_CHECK_EQ_INT(hbi_cpu_matvec(par, ops, mats[i], x, y_par), HBI_OK);
        HBI_CHECK(memcmp(y_ref, y_par, (size_t)M * sizeof(float)) == 0);
    }

    /* Exercise hbi_cpu_gemm across non-multiple T and dtypes vs hbi_cpu_matvec. */
    const size_t t_counts[] = {1u, 3u, 4u, 7u, 35u};
    const size_t max_T = 35u;
    float *X = (float *)malloc(max_T * (size_t)K * sizeof(float));
    float *Y_gemm = (float *)malloc(max_T * (size_t)M * sizeof(float));
    float *Y_mv = (float *)malloc(max_T * (size_t)M * sizeof(float));
    HBI_CHECK(X && Y_gemm && Y_mv);
    for (size_t i = 0u; i < max_T * (size_t)K; i++) {
        X[i] = rand_sym(&rng);
    }
    for (size_t ti = 0u; ti < sizeof(t_counts) / sizeof(t_counts[0]); ti++) {
        size_t T = t_counts[ti];
        for (size_t mi = 0u; mi < 3u; mi++) {
            for (size_t t = 0u; t < T; t++) {
                HBI_CHECK_EQ_INT(
                    hbi_cpu_matvec(par, ops, mats[mi], X + t * (size_t)K, Y_mv + t * (size_t)M),
                    HBI_OK);
            }
            HBI_CHECK_EQ_INT(hbi_cpu_gemm(par, ops, mats[mi], X, Y_gemm, T), HBI_OK);
            for (size_t idx = 0u; idx < T * (size_t)M; idx++) {
                float tol = 1e-4f * fmaxf(1.0f, fabsf(Y_mv[idx]));
                HBI_CHECK(fabsf(Y_gemm[idx] - Y_mv[idx]) <= tol);
            }
        }
    }
    free(X);
    free(Y_gemm);
    free(Y_mv);

    hbi_cpu_parallel_destroy(par);
    free(x);
    free(y_ref);
    free(y_par);
    hbi_tensor_destroy(&t_f32);
    hbi_tensor_destroy(&t_bf16);
    hbi_tensor_destroy(&t_f16);
    free(w_bf16);
    free(w_f16);
    free(x_buf);
}

int main(void) {
    HBI_TEST_BEGIN("cpu_simd");
    HBI_RUN(test_dispatch_and_scalar_override);
    HBI_RUN(test_dot_axpy_scale_lengths_and_unaligned);
    HBI_RUN(test_bf16_f16_dots_and_matvec);
    return HBI_TEST_END();
}
