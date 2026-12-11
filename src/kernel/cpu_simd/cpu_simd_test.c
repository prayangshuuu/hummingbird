/* cpu_simd_test.c — Unit tests for SIMD dot/axpy/scale kernels and runtime dispatch. */
#include "kernel/cpu_simd/cpu_simd.h"

#include "hbi_test.h"
#include "platform/platform.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int main(void) {
    HBI_TEST_BEGIN("cpu_simd");
    HBI_RUN(test_dispatch_and_scalar_override);
    HBI_RUN(test_dot_axpy_scale_lengths_and_unaligned);
    return HBI_TEST_END();
}
