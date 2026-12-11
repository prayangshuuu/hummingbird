/* quant_test.c — unit tests for dtype decoding / dequantization to fp32. */
#include "quant/quant.h"

#include "hbi_test.h"

#include <math.h>
#include <string.h>

static bool approx(float a, float b, float eps) {
    return fabsf(a - b) <= eps;
}

static void test_fp32_passthrough(void) {
    float in[3] = {1.5f, -0.25f, 100.0f};
    float out[3] = {0};
    HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_FP32, in, 3, NULL, out), HBI_OK);
    HBI_CHECK(out[0] == 1.5f && out[1] == -0.25f && out[2] == 100.0f);
}

static void test_bf16(void) {
    /* bf16 = top 16 bits of fp32. 1.0f=0x3F800000 → 0x3F80; -2.0f=0xC0000000 → 0xC000. */
    uint16_t in[3] = {0x3F80u, 0xC000u, 0x0000u};
    float out[3] = {0};
    HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_BF16, in, 3, NULL, out), HBI_OK);
    HBI_CHECK(out[0] == 1.0f);
    HBI_CHECK(out[1] == -2.0f);
    HBI_CHECK(out[2] == 0.0f);
}

static void test_fp16(void) {
    /* fp16: 1.0=0x3C00, 0.5=0x3800, -2.0=0xC000, 2.0=0x4000. */
    uint16_t in[4] = {0x3C00u, 0x3800u, 0xC000u, 0x4000u};
    float out[4] = {0};
    HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_FP16, in, 4, NULL, out), HBI_OK);
    HBI_CHECK(approx(out[0], 1.0f, 1e-6f));
    HBI_CHECK(approx(out[1], 0.5f, 1e-6f));
    HBI_CHECK(approx(out[2], -2.0f, 1e-6f));
    HBI_CHECK(approx(out[3], 2.0f, 1e-6f));
}

static void test_fp16_subnormal_inf(void) {
    /* Smallest positive subnormal = 2^-24 ≈ 5.96e-8 (0x0001); +inf = 0x7C00. */
    uint16_t in[2] = {0x0001u, 0x7C00u};
    float out[2] = {0};
    HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_FP16, in, 2, NULL, out), HBI_OK);
    HBI_CHECK(approx(out[0], ldexpf(1.0f, -24), 1e-12f));
    HBI_CHECK(isinf(out[1]) && out[1] > 0.0f);
}

/* Build a single 32-element MXFP4 block: all nibbles = code 2 (value 1.0),
 * packed low-first (two per byte → 0x22), scale = 2^1 (E8M0 byte = 128). */
static void test_mxfp4_block(void) {
    uint8_t packed[16];
    memset(packed, 0x22, sizeof(packed)); /* each nibble = 2 → 1.0 */
    uint8_t scale = 128u;                 /* 2^(128-127) = 2.0 */

    hbi_quant_meta meta;
    memset(&meta, 0, sizeof(meta));
    meta.scheme = HBI_QUANT_SCHEME_AFFINE_SYM;
    meta.group_size = 32;
    meta.group_axis = 0;
    meta.scales = &scale;
    meta.scale_dtype = HBI_DTYPE_INT8;
    meta.num_scales = 1;
    meta.nibble_order = HBI_NIBBLE_LOW_FIRST;

    float out[32] = {0};
    HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_MXFP4, packed, 32, &meta, out), HBI_OK);
    for (int i = 0; i < 32; i++) {
        HBI_CHECK(approx(out[i], 2.0f, 1e-6f)); /* 1.0 * 2.0 */
    }
}

/* Mixed nibble codes within a block: codes 0,1,2,3 → 0,0.5,1,1.5; scale 2^0=1. */
static void test_mxfp4_values(void) {
    uint8_t packed[16];
    /* low nibble first: byte = (high<<4)|low. Pairs: (0,1),(2,3) then zeros. */
    packed[0] = (uint8_t)((1u << 4) | 0u); /* elems 0,1 = code0,code1 */
    packed[1] = (uint8_t)((3u << 4) | 2u); /* elems 2,3 = code2,code3 */
    memset(packed + 2, 0x00, 14);          /* remaining = code0 = 0.0 */
    uint8_t scale = 127u;                  /* 2^0 = 1.0 */

    hbi_quant_meta meta;
    memset(&meta, 0, sizeof(meta));
    meta.group_size = 32;
    meta.scales = &scale;
    meta.scale_dtype = HBI_DTYPE_INT8;
    meta.num_scales = 1;
    meta.nibble_order = HBI_NIBBLE_LOW_FIRST;

    float out[32] = {0};
    HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_MXFP4, packed, 32, &meta, out), HBI_OK);
    HBI_CHECK(approx(out[0], 0.0f, 1e-6f));
    HBI_CHECK(approx(out[1], 0.5f, 1e-6f));
    HBI_CHECK(approx(out[2], 1.0f, 1e-6f));
    HBI_CHECK(approx(out[3], 1.5f, 1e-6f));
}

static void test_mxfp4_validation_fails(void) {
    uint8_t scale = 127u;
    hbi_quant_meta meta;
    memset(&meta, 0, sizeof(meta));
    meta.group_size = 16; /* wrong */
    meta.scales = &scale;
    meta.scale_dtype = HBI_DTYPE_INT8;
    meta.num_scales = 1;
    HBI_CHECK(hbi_quant_mxfp4_validate(&meta, 32) != HBI_OK);

    meta.group_size = 32;
    meta.num_scales = 5; /* wrong: 32 elems → 1 block */
    HBI_CHECK(hbi_quant_mxfp4_validate(&meta, 32) != HBI_OK);

    meta.num_scales = 1;
    HBI_CHECK_EQ_INT(hbi_quant_mxfp4_validate(&meta, 32), HBI_OK);
}

static void test_bad_args(void) {
    float out[1] = {0};
    HBI_CHECK(hbi_quant_dequantize_to_fp32(HBI_DTYPE_FP32, NULL, 1, NULL, out) != HBI_OK);
    float in[1] = {1.0f};
    HBI_CHECK(hbi_quant_dequantize_to_fp32(HBI_DTYPE_FP32, in, 0, NULL, out) != HBI_OK);
    HBI_CHECK(hbi_quant_dequantize_to_fp32(HBI_DTYPE_INT8, in, 1, NULL, out) != HBI_OK);
}

static void test_int8_not_implemented(void) {
    int8_t in[1] = {5};
    float out[1] = {0};

    hbi_quant_meta meta;
    memset(&meta, 0, sizeof(meta));
    meta.scheme = HBI_QUANT_SCHEME_AFFINE_SYM;
    meta.group_size = 32;

    hbi_status st = hbi_quant_dequantize_to_fp32(HBI_DTYPE_INT8, in, 1, &meta, out);
    HBI_CHECK(st == HBI_ERR_UNSUPPORTED);
}

static void test_legacy_hand_blocks(void) {
    float out[32] = {0};

    /* Q8_0: d=0.5 (fp16 0x3800), qs[j] = j - 16 -> exact (j - 16) * 0.5. */
    {
        uint8_t blk[34] = {0};
        blk[0] = 0x00u;
        blk[1] = 0x38u; /* 0.5 */
        for (int j = 0; j < 32; ++j) {
            blk[2 + j] = (uint8_t)(int8_t)(j - 16);
        }
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q8_0, blk, 32, NULL, out), HBI_OK);
        for (int j = 0; j < 32; ++j) {
            HBI_CHECK(approx(out[j], (float)(j - 16) * 0.5f, 1e-6f));
        }
    }

    /* Q4_0: d=1.0 (0x3C00); qs[j] low = j%16 (weights 0..15 -> j-8),
     * high = 15-j (weights 16..31 -> 7-j). Verifies nibble split 0..15 / 16..31. */
    {
        uint8_t blk[18] = {0};
        blk[0] = 0x00u;
        blk[1] = 0x3Cu; /* 1.0 */
        for (int j = 0; j < 16; ++j) {
            uint8_t lo = (uint8_t)j;
            uint8_t hi = (uint8_t)(15 - j);
            blk[2 + j] = (uint8_t)(lo | (hi << 4));
        }
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q4_0, blk, 32, NULL, out), HBI_OK);
        for (int j = 0; j < 16; ++j) {
            HBI_CHECK(approx(out[j], (float)(j - 8), 1e-6f));
            HBI_CHECK(approx(out[j + 16], (float)(15 - j - 8), 1e-6f));
        }
    }

    /* Q4_1: d=0.5 (0x3800), m=-2.0 (0xC000); q*0.5 - 2.0. */
    {
        uint8_t blk[20] = {0};
        blk[0] = 0x00u;
        blk[1] = 0x38u; /* d = 0.5 */
        blk[2] = 0x00u;
        blk[3] = 0xC0u; /* m = -2.0 */
        for (int j = 0; j < 16; ++j) {
            uint8_t lo = (uint8_t)j;
            uint8_t hi = (uint8_t)(15 - j);
            blk[4 + j] = (uint8_t)(lo | (hi << 4));
        }
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q4_1, blk, 32, NULL, out), HBI_OK);
        for (int j = 0; j < 16; ++j) {
            HBI_CHECK(approx(out[j], (float)j * 0.5f - 2.0f, 1e-6f));
            HBI_CHECK(approx(out[j + 16], (float)(15 - j) * 0.5f - 2.0f, 1e-6f));
        }
    }

    /* Q5_0: d=1.0 (0x3C00). Set qh alternating pattern where weight k has q = k
     * (0..15 -> qh bit=0, qs lo = j; 16..31 -> qh bit=1, qs hi = j) plus one
     * explicit inverted bit check to cover every qh bit 0..31 independently. */
    {
        uint8_t blk[22] = {0};
        blk[0] = 0x00u;
        blk[1] = 0x3Cu; /* d = 1.0 */
        /* Weight k = k (0..31) -> value k - 16 */
        uint32_t qh = 0xFFFF0000u; /* bits 0..15 = 0, bits 16..31 = 1 */
        /* Flip bit 3 (weight 3 gains +16) and clear bit 19 (weight 19 loses 16)
         * to catch any nibble/qh bit-index mismatch. */
        qh ^= (1u << 3) | (1u << 19);
        blk[2] = (uint8_t)(qh & 0xffu);
        blk[3] = (uint8_t)((qh >> 8) & 0xffu);
        blk[4] = (uint8_t)((qh >> 16) & 0xffu);
        blk[5] = (uint8_t)((qh >> 24) & 0xffu);
        for (int j = 0; j < 16; ++j) {
            blk[6 + j] = (uint8_t)(j | (j << 4));
        }
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q5_0, blk, 32, NULL, out), HBI_OK);
        for (int k = 0; k < 32; ++k) {
            int expected_q = k;
            if (k == 3) {
                expected_q += 16;
            } else if (k == 19) {
                expected_q -= 16;
            }
            HBI_CHECK(approx(out[k], (float)(expected_q - 16), 1e-6f));
        }
    }

    /* Q5_1: d=0.25 (0x3400), m=1.0 (0x3C00), verify 5th bit qh at indices 0..31. */
    {
        uint8_t blk[24] = {0};
        blk[0] = 0x00u;
        blk[1] = 0x34u; /* d = 0.25 */
        blk[2] = 0x00u;
        blk[3] = 0x3Cu;            /* m = 1.0 */
        uint32_t qh = 0xAAAAAAAAu; /* odd indices 1,3,...,31 get 5th bit = 1 */
        blk[4] = (uint8_t)(qh & 0xffu);
        blk[5] = (uint8_t)((qh >> 8) & 0xffu);
        blk[6] = (uint8_t)((qh >> 16) & 0xffu);
        blk[7] = (uint8_t)((qh >> 24) & 0xffu);
        for (int j = 0; j < 16; ++j) {
            blk[8 + j] = (uint8_t)(j | (j << 4));
        }
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q5_1, blk, 32, NULL, out), HBI_OK);
        for (int k = 0; k < 32; ++k) {
            int lo = k % 16;
            int hi = ((qh >> k) & 1u) ? 16 : 0;
            HBI_CHECK(approx(out[k], (float)(lo + hi) * 0.25f + 1.0f, 1e-6f));
        }
    }

    /* Require multiple of 32 elements. */
    uint8_t scratch[64] = {0};
    HBI_CHECK(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q8_0, scratch, 31, NULL, out) ==
              HBI_ERR_INVALID_ARG);
    HBI_CHECK(hbi_quant_quantize_from_fp32(HBI_DTYPE_Q4_0, out, 33, scratch, sizeof(scratch)) ==
              HBI_ERR_INVALID_ARG);
}

static void test_legacy_quantize_roundtrip(void) {
    /* Two blocks (64 elements) of deterministic pseudo-random floats in [-2, 2]. */
    float src[64];
    uint32_t rng = 0x12345678u;
    for (int i = 0; i < 64; ++i) {
        rng = rng * 1664525u + 1013904223u;
        float u = (float)(rng >> 8) / 16777216.0f; /* [0, 1) */
        src[i] = u * 4.0f - 2.0f;
    }

    const hbi_dtype types[5] = {HBI_DTYPE_Q8_0, HBI_DTYPE_Q4_0, HBI_DTYPE_Q4_1, HBI_DTYPE_Q5_0,
                                HBI_DTYPE_Q5_1};
    /* Theoretical max error per step for range <= 4 is <= step/2 + tiny fp16 rounding. */
    const float max_tol[5] = {
        0.02f,  /* Q8_0: 2 / 127 / 2 ~= 0.008 */
        0.16f,  /* Q4_0: 2 / 8 / 2 = 0.125 */
        0.16f,  /* Q4_1: 4 / 15 / 2 = 0.133 */
        0.085f, /* Q5_0: 2 / 16 / 2 = 0.0625 */
        0.085f, /* Q5_1: 4 / 31 / 2 = 0.0645 */
    };

    for (size_t t = 0; t < 5; ++t) {
        uint8_t qbuf[64 * 2]; /* plenty for 2 blocks */
        float dst[64] = {0};
        HBI_CHECK_EQ_INT(hbi_quant_quantize_from_fp32(types[t], src, 64, qbuf, sizeof(qbuf)),
                         HBI_OK);
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(types[t], qbuf, 64, NULL, dst), HBI_OK);
        for (int i = 0; i < 64; ++i) {
            HBI_CHECK(approx(dst[i], src[i], max_tol[t]));
        }
    }

    /* All-zeros block must roundtrip cleanly without division by zero / NaN. */
    float zeros[32] = {0};
    for (size_t t = 0; t < 5; ++t) {
        uint8_t qbuf[64];
        float dst[32];
        HBI_CHECK_EQ_INT(hbi_quant_quantize_from_fp32(types[t], zeros, 32, qbuf, sizeof(qbuf)),
                         HBI_OK);
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(types[t], qbuf, 32, NULL, dst), HBI_OK);
        for (int i = 0; i < 32; ++i) {
            HBI_CHECK(approx(dst[i], 0.0f, 1e-6f));
        }
    }
}

static void test_selftest(void) {
    HBI_CHECK_EQ_INT(hbi_quant_selftest(), HBI_OK);
}

int main(void) {
    HBI_TEST_BEGIN("quant");
    HBI_RUN(test_fp32_passthrough);
    HBI_RUN(test_bf16);
    HBI_RUN(test_fp16);
    HBI_RUN(test_fp16_subnormal_inf);
    HBI_RUN(test_mxfp4_block);
    HBI_RUN(test_mxfp4_values);
    HBI_RUN(test_mxfp4_validation_fails);
    HBI_RUN(test_bad_args);
    HBI_RUN(test_int8_not_implemented);
    HBI_RUN(test_legacy_hand_blocks);
    HBI_RUN(test_legacy_quantize_roundtrip);
    HBI_RUN(test_selftest);
    return HBI_TEST_END();
}
