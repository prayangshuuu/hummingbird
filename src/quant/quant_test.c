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

static void test_kquant_scale_min_k4(void) {
    /* Hand-pack 8 6-bit scales sc[0..7] and 8 6-bit mins mn[0..7] into 12 bytes
     * per ggml get_scale_min_k4 layout and verify roundtrip unpacking. */
    const uint8_t want_sc[8] = {5, 19, 37, 63, 12, 29, 44, 58};
    const uint8_t want_mn[8] = {3, 21, 40, 61, 9, 31, 47, 52};
    uint8_t packed[12] = {0};

    for (int j = 0; j < 4; ++j) {
        packed[j] =
            (uint8_t)(((uint32_t)want_sc[j] & 63u) | ((uint32_t)(want_sc[j + 4] >> 4) << 6));
        packed[j + 4] =
            (uint8_t)(((uint32_t)want_mn[j] & 63u) | ((uint32_t)(want_mn[j + 4] >> 4) << 6));
        packed[j + 8] = (uint8_t)(((uint32_t)want_sc[j + 4] & 0x0Fu) |
                                  (((uint32_t)want_mn[j + 4] & 0x0Fu) << 4));
    }

    for (int j = 0; j < 8; ++j) {
        uint8_t d = 0, m = 0;
        hbi_get_scale_min_k4(j, packed, &d, &m);
        HBI_CHECK_EQ_INT(d, want_sc[j]);
        HBI_CHECK_EQ_INT(m, want_mn[j]);
    }
}

static void test_kquant_hand_blocks(void) {
    float out[256] = {0};

    /* 1. Q2_K (84 bytes): d=0.5 (0x3800), dmin=0.25 (0x3400).
     * scales[is] = low 4 bits scale (is%4 + 1), high 4 bits min (1). */
    {
        uint8_t blk[84] = {0};
        for (int is = 0; is < 16; ++is) {
            uint8_t sc = (uint8_t)((is % 4) + 1);
            uint8_t mn = 1u;
            blk[is] = (uint8_t)(sc | (mn << 4));
        }
        /* All 2-bit quants set to: shift0=0, shift2=1, shift4=2, shift6=3 (0b11100100 = 0xE4). */
        memset(blk + 16, 0xE4u, 64u);
        blk[80] = 0x00u;
        blk[81] = 0x38u; /* d = 0.5 */
        blk[82] = 0x00u;
        blk[83] = 0x34u; /* dmin = 0.25 */
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q2_K, blk, 256, NULL, out), HBI_OK);
        for (int idx = 0; idx < 256; ++idx) {
            int sub = idx / 16;
            int chunk_pass = (idx % 128) / 32; /* 0..3 -> q2 == chunk_pass */
            float expected = 0.5f * (float)((sub % 4) + 1) * (float)chunk_pass - 0.25f * 1.0f;
            HBI_CHECK(approx(out[idx], expected, 1e-6f));
        }
    }

    /* 2. Q3_K (110 bytes): d=0.25 (0x3400), hmask=0x55 (even bits 1, odd bits 0 -> 0 / -4),
     * qs=0xE4 (pass 0..3 -> q2 = 0..3), packed scales[12] encoding constant 34 -> sc = +2. */
    {
        uint8_t blk[110] = {0};
        memset(blk, 0x55u, 32u); /* bits 0,2,4,6 set; bits 1,3,5,7 clear */
        memset(blk + 32u, 0xE4u, 64u);
        /* 6-bit value 34 (0x22): low4 = 2, high2 = 2 -> bytes 0..7 = 0x22, bytes 8..11 = 0xAA */
        memset(blk + 96u, 0x22u, 8u);
        memset(blk + 104u, 0xAAu, 4u);
        blk[108] = 0x00u;
        blk[109] = 0x34u; /* d = 0.25 */
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q3_K, blk, 256, NULL, out), HBI_OK);
        for (int idx = 0; idx < 256; ++idx) {
            int chunk_pass = (idx % 128) / 32;
            int bit_idx = (idx >= 128 ? 4 : 0) + chunk_pass;
            int sub = ((0x55u >> bit_idx) & 1u) ? 0 : 4;
            float expected = 0.25f * 2.0f * (float)(chunk_pass - sub);
            HBI_CHECK(approx(out[idx], expected, 1e-6f));
        }
    }

    /* 3. Q4_K (144 bytes): d=0.5 (0x3800), dmin=0.25 (0x3400),
     * scales sub-block j -> sc=j+1, mn=1; qs[l] low=(l%8), high=((l%8)+3). */
    {
        uint8_t blk[144] = {0};
        blk[0] = 0x00u;
        blk[1] = 0x38u; /* d = 0.5 */
        blk[2] = 0x00u;
        blk[3] = 0x34u; /* dmin = 0.25 */
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0 = (uint8_t)(j + 1);
            uint8_t sc1 = (uint8_t)(j + 5);
            blk[4 + j] = sc0; /* sc1 < 16 */
            blk[8 + j] = 1u;  /* mn0 = 1, mn1 = 1 (< 16) */
            blk[12 + j] = (uint8_t)((sc1 & 0x0Fu) | (1u << 4));
        }
        for (int l = 0; l < 128; ++l) {
            uint8_t lo = (uint8_t)(l % 8);
            uint8_t hi = (uint8_t)(lo + 3u);
            blk[16 + l] = (uint8_t)(lo | (hi << 4));
        }
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q4_K, blk, 256, NULL, out), HBI_OK);
        for (int idx = 0; idx < 256; ++idx) {
            int sb = idx / 32;
            int chunk = idx / 64;
            int half = (idx % 64) >= 32;
            int l = idx % 32;
            int byte_idx = chunk * 32 + l;
            int q4 = half ? ((byte_idx % 8) + 3) : (byte_idx % 8);
            float expected = 0.5f * (float)(sb + 1) * (float)q4 - 0.25f * 1.0f;
            HBI_CHECK(approx(out[idx], expected, 1e-6f));
        }
    }

    /* 4. Q5_K (176 bytes): same as Q4_K with qh bits set for half==1 (+16) on chunk 2 (bits 4,5).
     */
    {
        uint8_t blk[176] = {0};
        blk[0] = 0x00u;
        blk[1] = 0x38u; /* d = 0.5 */
        blk[2] = 0x00u;
        blk[3] = 0x34u; /* dmin = 0.25 */
        for (int j = 0; j < 4; ++j) {
            blk[4 + j] = (uint8_t)(j + 1);
            blk[8 + j] = 1u;
            blk[12 + j] = (uint8_t)(((uint32_t)(j + 5) & 0x0Fu) | (1u << 4));
        }
        memset(blk + 16u, 0x20u, 32u); /* bit 5 set everywhere -> chunk 2 high-half gains +16 */
        for (int l = 0; l < 128; ++l) {
            uint8_t lo = (uint8_t)(l % 8);
            blk[48 + l] = (uint8_t)(lo | ((lo + 2u) << 4));
        }
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q5_K, blk, 256, NULL, out), HBI_OK);
        for (int idx = 0; idx < 256; ++idx) {
            int sb = idx / 32;
            int chunk = idx / 64;
            int half = (idx % 64) >= 32;
            int l = idx % 32;
            int byte_idx = chunk * 32 + l;
            int q4 = half ? ((byte_idx % 8) + 2) : (byte_idx % 8);
            int bit5 = (chunk == 2 && half == 1) ? 16 : 0;
            float expected = 0.5f * (float)(sb + 1) * (float)(q4 + bit5) - 0.25f * 1.0f;
            HBI_CHECK(approx(out[idx], expected, 1e-6f));
        }
    }

    /* 5. Q6_K (210 bytes): d=0.5 (0x3800), sc[s] = (s%2 ? 2 : -1), ql=0x21, qh=0xE4 ->
     * q=(37/19/..). */
    {
        uint8_t blk[210] = {0};
        memset(blk, 0x52u, 128u);       /* ql: lo=2, hi=5 */
        memset(blk + 128u, 0xE4u, 64u); /* qh shifts: 0->0, 2->1, 4->2, 6->3 */
        for (int s = 0; s < 16; ++s) {
            blk[192 + s] = (uint8_t)(int8_t)((s % 2) ? 2 : -1);
        }
        blk[208] = 0x00u;
        blk[209] = 0x38u; /* d = 0.5 */
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q6_K, blk, 256, NULL, out), HBI_OK);
        for (int idx = 0; idx < 256; ++idx) {
            int qtr = (idx % 128) / 32; /* 0..3 */
            int nib = (qtr < 2) ? 2 : 5;
            int hi2 = qtr;
            int q6 = (nib | (hi2 << 4)) - 32;
            int sb = idx / 16;
            int8_t sc = (sb % 2) ? 2 : -1;
            float expected = 0.5f * (float)sc * (float)q6;
            HBI_CHECK(approx(out[idx], expected, 1e-6f));
        }
    }

    /* 6. Q8_K (292 bytes): float d=0.25, qs[j] = (j % 25) - 12. */
    {
        uint8_t blk[292] = {0};
        float d = 0.25f;
        memcpy(blk, &d, 4);
        for (int j = 0; j < 256; ++j) {
            blk[4 + j] = (uint8_t)(int8_t)((j % 25) - 12);
        }
        HBI_CHECK_EQ_INT(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q8_K, blk, 256, NULL, out), HBI_OK);
        for (int j = 0; j < 256; ++j) {
            HBI_CHECK(approx(out[j], 0.25f * (float)((j % 25) - 12), 1e-6f));
        }
    }

    /* Require multiple of 256 elements for K-quants. */
    uint8_t scratch[300] = {0};
    HBI_CHECK(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q4_K, scratch, 128, NULL, out) ==
              HBI_ERR_INVALID_ARG);
    HBI_CHECK(hbi_quant_dequantize_to_fp32(HBI_DTYPE_Q6_K, scratch, 255, NULL, out) ==
              HBI_ERR_INVALID_ARG);
}

static void test_iq_unsupported_errors(void) {
    uint8_t blk[256] = {0};
    float out[256] = {0};
    const hbi_dtype iq_types[] = {HBI_DTYPE_IQ2_XXS, HBI_DTYPE_IQ2_XS, HBI_DTYPE_IQ3_XXS,
                                  HBI_DTYPE_IQ1_S,   HBI_DTYPE_IQ4_NL, HBI_DTYPE_IQ3_S,
                                  HBI_DTYPE_IQ2_S,   HBI_DTYPE_IQ4_XS, HBI_DTYPE_IQ1_M};
    for (size_t i = 0; i < sizeof(iq_types) / sizeof(iq_types[0]); ++i) {
        hbi_error_clear();
        hbi_status st = hbi_quant_dequantize_to_fp32(iq_types[i], blk, 256, NULL, out);
        HBI_CHECK_EQ_INT(st, HBI_ERR_UNSUPPORTED);
        char msg[256];
        hbi_error_format(msg, sizeof(msg));
        HBI_CHECK(strstr(msg, hbi_dtype_str(iq_types[i])) != NULL);
    }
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
    HBI_RUN(test_kquant_scale_min_k4);
    HBI_RUN(test_kquant_hand_blocks);
    HBI_RUN(test_iq_unsupported_errors);
    HBI_RUN(test_selftest);
    return HBI_TEST_END();
}
