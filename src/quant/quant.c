/* quant.c — dtype decoding and dequantization to fp32 (RFC-015, DD-036).
 *
 * The single home for turning on-disk numeric formats into fp32 the reference
 * kernels consume. Correctness-first, scalar, no allocation. Native compressed
 * execution (MXFP4 kernels operating on packed data) is a later RFC and will
 * register against HBI_DTYPE_MXFP4 without changing this interface.
 */
#include "quant/quant_internal.h"

#include <float.h>
#include <math.h>
#include <string.h>

static inline uint16_t read_le_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t read_le_u32(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline void write_le_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static inline void write_le_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

/* ── Half / bfloat expansion ─────────────────────────────────────────────── */

/* IEEE 754 binary16 → binary32. Handles subnormals, inf, and NaN. */
static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign; /* signed zero */
        } else {
            /* Subnormal: normalize. */
            exp = 127u - 15u + 1u;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13); /* inf / NaN */
    } else {
        exp = exp - 15u + 127u;
        bits = sign | (exp << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* bfloat16 → binary32: bf16 is just the top 16 bits of fp32. */
static float bf16_to_fp32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* IEEE 754 binary32 → binary16 with round-to-nearest-even. */
static uint16_t fp32_to_fp16(float f) {
    uint32_t x = 0;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t abs_x = x & 0x7FFFFFFFu;

    if (abs_x > 0x7F800000u) {
        return (uint16_t)(sign | 0x7E00u | ((abs_x >> 13) & 0x03FFu)); /* NaN */
    }
    if (abs_x >= 0x47800000u) {
        return (uint16_t)(sign | 0x7C00u); /* Inf / overflow */
    }
    if (abs_x < 0x38800000u) {
        if (abs_x < 0x33000000u) {
            return (uint16_t)sign; /* underflow to +/-0 */
        }
        uint32_t mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
        uint32_t shift = 126u - (abs_x >> 23);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t rounded = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > round_bit || (rem == round_bit && (rounded & 1u))) {
            rounded++;
        }
        return (uint16_t)(sign | rounded);
    }
    uint32_t biased_exp = (abs_x >> 23) - 127u + 15u;
    uint32_t mant = (abs_x >> 13) & 0x03FFu;
    uint32_t rem = abs_x & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        mant++;
        if (mant == 0x0400u) {
            mant = 0;
            biased_exp++;
        }
    }
    return (uint16_t)(sign | (biased_exp << 10) | mant);
}

static inline int clamp_i32(int v, int lo, int hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

/* ── Legacy GGUF 32-element block quantizers / dequantizers ──────────────── */

void hbi_dequantize_row_q8_0(const void *src, float *dst, size_t n_elems) {
    const uint8_t *p = (const uint8_t *)src;
    size_t nb = n_elems / 32u;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *blk = p + i * 34u;
        float d = fp16_to_fp32(read_le_u16(blk));
        const int8_t *qs = (const int8_t *)(blk + 2u);
        float *out = dst + i * 32u;
        for (size_t j = 0; j < 32u; ++j) {
            out[j] = (float)qs[j] * d;
        }
    }
}

void hbi_dequantize_row_q4_0(const void *src, float *dst, size_t n_elems) {
    const uint8_t *p = (const uint8_t *)src;
    size_t nb = n_elems / 32u;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *blk = p + i * 18u;
        float d = fp16_to_fp32(read_le_u16(blk));
        const uint8_t *qs = blk + 2u;
        float *out = dst + i * 32u;
        for (size_t j = 0; j < 16u; ++j) {
            int x0 = (int)(qs[j] & 0x0Fu) - 8;
            int x1 = (int)(qs[j] >> 4) - 8;
            out[j] = (float)x0 * d;
            out[j + 16u] = (float)x1 * d;
        }
    }
}

void hbi_dequantize_row_q4_1(const void *src, float *dst, size_t n_elems) {
    const uint8_t *p = (const uint8_t *)src;
    size_t nb = n_elems / 32u;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *blk = p + i * 20u;
        float d = fp16_to_fp32(read_le_u16(blk));
        float m = fp16_to_fp32(read_le_u16(blk + 2u));
        const uint8_t *qs = blk + 4u;
        float *out = dst + i * 32u;
        for (size_t j = 0; j < 16u; ++j) {
            int x0 = (int)(qs[j] & 0x0Fu);
            int x1 = (int)(qs[j] >> 4);
            out[j] = (float)x0 * d + m;
            out[j + 16u] = (float)x1 * d + m;
        }
    }
}

void hbi_dequantize_row_q5_0(const void *src, float *dst, size_t n_elems) {
    const uint8_t *p = (const uint8_t *)src;
    size_t nb = n_elems / 32u;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *blk = p + i * 22u;
        float d = fp16_to_fp32(read_le_u16(blk));
        uint32_t qh = read_le_u32(blk + 2u);
        const uint8_t *qs = blk + 6u;
        float *out = dst + i * 32u;
        for (size_t j = 0; j < 16u; ++j) {
            uint32_t xh_0 = ((qh >> j) & 1u) << 4;
            uint32_t xh_1 = ((qh >> (j + 16u)) & 1u) << 4;
            int x0 = (int)((qs[j] & 0x0Fu) | xh_0) - 16;
            int x1 = (int)((qs[j] >> 4) | xh_1) - 16;
            out[j] = (float)x0 * d;
            out[j + 16u] = (float)x1 * d;
        }
    }
}

void hbi_dequantize_row_q5_1(const void *src, float *dst, size_t n_elems) {
    const uint8_t *p = (const uint8_t *)src;
    size_t nb = n_elems / 32u;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *blk = p + i * 24u;
        float d = fp16_to_fp32(read_le_u16(blk));
        float m = fp16_to_fp32(read_le_u16(blk + 2u));
        uint32_t qh = read_le_u32(blk + 4u);
        const uint8_t *qs = blk + 8u;
        float *out = dst + i * 32u;
        for (size_t j = 0; j < 16u; ++j) {
            uint32_t xh_0 = ((qh >> j) & 1u) << 4;
            uint32_t xh_1 = ((qh >> (j + 16u)) & 1u) << 4;
            int x0 = (int)((qs[j] & 0x0Fu) | xh_0);
            int x1 = (int)((qs[j] >> 4) | xh_1);
            out[j] = (float)x0 * d + m;
            out[j + 16u] = (float)x1 * d + m;
        }
    }
}

void hbi_quantize_row_q8_0(const float *src, void *dst, size_t n_elems) {
    uint8_t *p = (uint8_t *)dst;
    size_t nb = n_elems / 32u;
    for (size_t i = 0; i < nb; ++i) {
        const float *x = src + i * 32u;
        float amax = 0.0f;
        for (size_t j = 0; j < 32u; ++j) {
            float av = fabsf(x[j]);
            if (av > amax) {
                amax = av;
            }
        }
        float d = amax / 127.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t *blk = p + i * 34u;
        write_le_u16(blk, fp32_to_fp16(d));
        int8_t *qs = (int8_t *)(blk + 2u);
        for (size_t j = 0; j < 32u; ++j) {
            int v = (int)roundf(x[j] * id);
            qs[j] = (int8_t)clamp_i32(v, -127, 127);
        }
    }
}

void hbi_quantize_row_q4_0(const float *src, void *dst, size_t n_elems) {
    uint8_t *p = (uint8_t *)dst;
    size_t nb = n_elems / 32u;
    for (size_t i = 0; i < nb; ++i) {
        const float *x = src + i * 32u;
        float amax = 0.0f;
        float vmax = 0.0f;
        for (size_t j = 0; j < 32u; ++j) {
            float av = fabsf(x[j]);
            if (av > amax) {
                amax = av;
                vmax = x[j];
            }
        }
        float d = vmax / -8.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t *blk = p + i * 18u;
        write_le_u16(blk, fp32_to_fp16(d));
        uint8_t *qs = blk + 2u;
        for (size_t j = 0; j < 16u; ++j) {
            int xi0 = clamp_i32((int)roundf(x[j] * id) + 8, 0, 15);
            int xi1 = clamp_i32((int)roundf(x[j + 16u] * id) + 8, 0, 15);
            qs[j] = (uint8_t)((uint32_t)xi0 | ((uint32_t)xi1 << 4));
        }
    }
}

void hbi_quantize_row_q4_1(const float *src, void *dst, size_t n_elems) {
    uint8_t *p = (uint8_t *)dst;
    size_t nb = n_elems / 32u;
    for (size_t i = 0; i < nb; ++i) {
        const float *x = src + i * 32u;
        float vmin = FLT_MAX;
        float vmax = -FLT_MAX;
        for (size_t j = 0; j < 32u; ++j) {
            if (x[j] < vmin) {
                vmin = x[j];
            }
            if (x[j] > vmax) {
                vmax = x[j];
            }
        }
        float d = (vmax - vmin) / 15.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t *blk = p + i * 20u;
        write_le_u16(blk, fp32_to_fp16(d));
        write_le_u16(blk + 2u, fp32_to_fp16(vmin));
        uint8_t *qs = blk + 4u;
        for (size_t j = 0; j < 16u; ++j) {
            int xi0 = clamp_i32((int)roundf((x[j] - vmin) * id), 0, 15);
            int xi1 = clamp_i32((int)roundf((x[j + 16u] - vmin) * id), 0, 15);
            qs[j] = (uint8_t)((uint32_t)xi0 | ((uint32_t)xi1 << 4));
        }
    }
}

void hbi_quantize_row_q5_0(const float *src, void *dst, size_t n_elems) {
    uint8_t *p = (uint8_t *)dst;
    size_t nb = n_elems / 32u;
    for (size_t i = 0; i < nb; ++i) {
        const float *x = src + i * 32u;
        float amax = 0.0f;
        float vmax = 0.0f;
        for (size_t j = 0; j < 32u; ++j) {
            float av = fabsf(x[j]);
            if (av > amax) {
                amax = av;
                vmax = x[j];
            }
        }
        float d = vmax / -16.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t *blk = p + i * 22u;
        write_le_u16(blk, fp32_to_fp16(d));
        uint32_t qh = 0;
        uint8_t *qs = blk + 6u;
        for (size_t j = 0; j < 16u; ++j) {
            uint32_t xi0 = (uint32_t)clamp_i32((int)roundf(x[j] * id) + 16, 0, 31);
            uint32_t xi1 = (uint32_t)clamp_i32((int)roundf(x[j + 16u] * id) + 16, 0, 31);
            qs[j] = (uint8_t)((xi0 & 0x0Fu) | ((xi1 & 0x0Fu) << 4));
            qh |= ((xi0 & 0x10u) >> 4) << j;
            qh |= ((xi1 & 0x10u) >> 4) << (j + 16u);
        }
        write_le_u32(blk + 2u, qh);
    }
}

void hbi_quantize_row_q5_1(const float *src, void *dst, size_t n_elems) {
    uint8_t *p = (uint8_t *)dst;
    size_t nb = n_elems / 32u;
    for (size_t i = 0; i < nb; ++i) {
        const float *x = src + i * 32u;
        float vmin = FLT_MAX;
        float vmax = -FLT_MAX;
        for (size_t j = 0; j < 32u; ++j) {
            if (x[j] < vmin) {
                vmin = x[j];
            }
            if (x[j] > vmax) {
                vmax = x[j];
            }
        }
        float d = (vmax - vmin) / 31.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t *blk = p + i * 24u;
        write_le_u16(blk, fp32_to_fp16(d));
        write_le_u16(blk + 2u, fp32_to_fp16(vmin));
        uint32_t qh = 0;
        uint8_t *qs = blk + 8u;
        for (size_t j = 0; j < 16u; ++j) {
            uint32_t xi0 = (uint32_t)clamp_i32((int)roundf((x[j] - vmin) * id), 0, 31);
            uint32_t xi1 = (uint32_t)clamp_i32((int)roundf((x[j + 16u] - vmin) * id), 0, 31);
            qs[j] = (uint8_t)((xi0 & 0x0Fu) | ((xi1 & 0x0Fu) << 4));
            qh |= ((xi0 & 0x10u) >> 4) << j;
            qh |= ((xi1 & 0x10u) >> 4) << (j + 16u);
        }
        write_le_u32(blk + 4u, qh);
    }
}

/* ── MXFP4 ────────────────────────────────────────────────────────────────── */

/* The 16 E2M1 code points (sign,exp2,mant1). Index = 4-bit code. The magnitude
 * table is the OCP FP4 (E2M1) value set {0,0.5,1,1.5,2,3,4,6}; the top bit is the
 * sign. */
static const float k_e2m1_lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

/* Decode an E8M0 scale byte to a float power of two. E8M0 encodes an unbiased
 * exponent with bias 127; the value is 2^(e-127). e==0xFF is reserved/NaN in the
 * OCP spec — we treat it as 0 scale defensively (never produced by valid data). */
static float e8m0_to_scale(uint8_t e) {
    if (e == 0xFFu) {
        return 0.0f;
    }
    int32_t unbiased = (int32_t)e - 127;
    /* 2^unbiased via bit construction, valid for the full E8M0 range. */
    uint32_t bits = (uint32_t)(unbiased + 127) << 23;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

hbi_status hbi_quant_mxfp4_validate(const hbi_quant_meta *meta, size_t n_elems) {
    if (meta == NULL) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "mxfp4_validate: NULL meta");
    }
    if (meta->group_size != 32) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "mxfp4_validate: group_size %d != 32",
                            meta->group_size);
    }
    if (meta->scales == NULL) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "mxfp4_validate: NULL scales");
    }
    if (meta->scale_dtype != HBI_DTYPE_INT8) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "mxfp4_validate: scale_dtype %s != int8",
                            hbi_dtype_str(meta->scale_dtype));
    }
    size_t want = (n_elems + 31u) / 32u;
    if (meta->num_scales != want) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "mxfp4_validate: num_scales %zu != %zu",
                            meta->num_scales, want);
    }
    return HBI_OK;
}

/* Decode MXFP4: `src` holds packed nibbles (2 elements/byte, low nibble first),
 * `meta->scales` holds one E8M0 byte per 32-element block. */
static hbi_status dequant_mxfp4(const uint8_t *src, size_t n_elems, const hbi_quant_meta *meta,
                                float *dst) {
    hbi_status st = hbi_quant_mxfp4_validate(meta, n_elems);
    if (st != HBI_OK) {
        return st;
    }
    const uint8_t *scales = (const uint8_t *)meta->scales;
    bool high_first = (meta->nibble_order == HBI_NIBBLE_HIGH_FIRST);

    for (size_t i = 0; i < n_elems; i++) {
        uint8_t byte = src[i >> 1];
        uint8_t nib;
        bool is_high = (i & 1u) != 0;
        if (high_first) {
            is_high = !is_high;
        }
        nib = is_high ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);

        float scale = e8m0_to_scale(scales[i >> 5]); /* block of 32 */
        dst[i] = k_e2m1_lut[nib] * scale;
    }
    return HBI_OK;
}

/* ── Public entry point ──────────────────────────────────────────────────── */

hbi_status hbi_quant_dequantize_to_fp32(hbi_dtype src_dtype, const void *src, size_t n_elems,
                                        const hbi_quant_meta *meta, float *dst) {
    if (src == NULL || dst == NULL || n_elems == 0) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "dequant: NULL src/dst or zero elems");
    }
    switch (src_dtype) {
    case HBI_DTYPE_FP32:
        memcpy(dst, src, n_elems * sizeof(float));
        return HBI_OK;
    case HBI_DTYPE_FP16: {
        const uint16_t *s = (const uint16_t *)src;
        for (size_t i = 0; i < n_elems; i++) {
            dst[i] = fp16_to_fp32(s[i]);
        }
        return HBI_OK;
    }
    case HBI_DTYPE_BF16: {
        const uint16_t *s = (const uint16_t *)src;
        for (size_t i = 0; i < n_elems; i++) {
            dst[i] = bf16_to_fp32(s[i]);
        }
        return HBI_OK;
    }
    case HBI_DTYPE_MXFP4:
        return dequant_mxfp4((const uint8_t *)src, n_elems, meta, dst);
    case HBI_DTYPE_Q8_0:
    case HBI_DTYPE_Q4_0:
    case HBI_DTYPE_Q4_1:
    case HBI_DTYPE_Q5_0:
    case HBI_DTYPE_Q5_1:
        if ((n_elems % 32u) != 0u) {
            return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                                "dequant: %s requires multiple of 32 elements (got %zu)",
                                hbi_dtype_str(src_dtype), n_elems);
        }
        if (src_dtype == HBI_DTYPE_Q8_0) {
            hbi_dequantize_row_q8_0(src, dst, n_elems);
        } else if (src_dtype == HBI_DTYPE_Q4_0) {
            hbi_dequantize_row_q4_0(src, dst, n_elems);
        } else if (src_dtype == HBI_DTYPE_Q4_1) {
            hbi_dequantize_row_q4_1(src, dst, n_elems);
        } else if (src_dtype == HBI_DTYPE_Q5_0) {
            hbi_dequantize_row_q5_0(src, dst, n_elems);
        } else {
            hbi_dequantize_row_q5_1(src, dst, n_elems);
        }
        return HBI_OK;
    default:
        return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0, "dequant: unsupported dtype %s",
                            hbi_dtype_str(src_dtype));
    }
}

hbi_status hbi_quant_quantize_from_fp32(hbi_dtype dst_dtype, const float *src, size_t n_elems,
                                        void *dst, size_t dst_bytes) {
    if (src == NULL || dst == NULL || n_elems == 0u) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "quantize: NULL src/dst or zero elems");
    }
    if (!hbi_dtype_is_block_quant(dst_dtype)) {
        return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0, "quantize: unsupported dtype %s",
                            hbi_dtype_str(dst_dtype));
    }
    if ((n_elems % 32u) != 0u) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                            "quantize: %s requires multiple of 32 elements (got %zu)",
                            hbi_dtype_str(dst_dtype), n_elems);
    }
    size_t need = 0;
    hbi_status st = hbi_dtype_packed_nbytes(dst_dtype, (int64_t)n_elems, &need);
    if (st != HBI_OK) {
        return st;
    }
    if (dst_bytes < need) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "quantize: dst buffer %zu < %zu", dst_bytes,
                            need);
    }
    switch (dst_dtype) {
    case HBI_DTYPE_Q8_0:
        hbi_quantize_row_q8_0(src, dst, n_elems);
        return HBI_OK;
    case HBI_DTYPE_Q4_0:
        hbi_quantize_row_q4_0(src, dst, n_elems);
        return HBI_OK;
    case HBI_DTYPE_Q4_1:
        hbi_quantize_row_q4_1(src, dst, n_elems);
        return HBI_OK;
    case HBI_DTYPE_Q5_0:
        hbi_quantize_row_q5_0(src, dst, n_elems);
        return HBI_OK;
    case HBI_DTYPE_Q5_1:
        hbi_quantize_row_q5_1(src, dst, n_elems);
        return HBI_OK;
    default:
        return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0, "quantize: unsupported dtype %s",
                            hbi_dtype_str(dst_dtype));
    }
}

/* ── Module identity / self-test ─────────────────────────────────────────── */

const char *hbi_quant_name(void) {
    return "quant";
}

hbi_status hbi_quant_selftest(void) {
    /* fp32 passthrough. */
    float in[4] = {1.0f, -2.5f, 0.0f, 42.0f};
    float out[4] = {0};
    hbi_status st = hbi_quant_dequantize_to_fp32(HBI_DTYPE_FP32, in, 4, NULL, out);
    if (st != HBI_OK || out[0] != 1.0f || out[3] != 42.0f) {
        return HBI_ERR_INTERNAL;
    }
    /* bf16(1.0) == 0x3F80. */
    uint16_t b = 0x3F80u;
    float bf = 0.0f;
    st = hbi_quant_dequantize_to_fp32(HBI_DTYPE_BF16, &b, 1, NULL, &bf);
    if (st != HBI_OK || bf != 1.0f) {
        return HBI_ERR_INTERNAL;
    }
    return HBI_OK;
}
