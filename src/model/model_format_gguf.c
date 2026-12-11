/* model_format_gguf.c — GGUF v2/v3 format handler (PROMT 29).
 *
 * Implements bounds-checked parsing of GGUF v2 and v3 files:
 *   Header:  magic("GGUF"), u32 version (2 or 3), u64 n_tensors, u64 n_kv.
 *   KV pairs: non-NUL-terminated length-prefixed strings, typed scalar metadata,
 *             and zero-copy mmap-backed metadata array views (150k+ token vocabs
 *             are indexed by file offset without copying string bytes).
 *   Tensors: ggml_type -> hbi_dtype mapping with exact block_size/type_size,
 *            overflow-checked byte sizes, alignment padding (general.alignment,
 *            default 32), and zero-copy mmap pointers via hbi_file_map.
 *
 * Shape convention:
 *   GGUF stores dimensions in ggml order where ne[0] is the innermost
 *   (fastest-varying / contiguous) dimension, so a 2D weight matrix with
 *   ggml shape ne = [in, out] corresponds to HF row-major shape [out, in].
 *   This parser reverses dimensions into HF row-major order ([..., ne[1], ne[0]])
 *   while preserving ne[0] as the innermost contiguous axis.
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L
#endif
#include "model/model_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* GGUF magic: ASCII "GGUF". */
static const uint8_t GGUF_MAGIC[4] = {0x47, 0x47, 0x55, 0x46};

#define GGUF_DEFAULT_ALIGNMENT 32u
#define GGUF_MAX_ALIGNMENT (1u << 20) /* 1 MiB power-of-two upper bound */
#define GGUF_MAX_TENSORS (1048576u)
#define GGUF_MAX_KV (1048576u)
#define GGUF_MAX_ARRAY_LEN (16777216u)
#define GGUF_MAX_STRING_LEN (16u * 1024u * 1024u)
#define GGUF_MAX_ARRAY_DEPTH 4u
#define GGUF_READ_BUF_SIZE 65536u

/* Official ggml_type enum IDs (subset through GGML_TYPE_MXFP4 = 39). */
typedef enum gguf_ggml_type_id {
    GGUF_GGML_F32 = 0,
    GGUF_GGML_F16 = 1,
    GGUF_GGML_Q4_0 = 2,
    GGUF_GGML_Q4_1 = 3,
    GGUF_GGML_Q4_2 = 4, /* deprecated */
    GGUF_GGML_Q4_3 = 5, /* deprecated */
    GGUF_GGML_Q5_0 = 6,
    GGUF_GGML_Q5_1 = 7,
    GGUF_GGML_Q8_0 = 8,
    GGUF_GGML_Q8_1 = 9,
    GGUF_GGML_Q2_K = 10,
    GGUF_GGML_Q3_K = 11,
    GGUF_GGML_Q4_K = 12,
    GGUF_GGML_Q5_K = 13,
    GGUF_GGML_Q6_K = 14,
    GGUF_GGML_Q8_K = 15,
    GGUF_GGML_IQ2_XXS = 16,
    GGUF_GGML_IQ2_XS = 17,
    GGUF_GGML_IQ3_XXS = 18,
    GGUF_GGML_IQ1_S = 19,
    GGUF_GGML_IQ4_NL = 20,
    GGUF_GGML_IQ3_S = 21,
    GGUF_GGML_IQ2_S = 22,
    GGUF_GGML_IQ4_XS = 23,
    GGUF_GGML_I8 = 24,
    GGUF_GGML_I16 = 25,
    GGUF_GGML_I32 = 26,
    GGUF_GGML_I64 = 27,
    GGUF_GGML_F64 = 28,
    GGUF_GGML_IQ1_M = 29,
    GGUF_GGML_BF16 = 30,
    GGUF_GGML_Q4_0_4_4 = 31, /* deprecated */
    GGUF_GGML_Q4_0_4_8 = 32, /* deprecated */
    GGUF_GGML_Q4_0_8_8 = 33, /* deprecated */
    GGUF_GGML_TQ1_0 = 34,
    GGUF_GGML_TQ2_0 = 35,
    GGUF_GGML_IQ4_NL_4_4 = 36, /* deprecated */
    GGUF_GGML_IQ4_NL_4_8 = 37, /* deprecated */
    GGUF_GGML_IQ4_NL_8_8 = 38, /* deprecated */
    GGUF_GGML_MXFP4 = 39,
} gguf_ggml_type_id;

static hbi_dtype ggml_type_to_hbi(uint32_t ggml_type) {
    switch (ggml_type) {
    case GGUF_GGML_F32:
        return HBI_DTYPE_FP32;
    case GGUF_GGML_F16:
        return HBI_DTYPE_FP16;
    case GGUF_GGML_BF16:
        return HBI_DTYPE_BF16;
    case GGUF_GGML_I8:
        return HBI_DTYPE_INT8;
    case GGUF_GGML_I16:
        return HBI_DTYPE_INT16;
    case GGUF_GGML_I32:
        return HBI_DTYPE_INT32;
    case GGUF_GGML_I64:
        return HBI_DTYPE_INT64;
    case GGUF_GGML_F64:
        return HBI_DTYPE_FP64;
    case GGUF_GGML_Q4_0:
        return HBI_DTYPE_Q4_0;
    case GGUF_GGML_Q4_1:
        return HBI_DTYPE_Q4_1;
    case GGUF_GGML_Q5_0:
        return HBI_DTYPE_Q5_0;
    case GGUF_GGML_Q5_1:
        return HBI_DTYPE_Q5_1;
    case GGUF_GGML_Q8_0:
        return HBI_DTYPE_Q8_0;
    case GGUF_GGML_Q8_1:
        return HBI_DTYPE_Q8_1;
    case GGUF_GGML_Q2_K:
        return HBI_DTYPE_Q2_K;
    case GGUF_GGML_Q3_K:
        return HBI_DTYPE_Q3_K;
    case GGUF_GGML_Q4_K:
        return HBI_DTYPE_Q4_K;
    case GGUF_GGML_Q5_K:
        return HBI_DTYPE_Q5_K;
    case GGUF_GGML_Q6_K:
        return HBI_DTYPE_Q6_K;
    case GGUF_GGML_Q8_K:
        return HBI_DTYPE_Q8_K;
    case GGUF_GGML_IQ2_XXS:
        return HBI_DTYPE_IQ2_XXS;
    case GGUF_GGML_IQ2_XS:
        return HBI_DTYPE_IQ2_XS;
    case GGUF_GGML_IQ3_XXS:
        return HBI_DTYPE_IQ3_XXS;
    case GGUF_GGML_IQ1_S:
        return HBI_DTYPE_IQ1_S;
    case GGUF_GGML_IQ4_NL:
        return HBI_DTYPE_IQ4_NL;
    case GGUF_GGML_IQ3_S:
        return HBI_DTYPE_IQ3_S;
    case GGUF_GGML_IQ2_S:
        return HBI_DTYPE_IQ2_S;
    case GGUF_GGML_IQ4_XS:
        return HBI_DTYPE_IQ4_XS;
    case GGUF_GGML_IQ1_M:
        return HBI_DTYPE_IQ1_M;
    case GGUF_GGML_TQ1_0:
        return HBI_DTYPE_TQ1_0;
    case GGUF_GGML_TQ2_0:
        return HBI_DTYPE_TQ2_0;
    case GGUF_GGML_MXFP4:
        return HBI_DTYPE_MXFP4_BLOCK;
    default:
        return HBI_DTYPE_INVALID;
    }
}

static size_t gguf_scalar_byte_size(hbi_gguf_type t) {
    switch (t) {
    case HBI_GGUF_TYPE_UINT8:
    case HBI_GGUF_TYPE_INT8:
    case HBI_GGUF_TYPE_BOOL:
        return 1u;
    case HBI_GGUF_TYPE_UINT16:
    case HBI_GGUF_TYPE_INT16:
        return 2u;
    case HBI_GGUF_TYPE_UINT32:
    case HBI_GGUF_TYPE_INT32:
    case HBI_GGUF_TYPE_FLOAT32:
        return 4u;
    case HBI_GGUF_TYPE_UINT64:
    case HBI_GGUF_TYPE_INT64:
    case HBI_GGUF_TYPE_FLOAT64:
        return 8u;
    default:
        return 0u;
    }
}

/* ── Buffered bounds-checked file reader ─────────────────────────────────── */

typedef struct gguf_reader {
    FILE *f;
    uint64_t file_size;
    uint64_t file_pos;
    uint8_t buf[GGUF_READ_BUF_SIZE];
    size_t buf_pos;
    size_t buf_len;
} gguf_reader;

static int gguf_fseek(FILE *f, uint64_t offset, int whence) {
#if defined(_WIN32)
    return _fseeki64(f, (long long)offset, whence);
#else
    return fseeko(f, (off_t)offset, whence);
#endif
}

static int64_t gguf_ftell(FILE *f) {
#if defined(_WIN32)
    return (int64_t)_ftelli64(f);
#else
    return (int64_t)ftello(f);
#endif
}

static hbi_status reader_open(gguf_reader *r, const char *path) {
    memset(r, 0, sizeof(*r));
    r->f = fopen(path, "rb");
    if (!r->f) {
        return HBI_ERR_SETF(HBI_ERR_IO, 0, "gguf: cannot open '%s'", path);
    }
    if (gguf_fseek(r->f, 0, SEEK_END) != 0) {
        fclose(r->f);
        r->f = NULL;
        return HBI_ERR_SET(HBI_ERR_IO, 0, "gguf: seek end failed");
    }
    int64_t sz = gguf_ftell(r->f);
    if (sz < 0) {
        fclose(r->f);
        r->f = NULL;
        return HBI_ERR_SET(HBI_ERR_IO, 0, "gguf: ftell failed");
    }
    rewind(r->f);
    r->file_size = (uint64_t)sz;
    return HBI_OK;
}

static void reader_close(gguf_reader *r) {
    if (r->f) {
        fclose(r->f);
        r->f = NULL;
    }
}

static uint64_t reader_remaining(const gguf_reader *r) {
    return (r->file_pos <= r->file_size) ? (r->file_size - r->file_pos) : 0u;
}

static hbi_status reader_read_bytes(gguf_reader *r, void *dst, size_t n) {
    if (n == 0) {
        return HBI_OK;
    }
    if ((uint64_t)n > reader_remaining(r)) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "gguf: truncated read (%zu bytes requested, %" PRIu64
                            " remaining) at offset %" PRIu64,
                            n, reader_remaining(r), r->file_pos);
    }
    uint8_t *out = (uint8_t *)dst;
    size_t left = n;
    while (left > 0) {
        if (r->buf_pos == r->buf_len) {
            if (left >= GGUF_READ_BUF_SIZE) {
                size_t got = fread(out, 1, left, r->f);
                if (got != left) {
                    return HBI_ERR_SETF(HBI_ERR_IO, 0, "gguf: short read at offset %" PRIu64,
                                        r->file_pos);
                }
                r->file_pos += (uint64_t)got;
                return HBI_OK;
            }
            size_t to_read = GGUF_READ_BUF_SIZE;
            uint64_t rem_after = reader_remaining(r);
            if ((uint64_t)to_read > rem_after) {
                to_read = (size_t)rem_after;
            }
            size_t got = fread(r->buf, 1, to_read, r->f);
            if (got == 0) {
                return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "gguf: unexpected EOF at offset %" PRIu64,
                                    r->file_pos);
            }
            r->buf_pos = 0;
            r->buf_len = got;
        }
        size_t avail = r->buf_len - r->buf_pos;
        size_t take = left < avail ? left : avail;
        memcpy(out, r->buf + r->buf_pos, take);
        r->buf_pos += take;
        r->file_pos += (uint64_t)take;
        out += take;
        left -= take;
    }
    return HBI_OK;
}

static hbi_status reader_skip_bytes(gguf_reader *r, uint64_t n) {
    if (n == 0) {
        return HBI_OK;
    }
    if (n > reader_remaining(r)) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "gguf: truncated skip (%" PRIu64 " bytes requested, %" PRIu64
                            " remaining) at offset %" PRIu64,
                            n, reader_remaining(r), r->file_pos);
    }
    size_t avail = r->buf_len - r->buf_pos;
    if (n <= (uint64_t)avail) {
        r->buf_pos += (size_t)n;
        r->file_pos += n;
        return HBI_OK;
    }
    uint64_t target = r->file_pos + n;
    if (target > (uint64_t)INT64_MAX) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "gguf: offset overflow at %" PRIu64, r->file_pos);
    }
    if (gguf_fseek(r->f, target, SEEK_SET) != 0) {
        return HBI_ERR_SETF(HBI_ERR_IO, 0, "gguf: seek failed to offset %" PRIu64, target);
    }
    r->buf_pos = 0;
    r->buf_len = 0;
    r->file_pos = target;
    return HBI_OK;
}

static hbi_status read_u8(gguf_reader *r, uint8_t *out) {
    return reader_read_bytes(r, out, 1u);
}

static hbi_status read_u16(gguf_reader *r, uint16_t *out) {
    uint8_t b[2];
    hbi_status st = reader_read_bytes(r, b, 2u);
    if (st == HBI_OK) {
        *out = (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
    }
    return st;
}

static hbi_status read_u32(gguf_reader *r, uint32_t *out) {
    uint8_t b[4];
    hbi_status st = reader_read_bytes(r, b, 4u);
    if (st == HBI_OK) {
        *out = ((uint32_t)b[0]) | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) |
               ((uint32_t)b[3] << 24);
    }
    return st;
}

static hbi_status read_u64(gguf_reader *r, uint64_t *out) {
    uint8_t b[8];
    hbi_status st = reader_read_bytes(r, b, 8u);
    if (st == HBI_OK) {
        *out = ((uint64_t)b[0]) | ((uint64_t)b[1] << 8) | ((uint64_t)b[2] << 16) |
               ((uint64_t)b[3] << 24) | ((uint64_t)b[4] << 32) | ((uint64_t)b[5] << 40) |
               ((uint64_t)b[6] << 48) | ((uint64_t)b[7] << 56);
    }
    return st;
}

static hbi_status read_fixed_str(gguf_reader *r, char *out, size_t max_buf, uint64_t *out_len,
                                 bool allow_empty) {
    uint64_t off = r->file_pos;
    uint64_t len = 0;
    hbi_status st = read_u64(r, &len);
    if (st != HBI_OK) {
        return st;
    }
    if ((!allow_empty && len == 0u) || len >= (uint64_t)max_buf) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "gguf: invalid string length %" PRIu64 " at offset %" PRIu64, len, off);
    }
    if (len > reader_remaining(r)) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "gguf: string length %" PRIu64 " exceeds EOF at offset %" PRIu64, len,
                            off);
    }
    st = reader_read_bytes(r, out, (size_t)len);
    if (st != HBI_OK) {
        return st;
    }
    if (memchr(out, '\0', (size_t)len) != NULL) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "gguf: embedded NUL in string at offset %" PRIu64,
                            off);
    }
    out[len] = '\0';
    if (out_len) {
        *out_len = len;
    }
    return HBI_OK;
}

/* ── KV parsing ──────────────────────────────────────────────────────────── */

static hbi_status parse_array_value(gguf_reader *r, hbi_allocator *allocator,
                                    hbi_model_metadata *metadata, const char *key, uint32_t depth) {
    uint64_t arr_off = r->file_pos;
    uint32_t raw_type = 0;
    uint64_t count = 0;
    hbi_status st = read_u32(r, &raw_type);
    if (st != HBI_OK) {
        return st;
    }
    st = read_u64(r, &count);
    if (st != HBI_OK) {
        return st;
    }
    if (raw_type >= (uint32_t)HBI_GGUF_TYPE_COUNT) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "gguf: invalid array element type %u at offset %" PRIu64, raw_type,
                            arr_off);
    }
    if (count > GGUF_MAX_ARRAY_LEN) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "gguf: array length %" PRIu64 " exceeds cap at offset %" PRIu64, count,
                            arr_off);
    }
    hbi_gguf_type elem_type = (hbi_gguf_type)raw_type;
    uint64_t payload_offset = r->file_pos;

    if (elem_type == HBI_GGUF_TYPE_STRING) {
        uint64_t rem = reader_remaining(r);
        if (count > rem / 8u) {
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                "gguf: string array count %" PRIu64
                                " exceeds file bounds at offset %" PRIu64,
                                count, arr_off);
        }
        uint64_t *offs = NULL;
        if (key != NULL && metadata != NULL && count > 0) {
            if (count > (uint64_t)SIZE_MAX / sizeof(uint64_t)) {
                return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "gguf: array offset table overflow");
            }
            offs = (uint64_t *)hbi_alloc(allocator, (size_t)count * sizeof(uint64_t), 8,
                                         HBI_MEM_GENERAL);
            if (!offs) {
                return HBI_ERR_SET(HBI_ERR_OOM, 0, "gguf: string array offset table OOM");
            }
        }
        for (uint64_t i = 0; i < count; ++i) {
            uint64_t item_off = r->file_pos;
            if (offs) {
                offs[i] = item_off;
            }
            uint64_t slen = 0;
            st = read_u64(r, &slen);
            if (st != HBI_OK) {
                if (offs) {
                    hbi_free(allocator, offs);
                }
                return st;
            }
            if (slen > GGUF_MAX_STRING_LEN || slen > reader_remaining(r)) {
                if (offs) {
                    hbi_free(allocator, offs);
                }
                return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                    "gguf: array string len %" PRIu64
                                    " out of bounds at offset %" PRIu64,
                                    slen, item_off);
            }
            st = reader_skip_bytes(r, slen);
            if (st != HBI_OK) {
                if (offs) {
                    hbi_free(allocator, offs);
                }
                return st;
            }
        }
        uint64_t payload_bytes = r->file_pos - payload_offset;
        if (key != NULL && metadata != NULL) {
            return hbi_model_metadata_add_gguf_array(metadata, key, elem_type, count,
                                                     payload_offset, payload_bytes, offs);
        }
        if (offs) {
            hbi_free(allocator, offs);
        }
        return HBI_OK;
    }

    if (elem_type == HBI_GGUF_TYPE_ARRAY) {
        if (depth >= GGUF_MAX_ARRAY_DEPTH) {
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                "gguf: nested array depth exceeded at offset %" PRIu64, arr_off);
        }
        if (count > reader_remaining(r) / 12u) {
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                "gguf: nested array count %" PRIu64
                                " exceeds bounds at offset %" PRIu64,
                                count, arr_off);
        }
        for (uint64_t i = 0; i < count; ++i) {
            st = parse_array_value(r, allocator, metadata, NULL, depth + 1u);
            if (st != HBI_OK) {
                return st;
            }
        }
        uint64_t payload_bytes = r->file_pos - payload_offset;
        if (key != NULL && metadata != NULL) {
            return hbi_model_metadata_add_gguf_array(metadata, key, elem_type, count,
                                                     payload_offset, payload_bytes, NULL);
        }
        return HBI_OK;
    }

    size_t esz = gguf_scalar_byte_size(elem_type);
    if (esz == 0u) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "gguf: unhandled array elem type %u at %" PRIu64,
                            raw_type, arr_off);
    }
    if (count > reader_remaining(r) / (uint64_t)esz) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "gguf: array payload (%" PRIu64
                            " * %zu) exceeds EOF at offset %" PRIu64,
                            count, esz, arr_off);
    }
    uint64_t payload_bytes = count * (uint64_t)esz;
    st = reader_skip_bytes(r, payload_bytes);
    if (st != HBI_OK) {
        return st;
    }
    if (key != NULL && metadata != NULL) {
        return hbi_model_metadata_add_gguf_array(metadata, key, elem_type, count, payload_offset,
                                                 payload_bytes, NULL);
    }
    return HBI_OK;
}

typedef struct gguf_parse_ctx {
    uint32_t alignment;
    uint64_t split_count;
} gguf_parse_ctx;

static hbi_status parse_kv_entry(gguf_reader *r, hbi_allocator *allocator,
                                 hbi_model_metadata *metadata, gguf_parse_ctx *ctx) {
    char key[HBI_METADATA_KEY_MAX];
    hbi_status st = read_fixed_str(r, key, sizeof(key), NULL, false);
    if (st != HBI_OK) {
        return st;
    }

    uint64_t type_off = r->file_pos;
    uint32_t raw_type = 0;
    st = read_u32(r, &raw_type);
    if (st != HBI_OK) {
        return st;
    }
    if (raw_type >= (uint32_t)HBI_GGUF_TYPE_COUNT) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "gguf: invalid value type %u for '%s' at %" PRIu64,
                            raw_type, key, type_off);
    }

    uint64_t val_off = r->file_pos;
    hbi_gguf_type vtype = (hbi_gguf_type)raw_type;

    if (vtype == HBI_GGUF_TYPE_ARRAY) {
        return parse_array_value(r, allocator, metadata, key, 0u);
    }

    if (vtype == HBI_GGUF_TYPE_STRING) {
        uint64_t slen = 0;
        st = read_u64(r, &slen);
        if (st != HBI_OK) {
            return st;
        }
        if (slen > GGUF_MAX_STRING_LEN || slen > reader_remaining(r)) {
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                "gguf: string value len %" PRIu64 " out of bounds at %" PRIu64,
                                slen, val_off);
        }
        if (slen < HBI_METADATA_VALUE_MAX) {
            char val[HBI_METADATA_VALUE_MAX];
            st = reader_read_bytes(r, val, (size_t)slen);
            if (st != HBI_OK) {
                return st;
            }
            val[slen] = '\0';
            return metadata ? hbi_model_metadata_set(metadata, key, val) : HBI_OK;
        }
        char *buf = (char *)hbi_alloc(allocator, (size_t)slen + 1u, 0, HBI_MEM_GENERAL);
        if (!buf) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "gguf: long metadata string OOM");
        }
        st = reader_read_bytes(r, buf, (size_t)slen);
        if (st == HBI_OK && metadata) {
            st = hbi_model_metadata_set_long(metadata, key, buf, (size_t)slen);
        }
        hbi_free(allocator, buf);
        return st;
    }

    char valbuf[128];
    valbuf[0] = '\0';
    bool is_uint = false;
    bool is_int = false;
    uint64_t uval = 0;
    int64_t ival = 0;

    switch (vtype) {
    case HBI_GGUF_TYPE_UINT8: {
        uint8_t v = 0;
        st = read_u8(r, &v);
        uval = v;
        is_uint = true;
        break;
    }
    case HBI_GGUF_TYPE_INT8: {
        uint8_t u = 0;
        st = read_u8(r, &u);
        int8_t v;
        memcpy(&v, &u, sizeof(v));
        ival = v;
        is_int = true;
        break;
    }
    case HBI_GGUF_TYPE_UINT16: {
        uint16_t v = 0;
        st = read_u16(r, &v);
        uval = v;
        is_uint = true;
        break;
    }
    case HBI_GGUF_TYPE_INT16: {
        uint16_t u = 0;
        st = read_u16(r, &u);
        int16_t v;
        memcpy(&v, &u, sizeof(v));
        ival = v;
        is_int = true;
        break;
    }
    case HBI_GGUF_TYPE_UINT32: {
        uint32_t v = 0;
        st = read_u32(r, &v);
        uval = v;
        is_uint = true;
        break;
    }
    case HBI_GGUF_TYPE_INT32: {
        uint32_t u = 0;
        st = read_u32(r, &u);
        int32_t v;
        memcpy(&v, &u, sizeof(v));
        ival = v;
        is_int = true;
        break;
    }
    case HBI_GGUF_TYPE_UINT64: {
        st = read_u64(r, &uval);
        is_uint = true;
        break;
    }
    case HBI_GGUF_TYPE_INT64: {
        uint64_t u = 0;
        st = read_u64(r, &u);
        memcpy(&ival, &u, sizeof(ival));
        is_int = true;
        break;
    }
    case HBI_GGUF_TYPE_BOOL: {
        uint8_t v = 0;
        st = read_u8(r, &v);
        snprintf(valbuf, sizeof(valbuf), "%s", v ? "true" : "false");
        break;
    }
    case HBI_GGUF_TYPE_FLOAT32: {
        uint32_t u = 0;
        st = read_u32(r, &u);
        float f = 0.0f;
        memcpy(&f, &u, sizeof(f));
        snprintf(valbuf, sizeof(valbuf), "%.9g", (double)f);
        break;
    }
    case HBI_GGUF_TYPE_FLOAT64: {
        uint64_t u = 0;
        st = read_u64(r, &u);
        double d = 0.0;
        memcpy(&d, &u, sizeof(d));
        snprintf(valbuf, sizeof(valbuf), "%.17g", d);
        break;
    }
    default:
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "gguf: invalid scalar type %u at %" PRIu64,
                            raw_type, val_off);
    }
    if (st != HBI_OK) {
        return st;
    }

    if (is_uint) {
        snprintf(valbuf, sizeof(valbuf), "%" PRIu64, uval);
    } else if (is_int) {
        snprintf(valbuf, sizeof(valbuf), "%" PRIi64, ival);
    }

    if (strcmp(key, "general.alignment") == 0) {
        uint64_t a = 0;
        if (is_uint) {
            a = uval;
        } else if (is_int && ival > 0) {
            a = (uint64_t)ival;
        } else {
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                "gguf: bad general.alignment at offset %" PRIu64, val_off);
        }
        if (a == 0u || a > GGUF_MAX_ALIGNMENT || (a & (a - 1u)) != 0u) {
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                "gguf: invalid general.alignment %" PRIu64 " at offset %" PRIu64, a,
                                val_off);
        }
        ctx->alignment = (uint32_t)a;
    } else if (strcmp(key, "split.count") == 0) {
        if (is_uint) {
            ctx->split_count = uval;
        } else if (is_int && ival > 0) {
            ctx->split_count = (uint64_t)ival;
        }
    }

    return metadata ? hbi_model_metadata_set(metadata, key, valbuf) : HBI_OK;
}

/* ── Format handler callbacks ────────────────────────────────────────────── */

static bool gguf_detect(const char *path) {
    if (!path) {
        return false;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        return false;
    }
    uint8_t buf[4] = {0};
    size_t n = fread(buf, 1, 4, f);
    fclose(f);
    if (n < 4) {
        return false;
    }
    return memcmp(buf, GGUF_MAGIC, 4) == 0;
}

static size_t alignment_tier(uint64_t offset) {
    if ((offset % 64u) == 0u) {
        return 64u;
    }
    if ((offset % 16u) == 0u) {
        return 16u;
    }
    if ((offset % 4u) == 0u) {
        return 4u;
    }
    return 1u;
}

static hbi_status gguf_parse_metadata(const char *path, hbi_allocator *allocator,
                                      hbi_model_manifest *manifest, hbi_model_metadata *metadata) {
    if (!path || !allocator || !manifest) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "gguf_parse_metadata: NULL arg");
    }

    gguf_reader r;
    hbi_status st = reader_open(&r, path);
    if (st != HBI_OK) {
        return st;
    }

    if (r.file_size < 24u) {
        reader_close(&r);
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "gguf: file too small (%" PRIu64 " < 24 bytes) at offset 0",
                            r.file_size);
    }

    uint8_t magic[4] = {0};
    st = reader_read_bytes(&r, magic, 4u);
    if (st != HBI_OK || memcmp(magic, GGUF_MAGIC, 4u) != 0) {
        reader_close(&r);
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "gguf: invalid magic bytes at offset 0");
    }

    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    st = read_u32(&r, &version);
    if (st == HBI_OK) {
        st = read_u64(&r, &n_tensors);
    }
    if (st == HBI_OK) {
        st = read_u64(&r, &n_kv);
    }
    if (st != HBI_OK) {
        reader_close(&r);
        return st;
    }

    if (version == 1u) {
        reader_close(&r);
        return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "gguf: version 1 is unsupported at offset 4");
    }
    if (version != 2u && version != 3u) {
        reader_close(&r);
        return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0, "gguf: unsupported version %u at offset 4",
                            version);
    }

    uint64_t rem = reader_remaining(&r);
    if (n_tensors > GGUF_MAX_TENSORS || n_tensors > rem / 24u) {
        reader_close(&r);
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "gguf: tensor_count %" PRIu64 " out of range at offset 8", n_tensors);
    }
    if (n_kv > GGUF_MAX_KV || n_kv > rem / 13u) {
        reader_close(&r);
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "gguf: kv_count %" PRIu64 " out of range at offset 16", n_kv);
    }

    gguf_parse_ctx ctx;
    ctx.alignment = GGUF_DEFAULT_ALIGNMENT;
    ctx.split_count = 1u;

    for (uint64_t i = 0; i < n_kv; ++i) {
        st = parse_kv_entry(&r, allocator, metadata, &ctx);
        if (st != HBI_OK) {
            reader_close(&r);
            return st;
        }
    }

    if (ctx.split_count > 1u) {
        reader_close(&r);
        return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0,
                            "gguf: split GGUF files (split.count=%" PRIu64 ") are not supported",
                            ctx.split_count);
    }

    hbi_tensor_entry *tmp_entries = NULL;
    if (n_tensors > 0) {
        tmp_entries = (hbi_tensor_entry *)hbi_alloc(
            allocator, (size_t)n_tensors * sizeof(hbi_tensor_entry), 8, HBI_MEM_GENERAL);
        if (!tmp_entries) {
            reader_close(&r);
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "gguf: tensor info array OOM");
        }
        memset(tmp_entries, 0, (size_t)n_tensors * sizeof(hbi_tensor_entry));
    }

    for (uint64_t i = 0; i < n_tensors; ++i) {
        uint64_t tensor_off = r.file_pos;
        hbi_tensor_entry *e = &tmp_entries[i];

        st = read_fixed_str(&r, e->name, sizeof(e->name), NULL, false);
        if (st != HBI_OK) {
            goto cleanup;
        }

        uint64_t dims_off = r.file_pos;
        uint32_t n_dims = 0;
        st = read_u32(&r, &n_dims);
        if (st != HBI_OK) {
            goto cleanup;
        }
        if (n_dims == 0u || n_dims > HBI_TENSOR_MAX_RANK) {
            st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                              "gguf: tensor '%s' invalid rank %u at offset %" PRIu64, e->name,
                              n_dims, dims_off);
            goto cleanup;
        }

        uint64_t ne[HBI_TENSOR_MAX_RANK] = {0};
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim_off = r.file_pos;
            st = read_u64(&r, &ne[d]);
            if (st != HBI_OK) {
                goto cleanup;
            }
            if (ne[d] == 0u || ne[d] > (uint64_t)INT64_MAX) {
                st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                  "gguf: tensor '%s' bad dim[%u]=%" PRIu64 " at offset %" PRIu64,
                                  e->name, d, ne[d], dim_off);
                goto cleanup;
            }
        }

        /* Reverse ggml ne[] (innermost ne[0] first) to HF row-major order ([..., ne[1], ne[0]]). */
        int64_t hf_dims[HBI_TENSOR_MAX_RANK];
        for (uint32_t d = 0; d < n_dims; ++d) {
            hf_dims[d] = (int64_t)ne[n_dims - 1u - d];
        }
        st = hbi_shape_init(&e->shape, hf_dims, n_dims);
        if (st != HBI_OK) {
            st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                              "gguf: tensor '%s' shape overflow at offset %" PRIu64, e->name,
                              dims_off);
            goto cleanup;
        }

        uint64_t type_off = r.file_pos;
        uint32_t ggml_type = 0;
        st = read_u32(&r, &ggml_type);
        if (st != HBI_OK) {
            goto cleanup;
        }
        hbi_dtype dtype = ggml_type_to_hbi(ggml_type);
        if (dtype == HBI_DTYPE_INVALID) {
            st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                              "gguf: tensor '%s' unknown ggml_type %u at offset %" PRIu64, e->name,
                              ggml_type, type_off);
            goto cleanup;
        }
        e->dtype = dtype;

        uint64_t rel_off = 0;
        st = read_u64(&r, &rel_off);
        if (st != HBI_OK) {
            goto cleanup;
        }
        e->file_offset = rel_off; /* resolved to absolute offset once data_offset is known */

        uint32_t blck = hbi_dtype_block_size(dtype);
        if (blck > 1u && (ne[0] % (uint64_t)blck) != 0u) {
            st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                              "gguf: tensor '%s' innermost dim %" PRIu64
                              " not divisible by block size %u at offset %" PRIu64,
                              e->name, ne[0], blck, tensor_off);
            goto cleanup;
        }

        int64_t elem_count = 0;
        st = hbi_shape_elem_count(&e->shape, &elem_count);
        if (st != HBI_OK) {
            st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                              "gguf: tensor '%s' elem count overflow at offset %" PRIu64, e->name,
                              tensor_off);
            goto cleanup;
        }
        size_t expected_bytes = 0;
        st = hbi_dtype_packed_nbytes(dtype, elem_count, &expected_bytes);
        if (st != HBI_OK || expected_bytes == 0u) {
            st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                              "gguf: tensor '%s' byte size error at offset %" PRIu64, e->name,
                              tensor_off);
            goto cleanup;
        }
        e->byte_size = (uint64_t)expected_bytes;
        e->required_alignment = hbi_dtype_align(dtype);
        e->shard_index = 0u;
        e->residency = HBI_RESIDENCY_DEFAULT;
    }

    uint64_t after_infos = r.file_pos;
    uint64_t file_size = r.file_size;
    reader_close(&r);

    uint64_t align_u64 = (uint64_t)ctx.alignment;
    if (after_infos > UINT64_MAX - (align_u64 - 1u)) {
        st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "gguf: data section offset overflow at %" PRIu64,
                          after_infos);
        goto cleanup;
    }
    uint64_t data_offset = ((after_infos + align_u64 - 1u) / align_u64) * align_u64;
    if (n_tensors > 0 && data_offset > file_size) {
        st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                          "gguf: aligned data offset %" PRIu64 " exceeds file size %" PRIu64,
                          data_offset, file_size);
        goto cleanup;
    }

    for (uint64_t i = 0; i < n_tensors; ++i) {
        hbi_tensor_entry *e = &tmp_entries[i];
        uint64_t rel_off = e->file_offset;
        if (rel_off > file_size - data_offset) {
            st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                              "gguf: tensor '%s' offset %" PRIu64
                              " out of range (data_offset=%" PRIu64 ", file_size=%" PRIu64 ")",
                              e->name, rel_off, data_offset, file_size);
            goto cleanup;
        }
        uint64_t abs_off = data_offset + rel_off;
        if (e->byte_size > file_size - abs_off) {
            st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                              "gguf: tensor '%s' span [%" PRIu64 ", +%" PRIu64
                              ") exceeds file size %" PRIu64,
                              e->name, abs_off, e->byte_size, file_size);
            goto cleanup;
        }
        e->file_offset = abs_off;
        e->data_alignment = alignment_tier(abs_off);

        st = hbi_model_manifest_add(manifest, e);
        if (st != HBI_OK) {
            goto cleanup;
        }
    }

    st = HBI_OK;

cleanup:
    reader_close(&r);
    if (tmp_entries) {
        hbi_free(allocator, tmp_entries);
    }
    return st;
}

static hbi_status gguf_read_tensor_data(const char *path, const hbi_tensor_entry *entry, void *buf,
                                        size_t buf_size) {
    if (!path || !entry || !buf) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "gguf_read: NULL arg");
    }
    if (buf_size < entry->byte_size) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "gguf_read: buffer %zu < tensor %" PRIu64,
                            buf_size, entry->byte_size);
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        return HBI_ERR_SETF(HBI_ERR_IO, 0, "gguf_read: cannot open '%s'", path);
    }
    if (gguf_fseek(f, entry->file_offset, SEEK_SET) != 0) {
        fclose(f);
        return HBI_ERR_SET(HBI_ERR_IO, 0, "gguf_read: seek failed");
    }
    size_t n = fread(buf, 1, (size_t)entry->byte_size, f);
    fclose(f);
    if (n != (size_t)entry->byte_size) {
        return HBI_ERR_SETF(HBI_ERR_IO, 0, "gguf_read: short read (%zu/%" PRIu64 ")", n,
                            entry->byte_size);
    }
    return HBI_OK;
}

static hbi_status gguf_map_tensor(const hbi_load_session *session, const hbi_tensor_entry *entry,
                                  const void **out_ptr) {
    if (!session || !entry || !out_ptr || entry->shard_index >= session->num_shards ||
        !session->shards[entry->shard_index].map) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "gguf_map: NULL arg or invalid shard");
    }
    *out_ptr = NULL;
    hbi_file_map *map = session->shards[entry->shard_index].map;
    uint64_t map_size = hbi_file_map_size(map);
    const void *base = hbi_file_map_data(map);
    if (!base || entry->file_offset > map_size ||
        entry->byte_size > map_size - entry->file_offset) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "gguf_map: tensor '%s' exceeds mapped file bounds",
                            entry->name);
    }
    *out_ptr = (const unsigned char *)base + (size_t)entry->file_offset;
    return HBI_OK;
}

static const hbi_format_handler g_gguf_handler = {
    .name = "gguf",
    .format = HBI_MODEL_FORMAT_GGUF,
    .detect = gguf_detect,
    .parse_metadata = gguf_parse_metadata,
    .read_tensor_data = gguf_read_tensor_data,
    .map_tensor = gguf_map_tensor,
};

hbi_status hbi_format_gguf_register(void) {
    return hbi_format_handler_register(&g_gguf_handler);
}
