/* tokenizer_bpe.c — GPT-2 Byte-Level BPE encode/decode & O(n log n) merge engine (PROMT 16).
 *
 * Byte-to-Unicode derivation (GPT-2 / HF ByteLevel):
 *   Bytes in printable ASCII '!'..'~' (0x21..0x7E), Latin-1 supplement '¡'..'¬' (0xA1..0xAC),
 *   and '®'..'ÿ' (0xAE..0xFF) map to their identical Unicode code point.
 *   The remaining 68 bytes (0x00..0x20, 0x7F..0xA0, 0xAD) map in ascending byte order to
 *   U+0100..U+0143 (256..323).
 */
#include "tokenizer/tokenizer_hf.h"
#include "tokenizer/tokenizer_internal.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

/* ── GPT-2 bytes_to_unicode static tables ────────────────────────────────── */

static const uint16_t k_byte_to_cp[256] = {
    256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274,
    275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 33,  34,  35,  36,  37,
    38,  39,  40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,  56,
    57,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,
    76,  77,  78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,
    95,  96,  97,  98,  99,  100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113,
    114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 289, 290, 291, 292, 293, 294,
    295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313,
    314, 315, 316, 317, 318, 319, 320, 321, 322, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170,
    171, 172, 323, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189,
    190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208,
    209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227,
    228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246,
    247, 248, 249, 250, 251, 252, 253, 254, 255};

static const int16_t k_cp_to_byte[324] = {
    -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
    -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  33,  34,  35,
    36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,
    54,  55,  56,  57,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,  70,  71,
    72,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,
    90,  91,  92,  93,  94,  95,  96,  97,  98,  99,  100, 101, 102, 103, 104, 105, 106, 107,
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125,
    126, -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
    -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  161,
    162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, -1,  174, 175, 176, 177, 178, 179,
    180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197,
    198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215,
    216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233,
    234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251,
    252, 253, 254, 255, 0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  12,  13,
    14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,
    32,  127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143,
    144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 173};

static size_t encode_byte_symbol(uint8_t b, char out[4]) {
    uint16_t cp = k_byte_to_cp[b];
    if (cp <= 0x7Fu) {
        out[0] = (char)cp;
        out[1] = '\0';
        return 1u;
    }
    out[0] = (char)(0xC0u | (cp >> 6u));
    out[1] = (char)(0x80u | (cp & 0x3Fu));
    out[2] = '\0';
    return 2u;
}

/* ── Bounded direct-mapped chunk cache (LRU-free) ────────────────────────── */

#define BPE_CACHE_SLOTS 2048u
#define BPE_CACHE_MAX_CHUNK 64u
#define BPE_CACHE_MAX_IDS 32u

typedef struct bpe_cache_slot {
    uint64_t hash;
    uint16_t chunk_len;
    uint16_t n_ids;
    uint8_t bytes[BPE_CACHE_MAX_CHUNK];
    hbi_token_id ids[BPE_CACHE_MAX_IDS];
} bpe_cache_slot;

struct hbi_hf_bpe_cache {
    hbi_allocator *allocator;
    bpe_cache_slot *slots;
};

static uint64_t fnv1a_bytes(const uint8_t *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

hbi_status hbi_bpe_cache_create(hbi_allocator *allocator, hbi_hf_bpe_cache **out) {
    if (!allocator || !out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "bpe_cache_create: NULL arg");
    }
    hbi_hf_bpe_cache *c =
        (hbi_hf_bpe_cache *)hbi_alloc(allocator, sizeof(hbi_hf_bpe_cache), 8, HBI_MEM_GENERAL);
    if (!c) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "bpe_cache_create: struct OOM");
    }
    c->allocator = allocator;
    c->slots = (bpe_cache_slot *)hbi_alloc(allocator, BPE_CACHE_SLOTS * sizeof(bpe_cache_slot), 8,
                                           HBI_MEM_GENERAL);
    if (!c->slots) {
        hbi_free(allocator, c);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "bpe_cache_create: slots OOM");
    }
    memset(c->slots, 0, BPE_CACHE_SLOTS * sizeof(bpe_cache_slot));
    *out = c;
    return HBI_OK;
}

void hbi_bpe_cache_destroy(hbi_hf_bpe_cache *cache) {
    if (!cache) {
        return;
    }
    hbi_allocator *a = cache->allocator;
    hbi_free(a, cache->slots);
    hbi_free(a, cache);
}

/* ── O(n log n) Min-heap merge engine ────────────────────────────────────── */

typedef struct sym_node {
    uint32_t id;
    int32_t prev;
    int32_t next;
    uint32_t ver;
    uint32_t raw_off;
    uint32_t raw_len;
    bool alive;
} sym_node;

typedef struct merge_cand {
    uint32_t rank;
    int32_t left;
    int32_t right;
    uint32_t left_ver;
    uint32_t right_ver;
    uint32_t merged_id;
} merge_cand;

static inline bool cand_less(const merge_cand *a, const merge_cand *b) {
    if (a->rank != b->rank) {
        return a->rank < b->rank;
    }
    return a->left < b->left;
}

static void heap_push(merge_cand *heap, size_t *heap_len, const merge_cand *c) {
    size_t idx = (*heap_len)++;
    heap[idx] = *c;
    while (idx > 0u) {
        size_t parent = (idx - 1u) / 2u;
        if (!cand_less(&heap[idx], &heap[parent])) {
            break;
        }
        merge_cand tmp = heap[idx];
        heap[idx] = heap[parent];
        heap[parent] = tmp;
        idx = parent;
    }
}

static merge_cand heap_pop(merge_cand *heap, size_t *heap_len) {
    merge_cand top = heap[0];
    size_t n = --(*heap_len);
    if (n > 0u) {
        heap[0] = heap[n];
        size_t idx = 0u;
        for (;;) {
            size_t left = 2u * idx + 1u;
            size_t right = left + 1u;
            size_t smallest = idx;
            if (left < n && cand_less(&heap[left], &heap[smallest])) {
                smallest = left;
            }
            if (right < n && cand_less(&heap[right], &heap[smallest])) {
                smallest = right;
            }
            if (smallest == idx) {
                break;
            }
            merge_cand tmp = heap[idx];
            heap[idx] = heap[smallest];
            heap[smallest] = tmp;
            idx = smallest;
        }
    }
    return top;
}

static hbi_status push_pair_if_valid(const hbi_hf_tokenizer_spec *spec, const sym_node *nodes,
                                     int32_t left, int32_t right, merge_cand **heap,
                                     size_t *heap_len, size_t *heap_cap) {
    if (left < 0 || right < 0 || !nodes[left].alive || !nodes[right].alive) {
        return HBI_OK;
    }
    if (nodes[left].id == HBI_TOKEN_INVALID_ID || nodes[right].id == HBI_TOKEN_INVALID_ID) {
        return HBI_OK;
    }
    uint32_t rank = 0;
    uint32_t merged_id = 0;
    if (!hbi_hf_merge_lookup(spec, nodes[left].id, nodes[right].id, &rank, &merged_id)) {
        return HBI_OK;
    }
    if (*heap_len == *heap_cap) {
        size_t ncap = (*heap_cap) * 2u;
        merge_cand *nh = (merge_cand *)hbi_realloc(spec->allocator, *heap,
                                                   ncap * sizeof(merge_cand), 8, HBI_MEM_SCRATCH);
        if (!nh) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "bpe: heap grow OOM");
        }
        *heap = nh;
        *heap_cap = ncap;
    }
    merge_cand c = {
        .rank = rank,
        .left = left,
        .right = right,
        .left_ver = nodes[left].ver,
        .right_ver = nodes[right].ver,
        .merged_id = merged_id,
    };
    heap_push(*heap, heap_len, &c);
    return HBI_OK;
}

static hbi_status run_bpe_merges(const hbi_hf_tokenizer_spec *spec, sym_node *nodes,
                                 size_t n_syms) {
    if (n_syms <= 1u) {
        return HBI_OK;
    }
    hbi_allocator *a = spec->allocator;
    size_t heap_cap = n_syms * 3u + 8u;
    size_t heap_len = 0u;
    merge_cand *heap =
        (merge_cand *)hbi_alloc(a, heap_cap * sizeof(merge_cand), 8, HBI_MEM_SCRATCH);
    if (!heap) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "bpe: heap alloc OOM");
    }

    hbi_status st = HBI_OK;
    for (size_t i = 0; i + 1u < n_syms; i++) {
        st = push_pair_if_valid(spec, nodes, (int32_t)i, (int32_t)(i + 1u), &heap, &heap_len,
                                &heap_cap);
        if (st != HBI_OK) {
            hbi_free(a, heap);
            return st;
        }
    }

    while (heap_len > 0u) {
        merge_cand c = heap_pop(heap, &heap_len);
        int32_t l = c.left;
        int32_t r = c.right;
        if (!nodes[l].alive || !nodes[r].alive || nodes[l].next != r ||
            nodes[l].ver != c.left_ver || nodes[r].ver != c.right_ver) {
            continue; /* stale heap entry */
        }

        nodes[l].id = c.merged_id;
        nodes[l].ver++;
        nodes[r].alive = false;
        int32_t rnext = nodes[r].next;
        nodes[l].next = rnext;
        if (rnext >= 0) {
            nodes[rnext].prev = l;
        }

        st = push_pair_if_valid(spec, nodes, nodes[l].prev, l, &heap, &heap_len, &heap_cap);
        if (st == HBI_OK) {
            st = push_pair_if_valid(spec, nodes, l, nodes[l].next, &heap, &heap_len, &heap_cap);
        }
        if (st != HBI_OK) {
            hbi_free(a, heap);
            return st;
        }
    }
    hbi_free(a, heap);
    return HBI_OK;
}

hbi_status hbi_bpe_encode_chunk(const hbi_hf_tokenizer_spec *spec, const uint8_t *chunk, size_t len,
                                hbi_hf_bpe_cache *cache, hbi_token_sequence *out_ids) {
    if (!spec || (!chunk && len > 0u) || !out_ids) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "bpe_encode_chunk: NULL arg");
    }
    if (len == 0u) {
        return HBI_OK;
    }

    uint64_t chash = 0;
    if (cache && len <= BPE_CACHE_MAX_CHUNK) {
        chash = fnv1a_bytes(chunk, len);
        bpe_cache_slot *slot = &cache->slots[(size_t)(chash & (BPE_CACHE_SLOTS - 1u))];
        if (slot->chunk_len == len && slot->hash == chash && slot->n_ids > 0u &&
            memcmp(slot->bytes, chunk, len) == 0) {
            return hbi_token_sequence_append_many(out_ids, slot->ids, slot->n_ids);
        }
    }

    hbi_allocator *a = spec->allocator;

    if (spec->ignore_merges) {
        char *bl_buf = (char *)hbi_alloc(a, len * 2u + 1u, 0, HBI_MEM_SCRATCH);
        if (!bl_buf) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "bpe: ignore_merges buf OOM");
        }
        size_t pos = 0;
        for (size_t i = 0; i < len; i++) {
            pos += encode_byte_symbol(chunk[i], bl_buf + pos);
        }
        bl_buf[pos] = '\0';
        hbi_token_id whole_id = hbi_vocabulary_lookup(spec->vocab, bl_buf);
        hbi_free(a, bl_buf);
        if (whole_id != HBI_TOKEN_INVALID_ID) {
            if (cache && len <= BPE_CACHE_MAX_CHUNK) {
                bpe_cache_slot *slot = &cache->slots[(size_t)(chash & (BPE_CACHE_SLOTS - 1u))];
                slot->hash = chash;
                slot->chunk_len = (uint16_t)len;
                slot->n_ids = 1u;
                memcpy(slot->bytes, chunk, len);
                slot->ids[0] = whole_id;
            }
            return hbi_token_sequence_append(out_ids, whole_id);
        }
    }

    sym_node *nodes = (sym_node *)hbi_alloc(a, len * sizeof(sym_node), 8, HBI_MEM_SCRATCH);
    if (!nodes) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "bpe: nodes alloc OOM");
    }

    for (size_t i = 0; i < len; i++) {
        char sym[4];
        encode_byte_symbol(chunk[i], sym);
        hbi_token_id sid = hbi_vocabulary_lookup(spec->vocab, sym);
        if (sid == HBI_TOKEN_INVALID_ID) {
            if (spec->unk_id != HBI_TOKEN_INVALID_ID) {
                sid = spec->unk_id;
            } else {
                hbi_free(a, nodes);
                return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0,
                                    "bpe: missing byte-level symbol for byte 0x%02X", chunk[i]);
            }
        }
        nodes[i].id = sid;
        nodes[i].prev = (int32_t)i - 1;
        nodes[i].next = (i + 1u < len) ? (int32_t)(i + 1u) : -1;
        nodes[i].ver = 0u;
        nodes[i].raw_off = (uint32_t)i;
        nodes[i].raw_len = 1u;
        nodes[i].alive = true;
    }

    hbi_status st = run_bpe_merges(spec, nodes, len);
    if (st != HBI_OK) {
        hbi_free(a, nodes);
        return st;
    }

    uint32_t emitted = 0u;
    hbi_token_id cached_ids[BPE_CACHE_MAX_IDS];
    int32_t cur = 0;
    while (cur >= 0) {
        if (nodes[cur].alive) {
            if (emitted < BPE_CACHE_MAX_IDS) {
                cached_ids[emitted] = nodes[cur].id;
            }
            st = hbi_token_sequence_append(out_ids, nodes[cur].id);
            if (st != HBI_OK) {
                hbi_free(a, nodes);
                return st;
            }
            emitted++;
        }
        cur = nodes[cur].next;
    }

    if (cache && len <= BPE_CACHE_MAX_CHUNK && emitted > 0u && emitted <= BPE_CACHE_MAX_IDS) {
        bpe_cache_slot *slot = &cache->slots[(size_t)(chash & (BPE_CACHE_SLOTS - 1u))];
        slot->hash = chash;
        slot->chunk_len = (uint16_t)len;
        slot->n_ids = (uint16_t)emitted;
        memcpy(slot->bytes, chunk, len);
        memcpy(slot->ids, cached_ids, (size_t)emitted * sizeof(hbi_token_id));
    }

    hbi_free(a, nodes);
    return HBI_OK;
}

hbi_status hbi_spm_encode_chunk(const hbi_hf_tokenizer_spec *spec, const uint8_t *chunk, size_t len,
                                hbi_token_sequence *out_ids) {
    if (!spec || (!chunk && len > 0u) || !out_ids) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "spm_encode_chunk: NULL arg");
    }
    if (len == 0u) {
        return HBI_OK;
    }

    hbi_allocator *a = spec->allocator;
    sym_node *nodes = (sym_node *)hbi_alloc(a, len * sizeof(sym_node), 8, HBI_MEM_SCRATCH);
    if (!nodes) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "spm_encode_chunk: nodes alloc OOM");
    }

    size_t n_syms = 0u;
    size_t pos = 0u;
    while (pos < len) {
        uint32_t cp = 0u;
        uint32_t nbytes = hbi_utf8_decode(chunk + pos, len - pos, &cp);
        if (nbytes == 0u) {
            nbytes = 1u;
        }
        char sym[8];
        memcpy(sym, chunk + pos, nbytes);
        sym[nbytes] = '\0';

        nodes[n_syms].id = hbi_vocabulary_lookup(spec->vocab, sym);
        nodes[n_syms].prev = (int32_t)n_syms - 1;
        nodes[n_syms].next = -1;
        nodes[n_syms].ver = 0u;
        nodes[n_syms].raw_off = (uint32_t)pos;
        nodes[n_syms].raw_len = nbytes;
        nodes[n_syms].alive = true;
        if (n_syms > 0u) {
            nodes[n_syms - 1u].next = (int32_t)n_syms;
        }
        n_syms++;
        pos += nbytes;
    }

    hbi_status st = run_bpe_merges(spec, nodes, n_syms);
    if (st != HBI_OK) {
        hbi_free(a, nodes);
        return st;
    }

    int32_t cur = 0;
    while (cur >= 0) {
        if (nodes[cur].alive) {
            if (nodes[cur].id != HBI_TOKEN_INVALID_ID) {
                st = hbi_token_sequence_append(out_ids, nodes[cur].id);
                if (st != HBI_OK) {
                    hbi_free(a, nodes);
                    return st;
                }
            } else if (spec->byte_fallback) {
                for (uint32_t k = 0u; k < nodes[cur].raw_len; k++) {
                    char bt[8];
                    snprintf(bt, sizeof(bt), "<0x%02X>", chunk[nodes[cur].raw_off + k]);
                    hbi_token_id bid = hbi_vocabulary_lookup(spec->vocab, bt);
                    if (bid == HBI_TOKEN_INVALID_ID) {
                        bid = spec->unk_id;
                    }
                    if (bid != HBI_TOKEN_INVALID_ID) {
                        st = hbi_token_sequence_append(out_ids, bid);
                        if (st != HBI_OK) {
                            hbi_free(a, nodes);
                            return st;
                        }
                    }
                }
            } else if (spec->unk_id != HBI_TOKEN_INVALID_ID) {
                st = hbi_token_sequence_append(out_ids, spec->unk_id);
                if (st != HBI_OK) {
                    hbi_free(a, nodes);
                    return st;
                }
            }
        }
        cur = nodes[cur].next;
    }

    hbi_free(a, nodes);
    return HBI_OK;
}

/* ── Mode detection & Decode ─────────────────────────────────────────────── */

static bool step_has_kind(const hbi_hf_pipeline_step *step, hbi_hf_step_kind kind) {
    if (!step) {
        return false;
    }
    if (step->kind == kind) {
        return true;
    }
    if (step->kind == HBI_HF_STEP_SEQUENCE) {
        for (size_t i = 0; i < step->num_children; i++) {
            if (step_has_kind(&step->children[i], kind)) {
                return true;
            }
        }
    }
    return false;
}

bool hbi_hf_spec_is_spm(const hbi_hf_tokenizer_spec *spec) {
    if (!spec) {
        return false;
    }
    if (step_has_kind(&spec->pre_tokenizer, HBI_HF_STEP_BYTE_LEVEL) ||
        step_has_kind(&spec->decoder, HBI_HF_STEP_BYTE_LEVEL)) {
        return false;
    }
    if (spec->byte_fallback || step_has_kind(&spec->normalizer, HBI_HF_STEP_PREPEND) ||
        step_has_kind(&spec->normalizer, HBI_HF_STEP_REPLACE) ||
        step_has_kind(&spec->pre_tokenizer, HBI_HF_STEP_METASPACE) ||
        step_has_kind(&spec->decoder, HBI_HF_STEP_BYTE_FALLBACK) ||
        step_has_kind(&spec->decoder, HBI_HF_STEP_METASPACE) ||
        step_has_kind(&spec->decoder, HBI_HF_STEP_STRIP) ||
        step_has_kind(&spec->decoder, HBI_HF_STEP_REPLACE)) {
        return true;
    }
    return false;
}

static const hbi_hf_added_token *find_added_token(const hbi_hf_tokenizer_spec *spec,
                                                  hbi_token_id id) {
    for (size_t i = 0; i < spec->num_added_tokens; i++) {
        if (spec->added_tokens[i].id == id) {
            return &spec->added_tokens[i];
        }
    }
    return NULL;
}

static void emit_raw_bytes(const char *src, size_t n, char *out_text, size_t out_capacity,
                           size_t *pos) {
    for (size_t i = 0; i < n; i++) {
        if (*pos + 1u < out_capacity) {
            out_text[(*pos)++] = src[i];
        }
    }
}

typedef struct spm_dyn_buf {
    hbi_allocator *a;
    char *data;
    size_t len;
    size_t cap;
    bool heap_owned;
    char stack_buf[1024];
} spm_dyn_buf;

static void spm_buf_init(spm_dyn_buf *b, hbi_allocator *a) {
    b->a = a;
    b->data = b->stack_buf;
    b->len = 0u;
    b->cap = sizeof(b->stack_buf);
    b->heap_owned = false;
}

static void spm_buf_free(spm_dyn_buf *b) {
    if (b->heap_owned && b->data) {
        hbi_free(b->a, b->data);
    }
    b->data = NULL;
    b->len = 0u;
    b->cap = 0u;
    b->heap_owned = false;
}

static hbi_status spm_buf_reserve(spm_dyn_buf *b, size_t extra) {
    if (b->len + extra <= b->cap) {
        return HBI_OK;
    }
    size_t new_cap = b->cap * 2u;
    while (new_cap < b->len + extra) {
        if (new_cap > SIZE_MAX / 2u) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "bpe_decode: buffer overflow");
        }
        new_cap *= 2u;
    }
    char *nb = (char *)hbi_alloc(b->a, new_cap, 0, HBI_MEM_SCRATCH);
    if (!nb) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "bpe_decode: OOM");
    }
    if (b->len > 0u) {
        memcpy(nb, b->data, b->len);
    }
    if (b->heap_owned) {
        hbi_free(b->a, b->data);
    }
    b->data = nb;
    b->cap = new_cap;
    b->heap_owned = true;
    return HBI_OK;
}

static hbi_status spm_buf_append(spm_dyn_buf *b, const char *src, size_t n) {
    if (n == 0u) {
        return HBI_OK;
    }
    hbi_status st = spm_buf_reserve(b, n);
    if (st != HBI_OK) {
        return st;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return HBI_OK;
}

static hbi_status spm_buf_replace_all(spm_dyn_buf *b, const char *pat, size_t pat_len,
                                      const char *rep, size_t rep_len) {
    if (pat_len == 0u || b->len < pat_len) {
        return HBI_OK;
    }
    /* Fast scan: avoid work if pattern does not occur. */
    size_t i = 0u;
    bool found = false;
    while (i + pat_len <= b->len) {
        if (memcmp(b->data + i, pat, pat_len) == 0) {
            found = true;
            break;
        }
        i++;
    }
    if (!found) {
        return HBI_OK;
    }

    spm_dyn_buf tmp;
    spm_buf_init(&tmp, b->a);
    i = 0u;
    while (i < b->len) {
        if (i + pat_len <= b->len && memcmp(b->data + i, pat, pat_len) == 0) {
            hbi_status st = spm_buf_append(&tmp, rep, rep_len);
            if (st != HBI_OK) {
                spm_buf_free(&tmp);
                return st;
            }
            i += pat_len;
        } else {
            hbi_status st = spm_buf_append(&tmp, b->data + i, 1u);
            if (st != HBI_OK) {
                spm_buf_free(&tmp);
                return st;
            }
            i++;
        }
    }
    b->len = 0u;
    hbi_status st = spm_buf_append(b, tmp.data, tmp.len);
    spm_buf_free(&tmp);
    return st;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

static bool parse_byte_fallback_token(const char *piece, size_t plen, uint8_t *out_byte) {
    if (plen != 6u || piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' || piece[5] != '>') {
        return false;
    }
    int hi = hex_nibble(piece[3]);
    int lo = hex_nibble(piece[4]);
    if (hi < 0 || lo < 0) {
        return false;
    }
    *out_byte = (uint8_t)((hi << 4) | lo);
    return true;
}

static hbi_status apply_decoder_piece_replaces(const hbi_hf_pipeline_step *step, spm_dyn_buf *b) {
    if (!step) {
        return HBI_OK;
    }
    if (step->kind == HBI_HF_STEP_SEQUENCE) {
        for (size_t i = 0; i < step->num_children; i++) {
            hbi_status st = apply_decoder_piece_replaces(&step->children[i], b);
            if (st != HBI_OK) {
                return st;
            }
        }
        return HBI_OK;
    }
    if (step->kind == HBI_HF_STEP_REPLACE && step->replace_pattern && !step->replace_is_regex) {
        const char *rep = step->replace_content ? step->replace_content : "";
        return spm_buf_replace_all(b, step->replace_pattern, strlen(step->replace_pattern), rep,
                                   strlen(rep));
    }
    if (step->kind == HBI_HF_STEP_METASPACE) {
        const char *pat = step->replacement ? step->replacement : "\xE2\x96\x81";
        return spm_buf_replace_all(b, pat, strlen(pat), " ", 1u);
    }
    return HBI_OK;
}

static void apply_decoder_strip_steps(const hbi_hf_pipeline_step *step, const char *data,
                                      size_t *start_off, size_t *end_off) {
    if (!step) {
        return;
    }
    if (step->kind == HBI_HF_STEP_SEQUENCE) {
        for (size_t i = 0; i < step->num_children; i++) {
            apply_decoder_strip_steps(&step->children[i], data, start_off, end_off);
        }
        return;
    }
    if (step->kind == HBI_HF_STEP_STRIP) {
        const char *pat = step->strip_content ? step->strip_content : " ";
        size_t plen = strlen(pat);
        if (plen == 0u) {
            return;
        }
        for (uint32_t k = 0; k < step->strip_start; k++) {
            if (*end_off - *start_off >= plen && memcmp(data + *start_off, pat, plen) == 0) {
                *start_off += plen;
            } else {
                break;
            }
        }
        for (uint32_t k = 0; k < step->strip_stop; k++) {
            if (*end_off - *start_off >= plen && memcmp(data + *end_off - plen, pat, plen) == 0) {
                *end_off -= plen;
            } else {
                break;
            }
        }
    } else if (step->kind == HBI_HF_STEP_METASPACE) {
        if (step->prepend_scheme != HBI_HF_PREPEND_NEVER) {
            if (*end_off - *start_off >= 1u && data[*start_off] == ' ') {
                *start_off += 1u;
            }
        }
    }
}

static hbi_status spm_decode_tokens(const hbi_hf_tokenizer_spec *spec, const hbi_token_id *tokens,
                                    uint32_t token_count, bool skip_special, char *out_text,
                                    size_t out_capacity, size_t *out_len) {
    spm_dyn_buf full;
    spm_buf_init(&full, spec->allocator);
    spm_dyn_buf piece_buf;
    spm_buf_init(&piece_buf, spec->allocator);

    bool has_byte_fallback =
        spec->byte_fallback || step_has_kind(&spec->decoder, HBI_HF_STEP_BYTE_FALLBACK);
    bool has_explicit_rep = step_has_kind(&spec->decoder, HBI_HF_STEP_REPLACE) ||
                            step_has_kind(&spec->decoder, HBI_HF_STEP_METASPACE);

    hbi_status st = HBI_OK;
    for (uint32_t i = 0; i < token_count; i++) {
        hbi_token_id tid = tokens[i];
        if (skip_special && hbi_vocabulary_is_special(spec->vocab, tid)) {
            continue;
        }
        const hbi_hf_added_token *at = find_added_token(spec, tid);
        if (at) {
            if (!(skip_special && at->special)) {
                st = spm_buf_append(&full, at->content, at->content_len);
                if (st != HBI_OK) {
                    goto cleanup;
                }
            }
            continue;
        }

        const char *piece = hbi_vocabulary_text(spec->vocab, tid);
        if (!piece) {
            continue;
        }
        size_t plen = strlen(piece);
        uint8_t raw_byte = 0u;
        if (has_byte_fallback && parse_byte_fallback_token(piece, plen, &raw_byte)) {
            char c = (char)raw_byte;
            st = spm_buf_append(&full, &c, 1u);
            if (st != HBI_OK) {
                goto cleanup;
            }
            continue;
        }

        piece_buf.len = 0u;
        st = spm_buf_append(&piece_buf, piece, plen);
        if (st != HBI_OK) {
            goto cleanup;
        }
        if (has_explicit_rep) {
            st = apply_decoder_piece_replaces(&spec->decoder, &piece_buf);
        } else {
            st = spm_buf_replace_all(&piece_buf, "\xE2\x96\x81", 3u, " ", 1u);
        }
        if (st != HBI_OK) {
            goto cleanup;
        }
        st = spm_buf_append(&full, piece_buf.data, piece_buf.len);
        if (st != HBI_OK) {
            goto cleanup;
        }
    }

    size_t start_off = 0u;
    size_t end_off = full.len;
    apply_decoder_strip_steps(&spec->decoder, full.data, &start_off, &end_off);

    size_t final_len = end_off - start_off;
    size_t copy_len = final_len < (out_capacity - 1u) ? final_len : (out_capacity - 1u);
    if (copy_len > 0u) {
        memcpy(out_text, full.data + start_off, copy_len);
    }
    out_text[copy_len] = '\0';
    *out_len = copy_len;

cleanup:
    spm_buf_free(&piece_buf);
    spm_buf_free(&full);
    return st;
}

hbi_status hbi_bpe_decode(const hbi_hf_tokenizer_spec *spec, const hbi_token_id *tokens,
                          uint32_t token_count, bool skip_special, char *out_text,
                          size_t out_capacity, size_t *out_len) {
    if (!spec || (!tokens && token_count > 0u) || !out_text || !out_len || out_capacity == 0u) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "bpe_decode: invalid arg");
    }

    if (hbi_hf_spec_is_spm(spec)) {
        return spm_decode_tokens(spec, tokens, token_count, skip_special, out_text, out_capacity,
                                 out_len);
    }

    size_t pos = 0u;
    for (uint32_t i = 0; i < token_count; i++) {
        hbi_token_id tid = tokens[i];
        if (skip_special && hbi_vocabulary_is_special(spec->vocab, tid)) {
            continue;
        }
        const hbi_hf_added_token *at = find_added_token(spec, tid);
        if (at) {
            if (!(skip_special && at->special)) {
                emit_raw_bytes(at->content, at->content_len, out_text, out_capacity, &pos);
            }
            continue;
        }

        const char *piece = hbi_vocabulary_text(spec->vocab, tid);
        if (!piece) {
            continue;
        }
        size_t plen = strlen(piece);
        size_t j = 0u;
        while (j < plen) {
            uint32_t cp = 0;
            uint32_t consumed = hbi_utf8_decode((const uint8_t *)piece + j, plen - j, &cp);
            if (consumed == 0u) {
                if (pos + 1u < out_capacity) {
                    out_text[pos++] = piece[j];
                }
                j++;
                continue;
            }
            if (cp < 324u && k_cp_to_byte[cp] >= 0) {
                if (pos + 1u < out_capacity) {
                    out_text[pos++] = (char)(uint8_t)k_cp_to_byte[cp];
                }
            } else {
                emit_raw_bytes(piece + j, consumed, out_text, out_capacity, &pos);
            }
            j += consumed;
        }
    }

    out_text[pos] = '\0';
    *out_len = pos;
    return HBI_OK;
}

/* ── Tokenizer vtable ("hf_bpe") ─────────────────────────────────────────── */

typedef struct hf_mgr_binding {
    hbi_hf_tokenizer_vtable handle;
    hbi_hf_bpe_cache *cache;
} hf_mgr_binding;

static const hbi_hf_tokenizer_spec *extract_spec(const hbi_tokenizer *self,
                                                 hbi_hf_bpe_cache **out_cache) {
    if (out_cache) {
        *out_cache = NULL;
    }
    if (!self) {
        return NULL;
    }
    const hbi_hf_tokenizer_vtable *hv = (const hbi_hf_tokenizer_vtable *)self;
    if (!hv->spec) {
        return NULL;
    }
    /* When created via hbi_tokenizer_hf_manager_create, vtable sits inside hf_mgr_binding
     * (whose handle != &hv->spec->bpe_handle). */
    if (out_cache && hv != &hv->spec->bpe_handle) {
        const hf_mgr_binding *binding = (const hf_mgr_binding *)hv;
        *out_cache = binding->cache;
    }
    return hv->spec;
}

static hbi_status hf_bpe_init(const hbi_tokenizer *self, const hbi_vocabulary *vocab,
                              hbi_allocator *allocator) {
    HB_UNUSED(self);
    HB_UNUSED(allocator);
    if (!vocab) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hf_bpe init: NULL vocab");
    }
    return HBI_OK;
}

static hbi_status hf_bpe_encode(const hbi_tokenizer *self, const hbi_vocabulary *vocab,
                                const char *text, size_t text_len, hbi_token_sequence *out_seq) {
    HB_UNUSED(vocab);
    if (!text || !out_seq) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hf_bpe encode: NULL text or sequence");
    }
    hbi_hf_bpe_cache *cache = NULL;
    const hbi_hf_tokenizer_spec *spec = extract_spec(self, &cache);
    if (!spec) {
        return HBI_ERR_SET(
            HBI_ERR_STATE, 0,
            "hf_bpe encode: missing spec (create via hbi_tokenizer_hf_manager_create)");
    }
    /* Full HF pipeline: added/special-token trie splitting -> pre-tokenizer -> BPE chunks. */
    return hbi_hf_encode_with_options(spec, text, text_len, cache, true, true, out_seq);
}

static hbi_status hf_bpe_decode(const hbi_tokenizer *self, const hbi_vocabulary *vocab,
                                const hbi_token_id *tokens, uint32_t token_count, char *out_text,
                                size_t out_capacity, size_t *out_len) {
    HB_UNUSED(vocab);
    const hbi_hf_tokenizer_spec *spec = extract_spec(self, NULL);
    if (!spec) {
        return HBI_ERR_SET(
            HBI_ERR_STATE, 0,
            "hf_bpe decode: missing spec (create via hbi_tokenizer_hf_manager_create)");
    }
    return hbi_bpe_decode(spec, tokens, token_count, false, out_text, out_capacity, out_len);
}

static hbi_status emit_stream_bytes(const char *src, size_t n, char *out_text, size_t out_capacity,
                                    size_t *out_pos) {
    if (*out_pos + n >= out_capacity) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0,
                           "hf_bpe decode_incremental: output buffer too small");
    }
    memcpy(out_text + *out_pos, src, n);
    *out_pos += n;
    return HBI_OK;
}

static bool decoder_has_leading_space_strip(const hbi_hf_pipeline_step *step) {
    if (!step) {
        return false;
    }
    if (step->kind == HBI_HF_STEP_STRIP && step->strip_start > 0u) {
        return true;
    }
    if (step->kind == HBI_HF_STEP_METASPACE && step->prepend_scheme != HBI_HF_PREPEND_NEVER) {
        return true;
    }
    if (step->kind == HBI_HF_STEP_SEQUENCE) {
        for (size_t i = 0; i < step->num_children; i++) {
            if (decoder_has_leading_space_strip(&step->children[i])) {
                return true;
            }
        }
    }
    return false;
}

static hbi_status append_bytelevel_piece(const char *piece, size_t plen, spm_dyn_buf *out) {
    size_t j = 0u;
    while (j < plen) {
        uint32_t cp = 0u;
        uint32_t consumed = hbi_utf8_decode((const uint8_t *)piece + j, plen - j, &cp);
        if (consumed == 0u) {
            hbi_status st = spm_buf_append(out, piece + j, 1u);
            if (st != HBI_OK) {
                return st;
            }
            j++;
            continue;
        }
        if (cp < 324u && k_cp_to_byte[cp] >= 0) {
            char b = (char)(uint8_t)k_cp_to_byte[cp];
            hbi_status st = spm_buf_append(out, &b, 1u);
            if (st != HBI_OK) {
                return st;
            }
        } else {
            hbi_status st = spm_buf_append(out, piece + j, consumed);
            if (st != HBI_OK) {
                return st;
            }
        }
        j += consumed;
    }
    return HBI_OK;
}

static hbi_status hf_bpe_decode_incremental(const hbi_tokenizer *self, const hbi_vocabulary *vocab,
                                            hbi_token_id token, hbi_decode_state *state,
                                            char *out_text, size_t out_capacity, size_t *out_len) {
    HB_UNUSED(vocab);
    if (!self || !state || !out_text || !out_len || out_capacity == 0u) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hf_bpe decode_incremental: invalid arg");
    }
    out_text[0] = '\0';
    *out_len = 0u;

    const hbi_hf_tokenizer_spec *spec = extract_spec(self, NULL);
    if (!spec) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "hf_bpe decode_incremental: missing spec");
    }

    size_t out_pos = 0u;

    /* Flush sentinel: replace any buffered partial UTF-8 bytes with U+FFFD. */
    if (token == HBI_TOKEN_INVALID_ID) {
        if (state->pending_len > 0u) {
            hbi_status st = emit_stream_bytes("\xEF\xBF\xBD", 3u, out_text, out_capacity, &out_pos);
            if (st != HBI_OK) {
                return st;
            }
            state->pending_len = 0u;
        }
        out_text[out_pos] = '\0';
        *out_len = out_pos;
        return HBI_OK;
    }

    if (hbi_vocabulary_is_special(spec->vocab, token)) {
        return HBI_OK;
    }
    const hbi_hf_added_token *at = find_added_token(spec, token);
    if (at && at->special) {
        return HBI_OK;
    }

    spm_dyn_buf work;
    spm_buf_init(&work, spec->allocator);
    hbi_status st = HBI_OK;

    if (state->pending_len > 0u) {
        st = spm_buf_append(&work, (const char *)state->pending, state->pending_len);
        state->pending_len = 0u;
        if (st != HBI_OK) {
            goto cleanup;
        }
    }

    size_t prefix_len = work.len;
    bool spm = hbi_hf_spec_is_spm(spec);

    if (at) {
        st = spm_buf_append(&work, at->content, at->content_len);
    } else {
        const char *piece = hbi_vocabulary_text(spec->vocab, token);
        if (piece) {
            size_t plen = strlen(piece);
            if (!spm) {
                st = append_bytelevel_piece(piece, plen, &work);
            } else {
                bool has_byte_fallback =
                    spec->byte_fallback || step_has_kind(&spec->decoder, HBI_HF_STEP_BYTE_FALLBACK);
                uint8_t raw_byte = 0u;
                if (has_byte_fallback && parse_byte_fallback_token(piece, plen, &raw_byte)) {
                    char c = (char)raw_byte;
                    st = spm_buf_append(&work, &c, 1u);
                } else {
                    spm_dyn_buf pbuf;
                    spm_buf_init(&pbuf, spec->allocator);
                    st = spm_buf_append(&pbuf, piece, plen);
                    if (st == HBI_OK) {
                        bool has_explicit_rep =
                            step_has_kind(&spec->decoder, HBI_HF_STEP_REPLACE) ||
                            step_has_kind(&spec->decoder, HBI_HF_STEP_METASPACE);
                        if (has_explicit_rep) {
                            st = apply_decoder_piece_replaces(&spec->decoder, &pbuf);
                        } else {
                            st = spm_buf_replace_all(&pbuf, "\xE2\x96\x81", 3u, " ", 1u);
                        }
                    }
                    if (st == HBI_OK) {
                        st = spm_buf_append(&work, pbuf.data, pbuf.len);
                    }
                    spm_buf_free(&pbuf);
                }
            }
        }
    }
    if (st != HBI_OK) {
        goto cleanup;
    }

    size_t start_off = 0u;
    if (spm && !state->stream_started && work.len > prefix_len) {
        state->stream_started = true;
        if (prefix_len == 0u && work.data[0] == ' ' &&
            decoder_has_leading_space_strip(&spec->decoder)) {
            start_off = 1u;
        }
    } else if (!state->stream_started && work.len > prefix_len) {
        state->stream_started = true;
    }

    size_t i = start_off;
    while (i < work.len) {
        uint8_t b0 = (uint8_t)work.data[i];
        size_t rem = work.len - i;
        uint32_t need = 0u;
        if (b0 < 0x80u) {
            need = 1u;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            need = 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            need = 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            need = 4u;
        } else {
            st = emit_stream_bytes("\xEF\xBF\xBD", 3u, out_text, out_capacity, &out_pos);
            if (st != HBI_OK) {
                goto cleanup;
            }
            i += 1u;
            continue;
        }

        bool valid_prefix = true;
        uint32_t check_n = (uint32_t)(rem < need ? rem : need);
        for (uint32_t k = 1u; k < check_n; k++) {
            uint8_t bk = (uint8_t)work.data[i + k];
            if ((bk & 0xC0u) != 0x80u) {
                valid_prefix = false;
                break;
            }
            if (k == 1u) {
                if ((b0 == 0xE0u && bk < 0xA0u) || (b0 == 0xEDu && bk > 0x9Fu) ||
                    (b0 == 0xF0u && bk < 0x90u) || (b0 == 0xF4u && bk > 0x8Fu)) {
                    valid_prefix = false;
                    break;
                }
            }
        }
        if (!valid_prefix) {
            st = emit_stream_bytes("\xEF\xBF\xBD", 3u, out_text, out_capacity, &out_pos);
            if (st != HBI_OK) {
                goto cleanup;
            }
            i += 1u;
            continue;
        }

        if (rem < need) {
            memcpy(state->pending, work.data + i, rem);
            state->pending_len = (uint32_t)rem;
            break;
        }

        uint32_t cp = 0u;
        uint32_t decoded = hbi_utf8_decode((const uint8_t *)work.data + i, rem, &cp);
        if (decoded != need) {
            st = emit_stream_bytes("\xEF\xBF\xBD", 3u, out_text, out_capacity, &out_pos);
            if (st != HBI_OK) {
                goto cleanup;
            }
            i += 1u;
        } else {
            st = emit_stream_bytes(work.data + i, need, out_text, out_capacity, &out_pos);
            if (st != HBI_OK) {
                goto cleanup;
            }
            i += need;
        }
    }

    out_text[out_pos] = '\0';
    *out_len = out_pos;

cleanup:
    spm_buf_free(&work);
    return st;
}

hbi_status hbi_hf_vtable_encode_with_options(const hbi_tokenizer *self, const char *text,
                                             size_t text_len, bool add_special_tokens,
                                             bool parse_special, hbi_token_sequence *out_seq) {
    if (!self || (!text && text_len > 0u) || !out_seq) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hf_vtable_encode_with_options: invalid arg");
    }
    hbi_hf_bpe_cache *cache = NULL;
    const hbi_hf_tokenizer_spec *spec = extract_spec(self, &cache);
    if (!spec) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "hf_vtable_encode_with_options: missing spec");
    }
    return hbi_hf_encode_with_options(spec, text, text_len, cache, add_special_tokens,
                                      parse_special, out_seq);
}

hbi_status hbi_hf_vtable_decode_with_options(const hbi_tokenizer *self, const hbi_token_id *tokens,
                                             uint32_t token_count, bool skip_special_tokens,
                                             char *out_text, size_t out_capacity, size_t *out_len) {
    if (!self || (!tokens && token_count > 0u) || !out_text || !out_len || out_capacity == 0u) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hf_vtable_decode_with_options: invalid arg");
    }
    const hbi_hf_tokenizer_spec *spec = extract_spec(self, NULL);
    if (!spec) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "hf_vtable_decode_with_options: missing spec");
    }
    return hbi_bpe_decode(spec, tokens, token_count, skip_special_tokens, out_text, out_capacity,
                          out_len);
}

static void hf_bpe_shutdown(const hbi_tokenizer *self) {
    HB_UNUSED(self);
}

static const hbi_tokenizer k_hf_bpe_tokenizer = {
    .name = "hf_bpe",
    .init = hf_bpe_init,
    .encode = hf_bpe_encode,
    .decode = hf_bpe_decode,
    .encode_incremental = NULL,
    .decode_incremental = hf_bpe_decode_incremental,
    .free_context = NULL,
    .shutdown = hf_bpe_shutdown,
};

hbi_status hbi_hf_bpe_init_handle(hbi_hf_tokenizer_spec *spec) {
    if (!spec) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hf_bpe_init_handle: NULL spec");
    }
    spec->bpe_handle.vtable = k_hf_bpe_tokenizer;
    spec->bpe_handle.spec = spec;
    return HBI_OK;
}

hbi_status hbi_tokenizer_hf_bpe_register(void) {
    return hbi_tokenizer_register(&k_hf_bpe_tokenizer);
}

const hbi_tokenizer *hbi_tokenizer_hf_bpe_get(void) {
    return &k_hf_bpe_tokenizer;
}

static void destroy_mgr_binding(void *p) {
    hf_mgr_binding *b = (hf_mgr_binding *)p;
    if (!b) {
        return;
    }
    hbi_allocator *a = b->handle.spec ? b->handle.spec->allocator : NULL;
    if (b->cache) {
        hbi_bpe_cache_destroy(b->cache);
    }
    if (a) {
        hbi_free(a, b);
    }
}

hbi_status hbi_tokenizer_hf_manager_create(const hbi_hf_tokenizer_spec *spec,
                                           hbi_allocator *allocator,
                                           hbi_tokenizer_manager **out_mgr) {
    if (!spec || !allocator || !out_mgr) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hf_manager_create: NULL arg");
    }
    hf_mgr_binding *binding =
        (hf_mgr_binding *)hbi_alloc(allocator, sizeof(hf_mgr_binding), 8, HBI_MEM_GENERAL);
    if (!binding) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "hf_manager_create: binding OOM");
    }
    binding->handle.vtable = k_hf_bpe_tokenizer;
    binding->handle.spec = spec;
    binding->cache = NULL;
    hbi_status st = hbi_bpe_cache_create(allocator, &binding->cache);
    if (st != HBI_OK) {
        hbi_free(allocator, binding);
        return st;
    }

    hbi_tokenizer_manager *mgr = NULL;
    st = hbi_tokenizer_manager_create(&mgr, &binding->handle.vtable, spec->vocab, allocator);
    if (st != HBI_OK) {
        hbi_bpe_cache_destroy(binding->cache);
        hbi_free(allocator, binding);
        return st;
    }
    mgr->private_cache = binding;
    mgr->private_cache_destroy = destroy_mgr_binding;
    *out_mgr = mgr;
    return HBI_OK;
}

const hbi_hf_tokenizer_spec *hbi_tokenizer_hf_from_manager(const hbi_tokenizer_manager *mgr) {
    if (!mgr) {
        return NULL;
    }
    const hbi_tokenizer *tok = hbi_tokenizer_manager_tokenizer(mgr);
    if (!tok || tok == &k_hf_bpe_tokenizer || !tok->name || strcmp(tok->name, "hf_bpe") != 0) {
        return NULL;
    }
    return ((const hbi_hf_tokenizer_vtable *)tok)->spec;
}
