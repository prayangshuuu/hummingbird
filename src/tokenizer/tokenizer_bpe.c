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

#include <string.h>

/* ── GPT-2 bytes_to_unicode static tables ────────────────────────────────── */

static const uint16_t k_byte_to_cp[256] = {
    256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271,
    272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287,
    288,  33,  34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,
     48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,
     64,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,  79,
     80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,
     96,  97,  98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
    112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 289,
    290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305,
    306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321,
    322, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 323, 174, 175,
    176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
    192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207,
    208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223,
    224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239,
    240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255
};

static const int16_t k_cp_to_byte[324] = {
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  33,  34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,
     48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,
     64,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,  79,
     80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,
     96,  97,  98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
    112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,
     -1, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172,  -1, 174, 175,
    176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
    192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207,
    208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223,
    224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239,
    240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
      0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14,  15,
     16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,
     32, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141,
    142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157,
    158, 159, 160, 173
};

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
    uint32_t rank = 0;
    uint32_t merged_id = 0;
    if (!hbi_hf_merge_lookup(spec, nodes[left].id, nodes[right].id, &rank, &merged_id)) {
        return HBI_OK;
    }
    if (*heap_len == *heap_cap) {
        size_t ncap = (*heap_cap) * 2u;
        merge_cand *nh = (merge_cand *)hbi_realloc(
            spec->allocator, *heap, ncap * sizeof(merge_cand), 8, HBI_MEM_SCRATCH);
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
        nodes[i].alive = true;
    }

    if (len > 1u) {
        size_t heap_cap = len * 3u + 8u;
        size_t heap_len = 0u;
        merge_cand *heap =
            (merge_cand *)hbi_alloc(a, heap_cap * sizeof(merge_cand), 8, HBI_MEM_SCRATCH);
        if (!heap) {
            hbi_free(a, nodes);
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "bpe: heap alloc OOM");
        }

        hbi_status st = HBI_OK;
        for (size_t i = 0; i + 1u < len; i++) {
            st = push_pair_if_valid(spec, nodes, (int32_t)i, (int32_t)(i + 1u), &heap, &heap_len,
                                    &heap_cap);
            if (st != HBI_OK) {
                hbi_free(a, heap);
                hbi_free(a, nodes);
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
                st = push_pair_if_valid(spec, nodes, l, nodes[l].next, &heap, &heap_len,
                                        &heap_cap);
            }
            if (st != HBI_OK) {
                hbi_free(a, heap);
                hbi_free(a, nodes);
                return st;
            }
        }
        hbi_free(a, heap);
    }

    uint32_t emitted = 0u;
    hbi_token_id cached_ids[BPE_CACHE_MAX_IDS];
    int32_t cur = 0;
    while (cur >= 0) {
        if (nodes[cur].alive) {
            if (emitted < BPE_CACHE_MAX_IDS) {
                cached_ids[emitted] = nodes[cur].id;
            }
            hbi_status st = hbi_token_sequence_append(out_ids, nodes[cur].id);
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

/* ── Decode ──────────────────────────────────────────────────────────────── */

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

hbi_status hbi_bpe_decode(const hbi_hf_tokenizer_spec *spec, const hbi_token_id *tokens,
                          uint32_t token_count, bool skip_special, char *out_text,
                          size_t out_capacity, size_t *out_len) {
    if (!spec || (!tokens && token_count > 0u) || !out_text || !out_len || out_capacity == 0u) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "bpe_decode: invalid arg");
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
        return HBI_ERR_SET(HBI_ERR_STATE, 0,
                           "hf_bpe encode: missing spec (create via hbi_tokenizer_hf_manager_create)");
    }
    /* PROMT 16 baseline: single whole-input chunk; PROMT 17 plugs in pre-tokenizer + added split. */
    return hbi_bpe_encode_chunk(spec, (const uint8_t *)text, text_len, cache, out_seq);
}

static hbi_status hf_bpe_decode(const hbi_tokenizer *self, const hbi_vocabulary *vocab,
                                const hbi_token_id *tokens, uint32_t token_count, char *out_text,
                                size_t out_capacity, size_t *out_len) {
    HB_UNUSED(vocab);
    const hbi_hf_tokenizer_spec *spec = extract_spec(self, NULL);
    if (!spec) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0,
                           "hf_bpe decode: missing spec (create via hbi_tokenizer_hf_manager_create)");
    }
    return hbi_bpe_decode(spec, tokens, token_count, false, out_text, out_capacity, out_len);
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
    .decode_incremental = NULL,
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
