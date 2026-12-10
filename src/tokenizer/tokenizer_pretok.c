/* tokenizer_pretok.c — Regex-free HF pre-tokenizers & added-token splitting (PROMT 17). */
#include "tokenizer/tokenizer_hf.h"
#include "tokenizer/unicode_tables.h"

#include <ctype.h>
#include <string.h>

typedef struct decoded_cp {
    uint32_t cp;
    uint32_t bytes;
    bool valid;
} decoded_cp;

static decoded_cp next_cp(const char *s, size_t len, size_t pos) {
    if (pos >= len) {
        return (decoded_cp){0u, 0u, false};
    }
    uint32_t cp = 0;
    uint32_t n = hbi_utf8_decode((const uint8_t *)s + pos, len - pos, &cp);
    if (n == 0u) {
        return (decoded_cp){(uint32_t)(uint8_t)s[pos], 1u, false};
    }
    return (decoded_cp){cp, n, true};
}

static decoded_cp prev_cp(const char *s, size_t start_bound, size_t end_pos) {
    if (end_pos <= start_bound) {
        return (decoded_cp){0u, 0u, false};
    }
    size_t p = end_pos - 1u;
    size_t back = 0u;
    while (p > start_bound && back < 3u && (((uint8_t)s[p] & 0xC0u) == 0x80u)) {
        p--;
        back++;
    }
    uint32_t cp = 0;
    uint32_t n = hbi_utf8_decode((const uint8_t *)s + p, end_pos - p, &cp);
    if (n != (uint32_t)(end_pos - p)) {
        return (decoded_cp){(uint32_t)(uint8_t)s[end_pos - 1u], 1u, false};
    }
    return (decoded_cp){cp, n, true};
}

static inline bool cp_is_letter(decoded_cp d) {
    return d.valid && hbi_unicode_is_letter(d.cp);
}

static inline bool cp_is_number(decoded_cp d) {
    return d.valid && hbi_unicode_is_number(d.cp);
}

static inline bool cp_is_space(decoded_cp d) {
    return d.valid && hbi_unicode_is_space(d.cp);
}

static inline bool cp_is_punct_other(decoded_cp d) {
    return !cp_is_space(d) && !cp_is_letter(d) && !cp_is_number(d);
}

static bool is_word_cp(decoded_cp d) {
    if (!d.valid) {
        return false;
    }
    return hbi_unicode_is_letter(d.cp) || hbi_unicode_is_number(d.cp) || d.cp == '_';
}

/* ── Regex-free hand-written scanners ────────────────────────────────────── */

static size_t match_contraction(const char *s, size_t len, size_t pos, bool case_insensitive) {
    if (pos + 2u > len || s[pos] != '\'') {
        return 0u;
    }
    char c1 = s[pos + 1u];
    char l1 = case_insensitive ? (char)tolower((unsigned char)c1) : c1;
    if (l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd') {
        return 2u;
    }
    if (pos + 3u <= len) {
        char c2 = s[pos + 2u];
        char l2 = case_insensitive ? (char)tolower((unsigned char)c2) : c2;
        if ((l1 == 'r' && l2 == 'e') || (l1 == 'v' && l2 == 'e') || (l1 == 'l' && l2 == 'l')) {
            return 3u;
        }
    }
    return 0u;
}

/* Pattern: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+ */
static size_t scan_gpt2_next(const char *s, size_t len, size_t pos) {
    size_t c = match_contraction(s, len, pos, false);
    if (c > 0u) {
        return c;
    }

    size_t after_opt_sp = (s[pos] == ' ' && pos + 1u < len) ? pos + 1u : pos;
    decoded_cp d = next_cp(s, len, after_opt_sp);

    /*  ?\p{L}+ */
    if (cp_is_letter(d)) {
        size_t p = after_opt_sp + d.bytes;
        while (p < len) {
            decoded_cp nx = next_cp(s, len, p);
            if (!cp_is_letter(nx)) {
                break;
            }
            p += nx.bytes;
        }
        return p - pos;
    }

    /*  ?\p{N}+ */
    if (cp_is_number(d)) {
        size_t p = after_opt_sp + d.bytes;
        while (p < len) {
            decoded_cp nx = next_cp(s, len, p);
            if (!cp_is_number(nx)) {
                break;
            }
            p += nx.bytes;
        }
        return p - pos;
    }

    /*  ?[^\s\p{L}\p{N}]+ */
    if (cp_is_punct_other(d)) {
        size_t p = after_opt_sp + d.bytes;
        while (p < len) {
            decoded_cp nx = next_cp(s, len, p);
            if (!cp_is_punct_other(nx)) {
                break;
            }
            p += nx.bytes;
        }
        return p - pos;
    }

    /* \s+(?!\S) | \s+ */
    size_t p = pos;
    size_t prev_ws = pos;
    size_t ws_count = 0u;
    while (p < len) {
        decoded_cp nx = next_cp(s, len, p);
        if (!cp_is_space(nx)) {
            break;
        }
        prev_ws = p;
        p += nx.bytes;
        ws_count++;
    }
    if (ws_count > 0u) {
        if (p < len && ws_count >= 2u) {
            return prev_ws - pos;
        }
        return p - pos;
    }

    return next_cp(s, len, pos).bytes;
}

/* Shared Llama-3 (max_digits=3) and Qwen2 (max_digits=1) cl100k-style scanner.
 * Pattern:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,M}|
 *   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 */
static size_t scan_cl100k_next(const char *s, size_t len, size_t pos, uint32_t max_digits) {
    size_t c = match_contraction(s, len, pos, true);
    if (c > 0u) {
        return c;
    }

    decoded_cp d0 = next_cp(s, len, pos);

    /* [^\r\n\p{L}\p{N}]?\p{L}+ (prefer matching non-\r\n prefix when followed by \p{L}+). */
    if (d0.cp != '\r' && d0.cp != '\n' && !cp_is_letter(d0) && !cp_is_number(d0) &&
        pos + d0.bytes < len) {
        decoded_cp d1 = next_cp(s, len, pos + d0.bytes);
        if (cp_is_letter(d1)) {
            size_t p = pos + d0.bytes + d1.bytes;
            while (p < len) {
                decoded_cp nx = next_cp(s, len, p);
                if (!cp_is_letter(nx)) {
                    break;
                }
                p += nx.bytes;
            }
            return p - pos;
        }
    }
    if (cp_is_letter(d0)) {
        size_t p = pos + d0.bytes;
        while (p < len) {
            decoded_cp nx = next_cp(s, len, p);
            if (!cp_is_letter(nx)) {
                break;
            }
            p += nx.bytes;
        }
        return p - pos;
    }

    /* \p{N}{1,max_digits} */
    if (cp_is_number(d0)) {
        size_t p = pos + d0.bytes;
        uint32_t digits = 1u;
        while (p < len && digits < max_digits) {
            decoded_cp nx = next_cp(s, len, p);
            if (!cp_is_number(nx)) {
                break;
            }
            p += nx.bytes;
            digits++;
        }
        return p - pos;
    }

    /*  ?[^\s\p{L}\p{N}]+[\r\n]* */
    size_t after_opt_sp = (s[pos] == ' ' && pos + 1u < len) ? pos + 1u : pos;
    decoded_cp dp = next_cp(s, len, after_opt_sp);
    if (cp_is_punct_other(dp)) {
        size_t p = after_opt_sp + dp.bytes;
        while (p < len) {
            decoded_cp nx = next_cp(s, len, p);
            if (!cp_is_punct_other(nx)) {
                break;
            }
            p += nx.bytes;
        }
        while (p < len && (s[p] == '\r' || s[p] == '\n')) {
            p++;
        }
        return p - pos;
    }

    /* \s*[\r\n]+ | \s+(?!\S) | \s+ */
    size_t p = pos;
    size_t last_nl_end = pos;
    size_t prev_ws = pos;
    size_t ws_count = 0u;
    while (p < len) {
        decoded_cp nx = next_cp(s, len, p);
        if (!cp_is_space(nx)) {
            break;
        }
        prev_ws = p;
        p += nx.bytes;
        ws_count++;
        if (nx.cp == '\r' || nx.cp == '\n') {
            last_nl_end = p;
        }
    }
    if (last_nl_end > pos) {
        return last_nl_end - pos;
    }
    if (ws_count > 0u) {
        if (p < len && ws_count >= 2u) {
            return prev_ws - pos;
        }
        return p - pos;
    }

    return d0.bytes > 0u ? d0.bytes : 1u;
}

hbi_status hbi_pretok_split_pattern(hbi_hf_split_pattern_id pat_id, const char *raw_pat,
                                    const char *text, size_t len, hbi_pretok_chunk_fn cb,
                                    void *ud) {
    if ((!text && len > 0u) || !cb) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "pretok_split_pattern: NULL arg");
    }
    if (pat_id != HBI_HF_PAT_GPT2 && pat_id != HBI_HF_PAT_LLAMA3 && pat_id != HBI_HF_PAT_QWEN2) {
        return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0,
                            "tokenizer: unsupported Split regex pattern '%s'",
                            raw_pat ? raw_pat : "(null)");
    }

    size_t pos = 0u;
    while (pos < len) {
        size_t n = 0u;
        if (pat_id == HBI_HF_PAT_GPT2) {
            n = scan_gpt2_next(text, len, pos);
        } else {
            uint32_t max_d = (pat_id == HBI_HF_PAT_LLAMA3) ? 3u : 1u;
            n = scan_cl100k_next(text, len, pos, max_d);
        }
        if (n == 0u) {
            n = 1u;
        }
        hbi_status st = cb(text + pos, n, ud);
        if (st != HBI_OK) {
            return st;
        }
        pos += n;
    }
    return HBI_OK;
}

/* ── Added-token trie ────────────────────────────────────────────────────── */

typedef struct added_trie_node {
    int32_t first_child;
    int32_t next_sibling;
    int32_t tok_idx;
    uint8_t byte_ch;
} added_trie_node;

struct hbi_hf_added_trie {
    added_trie_node *nodes;
    size_t count;
    size_t capacity;
};

static hbi_status trie_add_node(hbi_allocator *a, hbi_hf_added_trie *t, uint8_t ch,
                                int32_t *out_idx) {
    if (t->count == t->capacity) {
        size_t ncap = t->capacity * 2u;
        added_trie_node *nn = (added_trie_node *)hbi_realloc(
            a, t->nodes, ncap * sizeof(added_trie_node), 8, HBI_MEM_GENERAL);
        if (!nn) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "added_trie: grow OOM");
        }
        t->nodes = nn;
        t->capacity = ncap;
    }
    int32_t idx = (int32_t)t->count++;
    t->nodes[idx].first_child = -1;
    t->nodes[idx].next_sibling = -1;
    t->nodes[idx].tok_idx = -1;
    t->nodes[idx].byte_ch = ch;
    *out_idx = idx;
    return HBI_OK;
}

hbi_status hbi_hf_added_trie_build(hbi_hf_tokenizer_spec *spec) {
    if (!spec) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "added_trie_build: NULL spec");
    }
    if (spec->num_added_tokens == 0u) {
        spec->added_trie = NULL;
        return HBI_OK;
    }

    hbi_allocator *a = spec->allocator;
    hbi_hf_added_trie *t =
        (hbi_hf_added_trie *)hbi_alloc(a, sizeof(hbi_hf_added_trie), 8, HBI_MEM_GENERAL);
    if (!t) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "added_trie: struct OOM");
    }
    size_t init_cap = spec->num_added_tokens * 8u + 16u;
    t->nodes =
        (added_trie_node *)hbi_alloc(a, init_cap * sizeof(added_trie_node), 8, HBI_MEM_GENERAL);
    if (!t->nodes) {
        hbi_free(a, t);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "added_trie: nodes OOM");
    }
    t->count = 1u;
    t->capacity = init_cap;
    t->nodes[0] = (added_trie_node){.first_child = -1, .next_sibling = -1, .tok_idx = -1};

    for (size_t i = 0; i < spec->num_added_tokens; i++) {
        const char *s = spec->added_tokens[i].content;
        size_t slen = spec->added_tokens[i].content_len;
        int32_t cur = 0;
        for (size_t j = 0; j < slen; j++) {
            uint8_t ch = (uint8_t)s[j];
            int32_t child = t->nodes[cur].first_child;
            while (child >= 0 && t->nodes[child].byte_ch != ch) {
                child = t->nodes[child].next_sibling;
            }
            if (child < 0) {
                hbi_status st = trie_add_node(a, t, ch, &child);
                if (st != HBI_OK) {
                    hbi_hf_added_trie_destroy(a, t);
                    return st;
                }
                t->nodes[child].next_sibling = t->nodes[cur].first_child;
                t->nodes[cur].first_child = child;
            }
            cur = child;
        }
        if (t->nodes[cur].tok_idx < 0) {
            t->nodes[cur].tok_idx = (int32_t)i;
        }
    }

    spec->added_trie = t;
    return HBI_OK;
}

void hbi_hf_added_trie_destroy(hbi_allocator *a, hbi_hf_added_trie *trie) {
    if (!trie) {
        return;
    }
    if (a) {
        hbi_free(a, trie->nodes);
        hbi_free(a, trie);
    }
}

/* ── Normalizer, Metaspace, & Pre-tokenizer segment encoding ─────────────── */

typedef struct pt_dyn_buf {
    hbi_allocator *a;
    char *data;
    size_t len;
    size_t cap;
    bool heap_owned;
    char stack_buf[1024];
} pt_dyn_buf;

static void pt_buf_init(pt_dyn_buf *b, hbi_allocator *a) {
    b->a = a;
    b->data = b->stack_buf;
    b->len = 0u;
    b->cap = sizeof(b->stack_buf);
    b->heap_owned = false;
}

static void pt_buf_free(pt_dyn_buf *b) {
    if (b->heap_owned && b->data) {
        hbi_free(b->a, b->data);
    }
    b->data = NULL;
    b->len = 0u;
    b->cap = 0u;
    b->heap_owned = false;
}

static hbi_status pt_buf_reserve(pt_dyn_buf *b, size_t extra) {
    if (b->len + extra <= b->cap) {
        return HBI_OK;
    }
    size_t new_cap = b->cap * 2u;
    while (new_cap < b->len + extra) {
        if (new_cap > SIZE_MAX / 2u) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "pretok: buffer overflow");
        }
        new_cap *= 2u;
    }
    char *nb = (char *)hbi_alloc(b->a, new_cap, 0, HBI_MEM_SCRATCH);
    if (!nb) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "pretok: OOM");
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

static hbi_status pt_buf_append(pt_dyn_buf *b, const char *src, size_t n) {
    if (n == 0u) {
        return HBI_OK;
    }
    hbi_status st = pt_buf_reserve(b, n);
    if (st != HBI_OK) {
        return st;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return HBI_OK;
}

static hbi_status pt_buf_replace_all(pt_dyn_buf *b, const char *pat, size_t pat_len,
                                     const char *rep, size_t rep_len) {
    if (pat_len == 0u || b->len < pat_len) {
        return HBI_OK;
    }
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

    pt_dyn_buf tmp;
    pt_buf_init(&tmp, b->a);
    i = 0u;
    while (i < b->len) {
        if (i + pat_len <= b->len && memcmp(b->data + i, pat, pat_len) == 0) {
            hbi_status st = pt_buf_append(&tmp, rep, rep_len);
            if (st != HBI_OK) {
                pt_buf_free(&tmp);
                return st;
            }
            i += pat_len;
        } else {
            hbi_status st = pt_buf_append(&tmp, b->data + i, 1u);
            if (st != HBI_OK) {
                pt_buf_free(&tmp);
                return st;
            }
            i++;
        }
    }
    b->len = 0u;
    hbi_status st = pt_buf_append(b, tmp.data, tmp.len);
    pt_buf_free(&tmp);
    return st;
}

static hbi_status nfd_push_cp(hbi_allocator *a, uint32_t **buf, size_t *len, size_t *cap,
                              uint32_t cp) {
    if (*len == *cap) {
        size_t ncap = (*cap) * 2u;
        uint32_t *nb =
            (uint32_t *)hbi_realloc(a, *buf, ncap * sizeof(uint32_t), 0, HBI_MEM_SCRATCH);
        if (!nb) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "nfc: OOM");
        }
        *buf = nb;
        *cap = ncap;
    }
    (*buf)[(*len)++] = cp;
    return HBI_OK;
}

static hbi_status nfd_append_cp(hbi_allocator *a, uint32_t **buf, size_t *len, size_t *cap,
                                uint32_t cp) {
    if (cp >= 0xAC00u && cp <= 0xD7A3u) {
        uint32_t s_idx = cp - 0xAC00u;
        uint32_t l = 0x1100u + s_idx / 588u;
        uint32_t v = 0x1161u + (s_idx % 588u) / 28u;
        uint32_t t = s_idx % 28u;
        hbi_status st = nfd_push_cp(a, buf, len, cap, l);
        if (st == HBI_OK) {
            st = nfd_push_cp(a, buf, len, cap, v);
        }
        if (st == HBI_OK && t > 0u) {
            st = nfd_push_cp(a, buf, len, cap, 0x11A7u + t);
        }
        return st;
    }
    if (cp <= 0x10FFFFu) {
        uint32_t d[2] = {0u, 0u};
        uint32_t cnt = hbi_unicode_canonical_decomp(cp, d);
        if (cnt > 0u) {
            hbi_status st = nfd_append_cp(a, buf, len, cap, d[0]);
            if (st == HBI_OK && cnt == 2u) {
                st = nfd_append_cp(a, buf, len, cap, d[1]);
            }
            return st;
        }
    }
    return nfd_push_cp(a, buf, len, cap, cp);
}

static hbi_status apply_nfc(pt_dyn_buf *b) {
    if (b->len == 0u) {
        return HBI_OK;
    }
    bool all_ascii = true;
    for (size_t i = 0u; i < b->len; i++) {
        if ((uint8_t)b->data[i] >= 0x80u) {
            all_ascii = false;
            break;
        }
    }
    if (all_ascii) {
        return HBI_OK;
    }

    hbi_allocator *a = b->a;
    size_t cap = b->len * 3u + 16u;
    size_t n = 0u;
    uint32_t *cps = (uint32_t *)hbi_alloc(a, cap * sizeof(uint32_t), 0, HBI_MEM_SCRATCH);
    if (!cps) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "nfc: buf OOM");
    }

    hbi_status st = HBI_OK;
    size_t pos = 0u;
    while (pos < b->len) {
        decoded_cp d = next_cp(b->data, b->len, pos);
        uint32_t val = d.valid ? d.cp : (0x80000000u | (uint32_t)(uint8_t)b->data[pos]);
        st = nfd_append_cp(a, &cps, &n, &cap, val);
        if (st != HBI_OK) {
            hbi_free(a, cps);
            return st;
        }
        pos += d.bytes > 0u ? d.bytes : 1u;
    }

    /* Canonical ordering of non-starter combining marks (stable insertion sort). */
    size_t i = 0u;
    while (i < n) {
        uint8_t c0 = (cps[i] <= 0x10FFFFu) ? hbi_unicode_ccc(cps[i]) : 0u;
        if (c0 == 0u) {
            i++;
            continue;
        }
        size_t j = i + 1u;
        while (j < n) {
            uint8_t cj = (cps[j] <= 0x10FFFFu) ? hbi_unicode_ccc(cps[j]) : 0u;
            if (cj == 0u) {
                break;
            }
            j++;
        }
        for (size_t k = i + 1u; k < j; k++) {
            uint32_t key = cps[k];
            uint8_t key_ccc = hbi_unicode_ccc(key);
            size_t m = k;
            while (m > i && hbi_unicode_ccc(cps[m - 1u]) > key_ccc) {
                cps[m] = cps[m - 1u];
                m--;
            }
            cps[m] = key;
        }
        i = j;
    }

    /* Canonical composition. */
    size_t out_n = 0u;
    size_t starter_idx = SIZE_MAX;
    uint8_t last_ccc = 0u;
    for (size_t k = 0u; k < n; k++) {
        uint32_t ch = cps[k];
        if (ch > 0x10FFFFu) {
            cps[out_n++] = ch;
            starter_idx = SIZE_MAX;
            last_ccc = 0u;
            continue;
        }
        uint8_t ch_ccc = hbi_unicode_ccc(ch);
        uint32_t composed = 0u;
        if (starter_idx != SIZE_MAX && (last_ccc == 0u || last_ccc < ch_ccc)) {
            uint32_t starter = cps[starter_idx];
            if (starter >= 0x1100u && starter <= 0x1112u && ch >= 0x1161u && ch <= 0x1175u) {
                composed = 0xAC00u + ((starter - 0x1100u) * 21u + (ch - 0x1161u)) * 28u;
            } else if (starter >= 0xAC00u && starter <= 0xD7A3u &&
                       ((starter - 0xAC00u) % 28u) == 0u && ch >= 0x11A8u && ch <= 0x11C2u) {
                composed = starter + (ch - 0x11A7u);
            } else {
                composed = hbi_unicode_canonical_comp(starter, ch);
            }
        }
        if (composed != 0u) {
            cps[starter_idx] = composed;
        } else {
            cps[out_n++] = ch;
            if (ch_ccc == 0u) {
                starter_idx = out_n - 1u;
                last_ccc = 0u;
            } else {
                last_ccc = ch_ccc;
            }
        }
    }

    b->len = 0u;
    for (size_t k = 0u; k < out_n; k++) {
        uint8_t utf8[4];
        uint32_t ulen = 0u;
        if (cps[k] > 0x10FFFFu) {
            utf8[0] = (uint8_t)(cps[k] & 0xFFu);
            ulen = 1u;
        } else {
            ulen = hbi_utf8_encode(cps[k], utf8);
        }
        st = pt_buf_append(b, (const char *)utf8, ulen);
        if (st != HBI_OK) {
            hbi_free(a, cps);
            return st;
        }
    }

    hbi_free(a, cps);
    return HBI_OK;
}

static hbi_status apply_normalizer_step(const hbi_hf_pipeline_step *step, pt_dyn_buf *b) {
    if (!step) {
        return HBI_OK;
    }
    switch (step->kind) {
    case HBI_HF_STEP_NONE:
        return HBI_OK;

    case HBI_HF_STEP_NFC:
        return apply_nfc(b);

    case HBI_HF_STEP_SEQUENCE:
        for (size_t i = 0; i < step->num_children; i++) {
            hbi_status st = apply_normalizer_step(&step->children[i], b);
            if (st != HBI_OK) {
                return st;
            }
        }
        return HBI_OK;

    case HBI_HF_STEP_PREPEND: {
        if (b->len == 0u || !step->prepend_str || step->prepend_str[0] == '\0') {
            return HBI_OK;
        }
        size_t plen = strlen(step->prepend_str);
        hbi_status st = pt_buf_reserve(b, plen);
        if (st != HBI_OK) {
            return st;
        }
        memmove(b->data + plen, b->data, b->len);
        memcpy(b->data, step->prepend_str, plen);
        b->len += plen;
        return HBI_OK;
    }

    case HBI_HF_STEP_REPLACE: {
        if (!step->replace_pattern) {
            return HBI_OK;
        }
        if (step->replace_is_regex) {
            return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "normalizer: regex Replace is unsupported");
        }
        const char *rep = step->replace_content ? step->replace_content : "";
        return pt_buf_replace_all(b, step->replace_pattern, strlen(step->replace_pattern), rep,
                                  strlen(rep));
    }

    default:
        return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "pretok: unsupported normalizer kind");
    }
}

typedef struct encode_chunk_ctx {
    const hbi_hf_tokenizer_spec *spec;
    hbi_hf_bpe_cache *cache;
    hbi_token_sequence *out_seq;
    bool spm_mode;
    bool first_segment;
} encode_chunk_ctx;

static hbi_status on_pretok_chunk(const char *chunk, size_t len, void *ud) {
    encode_chunk_ctx *ctx = (encode_chunk_ctx *)ud;
    if (ctx->spm_mode) {
        return hbi_spm_encode_chunk(ctx->spec, (const uint8_t *)chunk, len, ctx->out_seq);
    }
    return hbi_bpe_encode_chunk(ctx->spec, (const uint8_t *)chunk, len, ctx->cache, ctx->out_seq);
}

static hbi_status apply_metaspace_and_emit(const hbi_hf_tokenizer_spec *spec,
                                           const hbi_hf_pipeline_step *step, const char *text,
                                           size_t len, encode_chunk_ctx *ectx,
                                           hbi_pretok_chunk_fn next_cb, void *next_ud) {
    if (len == 0u) {
        return HBI_OK;
    }
    const char *rep =
        (step->replacement && step->replacement[0] != '\0') ? step->replacement : "\xE2\x96\x81";
    size_t rep_len = strlen(rep);

    pt_dyn_buf b;
    pt_buf_init(&b, spec->allocator);
    hbi_status st = pt_buf_append(&b, text, len);
    if (st == HBI_OK) {
        st = pt_buf_replace_all(&b, " ", 1u, rep, rep_len);
    }
    if (st == HBI_OK) {
        bool do_prepend = (step->prepend_scheme == HBI_HF_PREPEND_ALWAYS) ||
                          (step->prepend_scheme == HBI_HF_PREPEND_FIRST && ectx->first_segment);
        if (do_prepend && !(b.len >= rep_len && memcmp(b.data, rep, rep_len) == 0)) {
            st = pt_buf_reserve(&b, rep_len);
            if (st == HBI_OK) {
                memmove(b.data + rep_len, b.data, b.len);
                memcpy(b.data, rep, rep_len);
                b.len += rep_len;
            }
        }
    }

    if (st == HBI_OK) {
        if (!step->split_flag) {
            st = next_cb(b.data, b.len, next_ud);
        } else {
            size_t chunk_start = 0u;
            size_t i = 0u;
            while (i < b.len) {
                if (i > chunk_start && i + rep_len <= b.len &&
                    memcmp(b.data + i, rep, rep_len) == 0) {
                    st = next_cb(b.data + chunk_start, i - chunk_start, next_ud);
                    if (st != HBI_OK) {
                        break;
                    }
                    chunk_start = i;
                    i += rep_len;
                } else {
                    i++;
                }
            }
            if (st == HBI_OK && chunk_start < b.len) {
                st = next_cb(b.data + chunk_start, b.len - chunk_start, next_ud);
            }
        }
    }

    pt_buf_free(&b);
    return st;
}

static hbi_status apply_digits_emit(const hbi_hf_pipeline_step *step, const char *text, size_t len,
                                    hbi_pretok_chunk_fn next_cb, void *next_ud) {
    size_t pos = 0u;
    while (pos < len) {
        decoded_cp d = next_cp(text, len, pos);
        if (cp_is_number(d)) {
            if (step->individual_digits) {
                size_t clen = d.bytes > 0u ? d.bytes : 1u;
                hbi_status st = next_cb(text + pos, clen, next_ud);
                if (st != HBI_OK) {
                    return st;
                }
                pos += clen;
            } else {
                size_t start = pos;
                pos += d.bytes > 0u ? d.bytes : 1u;
                while (pos < len) {
                    decoded_cp nx = next_cp(text, len, pos);
                    if (!cp_is_number(nx)) {
                        break;
                    }
                    pos += nx.bytes > 0u ? nx.bytes : 1u;
                }
                hbi_status st = next_cb(text + start, pos - start, next_ud);
                if (st != HBI_OK) {
                    return st;
                }
            }
        } else {
            size_t start = pos;
            pos += d.bytes > 0u ? d.bytes : 1u;
            while (pos < len) {
                decoded_cp nx = next_cp(text, len, pos);
                if (cp_is_number(nx)) {
                    break;
                }
                pos += nx.bytes > 0u ? nx.bytes : 1u;
            }
            hbi_status st = next_cb(text + start, pos - start, next_ud);
            if (st != HBI_OK) {
                return st;
            }
        }
    }
    return HBI_OK;
}

static hbi_status run_pretok_step_emit(const hbi_hf_tokenizer_spec *spec,
                                       const hbi_hf_pipeline_step *step, const char *text,
                                       size_t len, encode_chunk_ctx *ectx,
                                       hbi_pretok_chunk_fn next_cb, void *next_ud);

typedef struct seq_chain_ctx {
    const hbi_hf_tokenizer_spec *spec;
    const hbi_hf_pipeline_step *steps;
    size_t count;
    size_t idx;
    encode_chunk_ctx *ectx;
    hbi_pretok_chunk_fn final_cb;
    void *final_ud;
} seq_chain_ctx;

static hbi_status on_seq_chain_chunk(const char *chunk, size_t len, void *ud) {
    seq_chain_ctx *sc = (seq_chain_ctx *)ud;
    if (sc->idx + 1u >= sc->count) {
        return sc->final_cb(chunk, len, sc->final_ud);
    }
    seq_chain_ctx next_sc = *sc;
    next_sc.idx = sc->idx + 1u;
    hbi_pretok_chunk_fn cb =
        (next_sc.idx + 1u >= next_sc.count) ? sc->final_cb : on_seq_chain_chunk;
    void *cb_ud = (next_sc.idx + 1u >= next_sc.count) ? sc->final_ud : (void *)&next_sc;
    return run_pretok_step_emit(sc->spec, &sc->steps[next_sc.idx], chunk, len, sc->ectx, cb, cb_ud);
}

static hbi_status run_pretok_step_emit(const hbi_hf_tokenizer_spec *spec,
                                       const hbi_hf_pipeline_step *step, const char *text,
                                       size_t len, encode_chunk_ctx *ectx,
                                       hbi_pretok_chunk_fn next_cb, void *next_ud) {
    if (len == 0u) {
        return HBI_OK;
    }
    switch (step->kind) {
    case HBI_HF_STEP_NONE:
        return next_cb(text, len, next_ud);

    case HBI_HF_STEP_METASPACE:
        return apply_metaspace_and_emit(spec, step, text, len, ectx, next_cb, next_ud);

    case HBI_HF_STEP_DIGITS:
        return apply_digits_emit(step, text, len, next_cb, next_ud);

    case HBI_HF_STEP_BYTE_LEVEL: {
        const char *in_ptr = text;
        size_t in_len = len;
        char *prefixed = NULL;
        if (step->add_prefix_space && text[0] != ' ') {
            prefixed = (char *)hbi_alloc(spec->allocator, len + 2u, 0, HBI_MEM_SCRATCH);
            if (!prefixed) {
                return HBI_ERR_SET(HBI_ERR_OOM, 0, "pretok: add_prefix_space OOM");
            }
            prefixed[0] = ' ';
            memcpy(prefixed + 1u, text, len);
            prefixed[len + 1u] = '\0';
            in_ptr = prefixed;
            in_len = len + 1u;
        }
        hbi_status st;
        if (step->use_regex) {
            st = hbi_pretok_split_pattern(HBI_HF_PAT_GPT2, NULL, in_ptr, in_len, next_cb, next_ud);
        } else {
            st = next_cb(in_ptr, in_len, next_ud);
        }
        if (prefixed) {
            hbi_free(spec->allocator, prefixed);
        }
        return st;
    }

    case HBI_HF_STEP_SPLIT:
        return hbi_pretok_split_pattern(step->pattern_id, step->pattern, text, len, next_cb,
                                        next_ud);

    case HBI_HF_STEP_SEQUENCE: {
        if (step->num_children == 0u) {
            return next_cb(text, len, next_ud);
        }
        if (step->num_children == 1u) {
            return run_pretok_step_emit(spec, &step->children[0], text, len, ectx, next_cb,
                                        next_ud);
        }
        seq_chain_ctx sc = {
            .spec = spec,
            .steps = step->children,
            .count = step->num_children,
            .idx = 0u,
            .ectx = ectx,
            .final_cb = next_cb,
            .final_ud = next_ud,
        };
        return run_pretok_step_emit(spec, &step->children[0], text, len, ectx, on_seq_chain_chunk,
                                    &sc);
    }

    default:
        return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "pretok: unsupported pre_tokenizer kind");
    }
}

static hbi_status encode_plain_segment(const hbi_hf_tokenizer_spec *spec, const char *text,
                                       size_t len, encode_chunk_ctx *ectx) {
    if (len == 0u) {
        return HBI_OK;
    }
    const char *norm_ptr = text;
    size_t norm_len = len;
    pt_dyn_buf nbuf;
    bool used_nbuf = false;

    if (spec->normalizer.kind != HBI_HF_STEP_NONE) {
        pt_buf_init(&nbuf, spec->allocator);
        used_nbuf = true;
        hbi_status st = pt_buf_append(&nbuf, text, len);
        if (st == HBI_OK) {
            st = apply_normalizer_step(&spec->normalizer, &nbuf);
        }
        if (st != HBI_OK) {
            pt_buf_free(&nbuf);
            return st;
        }
        norm_ptr = nbuf.data;
        norm_len = nbuf.len;
    }

    hbi_status st = run_pretok_step_emit(spec, &spec->pre_tokenizer, norm_ptr, norm_len, ectx,
                                         on_pretok_chunk, ectx);
    ectx->first_segment = false;
    if (used_nbuf) {
        pt_buf_free(&nbuf);
    }
    return st;
}

hbi_status hbi_hf_encode_with_options(const hbi_hf_tokenizer_spec *spec, const char *text,
                                      size_t len, hbi_hf_bpe_cache *cache, bool add_special_tokens,
                                      bool parse_special, hbi_token_sequence *out_seq) {
    if (!spec || (!text && len > 0u) || !out_seq) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hf_encode: NULL arg");
    }

    if (add_special_tokens && (spec->post_has_bos || spec->cfg_add_bos_token)) {
        hbi_token_id bos = spec->post_has_bos ? spec->post_bos_id : spec->cfg_bos_id;
        if (bos != HBI_TOKEN_INVALID_ID) {
            hbi_status st = hbi_token_sequence_append(out_seq, bos);
            if (st != HBI_OK) {
                return st;
            }
        }
    }

    encode_chunk_ctx ectx = {
        .spec = spec,
        .cache = cache,
        .out_seq = out_seq,
        .spm_mode = hbi_hf_spec_is_spm(spec),
        .first_segment = true,
    };
    const hbi_hf_added_trie *trie = spec->added_trie;
    size_t pos = 0u;
    size_t seg_start = 0u;

    while (pos < len) {
        int32_t best_idx = -1;
        size_t best_end = pos;

        if (trie) {
            int32_t cur = 0;
            for (size_t j = pos; j < len; j++) {
                uint8_t ch = (uint8_t)text[j];
                int32_t child = trie->nodes[cur].first_child;
                while (child >= 0 && trie->nodes[child].byte_ch != ch) {
                    child = trie->nodes[child].next_sibling;
                }
                if (child < 0) {
                    break;
                }
                cur = child;
                int32_t tidx = trie->nodes[cur].tok_idx;
                if (tidx >= 0) {
                    const hbi_hf_added_token *at = &spec->added_tokens[tidx];
                    if (at->special && !parse_special) {
                        continue;
                    }
                    if (at->single_word) {
                        if (pos > 0u && is_word_cp(prev_cp(text, 0u, pos))) {
                            continue;
                        }
                        if (j + 1u < len && is_word_cp(next_cp(text, len, j + 1u))) {
                            continue;
                        }
                    }
                    best_idx = tidx;
                    best_end = j + 1u;
                }
            }
        }

        if (best_idx >= 0) {
            const hbi_hf_added_token *at = &spec->added_tokens[best_idx];
            size_t seg_end = pos;
            if (at->lstrip) {
                while (seg_end > seg_start) {
                    decoded_cp pcp = prev_cp(text, seg_start, seg_end);
                    if (!cp_is_space(pcp)) {
                        break;
                    }
                    seg_end -= pcp.bytes;
                }
            }
            if (seg_end > seg_start) {
                hbi_status st =
                    encode_plain_segment(spec, text + seg_start, seg_end - seg_start, &ectx);
                if (st != HBI_OK) {
                    return st;
                }
            }

            hbi_status st = hbi_token_sequence_append(out_seq, at->id);
            if (st != HBI_OK) {
                return st;
            }

            pos = best_end;
            if (at->rstrip) {
                while (pos < len) {
                    decoded_cp ncp = next_cp(text, len, pos);
                    if (!cp_is_space(ncp)) {
                        break;
                    }
                    pos += ncp.bytes;
                }
            }
            seg_start = pos;
        } else {
            pos++;
        }
    }

    if (len > seg_start) {
        hbi_status st = encode_plain_segment(spec, text + seg_start, len - seg_start, &ectx);
        if (st != HBI_OK) {
            return st;
        }
    }

    if (add_special_tokens && (spec->post_has_eos || spec->cfg_add_eos_token)) {
        hbi_token_id eos = spec->post_has_eos ? spec->post_eos_id : spec->cfg_eos_id;
        if (eos != HBI_TOKEN_INVALID_ID) {
            hbi_status st = hbi_token_sequence_append(out_seq, eos);
            if (st != HBI_OK) {
                return st;
            }
        }
    }

    return HBI_OK;
}
