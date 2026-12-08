/* tokenizer.c — Tokenizer Framework implementation (RFC-013).
 *
 * UTF-8 utilities, token sequence, vocabulary (FNV-1a open-addressing hash
 * table), decode state, tokenizer registry, and tokenizer manager.
 */
#include "tokenizer/tokenizer_hf.h"
#include "tokenizer/tokenizer_internal.h"

#include <string.h>

/* ── UTF-8 utilities ──────────────────────────────────────────────────────── */

uint32_t hbi_utf8_seq_len(uint8_t b) {
    if ((b & 0x80u) == 0u) {
        return 1u; /* 0xxxxxxx */
    }
    if ((b & 0xE0u) == 0xC0u) {
        return 2u; /* 110xxxxx */
    }
    if ((b & 0xF0u) == 0xE0u) {
        return 3u; /* 1110xxxx */
    }
    if ((b & 0xF8u) == 0xF0u) {
        return 4u; /* 11110xxx */
    }
    return 0u; /* invalid leading byte */
}

uint32_t hbi_utf8_decode(const uint8_t *src, size_t src_len, uint32_t *out_cp) {
    if (!src || src_len == 0u || !out_cp) {
        if (out_cp) {
            *out_cp = 0xFFFDu;
        }
        return 0u;
    }
    uint32_t len = hbi_utf8_seq_len(src[0]);
    if (len == 0u || (size_t)len > src_len) {
        *out_cp = 0xFFFDu;
        return 0u;
    }
    uint32_t cp;
    switch (len) {
    case 1u:
        cp = src[0];
        break;
    case 2u:
        cp = (uint32_t)(src[0] & 0x1Fu) << 6u;
        cp |= (uint32_t)(src[1] & 0x3Fu);
        break;
    case 3u:
        cp = (uint32_t)(src[0] & 0x0Fu) << 12u;
        cp |= (uint32_t)(src[1] & 0x3Fu) << 6u;
        cp |= (uint32_t)(src[2] & 0x3Fu);
        break;
    case 4u:
        cp = (uint32_t)(src[0] & 0x07u) << 18u;
        cp |= (uint32_t)(src[1] & 0x3Fu) << 12u;
        cp |= (uint32_t)(src[2] & 0x3Fu) << 6u;
        cp |= (uint32_t)(src[3] & 0x3Fu);
        break;
    default:
        *out_cp = 0xFFFDu;
        return 0u;
    }
    /* Validate continuation bytes. */
    for (uint32_t i = 1u; i < len; i++) {
        if ((src[i] & 0xC0u) != 0x80u) {
            *out_cp = 0xFFFDu;
            return 0u;
        }
    }
    /* Reject overlong encodings and surrogates. */
    if (cp < 0x80u && len != 1u) {
        *out_cp = 0xFFFDu;
        return 0u;
    }
    if (cp >= 0xD800u && cp <= 0xDFFFu) {
        *out_cp = 0xFFFDu;
        return 0u;
    }
    if (cp > 0x10FFFFu) {
        *out_cp = 0xFFFDu;
        return 0u;
    }
    *out_cp = cp;
    return len;
}

uint32_t hbi_utf8_encode(uint32_t cp, uint8_t *dst) {
    if (!dst || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        return 0u;
    }
    if (cp < 0x80u) {
        dst[0] = (uint8_t)cp;
        return 1u;
    }
    if (cp < 0x800u) {
        dst[0] = (uint8_t)(0xC0u | (cp >> 6u));
        dst[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        dst[0] = (uint8_t)(0xE0u | (cp >> 12u));
        dst[1] = (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu));
        dst[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    dst[0] = (uint8_t)(0xF0u | (cp >> 18u));
    dst[1] = (uint8_t)(0x80u | ((cp >> 12u) & 0x3Fu));
    dst[2] = (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu));
    dst[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
    return 4u;
}

bool hbi_utf8_validate(const uint8_t *text, size_t len) {
    if (!text && len > 0u) {
        return false;
    }
    size_t i = 0u;
    while (i < len) {
        uint32_t cp;
        uint32_t consumed = hbi_utf8_decode(text + i, len - i, &cp);
        if (consumed == 0u) {
            return false;
        }
        i += (size_t)consumed;
    }
    return true;
}

/* ── Special token type strings ───────────────────────────────────────────── */

const char *hbi_special_token_type_str(hbi_special_token_type t) {
    switch (t) {
    case HBI_SPECIAL_UNKNOWN:
        return "unknown";
    case HBI_SPECIAL_PAD:
        return "pad";
    case HBI_SPECIAL_BOS:
        return "bos";
    case HBI_SPECIAL_EOS:
        return "eos";
    case HBI_SPECIAL_SEP:
        return "sep";
    case HBI_SPECIAL_CLS:
        return "cls";
    case HBI_SPECIAL_MASK:
        return "mask";
    default:
        return "invalid";
    }
}

/* ── Token sequence ───────────────────────────────────────────────────────── */

hbi_status hbi_token_sequence_create(hbi_token_sequence **out, hbi_allocator *allocator) {
    if (!out || !allocator) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL out or allocator");
    }
    hbi_token_sequence *seq =
        (hbi_token_sequence *)hbi_alloc(allocator, sizeof(hbi_token_sequence), 0, HBI_MEM_GENERAL);
    if (!seq) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "token sequence allocation failed");
    }
    seq->allocator = allocator;
    seq->count = 0u;
    seq->capacity = HBI_TOKEN_SEQ_INITIAL_CAP;
    seq->data = (hbi_token_id *)hbi_alloc(allocator, (size_t)seq->capacity * sizeof(hbi_token_id),
                                          0, HBI_MEM_GENERAL);
    if (!seq->data) {
        hbi_free(allocator, seq);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "token sequence data allocation failed");
    }
    *out = seq;
    return HBI_OK;
}

void hbi_token_sequence_destroy(hbi_token_sequence *seq) {
    if (!seq) {
        return;
    }
    hbi_allocator *a = seq->allocator;
    hbi_free(a, seq->data);
    hbi_free(a, seq);
}

static hbi_status token_sequence_grow(hbi_token_sequence *seq, uint32_t needed) {
    if (seq->count + needed <= seq->capacity) {
        return HBI_OK;
    }
    uint32_t new_cap = seq->capacity;
    while (new_cap < seq->count + needed) {
        new_cap *= 2u;
    }
    hbi_token_id *new_data = (hbi_token_id *)hbi_realloc(
        seq->allocator, seq->data, (size_t)new_cap * sizeof(hbi_token_id), 0, HBI_MEM_GENERAL);
    if (!new_data) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "token sequence grow failed");
    }
    seq->data = new_data;
    seq->capacity = new_cap;
    return HBI_OK;
}

hbi_status hbi_token_sequence_append(hbi_token_sequence *seq, hbi_token_id id) {
    if (!seq) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL sequence");
    }
    hbi_status st = token_sequence_grow(seq, 1u);
    if (st != HBI_OK) {
        return st;
    }
    seq->data[seq->count++] = id;
    return HBI_OK;
}

hbi_status hbi_token_sequence_append_many(hbi_token_sequence *seq, const hbi_token_id *ids,
                                          size_t count) {
    if (!seq || (!ids && count > 0u)) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL sequence or ids");
    }
    if (count == 0u) {
        return HBI_OK;
    }
    hbi_status st = token_sequence_grow(seq, (uint32_t)count);
    if (st != HBI_OK) {
        return st;
    }
    memcpy(seq->data + seq->count, ids, count * sizeof(hbi_token_id));
    seq->count += (uint32_t)count;
    return HBI_OK;
}

uint32_t hbi_token_sequence_count(const hbi_token_sequence *seq) {
    return seq ? seq->count : 0u;
}

hbi_token_id hbi_token_sequence_get(const hbi_token_sequence *seq, uint32_t index) {
    if (!seq || index >= seq->count) {
        return HBI_TOKEN_INVALID_ID;
    }
    return seq->data[index];
}

const hbi_token_id *hbi_token_sequence_data(const hbi_token_sequence *seq) {
    return seq ? seq->data : NULL;
}

void hbi_token_sequence_clear(hbi_token_sequence *seq) {
    if (seq) {
        seq->count = 0u;
    }
}

/* ── Vocabulary ───────────────────────────────────────────────────────────── */

#define VOCAB_CHUNK_BYTES (64u * 1024u)

/* FNV-1a hash for token text. */
static size_t vocab_hash_text(const char *text, size_t len, size_t capacity) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(uint8_t)text[i];
        h *= 0x100000001b3ULL;
    }
    return (size_t)(h & (uint64_t)(capacity - 1u));
}

/* SplitMix64 integer mix for token ID hash. */
static size_t vocab_hash_id(hbi_token_id id, size_t capacity) {
    uint64_t x = (uint64_t)id + 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    x ^= x >> 31u;
    return (size_t)(x & (uint64_t)(capacity - 1u));
}

static size_t vocab_next_pow2(size_t n) {
    size_t cap = 16u;
    while (cap < n) {
        cap *= 2u;
    }
    return cap;
}

static const char *vocab_intern_string(hbi_vocabulary *v, const char *text, size_t len) {
    size_t need = len + 1u;
    hbi_vocab_string_chunk *c = v->str_head;
    if (!c || need > c->cap - c->used) {
        size_t chunk_cap = need > VOCAB_CHUNK_BYTES ? need : VOCAB_CHUNK_BYTES;
        c = (hbi_vocab_string_chunk *)hbi_alloc(v->allocator,
                                                sizeof(hbi_vocab_string_chunk) + chunk_cap, 0,
                                                HBI_MEM_GENERAL);
        if (!c) {
            return NULL;
        }
        c->cap = chunk_cap;
        c->used = 0u;
        c->next = v->str_head;
        v->str_head = c;
    }
    char *dst = c->data + c->used;
    memcpy(dst, text, need);
    c->used += need;
    return dst;
}

hbi_status hbi_vocabulary_create(hbi_vocabulary **out, hbi_allocator *allocator,
                                 size_t initial_capacity) {
    if (!out || !allocator) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL out or allocator");
    }
    if (initial_capacity < 16u) {
        initial_capacity = 16u;
    }
    size_t entry_cap = initial_capacity;
    size_t hash_cap = vocab_next_pow2(initial_capacity * 2u);

    hbi_vocabulary *v =
        (hbi_vocabulary *)hbi_alloc(allocator, sizeof(hbi_vocabulary), 0, HBI_MEM_GENERAL);
    if (!v) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "vocabulary allocation failed");
    }
    memset(v, 0, sizeof(*v));
    v->allocator = allocator;

    v->entries = (hbi_vocab_entry *)hbi_alloc(allocator, entry_cap * sizeof(hbi_vocab_entry), 0,
                                              HBI_MEM_GENERAL);
    v->text_slots =
        (size_t *)hbi_alloc(allocator, hash_cap * sizeof(size_t), 0, HBI_MEM_GENERAL);
    v->id_slots = (size_t *)hbi_alloc(allocator, hash_cap * sizeof(size_t), 0, HBI_MEM_GENERAL);
    if (!v->entries || !v->text_slots || !v->id_slots) {
        hbi_vocabulary_destroy(v);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "vocabulary table allocation failed");
    }
    memset(v->text_slots, 0, hash_cap * sizeof(size_t));
    memset(v->id_slots, 0, hash_cap * sizeof(size_t));
    v->entry_capacity = entry_cap;
    v->table_capacity = hash_cap;
    v->count = 0u;
    for (int i = 0; i < HBI_SPECIAL_COUNT; i++) {
        v->special_ids[i] = HBI_TOKEN_INVALID_ID;
    }
    *out = v;
    return HBI_OK;
}

void hbi_vocabulary_destroy(hbi_vocabulary *vocab) {
    if (!vocab) {
        return;
    }
    hbi_allocator *a = vocab->allocator;
    hbi_vocab_string_chunk *c = vocab->str_head;
    while (c) {
        hbi_vocab_string_chunk *next = c->next;
        hbi_free(a, c);
        c = next;
    }
    hbi_free(a, vocab->entries);
    hbi_free(a, vocab->text_slots);
    hbi_free(a, vocab->id_slots);
    hbi_free(a, vocab);
}

static size_t vocab_find_by_text(const hbi_vocabulary *vocab, const char *text, size_t len) {
    size_t idx = vocab_hash_text(text, len, vocab->table_capacity);
    for (size_t i = 0u; i < vocab->table_capacity; i++) {
        size_t slot = (idx + i) & (vocab->table_capacity - 1u);
        size_t val = vocab->text_slots[slot];
        if (val == 0u) {
            return vocab->entry_capacity;
        }
        size_t eidx = val - 1u;
        if (vocab->entries[eidx].text_len == len &&
            memcmp(vocab->entries[eidx].text, text, len) == 0) {
            return eidx;
        }
    }
    return vocab->entry_capacity;
}

static size_t vocab_find_by_id(const hbi_vocabulary *vocab, hbi_token_id id) {
    size_t idx = vocab_hash_id(id, vocab->table_capacity);
    for (size_t i = 0u; i < vocab->table_capacity; i++) {
        size_t slot = (idx + i) & (vocab->table_capacity - 1u);
        size_t val = vocab->id_slots[slot];
        if (val == 0u) {
            return vocab->entry_capacity;
        }
        size_t eidx = val - 1u;
        if (vocab->entries[eidx].id == id) {
            return eidx;
        }
    }
    return vocab->entry_capacity;
}

static void insert_text_slot(size_t *slots, size_t cap, const hbi_vocab_entry *entries,
                             size_t eidx) {
    size_t idx = vocab_hash_text(entries[eidx].text, entries[eidx].text_len, cap);
    for (size_t i = 0u; i < cap; i++) {
        size_t slot = (idx + i) & (cap - 1u);
        if (slots[slot] == 0u) {
            slots[slot] = eidx + 1u;
            return;
        }
    }
}

static void insert_id_slot(size_t *slots, size_t cap, hbi_token_id id, size_t eidx) {
    size_t idx = vocab_hash_id(id, cap);
    for (size_t i = 0u; i < cap; i++) {
        size_t slot = (idx + i) & (cap - 1u);
        if (slots[slot] == 0u) {
            slots[slot] = eidx + 1u;
            return;
        }
    }
}

static hbi_status vocab_rehash(hbi_vocabulary *vocab, size_t new_cap) {
    size_t *new_text = (size_t *)hbi_alloc(vocab->allocator, new_cap * sizeof(size_t), 0,
                                           HBI_MEM_GENERAL);
    size_t *new_id =
        (size_t *)hbi_alloc(vocab->allocator, new_cap * sizeof(size_t), 0, HBI_MEM_GENERAL);
    if (!new_text || !new_id) {
        hbi_free(vocab->allocator, new_text);
        hbi_free(vocab->allocator, new_id);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "vocabulary rehash failed");
    }
    memset(new_text, 0, new_cap * sizeof(size_t));
    memset(new_id, 0, new_cap * sizeof(size_t));

    for (uint32_t i = 0u; i < vocab->count; i++) {
        insert_text_slot(new_text, new_cap, vocab->entries, i);
        insert_id_slot(new_id, new_cap, vocab->entries[i].id, i);
    }

    hbi_free(vocab->allocator, vocab->text_slots);
    hbi_free(vocab->allocator, vocab->id_slots);
    vocab->text_slots = new_text;
    vocab->id_slots = new_id;
    vocab->table_capacity = new_cap;
    return HBI_OK;
}

hbi_status hbi_vocabulary_add(hbi_vocabulary *vocab, const char *text, hbi_token_id id) {
    if (!vocab || !text) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL vocab or text");
    }
    size_t text_len = strlen(text);
    if (text_len == 0u) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "empty token text");
    }

    size_t existing = vocab_find_by_id(vocab, id);
    if (existing < vocab->count) {
        if (vocab->entries[existing].text_len != text_len ||
            memcmp(vocab->entries[existing].text, text, text_len) != 0) {
            return HBI_ERR_SET(HBI_ERR_STATE, 0, "duplicate token ID with different text");
        }
        return HBI_OK;
    }

    size_t text_idx = vocab_find_by_text(vocab, text, text_len);
    if (text_idx < vocab->count) {
        if (vocab->entries[text_idx].id != id) {
            return HBI_ERR_SET(HBI_ERR_STATE, 0, "duplicate token text with different ID");
        }
        return HBI_OK;
    }

    if ((size_t)vocab->count == vocab->entry_capacity) {
        size_t new_ecap = vocab->entry_capacity * 2u;
        hbi_vocab_entry *new_entries = (hbi_vocab_entry *)hbi_realloc(
            vocab->allocator, vocab->entries, new_ecap * sizeof(hbi_vocab_entry), 0,
            HBI_MEM_GENERAL);
        if (!new_entries) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "vocabulary entries grow failed");
        }
        vocab->entries = new_entries;
        vocab->entry_capacity = new_ecap;
    }

    if ((size_t)vocab->count * 10u > vocab->table_capacity * 6u) {
        hbi_status st = vocab_rehash(vocab, vocab->table_capacity * 2u);
        if (st != HBI_OK) {
            return st;
        }
    }

    const char *interned = vocab_intern_string(vocab, text, text_len);
    if (!interned) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "vocabulary string alloc failed");
    }

    uint32_t eidx = vocab->count;
    hbi_vocab_entry *ent = &vocab->entries[eidx];
    ent->text = interned;
    ent->text_len = (uint32_t)text_len;
    ent->id = id;
    ent->is_special = false;
    ent->special_type = HBI_SPECIAL_UNKNOWN;
    vocab->count++;

    insert_text_slot(vocab->text_slots, vocab->table_capacity, vocab->entries, eidx);
    insert_id_slot(vocab->id_slots, vocab->table_capacity, id, eidx);
    return HBI_OK;
}

hbi_status hbi_vocabulary_set_special(hbi_vocabulary *vocab, hbi_token_id id,
                                      hbi_special_token_type type) {
    if (!vocab || type < HBI_SPECIAL_UNKNOWN || type >= HBI_SPECIAL_COUNT) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL vocab or invalid special type");
    }
    size_t eidx = vocab_find_by_id(vocab, id);
    if (eidx >= vocab->count) {
        return HBI_ERR_SET(HBI_ERR_NOT_FOUND, 0, "token ID not in vocabulary");
    }
    vocab->entries[eidx].is_special = true;
    vocab->entries[eidx].special_type = type;
    vocab->special_ids[type] = id;
    return HBI_OK;
}

hbi_token_id hbi_vocabulary_lookup(const hbi_vocabulary *vocab, const char *text) {
    if (!vocab || !text) {
        return HBI_TOKEN_INVALID_ID;
    }
    size_t eidx = vocab_find_by_text(vocab, text, strlen(text));
    if (eidx >= vocab->count) {
        return HBI_TOKEN_INVALID_ID;
    }
    return vocab->entries[eidx].id;
}

const char *hbi_vocabulary_text(const hbi_vocabulary *vocab, hbi_token_id id) {
    if (!vocab) {
        return NULL;
    }
    size_t eidx = vocab_find_by_id(vocab, id);
    if (eidx >= vocab->count) {
        return NULL;
    }
    return vocab->entries[eidx].text;
}

uint32_t hbi_vocabulary_size(const hbi_vocabulary *vocab) {
    return vocab ? vocab->count : 0u;
}

bool hbi_vocabulary_is_special(const hbi_vocabulary *vocab, hbi_token_id id) {
    if (!vocab) {
        return false;
    }
    size_t eidx = vocab_find_by_id(vocab, id);
    if (eidx >= vocab->count) {
        return false;
    }
    return vocab->entries[eidx].is_special;
}

hbi_token_id hbi_vocabulary_special_id(const hbi_vocabulary *vocab, hbi_special_token_type type) {
    if (!vocab || type < HBI_SPECIAL_UNKNOWN || type >= HBI_SPECIAL_COUNT) {
        return HBI_TOKEN_INVALID_ID;
    }
    return vocab->special_ids[type];
}

hbi_status hbi_vocabulary_validate(const hbi_vocabulary *vocab) {
    if (!vocab) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL vocabulary");
    }
    for (uint32_t i = 0u; i < vocab->count; i++) {
        if (!hbi_utf8_validate((const uint8_t *)vocab->entries[i].text,
                               vocab->entries[i].text_len)) {
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "invalid UTF-8 in token '%s'",
                                vocab->entries[i].text);
        }
    }
    if (vocab->special_ids[HBI_SPECIAL_UNKNOWN] == HBI_TOKEN_INVALID_ID) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "vocabulary missing unknown token");
    }
    return HBI_OK;
}

/* ── Decode state ─────────────────────────────────────────────────────────── */

hbi_status hbi_decode_state_create(hbi_decode_state **out, hbi_allocator *allocator) {
    if (!out || !allocator) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL out or allocator");
    }
    hbi_decode_state *s =
        (hbi_decode_state *)hbi_alloc(allocator, sizeof(hbi_decode_state), 0, HBI_MEM_GENERAL);
    if (!s) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "decode state allocation failed");
    }
    memset(s->pending, 0, sizeof(s->pending));
    s->pending_len = 0u;
    s->stream_started = false;
    s->allocator = allocator;
    *out = s;
    return HBI_OK;
}

void hbi_decode_state_destroy(hbi_decode_state *state) {
    if (!state) {
        return;
    }
    hbi_free(state->allocator, state);
}

void hbi_decode_state_reset(hbi_decode_state *state) {
    if (state) {
        memset(state->pending, 0, sizeof(state->pending));
        state->pending_len = 0u;
        state->stream_started = false;
    }
}

/* ── Tokenizer registry ───────────────────────────────────────────────────── */

static const hbi_tokenizer *g_tokenizer_registry[HBI_TOKENIZER_REGISTRY_MAX];
static uint32_t g_tokenizer_registry_count = 0u;

static hbi_mutex *g_tokenizer_mutex = NULL;
static atomic_bool g_tokenizer_mutex_ready = false;

static hbi_mutex *tokenizer_mutex(void) {
    if (atomic_load_explicit(&g_tokenizer_mutex_ready, memory_order_acquire)) {
        return g_tokenizer_mutex;
    }
    if (g_tokenizer_mutex == NULL) {
        hbi_mutex *m = NULL;
        if (hbi_mutex_init(&m) == HBI_OK) {
            g_tokenizer_mutex = m;
        }
    }
    atomic_store_explicit(&g_tokenizer_mutex_ready, true, memory_order_release);
    return g_tokenizer_mutex;
}

hbi_status hbi_tokenizer_register(const hbi_tokenizer *tokenizer) {
    if (!tokenizer || !tokenizer->name || !tokenizer->encode || !tokenizer->decode) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL tokenizer or missing required fields");
    }
    hbi_mutex *m = tokenizer_mutex();
    if (m)
        hbi_mutex_lock(m);
    /* Check for duplicates. */
    for (uint32_t i = 0u; i < g_tokenizer_registry_count; i++) {
        if (strcmp(g_tokenizer_registry[i]->name, tokenizer->name) == 0) {
            if (m)
                hbi_mutex_unlock(m);
            return HBI_ERR_SET(HBI_ERR_STATE, 0, "duplicate tokenizer name");
        }
    }
    if (g_tokenizer_registry_count >= HBI_TOKENIZER_REGISTRY_MAX) {
        if (m)
            hbi_mutex_unlock(m);
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "tokenizer registry full");
    }
    g_tokenizer_registry[g_tokenizer_registry_count++] = tokenizer;
    if (m)
        hbi_mutex_unlock(m);
    return HBI_OK;
}

const hbi_tokenizer *hbi_tokenizer_find(const char *name) {
    if (!name) {
        return NULL;
    }
    hbi_mutex *m = tokenizer_mutex();
    if (m)
        hbi_mutex_lock(m);
    const hbi_tokenizer *found = NULL;
    for (uint32_t i = 0u; i < g_tokenizer_registry_count; i++) {
        if (strcmp(g_tokenizer_registry[i]->name, name) == 0) {
            found = g_tokenizer_registry[i];
            break;
        }
    }
    if (m)
        hbi_mutex_unlock(m);
    return found;
}

int hbi_tokenizer_count(void) {
    hbi_mutex *m = tokenizer_mutex();
    if (m)
        hbi_mutex_lock(m);
    int count = (int)g_tokenizer_registry_count;
    if (m)
        hbi_mutex_unlock(m);
    return count;
}

void hbi_tokenizer_registry_clear(void) {
    hbi_mutex *m = tokenizer_mutex();
    if (m)
        hbi_mutex_lock(m);
    g_tokenizer_registry_count = 0u;
    if (m)
        hbi_mutex_unlock(m);
}

/* ── Tokenizer manager ────────────────────────────────────────────────────── */

hbi_status hbi_tokenizer_manager_create(hbi_tokenizer_manager **out, const hbi_tokenizer *tokenizer,
                                        const hbi_vocabulary *vocab, hbi_allocator *allocator) {
    if (!out || !tokenizer || !vocab || !allocator) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL argument");
    }
    hbi_tokenizer_manager *mgr = (hbi_tokenizer_manager *)hbi_alloc(
        allocator, sizeof(hbi_tokenizer_manager), 0, HBI_MEM_GENERAL);
    if (!mgr) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer manager allocation failed");
    }
    memset(mgr, 0, sizeof(*mgr));
    mgr->tokenizer = tokenizer;
    mgr->vocabulary = vocab;
    mgr->allocator = allocator;

    hbi_status st = HBI_OK;
    /* Call tokenizer init if available. */
    if (tokenizer->init) {
        st = tokenizer->init(tokenizer, vocab, allocator);
        if (st != HBI_OK) {
            hbi_free(allocator, mgr);
            return st;
        }
    }

    mgr->initialized = true;
    atomic_init(&mgr->encode_time_ns, 0);
    atomic_init(&mgr->decode_time_ns, 0);
    atomic_init(&mgr->tokens_encoded, 0);
    atomic_init(&mgr->tokens_decoded, 0);
    atomic_init(&mgr->vocabulary_lookups, 0);
    atomic_init(&mgr->encode_calls, 0);
    atomic_init(&mgr->decode_calls, 0);

    *out = mgr;
    return HBI_OK;
}

void hbi_tokenizer_manager_destroy(hbi_tokenizer_manager *manager) {
    if (!manager) {
        return;
    }
    if (manager->private_cache && manager->private_cache_destroy) {
        manager->private_cache_destroy(manager->private_cache);
        manager->private_cache = NULL;
    }
    hbi_free(manager->allocator, manager);
}

hbi_status hbi_tokenizer_manager_encode(const hbi_tokenizer_manager *manager, const char *text,
                                        size_t text_len, hbi_token_sequence *out_seq) {
    return hbi_tokenizer_manager_encode_with_options(manager, text, text_len, true, true, out_seq);
}

hbi_status hbi_tokenizer_manager_encode_with_options(const hbi_tokenizer_manager *manager,
                                                     const char *text, size_t text_len,
                                                     bool add_special_tokens, bool parse_special,
                                                     hbi_token_sequence *out_seq) {
    if (!manager || !text || !out_seq) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL manager, text, or sequence");
    }
    if (!manager->initialized) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "manager not initialized");
    }
    uint64_t t0 = hbi_time_monotonic_ns();
    hbi_status st;
    if (manager->tokenizer->name && strcmp(manager->tokenizer->name, "hf_bpe") == 0) {
        st = hbi_hf_vtable_encode_with_options(manager->tokenizer, text, text_len,
                                               add_special_tokens, parse_special, out_seq);
    } else {
        HB_UNUSED(add_special_tokens);
        HB_UNUSED(parse_special);
        st = manager->tokenizer->encode(manager->tokenizer, manager->vocabulary, text, text_len,
                                        out_seq);
    }
    uint64_t t1 = hbi_time_monotonic_ns();
    if (st == HBI_OK) {
        hbi_tokenizer_manager *mut = (hbi_tokenizer_manager *)(uintptr_t)manager;
        atomic_fetch_add_explicit(&mut->encode_time_ns, (t1 - t0), memory_order_relaxed);
        atomic_fetch_add_explicit(&mut->encode_calls, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&mut->tokens_encoded, (uint64_t)hbi_token_sequence_count(out_seq),
                                  memory_order_relaxed);
    }
    return st;
}

hbi_status hbi_tokenizer_manager_decode(const hbi_tokenizer_manager *manager,
                                        const hbi_token_id *tokens, uint32_t token_count,
                                        char *out_text, size_t out_capacity, size_t *out_len) {
    return hbi_tokenizer_manager_decode_with_options(manager, tokens, token_count, false, out_text,
                                                     out_capacity, out_len);
}

hbi_status hbi_tokenizer_manager_decode_with_options(const hbi_tokenizer_manager *manager,
                                                     const hbi_token_id *tokens,
                                                     uint32_t token_count,
                                                     bool skip_special_tokens, char *out_text,
                                                     size_t out_capacity, size_t *out_len) {
    if (!manager || (!tokens && token_count > 0u) || !out_text || !out_len) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL argument");
    }
    if (!manager->initialized) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "manager not initialized");
    }
    uint64_t t0 = hbi_time_monotonic_ns();
    hbi_status st;
    if (manager->tokenizer->name && strcmp(manager->tokenizer->name, "hf_bpe") == 0) {
        st = hbi_hf_vtable_decode_with_options(manager->tokenizer, tokens, token_count,
                                               skip_special_tokens, out_text, out_capacity,
                                               out_len);
    } else {
        HB_UNUSED(skip_special_tokens);
        st = manager->tokenizer->decode(manager->tokenizer, manager->vocabulary, tokens,
                                        token_count, out_text, out_capacity, out_len);
    }
    uint64_t t1 = hbi_time_monotonic_ns();
    if (st == HBI_OK) {
        hbi_tokenizer_manager *mut = (hbi_tokenizer_manager *)(uintptr_t)manager;
        atomic_fetch_add_explicit(&mut->decode_time_ns, (t1 - t0), memory_order_relaxed);
        atomic_fetch_add_explicit(&mut->decode_calls, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&mut->tokens_decoded, (uint64_t)token_count,
                                  memory_order_relaxed);
    }
    return st;
}

hbi_status hbi_tokenizer_manager_encode_incremental(const hbi_tokenizer_manager *manager,
                                                    void **encode_context, const char *text,
                                                    size_t text_len, hbi_token_sequence *out_seq) {
    if (!manager || !text || !out_seq || !encode_context) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL argument");
    }
    if (!manager->initialized) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "manager not initialized");
    }
    if (!manager->tokenizer->encode_incremental) {
        return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "incremental encode not supported");
    }
    return manager->tokenizer->encode_incremental(manager->tokenizer, manager->vocabulary, text,
                                                  text_len, out_seq, encode_context);
}

hbi_status hbi_tokenizer_manager_decode_incremental(const hbi_tokenizer_manager *manager,
                                                    hbi_decode_state *state, hbi_token_id token,
                                                    char *out_text, size_t out_capacity,
                                                    size_t *out_len) {
    if (!manager || !state || !out_text || !out_len) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL argument");
    }
    if (!manager->initialized) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "manager not initialized");
    }
    if (!manager->tokenizer->decode_incremental) {
        return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "incremental decode not supported");
    }
    return manager->tokenizer->decode_incremental(manager->tokenizer, manager->vocabulary, token,
                                                  state, out_text, out_capacity, out_len);
}

hbi_status hbi_tokenizer_manager_decode_flush(const hbi_tokenizer_manager *manager,
                                              hbi_decode_state *state, char *out_text,
                                              size_t out_capacity, size_t *out_len) {
    hbi_status st = hbi_tokenizer_manager_decode_incremental(manager, state, HBI_TOKEN_INVALID_ID,
                                                             out_text, out_capacity, out_len);
    if (st == HBI_OK) {
        state->pending_len = 0u;
        state->stream_started = false;
    }
    return st;
}

void hbi_tokenizer_manager_free_context(const hbi_tokenizer_manager *manager,
                                        void *encode_context) {
    if (!manager) {
        return;
    }
    if (encode_context && manager->tokenizer->free_context) {
        manager->tokenizer->free_context(manager->tokenizer, encode_context);
    }
}

const hbi_vocabulary *hbi_tokenizer_manager_vocabulary(const hbi_tokenizer_manager *manager) {
    return manager ? manager->vocabulary : NULL;
}

const hbi_tokenizer *hbi_tokenizer_manager_tokenizer(const hbi_tokenizer_manager *manager) {
    return manager ? manager->tokenizer : NULL;
}

hbi_status hbi_tokenizer_manager_get_statistics(const hbi_tokenizer_manager *manager,
                                                hbi_tokenizer_statistics *out) {
    if (!manager || !out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "NULL argument");
    }
    out->encode_time_ns = atomic_load_explicit(&manager->encode_time_ns, memory_order_relaxed);
    out->decode_time_ns = atomic_load_explicit(&manager->decode_time_ns, memory_order_relaxed);
    out->tokens_encoded = atomic_load_explicit(&manager->tokens_encoded, memory_order_relaxed);
    out->tokens_decoded = atomic_load_explicit(&manager->tokens_decoded, memory_order_relaxed);
    out->vocabulary_lookups =
        atomic_load_explicit(&manager->vocabulary_lookups, memory_order_relaxed);
    out->encode_calls = atomic_load_explicit(&manager->encode_calls, memory_order_relaxed);
    out->decode_calls = atomic_load_explicit(&manager->decode_calls, memory_order_relaxed);
    return HBI_OK;
}

/* ── Module identity / self-test ──────────────────────────────────────────── */

const char *hbi_tokenizer_name(void) {
    return "tokenizer";
}

hbi_status hbi_tokenizer_selftest(void) {
    /* Validate UTF-8 round-trip for ASCII. */
    uint8_t buf[4];
    uint32_t n = hbi_utf8_encode(0x41u, buf); /* 'A' */
    if (n != 1u || buf[0] != 0x41u) {
        return HBI_ERR_INTERNAL;
    }
    uint32_t cp;
    n = hbi_utf8_decode(buf, 1u, &cp);
    if (n != 1u || cp != 0x41u) {
        return HBI_ERR_INTERNAL;
    }
    return HBI_OK;
}
