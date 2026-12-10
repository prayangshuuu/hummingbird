/* tokenizer_test.c — comprehensive tests for the Tokenizer Framework (RFC-013). */
#include "tokenizer/tokenizer_hf.h"
#include "tokenizer/tokenizer_internal.h"
#include "tokenizer/unicode_tables.h"

#include "hbi_test.h"
#include "platform/platform.h"
#include "json/json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ── Helper ───────────────────────────────────────────────────────────────── */

static hbi_allocator *test_alloc(void) {
    return hbi_allocator_system();
}

/* Build a small test vocabulary:
 *   ID 0 = <unk> (special: UNKNOWN)
 *   ID 1 = <pad> (special: PAD)
 *   ID 2 = <bos> (special: BOS)
 *   ID 3 = <eos> (special: EOS)
 *   ID 5-132 = bytes 0x00-0x7F + MOCK_OFFSET(5)
 * Plus a few word tokens for vocabulary tests. */
static hbi_status setup_test_vocab(hbi_vocabulary **out) {
    hbi_allocator *a = test_alloc();
    hbi_status st = hbi_vocabulary_create(out, a, 256u);
    if (st != HBI_OK) {
        return st;
    }
    /* Special tokens. */
    st = hbi_vocabulary_add(*out, "<unk>", 0u);
    if (st != HBI_OK) {
        return st;
    }
    st = hbi_vocabulary_set_special(*out, 0u, HBI_SPECIAL_UNKNOWN);
    if (st != HBI_OK) {
        return st;
    }
    st = hbi_vocabulary_add(*out, "<pad>", 1u);
    if (st != HBI_OK) {
        return st;
    }
    st = hbi_vocabulary_set_special(*out, 1u, HBI_SPECIAL_PAD);
    if (st != HBI_OK) {
        return st;
    }
    st = hbi_vocabulary_add(*out, "<bos>", 2u);
    if (st != HBI_OK) {
        return st;
    }
    st = hbi_vocabulary_set_special(*out, 2u, HBI_SPECIAL_BOS);
    if (st != HBI_OK) {
        return st;
    }
    st = hbi_vocabulary_add(*out, "<eos>", 3u);
    if (st != HBI_OK) {
        return st;
    }
    st = hbi_vocabulary_set_special(*out, 3u, HBI_SPECIAL_EOS);
    if (st != HBI_OK) {
        return st;
    }
    /* Word tokens. */
    st = hbi_vocabulary_add(*out, "hello", 10u);
    if (st != HBI_OK) {
        return st;
    }
    st = hbi_vocabulary_add(*out, "world", 11u);
    if (st != HBI_OK) {
        return st;
    }
    return HBI_OK;
}

/* ── UTF-8 tests ──────────────────────────────────────────────────────────── */

static void test_utf8_seq_len(void) {
    HBI_CHECK_EQ_INT(hbi_utf8_seq_len(0x41u), 1u); /* 'A' */
    HBI_CHECK_EQ_INT(hbi_utf8_seq_len(0xC2u), 2u); /* 2-byte leading */
    HBI_CHECK_EQ_INT(hbi_utf8_seq_len(0xE0u), 3u); /* 3-byte leading */
    HBI_CHECK_EQ_INT(hbi_utf8_seq_len(0xF0u), 4u); /* 4-byte leading */
    HBI_CHECK_EQ_INT(hbi_utf8_seq_len(0x80u), 0u); /* continuation = invalid */
    HBI_CHECK_EQ_INT(hbi_utf8_seq_len(0xFEu), 0u); /* invalid */
    HBI_CHECK_EQ_INT(hbi_utf8_seq_len(0xFFu), 0u); /* invalid */
}

static void test_utf8_decode_ascii(void) {
    uint8_t src[] = {0x48u}; /* 'H' */
    uint32_t cp;
    uint32_t n = hbi_utf8_decode(src, sizeof(src), &cp);
    HBI_CHECK_EQ_INT(n, 1u);
    HBI_CHECK_EQ_INT(cp, 0x48u);
}

static void test_utf8_decode_multibyte(void) {
    /* U+00E9 (é) = 0xC3 0xA9 */
    uint8_t src[] = {0xC3u, 0xA9u};
    uint32_t cp;
    uint32_t n = hbi_utf8_decode(src, sizeof(src), &cp);
    HBI_CHECK_EQ_INT(n, 2u);
    HBI_CHECK_EQ_INT(cp, 0x00E9u);

    /* U+4E16 (世) = 0xE4 0xB8 0x96 */
    uint8_t src3[] = {0xE4u, 0xB8u, 0x96u};
    n = hbi_utf8_decode(src3, sizeof(src3), &cp);
    HBI_CHECK_EQ_INT(n, 3u);
    HBI_CHECK_EQ_INT(cp, 0x4E16u);

    /* U+1F600 (😀) = 0xF0 0x9F 0x98 0x80 */
    uint8_t src4[] = {0xF0u, 0x9Fu, 0x98u, 0x80u};
    n = hbi_utf8_decode(src4, sizeof(src4), &cp);
    HBI_CHECK_EQ_INT(n, 4u);
    HBI_CHECK_EQ_INT(cp, 0x1F600u);
}

static void test_utf8_decode_invalid(void) {
    uint32_t cp;
    /* Truncated sequence. */
    uint8_t truncated[] = {0xC3u};
    HBI_CHECK_EQ_INT(hbi_utf8_decode(truncated, 1u, &cp), 0u);
    HBI_CHECK_EQ_INT(cp, 0xFFFDu);

    /* Bad continuation. */
    uint8_t bad_cont[] = {0xC3u, 0x41u};
    HBI_CHECK_EQ_INT(hbi_utf8_decode(bad_cont, 2u, &cp), 0u);

    /* Surrogate. */
    uint8_t surrogate[] = {0xEDu, 0xA0u, 0x80u}; /* U+D800 */
    HBI_CHECK_EQ_INT(hbi_utf8_decode(surrogate, 3u, &cp), 0u);
}

static void test_utf8_encode_roundtrip(void) {
    uint8_t buf[4];
    uint32_t codepoints[] = {0x41u, 0x00E9u, 0x4E16u, 0x1F600u};
    for (size_t i = 0u; i < HB_ARRAY_LEN(codepoints); i++) {
        uint32_t enc_len = hbi_utf8_encode(codepoints[i], buf);
        HBI_CHECK(enc_len > 0u);
        uint32_t cp;
        uint32_t dec_len = hbi_utf8_decode(buf, enc_len, &cp);
        HBI_CHECK_EQ_INT(dec_len, enc_len);
        HBI_CHECK_EQ_INT(cp, codepoints[i]);
    }
}

static void test_utf8_validate(void) {
    HBI_CHECK(hbi_utf8_validate((const uint8_t *)"hello", 5u));
    /* Valid 2-byte. */
    uint8_t valid2[] = {0xC3u, 0xA9u, 0x41u};
    HBI_CHECK(hbi_utf8_validate(valid2, sizeof(valid2)));
    /* Invalid: orphan continuation. */
    uint8_t bad[] = {0x41u, 0x80u, 0x41u};
    HBI_CHECK(!hbi_utf8_validate(bad, sizeof(bad)));
    /* Empty is valid. */
    HBI_CHECK(hbi_utf8_validate((const uint8_t *)"", 0u));
}

/* ── Special token type strings ───────────────────────────────────────────── */

static void test_special_token_type_str(void) {
    HBI_CHECK_STR_EQ(hbi_special_token_type_str(HBI_SPECIAL_UNKNOWN), "unknown");
    HBI_CHECK_STR_EQ(hbi_special_token_type_str(HBI_SPECIAL_PAD), "pad");
    HBI_CHECK_STR_EQ(hbi_special_token_type_str(HBI_SPECIAL_BOS), "bos");
    HBI_CHECK_STR_EQ(hbi_special_token_type_str(HBI_SPECIAL_EOS), "eos");
    HBI_CHECK_STR_EQ(hbi_special_token_type_str(HBI_SPECIAL_SEP), "sep");
    HBI_CHECK_STR_EQ(hbi_special_token_type_str(HBI_SPECIAL_CLS), "cls");
    HBI_CHECK_STR_EQ(hbi_special_token_type_str(HBI_SPECIAL_MASK), "mask");
    HBI_CHECK_STR_EQ(hbi_special_token_type_str(HBI_SPECIAL_COUNT), "invalid");
}

/* ── Token sequence tests ─────────────────────────────────────────────────── */

static void test_token_sequence_basic(void) {
    hbi_allocator *a = test_alloc();
    hbi_token_sequence *seq = NULL;
    HBI_CHECK(hbi_token_sequence_create(&seq, a) == HBI_OK);
    HBI_CHECK(seq != NULL);
    HBI_CHECK_EQ_INT(hbi_token_sequence_count(seq), 0u);

    HBI_CHECK(hbi_token_sequence_append(seq, 42u) == HBI_OK);
    HBI_CHECK_EQ_INT(hbi_token_sequence_count(seq), 1u);
    HBI_CHECK_EQ_INT(hbi_token_sequence_get(seq, 0u), 42u);

    /* Append many. */
    hbi_token_id ids[] = {10u, 20u, 30u};
    HBI_CHECK(hbi_token_sequence_append_many(seq, ids, 3u) == HBI_OK);
    HBI_CHECK_EQ_INT(hbi_token_sequence_count(seq), 4u);
    HBI_CHECK_EQ_INT(hbi_token_sequence_get(seq, 1u), 10u);
    HBI_CHECK_EQ_INT(hbi_token_sequence_get(seq, 3u), 30u);

    /* Out of range. */
    HBI_CHECK_EQ_INT(hbi_token_sequence_get(seq, 99u), HBI_TOKEN_INVALID_ID);

    /* Clear. */
    hbi_token_sequence_clear(seq);
    HBI_CHECK_EQ_INT(hbi_token_sequence_count(seq), 0u);

    /* Data pointer. */
    HBI_CHECK(hbi_token_sequence_data(seq) != NULL);

    hbi_token_sequence_destroy(seq);
    /* NULL-safe. */
    hbi_token_sequence_destroy(NULL);
}

static void test_token_sequence_grow(void) {
    hbi_allocator *a = test_alloc();
    hbi_token_sequence *seq = NULL;
    HBI_CHECK(hbi_token_sequence_create(&seq, a) == HBI_OK);
    /* Append more than initial capacity to trigger grow. */
    for (uint32_t i = 0u; i < 200u; i++) {
        HBI_CHECK(hbi_token_sequence_append(seq, i) == HBI_OK);
    }
    HBI_CHECK_EQ_INT(hbi_token_sequence_count(seq), 200u);
    for (uint32_t i = 0u; i < 200u; i++) {
        HBI_CHECK_EQ_INT(hbi_token_sequence_get(seq, i), i);
    }
    hbi_token_sequence_destroy(seq);
}

/* ── Vocabulary tests ─────────────────────────────────────────────────────── */

static void test_vocabulary_basic(void) {
    hbi_vocabulary *v = NULL;
    HBI_CHECK(hbi_vocabulary_create(&v, test_alloc(), 32u) == HBI_OK);
    HBI_CHECK(v != NULL);
    HBI_CHECK_EQ_INT(hbi_vocabulary_size(v), 0u);

    HBI_CHECK(hbi_vocabulary_add(v, "hello", 10u) == HBI_OK);
    HBI_CHECK_EQ_INT(hbi_vocabulary_size(v), 1u);
    HBI_CHECK_EQ_INT(hbi_vocabulary_lookup(v, "hello"), 10u);
    HBI_CHECK_STR_EQ(hbi_vocabulary_text(v, 10u), "hello");

    HBI_CHECK_EQ_INT(hbi_vocabulary_lookup(v, "missing"), HBI_TOKEN_INVALID_ID);
    HBI_CHECK(hbi_vocabulary_text(v, 999u) == NULL);

    hbi_vocabulary_destroy(v);
    hbi_vocabulary_destroy(NULL); /* NULL-safe */
}

static void test_vocabulary_special_tokens(void) {
    hbi_vocabulary *v = NULL;
    HBI_CHECK(hbi_vocabulary_create(&v, test_alloc(), 16u) == HBI_OK);
    HBI_CHECK(hbi_vocabulary_add(v, "<unk>", 0u) == HBI_OK);
    HBI_CHECK(hbi_vocabulary_set_special(v, 0u, HBI_SPECIAL_UNKNOWN) == HBI_OK);
    HBI_CHECK(hbi_vocabulary_is_special(v, 0u));
    HBI_CHECK(!hbi_vocabulary_is_special(v, 99u));
    HBI_CHECK_EQ_INT(hbi_vocabulary_special_id(v, HBI_SPECIAL_UNKNOWN), 0u);
    HBI_CHECK_EQ_INT(hbi_vocabulary_special_id(v, HBI_SPECIAL_EOS), HBI_TOKEN_INVALID_ID);

    /* Set special on missing ID. */
    HBI_CHECK(hbi_vocabulary_set_special(v, 999u, HBI_SPECIAL_PAD) == HBI_ERR_NOT_FOUND);
    hbi_vocabulary_destroy(v);
}

static void test_vocabulary_duplicates(void) {
    hbi_vocabulary *v = NULL;
    HBI_CHECK(hbi_vocabulary_create(&v, test_alloc(), 16u) == HBI_OK);
    HBI_CHECK(hbi_vocabulary_add(v, "hello", 10u) == HBI_OK);
    /* Exact duplicate is idempotent. */
    HBI_CHECK(hbi_vocabulary_add(v, "hello", 10u) == HBI_OK);
    /* Same ID, different text. */
    HBI_CHECK(hbi_vocabulary_add(v, "world", 10u) == HBI_ERR_STATE);
    /* Same text, different ID. */
    HBI_CHECK(hbi_vocabulary_add(v, "hello", 11u) == HBI_ERR_STATE);
    hbi_vocabulary_destroy(v);
}

static void test_vocabulary_validate(void) {
    hbi_vocabulary *v = NULL;
    HBI_CHECK(hbi_vocabulary_create(&v, test_alloc(), 16u) == HBI_OK);
    /* Missing unknown token. */
    HBI_CHECK(hbi_vocabulary_validate(v) == HBI_ERR_STATE);
    /* Add unknown. */
    HBI_CHECK(hbi_vocabulary_add(v, "<unk>", 0u) == HBI_OK);
    HBI_CHECK(hbi_vocabulary_set_special(v, 0u, HBI_SPECIAL_UNKNOWN) == HBI_OK);
    HBI_CHECK(hbi_vocabulary_validate(v) == HBI_OK);
    hbi_vocabulary_destroy(v);
}

static void test_vocabulary_large(void) {
    hbi_vocabulary *v = NULL;
    HBI_CHECK(hbi_vocabulary_create(&v, test_alloc(), 16u) == HBI_OK);
    /* Add 200 tokens to exercise hash-table resizing. */
    char buf[32];
    for (uint32_t i = 0u; i < 200u; i++) {
        snprintf(buf, sizeof(buf), "token_%u", i);
        HBI_CHECK(hbi_vocabulary_add(v, buf, i) == HBI_OK);
    }
    HBI_CHECK_EQ_INT(hbi_vocabulary_size(v), 200u);
    /* Verify all lookups. */
    for (uint32_t i = 0u; i < 200u; i++) {
        snprintf(buf, sizeof(buf), "token_%u", i);
        HBI_CHECK_EQ_INT(hbi_vocabulary_lookup(v, buf), i);
    }
    hbi_vocabulary_destroy(v);
}

/* ── Decode state tests ───────────────────────────────────────────────────── */

static void test_decode_state(void) {
    hbi_decode_state *s = NULL;
    HBI_CHECK(hbi_decode_state_create(&s, test_alloc()) == HBI_OK);
    HBI_CHECK(s != NULL);
    HBI_CHECK_EQ_INT(s->pending_len, 0u);
    hbi_decode_state_reset(s);
    HBI_CHECK_EQ_INT(s->pending_len, 0u);
    hbi_decode_state_destroy(s);
    hbi_decode_state_destroy(NULL);
}

/* ── Registry tests ───────────────────────────────────────────────────────── */

static void test_registry_basic(void) {
    hbi_tokenizer_registry_clear();
    HBI_CHECK_EQ_INT(hbi_tokenizer_count(), 0);

    HBI_CHECK(hbi_tokenizer_mock_register() == HBI_OK);
    HBI_CHECK_EQ_INT(hbi_tokenizer_count(), 1);

    const hbi_tokenizer *t = hbi_tokenizer_find("mock");
    HBI_CHECK(t != NULL);
    HBI_CHECK_STR_EQ(t->name, "mock");

    HBI_CHECK(hbi_tokenizer_find("nonexistent") == NULL);

    /* Duplicate registration. */
    HBI_CHECK(hbi_tokenizer_mock_register() == HBI_ERR_STATE);
    hbi_tokenizer_registry_clear();
}

static void test_registry_invalid(void) {
    hbi_tokenizer_registry_clear();
    /* NULL tokenizer. */
    HBI_CHECK(hbi_tokenizer_register(NULL) == HBI_ERR_INVALID_ARG);
    /* Missing required fields. */
    hbi_tokenizer incomplete;
    memset(&incomplete, 0, sizeof(incomplete));
    HBI_CHECK(hbi_tokenizer_register(&incomplete) == HBI_ERR_INVALID_ARG);
    hbi_tokenizer_registry_clear();
}

/* ── Manager tests ────────────────────────────────────────────────────────── */

static void test_manager_encode_decode(void) {
    hbi_tokenizer_registry_clear();
    HBI_CHECK(hbi_tokenizer_mock_register() == HBI_OK);

    hbi_vocabulary *vocab = NULL;
    HBI_CHECK(setup_test_vocab(&vocab) == HBI_OK);

    const hbi_tokenizer *tok = hbi_tokenizer_find("mock");
    HBI_CHECK(tok != NULL);

    hbi_tokenizer_manager *mgr = NULL;
    HBI_CHECK(hbi_tokenizer_manager_create(&mgr, tok, vocab, test_alloc()) == HBI_OK);
    HBI_CHECK(mgr != NULL);

    /* Encode. */
    hbi_token_sequence *seq = NULL;
    HBI_CHECK(hbi_token_sequence_create(&seq, test_alloc()) == HBI_OK);
    const char *input = "Hi";
    HBI_CHECK(hbi_tokenizer_manager_encode(mgr, input, strlen(input), seq) == HBI_OK);
    HBI_CHECK_EQ_INT(hbi_token_sequence_count(seq), 2u);
    /* 'H' = 0x48 + 5 = 77, 'i' = 0x69 + 5 = 110 */
    HBI_CHECK_EQ_INT(hbi_token_sequence_get(seq, 0u), 77u);
    HBI_CHECK_EQ_INT(hbi_token_sequence_get(seq, 1u), 110u);

    /* Decode. */
    char out[64];
    size_t out_len = 0u;
    HBI_CHECK(hbi_tokenizer_manager_decode(mgr, hbi_token_sequence_data(seq),
                                           hbi_token_sequence_count(seq), out, sizeof(out),
                                           &out_len) == HBI_OK);
    HBI_CHECK_EQ_INT(out_len, 2u);
    HBI_CHECK_STR_EQ(out, "Hi");

    hbi_token_sequence_destroy(seq);
    hbi_tokenizer_manager_destroy(mgr);
    hbi_vocabulary_destroy(vocab);
    hbi_tokenizer_registry_clear();
}

static void test_manager_empty_input(void) {
    hbi_tokenizer_registry_clear();
    HBI_CHECK(hbi_tokenizer_mock_register() == HBI_OK);

    hbi_vocabulary *vocab = NULL;
    HBI_CHECK(setup_test_vocab(&vocab) == HBI_OK);

    const hbi_tokenizer *tok = hbi_tokenizer_find("mock");
    hbi_tokenizer_manager *mgr = NULL;
    HBI_CHECK(hbi_tokenizer_manager_create(&mgr, tok, vocab, test_alloc()) == HBI_OK);

    hbi_token_sequence *seq = NULL;
    HBI_CHECK(hbi_token_sequence_create(&seq, test_alloc()) == HBI_OK);

    /* Empty string encode. */
    HBI_CHECK(hbi_tokenizer_manager_encode(mgr, "", 0u, seq) == HBI_OK);
    HBI_CHECK_EQ_INT(hbi_token_sequence_count(seq), 0u);

    /* Empty token decode. */
    char out[8];
    size_t out_len = 0u;
    HBI_CHECK(hbi_tokenizer_manager_decode(mgr, NULL, 0u, out, sizeof(out), &out_len) == HBI_OK);
    HBI_CHECK_EQ_INT(out_len, 0u);

    hbi_token_sequence_destroy(seq);
    hbi_tokenizer_manager_destroy(mgr);
    hbi_vocabulary_destroy(vocab);
    hbi_tokenizer_registry_clear();
}

static void test_manager_incremental_encode(void) {
    hbi_tokenizer_registry_clear();
    HBI_CHECK(hbi_tokenizer_mock_register() == HBI_OK);

    hbi_vocabulary *vocab = NULL;
    HBI_CHECK(setup_test_vocab(&vocab) == HBI_OK);

    const hbi_tokenizer *tok = hbi_tokenizer_find("mock");
    hbi_tokenizer_manager *mgr = NULL;
    HBI_CHECK(hbi_tokenizer_manager_create(&mgr, tok, vocab, test_alloc()) == HBI_OK);

    hbi_token_sequence *seq = NULL;
    HBI_CHECK(hbi_token_sequence_create(&seq, test_alloc()) == HBI_OK);

    /* Incremental: send "He" then "llo". */
    void *encode_context = NULL;
    HBI_CHECK(hbi_tokenizer_manager_encode_incremental(mgr, &encode_context, "He", 2u, seq) ==
              HBI_OK);
    HBI_CHECK_EQ_INT(hbi_token_sequence_count(seq), 2u);
    HBI_CHECK(hbi_tokenizer_manager_encode_incremental(mgr, &encode_context, "llo", 3u, seq) ==
              HBI_OK);
    HBI_CHECK_EQ_INT(hbi_token_sequence_count(seq), 5u);

    hbi_tokenizer_manager_free_context(mgr, encode_context);
    hbi_token_sequence_destroy(seq);
    hbi_tokenizer_manager_destroy(mgr);
    hbi_vocabulary_destroy(vocab);
    hbi_tokenizer_registry_clear();
}

static void test_manager_incremental_decode(void) {
    hbi_tokenizer_registry_clear();
    HBI_CHECK(hbi_tokenizer_mock_register() == HBI_OK);

    hbi_vocabulary *vocab = NULL;
    HBI_CHECK(setup_test_vocab(&vocab) == HBI_OK);

    const hbi_tokenizer *tok = hbi_tokenizer_find("mock");
    hbi_tokenizer_manager *mgr = NULL;
    HBI_CHECK(hbi_tokenizer_manager_create(&mgr, tok, vocab, test_alloc()) == HBI_OK);

    /* Decode 'A' (0x41 + 5 = 70) and 'B' (0x42 + 5 = 71) incrementally. */
    char out[8];
    size_t out_len = 0u;
    hbi_decode_state *state = NULL;
    HBI_CHECK(hbi_decode_state_create(&state, test_alloc()) == HBI_OK);

    HBI_CHECK(hbi_tokenizer_manager_decode_incremental(mgr, state, 70u, out, sizeof(out),
                                                       &out_len) == HBI_OK);
    HBI_CHECK_EQ_INT(out_len, 1u);
    HBI_CHECK_EQ_INT(out[0], 'A');

    HBI_CHECK(hbi_tokenizer_manager_decode_incremental(mgr, state, 71u, out, sizeof(out),
                                                       &out_len) == HBI_OK);
    HBI_CHECK_EQ_INT(out_len, 1u);
    HBI_CHECK_EQ_INT(out[0], 'B');

    /* Special token (ID 2 = BOS) should produce no output. */
    HBI_CHECK(hbi_tokenizer_manager_decode_incremental(mgr, state, 2u, out, sizeof(out),
                                                       &out_len) == HBI_OK);
    HBI_CHECK_EQ_INT(out_len, 0u);

    hbi_decode_state_destroy(state);

    hbi_tokenizer_manager_destroy(mgr);
    hbi_vocabulary_destroy(vocab);
    hbi_tokenizer_registry_clear();
}

static void test_manager_statistics(void) {
    hbi_tokenizer_registry_clear();
    HBI_CHECK(hbi_tokenizer_mock_register() == HBI_OK);

    hbi_vocabulary *vocab = NULL;
    HBI_CHECK(setup_test_vocab(&vocab) == HBI_OK);

    const hbi_tokenizer *tok = hbi_tokenizer_find("mock");
    hbi_tokenizer_manager *mgr = NULL;
    HBI_CHECK(hbi_tokenizer_manager_create(&mgr, tok, vocab, test_alloc()) == HBI_OK);

    hbi_token_sequence *seq = NULL;
    HBI_CHECK(hbi_token_sequence_create(&seq, test_alloc()) == HBI_OK);

    HBI_CHECK(hbi_tokenizer_manager_encode(mgr, "abc", 3u, seq) == HBI_OK);
    char out[16];
    size_t out_len = 0u;
    HBI_CHECK(hbi_tokenizer_manager_decode(mgr, hbi_token_sequence_data(seq),
                                           hbi_token_sequence_count(seq), out, sizeof(out),
                                           &out_len) == HBI_OK);

    hbi_tokenizer_statistics stats;
    HBI_CHECK(hbi_tokenizer_manager_get_statistics(mgr, &stats) == HBI_OK);
    HBI_CHECK_EQ_INT(stats.encode_calls, 1u);
    HBI_CHECK_EQ_INT(stats.decode_calls, 1u);
    HBI_CHECK(stats.tokens_encoded >= 3u);
    HBI_CHECK(stats.tokens_decoded >= 3u);

    hbi_token_sequence_destroy(seq);
    hbi_tokenizer_manager_destroy(mgr);
    hbi_vocabulary_destroy(vocab);
    hbi_tokenizer_registry_clear();
}

static void test_manager_reset(void) {
    hbi_tokenizer_registry_clear();
    HBI_CHECK(hbi_tokenizer_mock_register() == HBI_OK);

    hbi_vocabulary *vocab = NULL;
    HBI_CHECK(setup_test_vocab(&vocab) == HBI_OK);

    const hbi_tokenizer *tok = hbi_tokenizer_find("mock");
    hbi_tokenizer_manager *mgr = NULL;
    HBI_CHECK(hbi_tokenizer_manager_create(&mgr, tok, vocab, test_alloc()) == HBI_OK);

    hbi_token_sequence *seq = NULL;
    HBI_CHECK(hbi_token_sequence_create(&seq, test_alloc()) == HBI_OK);

    /* Encode incrementally to create context. */
    void *encode_context = NULL;
    HBI_CHECK(hbi_tokenizer_manager_encode_incremental(mgr, &encode_context, "x", 1u, seq) ==
              HBI_OK);
    HBI_CHECK_EQ_INT(hbi_token_sequence_count(seq), 1u);

    /* Free should clear encode context. */
    hbi_tokenizer_manager_free_context(mgr, encode_context);

    /* Accessors. */
    HBI_CHECK(hbi_tokenizer_manager_vocabulary(mgr) == vocab);
    HBI_CHECK(hbi_tokenizer_manager_tokenizer(mgr) == tok);

    hbi_token_sequence_destroy(seq);
    hbi_tokenizer_manager_destroy(mgr);
    hbi_vocabulary_destroy(vocab);
    hbi_tokenizer_registry_clear();
}

/* ── Error handling tests ─────────────────────────────────────────────────── */

static void test_null_args(void) {
    /* Token sequence. */
    HBI_CHECK(hbi_token_sequence_create(NULL, test_alloc()) == HBI_ERR_INVALID_ARG);
    HBI_CHECK(hbi_token_sequence_append(NULL, 0u) == HBI_ERR_INVALID_ARG);

    /* Vocabulary. */
    HBI_CHECK(hbi_vocabulary_create(NULL, test_alloc(), 16u) == HBI_ERR_INVALID_ARG);
    HBI_CHECK(hbi_vocabulary_add(NULL, "x", 0u) == HBI_ERR_INVALID_ARG);
    hbi_vocabulary v_dummy;
    memset(&v_dummy, 0, sizeof(v_dummy));
    HBI_CHECK_EQ_INT(hbi_vocabulary_lookup(&v_dummy, NULL), HBI_TOKEN_INVALID_ID);

    /* Decode state. */
    HBI_CHECK(hbi_decode_state_create(NULL, test_alloc()) == HBI_ERR_INVALID_ARG);

    /* Manager. */
    HBI_CHECK(hbi_tokenizer_manager_create(NULL, NULL, NULL, NULL) == HBI_ERR_INVALID_ARG);

    /* Statistics. */
    HBI_CHECK(hbi_tokenizer_manager_get_statistics(NULL, NULL) == HBI_ERR_INVALID_ARG);
}

/* ── Selftest ─────────────────────────────────────────────────────────────── */

static void test_selftest(void) {
    HBI_CHECK(hbi_tokenizer_selftest() == HBI_OK);
    HBI_CHECK_STR_EQ(hbi_tokenizer_name(), "tokenizer");
}

static void test_vocabulary_300k_scale(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_vocabulary *vocab = NULL;
    HBI_CHECK_EQ_INT(hbi_vocabulary_create(&vocab, alloc, 16u), HBI_OK);

    const uint32_t N = 300000u;
    uint64_t t0 = hbi_time_monotonic_ns();
    char buf[32];
    for (uint32_t i = 0; i < N; i++) {
        snprintf(buf, sizeof(buf), "tok_%06u", i);
        HBI_CHECK_EQ_INT(hbi_vocabulary_add(vocab, buf, i), HBI_OK);
    }
    uint64_t elapsed_ms = (hbi_time_monotonic_ns() - t0) / 1000000ULL;
    HBI_CHECK_EQ_INT(hbi_vocabulary_size(vocab), N);
    HBI_CHECK_EQ_INT(hbi_vocabulary_lookup(vocab, "tok_000000"), 0u);
    HBI_CHECK_EQ_INT(hbi_vocabulary_lookup(vocab, "tok_150000"), 150000u);
    HBI_CHECK_EQ_INT(hbi_vocabulary_lookup(vocab, "tok_299999"), 299999u);
    HBI_CHECK_STR_EQ(hbi_vocabulary_text(vocab, 299999u), "tok_299999");
    printf("  [vocab-300k] inserted %u tokens in %llu ms\n", N, (unsigned long long)elapsed_ms);

    hbi_vocabulary_destroy(vocab);
}

static void test_hf_load_tok_bytelevel(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_hf_tokenizer_spec *spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load("tests/fixtures/tok_bytelevel", alloc, &spec), HBI_OK);
    HBI_CHECK(spec != NULL);
    HBI_CHECK_STR_EQ(spec->model_type, "BPE");
    HBI_CHECK(!spec->byte_fallback);
    HBI_CHECK(!spec->ignore_merges);
    HBI_CHECK(hbi_vocabulary_size(spec->vocab) >= 300u);
    HBI_CHECK(spec->merge_count >= 50u);

    hbi_token_id id_t = hbi_vocabulary_lookup(spec->vocab, "t");
    hbi_token_id id_h = hbi_vocabulary_lookup(spec->vocab, "h");
    hbi_token_id id_th = hbi_vocabulary_lookup(spec->vocab, "th");
    HBI_CHECK(id_t != HBI_TOKEN_INVALID_ID && id_h != HBI_TOKEN_INVALID_ID &&
              id_th != HBI_TOKEN_INVALID_ID);
    uint32_t rank = UINT32_MAX, merged = HBI_TOKEN_INVALID_ID;
    HBI_CHECK(hbi_hf_merge_lookup(spec, id_t, id_h, &rank, &merged));
    HBI_CHECK_EQ_INT(rank, 0u);
    HBI_CHECK_EQ_INT(merged, id_th);

    hbi_token_id eos_id = hbi_vocabulary_lookup(spec->vocab, "<|endoftext|>");
    hbi_token_id bos_id = hbi_vocabulary_lookup(spec->vocab, "<|bos|>");
    HBI_CHECK(eos_id != HBI_TOKEN_INVALID_ID && bos_id != HBI_TOKEN_INVALID_ID);
    HBI_CHECK(hbi_vocabulary_is_special(spec->vocab, eos_id));
    HBI_CHECK(hbi_vocabulary_is_special(spec->vocab, bos_id));
    HBI_CHECK_EQ_INT((int)spec->num_added_tokens, 3);

    HBI_CHECK_EQ_INT(spec->normalizer.kind, HBI_HF_STEP_NFC);
    HBI_CHECK_EQ_INT(spec->pre_tokenizer.kind, HBI_HF_STEP_SEQUENCE);
    HBI_CHECK_EQ_INT((int)spec->pre_tokenizer.num_children, 2);
    HBI_CHECK_EQ_INT(spec->pre_tokenizer.children[0].kind, HBI_HF_STEP_SPLIT);
    HBI_CHECK_EQ_INT(spec->pre_tokenizer.children[0].pattern_id, HBI_HF_PAT_GPT2);
    HBI_CHECK_EQ_INT(spec->pre_tokenizer.children[1].kind, HBI_HF_STEP_BYTE_LEVEL);
    HBI_CHECK(!spec->pre_tokenizer.children[1].add_prefix_space);
    HBI_CHECK(!spec->pre_tokenizer.children[1].use_regex);
    HBI_CHECK_EQ_INT(spec->decoder.kind, HBI_HF_STEP_BYTE_LEVEL);

    HBI_CHECK(spec->cfg_bos_token != NULL);
    HBI_CHECK_STR_EQ(spec->cfg_bos_token, "<|bos|>");
    HBI_CHECK(spec->cfg_eos_token != NULL);
    HBI_CHECK_STR_EQ(spec->cfg_eos_token, "<|endoftext|>");
    HBI_CHECK(spec->chat_template != NULL);

    hbi_hf_tokenizer_spec_destroy(spec);
}

static void test_hf_load_tok_spm(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_hf_tokenizer_spec *spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load("tests/fixtures/tok_spm/tokenizer.json", alloc, &spec),
                     HBI_OK);
    HBI_CHECK(spec != NULL);
    HBI_CHECK_STR_EQ(spec->model_type, "BPE");
    HBI_CHECK(spec->byte_fallback);
    HBI_CHECK_EQ_INT((int)spec->unk_id, 0);
    HBI_CHECK(hbi_vocabulary_size(spec->vocab) >= 300u);
    HBI_CHECK(spec->merge_count >= 50u);

    hbi_token_id id_w = hbi_vocabulary_lookup(spec->vocab, "w");
    hbi_token_id id_o = hbi_vocabulary_lookup(spec->vocab, "o");
    hbi_token_id id_wo = hbi_vocabulary_lookup(spec->vocab, "wo");
    HBI_CHECK(hbi_hf_merge_lookup(spec, id_w, id_o, NULL, &id_wo));

    HBI_CHECK_EQ_INT(spec->normalizer.kind, HBI_HF_STEP_SEQUENCE);
    HBI_CHECK_EQ_INT((int)spec->normalizer.num_children, 2);
    HBI_CHECK_EQ_INT(spec->normalizer.children[0].kind, HBI_HF_STEP_PREPEND);
    HBI_CHECK_EQ_INT(spec->normalizer.children[1].kind, HBI_HF_STEP_REPLACE);
    HBI_CHECK_EQ_INT(spec->pre_tokenizer.kind, HBI_HF_STEP_NONE);

    HBI_CHECK(spec->post_has_bos);
    HBI_CHECK_EQ_INT(spec->post_bos_id, 1u);
    HBI_CHECK(spec->cfg_add_bos_token);

    HBI_CHECK_EQ_INT(spec->decoder.kind, HBI_HF_STEP_SEQUENCE);
    HBI_CHECK_EQ_INT((int)spec->decoder.num_children, 4);
    HBI_CHECK_EQ_INT(spec->decoder.children[0].kind, HBI_HF_STEP_REPLACE);
    HBI_CHECK_EQ_INT(spec->decoder.children[1].kind, HBI_HF_STEP_BYTE_FALLBACK);
    HBI_CHECK_EQ_INT(spec->decoder.children[2].kind, HBI_HF_STEP_FUSE);
    HBI_CHECK_EQ_INT(spec->decoder.children[3].kind, HBI_HF_STEP_STRIP);

    hbi_hf_tokenizer_spec_destroy(spec);
}

static void write_str_file(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    HBI_CHECK(f != NULL);
    HBI_CHECK(fwrite(text, 1, strlen(text), f) == strlen(text));
    fclose(f);
}

static void test_hf_load_metaspace_and_unsupported(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    const char *tmp = HB_TEST_TMP_DIR "/tok_hf_tmp.json";
    hbi_hf_tokenizer_spec *spec = NULL;
    char ebuf[256];

    write_str_file(tmp, "{\"added_tokens\":[],\"normalizer\":null,"
                        "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"_\","
                        "\"prepend_scheme\":\"first\",\"split\":true},"
                        "\"post_processor\":null,\"decoder\":null,"
                        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"_\":0,\"a\":1},\"merges\":[]}}");
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load(tmp, alloc, &spec), HBI_OK);
    HBI_CHECK_EQ_INT(spec->pre_tokenizer.kind, HBI_HF_STEP_METASPACE);
    HBI_CHECK_EQ_INT(spec->pre_tokenizer.prepend_scheme, HBI_HF_PREPEND_FIRST);
    HBI_CHECK_STR_EQ(spec->pre_tokenizer.replacement, "_");
    HBI_CHECK(spec->pre_tokenizer.split_flag);
    hbi_hf_tokenizer_spec_destroy(spec);

    write_str_file(tmp, "{\"added_tokens\":[],\"normalizer\":null,"
                        "\"pre_tokenizer\":{\"type\":\"Punctuation\"},"
                        "\"post_processor\":null,\"decoder\":null,"
                        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}");
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load(tmp, alloc, &spec), HBI_ERR_UNSUPPORTED);
    hbi_error_format(ebuf, sizeof(ebuf));
    HBI_CHECK(strstr(ebuf, "Punctuation") != NULL);

    write_str_file(tmp, "{\"added_tokens\":[],\"normalizer\":{\"type\":\"Lowercase\"},"
                        "\"pre_tokenizer\":null,\"post_processor\":null,\"decoder\":null,"
                        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}");
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load(tmp, alloc, &spec), HBI_ERR_UNSUPPORTED);
    hbi_error_format(ebuf, sizeof(ebuf));
    HBI_CHECK(strstr(ebuf, "Lowercase") != NULL);

    write_str_file(tmp, "{\"added_tokens\":[],\"normalizer\":null,\"pre_tokenizer\":null,"
                        "\"post_processor\":null,\"decoder\":{\"type\":\"WordPiece\"},"
                        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}");
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load(tmp, alloc, &spec), HBI_ERR_UNSUPPORTED);
    hbi_error_format(ebuf, sizeof(ebuf));
    HBI_CHECK(strstr(ebuf, "WordPiece") != NULL);

    write_str_file(tmp, "{\"added_tokens\":[],\"normalizer\":null,\"pre_tokenizer\":null,"
                        "\"post_processor\":null,\"decoder\":null,"
                        "\"model\":{\"type\":\"Unigram\",\"vocab\":{}}}");
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load(tmp, alloc, &spec), HBI_ERR_UNSUPPORTED);
    hbi_error_format(ebuf, sizeof(ebuf));
    HBI_CHECK(strstr(ebuf, "Unigram") != NULL);

    remove(tmp);
}

static void test_bpe_expected_cases(void) {
    hbi_allocator *alloc = hbi_allocator_system();

    /* Verify "hf_bpe" vtable registers cleanly into tokenizer registry. */
    hbi_tokenizer_registry_clear();
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_bpe_register(), HBI_OK);
    HBI_CHECK(hbi_tokenizer_find("hf_bpe") != NULL);

    hbi_hf_tokenizer_spec *spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load("tests/fixtures/tok_bytelevel", alloc, &spec), HBI_OK);
    hbi_tokenizer_manager *mgr = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_manager_create(spec, alloc, &mgr), HBI_OK);

    hbi_file_map *map = NULL;
    HBI_CHECK_EQ_INT(hbi_file_map_open(&map, "tests/fixtures/tok_bytelevel/expected.json"), HBI_OK);
    hbi_json_value *root = NULL;
    HBI_CHECK_EQ_INT(
        hbi_json_parse((const char *)hbi_file_map_data(map), hbi_file_map_size(map), alloc, &root),
        HBI_OK);
    hbi_file_map_close(map);

    const hbi_json_value *cases = hbi_json_object_get(root, "cases");
    HBI_CHECK(hbi_json_is_array(cases));
    size_t n_cases = hbi_json_array_count(cases);
    HBI_CHECK(n_cases > 0);

    hbi_token_sequence *seq = NULL;
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&seq, alloc), HBI_OK);

    for (size_t i = 0; i < n_cases; i++) {
        const hbi_json_value *c = hbi_json_array_at(cases, i);
        const char *text = hbi_json_as_string(hbi_json_object_get(c, "text"));
        const hbi_json_value *jids = hbi_json_object_get(c, "ids");
        HBI_CHECK(text != NULL && hbi_json_is_array(jids));

        hbi_token_sequence_clear(seq);
        HBI_CHECK_EQ_INT(hbi_tokenizer_manager_encode(mgr, text, strlen(text), seq), HBI_OK);

        size_t exp_len = hbi_json_array_count(jids);
        HBI_CHECK_EQ_INT((int)hbi_token_sequence_count(seq), (int)exp_len);
        for (size_t j = 0; j < exp_len; j++) {
            int64_t eid = 0;
            HBI_CHECK_EQ_INT(hbi_json_as_int(hbi_json_array_at(jids, j), &eid), HBI_OK);
            HBI_CHECK_EQ_INT(hbi_token_sequence_get(seq, (uint32_t)j), (hbi_token_id)eid);
        }

        char dec_buf[512];
        size_t dec_len = 0;
        HBI_CHECK_EQ_INT(hbi_tokenizer_manager_decode(mgr, hbi_token_sequence_data(seq),
                                                      hbi_token_sequence_count(seq), dec_buf,
                                                      sizeof(dec_buf), &dec_len),
                         HBI_OK);
        HBI_CHECK_EQ_INT((int)dec_len, (int)strlen(text));
        HBI_CHECK_STR_EQ(dec_buf, text);
    }

    hbi_token_sequence_destroy(seq);
    hbi_json_free(root, alloc);
    hbi_tokenizer_manager_destroy(mgr);
    hbi_hf_tokenizer_spec_destroy(spec);
    hbi_tokenizer_registry_clear();
}

static void test_bpe_ignore_merges_and_skip_special(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    const char *tmp = HB_TEST_TMP_DIR "/tok_ignore_merges.json";
    /* When ignore_merges=true and chunk "abc" exists in vocab (id 3), emit [3] directly even
     * without merges producing it cleanly, whereas decode respects skip_special. */
    FILE *f = fopen(tmp, "wb");
    HBI_CHECK(f != NULL);
    const char *json =
        "{\"added_tokens\":[{\"id\":4,\"content\":\"<|bos|>\",\"special\":true,\"lstrip\":false,"
        "\"rstrip\":false,\"normalized\":false,\"single_word\":false}],"
        "\"normalizer\":null,\"pre_tokenizer\":null,\"post_processor\":null,\"decoder\":null,"
        "\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,"
        "\"vocab\":{\"a\":0,\"b\":1,\"c\":2,\"abc\":3,\"ab\":5},\"merges\":[\"a b\"]}}";
    HBI_CHECK(fwrite(json, 1, strlen(json), f) == strlen(json));
    fclose(f);

    hbi_hf_tokenizer_spec *spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load(tmp, alloc, &spec), HBI_OK);
    HBI_CHECK(spec->ignore_merges);

    hbi_token_sequence *seq = NULL;
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&seq, alloc), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_bpe_encode_chunk(spec, (const uint8_t *)"abc", 3, NULL, seq), HBI_OK);
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_count(seq), 1);
    HBI_CHECK_EQ_INT(hbi_token_sequence_get(seq, 0), 3u);

    hbi_token_id ids[] = {4u, 3u};
    char buf[64];
    size_t len = 0;
    HBI_CHECK_EQ_INT(hbi_bpe_decode(spec, ids, 2, false, buf, sizeof(buf), &len), HBI_OK);
    HBI_CHECK_STR_EQ(buf, "<|bos|>abc");
    HBI_CHECK_EQ_INT(hbi_bpe_decode(spec, ids, 2, true, buf, sizeof(buf), &len), HBI_OK);
    HBI_CHECK_STR_EQ(buf, "abc");

    hbi_token_sequence_destroy(seq);
    hbi_hf_tokenizer_spec_destroy(spec);
    remove(tmp);
}

static uint64_t splitmix64_next(uint64_t *state) {
    *state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

static void test_bpe_utf8_roundtrip_1000(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_hf_tokenizer_spec *spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load("tests/fixtures/tok_bytelevel", alloc, &spec), HBI_OK);
    hbi_tokenizer_manager *mgr = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_manager_create(spec, alloc, &mgr), HBI_OK);

    hbi_token_sequence *seq = NULL;
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&seq, alloc), HBI_OK);

    uint64_t seed = 20261208ULL;
    char input[256];
    char decoded[512];

    for (int trial = 0; trial < 1000; trial++) {
        uint32_t n_cp = (uint32_t)(splitmix64_next(&seed) % 40u) + 1u;
        size_t pos = 0;
        for (uint32_t k = 0; k < n_cp && pos + 5u < sizeof(input); k++) {
            uint64_t r = splitmix64_next(&seed);
            uint32_t cp = 0;
            switch (r % 4u) {
            case 0: /* Printable ASCII + whitespace */
                cp = (uint32_t)(0x20u + (r >> 8u) % 95u);
                break;
            case 1: /* 2-byte UTF-8 Latin/Greek */
                cp = (uint32_t)(0x00A1u + (r >> 8u) % 256u);
                break;
            case 2: /* 3-byte UTF-8 CJK */
                cp = (uint32_t)(0x4E00u + (r >> 8u) % 4096u);
                break;
            default: /* 4-byte UTF-8 Emoji */
                cp = (uint32_t)(0x1F600u + (r >> 8u) % 64u);
                break;
            }
            pos += hbi_utf8_encode(cp, (uint8_t *)input + pos);
        }
        input[pos] = '\0';

        hbi_token_sequence_clear(seq);
        HBI_CHECK_EQ_INT(hbi_tokenizer_manager_encode(mgr, input, pos, seq), HBI_OK);
        size_t dec_len = 0;
        HBI_CHECK_EQ_INT(hbi_tokenizer_manager_decode(mgr, hbi_token_sequence_data(seq),
                                                      hbi_token_sequence_count(seq), decoded,
                                                      sizeof(decoded), &dec_len),
                         HBI_OK);
        HBI_CHECK_EQ_INT((int)dec_len, (int)pos);
        HBI_CHECK(memcmp(decoded, input, pos) == 0);
    }

    hbi_token_sequence_destroy(seq);
    hbi_tokenizer_manager_destroy(mgr);
    hbi_hf_tokenizer_spec_destroy(spec);
}

static void test_bpe_throughput_1mb(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_hf_tokenizer_spec *spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load("tests/fixtures/tok_bytelevel", alloc, &spec), HBI_OK);
    hbi_hf_bpe_cache *cache = NULL;
    HBI_CHECK_EQ_INT(hbi_bpe_cache_create(alloc, &cache), HBI_OK);

    const char *sample_chunks[] = {"hello", " world", " the", " cat", " and", " python", " 00123"};
    size_t target_bytes = 1024u * 1024u;
    size_t encoded_bytes = 0u;
    uint64_t total_tokens = 0u;

    hbi_token_sequence *seq = NULL;
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&seq, alloc), HBI_OK);

    uint64_t t0 = hbi_time_monotonic_ns();
    size_t idx = 0u;
    while (encoded_bytes < target_bytes) {
        const char *c = sample_chunks[idx % (sizeof(sample_chunks) / sizeof(sample_chunks[0]))];
        size_t clen = strlen(c);
        hbi_token_sequence_clear(seq);
        HBI_CHECK_EQ_INT(hbi_bpe_encode_chunk(spec, (const uint8_t *)c, clen, cache, seq), HBI_OK);
        encoded_bytes += clen;
        total_tokens += hbi_token_sequence_count(seq);
        idx++;
    }
    uint64_t elapsed_ms = (hbi_time_monotonic_ns() - t0) / 1000000ULL;
    HBI_CHECK(total_tokens > 0u);
    printf("  [bpe-1mb] encoded %zu bytes (%llu tokens) in %llu ms\n", encoded_bytes,
           (unsigned long long)total_tokens, (unsigned long long)elapsed_ms);

    hbi_token_sequence_destroy(seq);
    hbi_bpe_cache_destroy(cache);
    hbi_hf_tokenizer_spec_destroy(spec);
}

static void test_unicode_tables(void) {
    HBI_CHECK(hbi_unicode_is_lu('A') && !hbi_unicode_is_lu('a'));
    HBI_CHECK(hbi_unicode_is_ll('z') && !hbi_unicode_is_ll('Z'));
    HBI_CHECK(hbi_unicode_is_letter('A') && hbi_unicode_is_letter('z'));
    HBI_CHECK(hbi_unicode_is_letter(0x00E9u)); /* 'é' */
    HBI_CHECK(hbi_unicode_is_letter(0x4E2Du)); /* '中' */
    HBI_CHECK(hbi_unicode_is_lo(0x4E2Du));
    HBI_CHECK(hbi_unicode_is_number('7') && hbi_unicode_is_number(0x2160u)); /* Roman I */
    HBI_CHECK(hbi_unicode_is_space(' ') && hbi_unicode_is_space('\n') &&
              hbi_unicode_is_space(0x00A0u) && hbi_unicode_is_space(0x2003u));
    HBI_CHECK(!hbi_unicode_is_letter(0x1F600u) && !hbi_unicode_is_number(0x1F600u) &&
              !hbi_unicode_is_space(0x1F600u));
}

typedef struct split_collector {
    char chunks[64][128];
    uint32_t count;
} split_collector;

static hbi_status collect_split_chunk(const char *chunk, size_t len, void *ud) {
    split_collector *c = (split_collector *)ud;
    if (c->count >= 64u || len >= 128u) {
        return HBI_ERR_INVALID_ARG;
    }
    memcpy(c->chunks[c->count], chunk, len);
    c->chunks[c->count][len] = '\0';
    c->count++;
    return HBI_OK;
}

static void test_pretok_scanners_oracle(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_file_map *map = NULL;
    HBI_CHECK_EQ_INT(hbi_file_map_open(&map, "tests/fixtures/pretok_cases.json"), HBI_OK);
    hbi_json_value *root = NULL;
    HBI_CHECK_EQ_INT(
        hbi_json_parse((const char *)hbi_file_map_data(map), hbi_file_map_size(map), alloc, &root),
        HBI_OK);
    hbi_file_map_close(map);

    const hbi_json_value *cases = hbi_json_object_get(root, "cases");
    HBI_CHECK(hbi_json_is_array(cases));

    struct {
        const char *key;
        hbi_hf_split_pattern_id pat;
    } variants[] = {
        {"gpt2", HBI_HF_PAT_GPT2},
        {"llama3", HBI_HF_PAT_LLAMA3},
        {"qwen2", HBI_HF_PAT_QWEN2},
    };

    for (size_t i = 0; i < hbi_json_array_count(cases); i++) {
        const hbi_json_value *c = hbi_json_array_at(cases, i);
        const char *text = hbi_json_as_string(hbi_json_object_get(c, "text"));
        HBI_CHECK(text != NULL);

        for (size_t v = 0; v < 3; v++) {
            const hbi_json_value *arr = hbi_json_object_get(c, variants[v].key);
            HBI_CHECK(hbi_json_is_array(arr));
            split_collector col;
            memset(&col, 0, sizeof(col));
            HBI_CHECK_EQ_INT(hbi_pretok_split_pattern(variants[v].pat, NULL, text, strlen(text),
                                                      collect_split_chunk, &col),
                             HBI_OK);
            HBI_CHECK_EQ_INT((int)col.count, (int)hbi_json_array_count(arr));
            for (uint32_t j = 0; j < col.count; j++) {
                const char *exp = hbi_json_as_string(hbi_json_array_at(arr, j));
                HBI_CHECK(exp != NULL);
                HBI_CHECK_STR_EQ(col.chunks[j], exp);
            }
        }
    }

    /* Unknown pattern returns HBI_ERR_UNSUPPORTED printing the pattern. */
    split_collector col;
    memset(&col, 0, sizeof(col));
    HBI_CHECK_EQ_INT(hbi_pretok_split_pattern(HBI_HF_PAT_OTHER, "custom_[0-9]+", "123", 3,
                                              collect_split_chunk, &col),
                     HBI_ERR_UNSUPPORTED);
    char ebuf[256];
    hbi_error_format(ebuf, sizeof(ebuf));
    HBI_CHECK(strstr(ebuf, "custom_[0-9]+") != NULL);

    hbi_json_free(root, alloc);
}

static void test_added_token_splitting_and_flags(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    const char *tmp = HB_TEST_TMP_DIR "/tok_added_flags.json";
    FILE *f = fopen(tmp, "wb");
    HBI_CHECK(f != NULL);
    const char *json =
        "{\"added_tokens\":["
        "{\"id\":256,\"content\":\"<|im|>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,"
        "\"normalized\":false,\"single_word\":false},"
        "{\"id\":257,\"content\":\"<|im_start|>\",\"special\":true,\"lstrip\":true,\"rstrip\":true,"
        "\"normalized\":false,\"single_word\":false},"
        "{\"id\":258,\"content\":\"kw\",\"special\":false,\"lstrip\":false,\"rstrip\":false,"
        "\"normalized\":false,\"single_word\":true}"
        "],"
        "\"normalizer\":null,"
        "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
        "\"trim_offsets\":true,\"use_regex\":true},"
        "\"post_processor\":null,"
        "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,"
        "\"use_regex\":false},";
    HBI_CHECK(fwrite(json, 1, strlen(json), f) == strlen(json));

    /* Write 256 byte-level entries for vocab so any fallback splits cleanly. */
    fprintf(f, "\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (int b = 0; b < 256; b++) {
        uint16_t cp = 0;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            cp = (uint16_t)b;
        } else {
            int n = 0;
            for (int k = 0; k < b; k++) {
                if (!((k >= 33 && k <= 126) || (k >= 161 && k <= 172) || (k >= 174 && k <= 255))) {
                    n++;
                }
            }
            cp = (uint16_t)(256 + n);
        }
        char sym[8];
        if (cp == '"') {
            snprintf(sym, sizeof(sym), "\\\"");
        } else if (cp == '\\') {
            snprintf(sym, sizeof(sym), "\\\\");
        } else if (cp <= 0x7Fu) {
            sym[0] = (char)cp;
            sym[1] = '\0';
        } else {
            sym[0] = (char)(0xC0u | (cp >> 6u));
            sym[1] = (char)(0x80u | (cp & 0x3Fu));
            sym[2] = '\0';
        }
        fprintf(f, "%s\"%s\":%d", b > 0 ? "," : "", sym, b);
    }
    fprintf(f, "},\"merges\":[]}}");
    fclose(f);

    hbi_hf_tokenizer_spec *spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load(tmp, alloc, &spec), HBI_OK);

    hbi_token_sequence *seq = NULL;
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&seq, alloc), HBI_OK);

    /* 1. Longest match (<|im_start|> over <|im|>) + lstrip/rstrip trims surrounding spaces. */
    const char *s1 = "hi   <|im_start|>   go";
    HBI_CHECK_EQ_INT(hbi_hf_encode_with_options(spec, s1, strlen(s1), NULL, false, true, seq),
                     HBI_OK);
    /* Expect: 'h','i', 257 (<|im_start|>), 'g','o' (spaces stripped around 257). */
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_count(seq), 5);
    HBI_CHECK_EQ_INT(hbi_token_sequence_get(seq, 2), 257u);

    /* 2. parse_special = false treats <|im_start|> as plain text (no 257 token). */
    hbi_token_sequence_clear(seq);
    HBI_CHECK_EQ_INT(hbi_hf_encode_with_options(spec, s1, strlen(s1), NULL, false, false, seq),
                     HBI_OK);
    HBI_CHECK(hbi_token_sequence_count(seq) > 5u);
    for (uint32_t i = 0; i < hbi_token_sequence_count(seq); i++) {
        HBI_CHECK(hbi_token_sequence_get(seq, i) != 257u);
    }

    /* 3. single_word=true matches " kw!" -> 258, but rejects "mykw" -> separate bytes. */
    hbi_token_sequence_clear(seq);
    const char *s2 = "a kw!";
    HBI_CHECK_EQ_INT(hbi_hf_encode_with_options(spec, s2, strlen(s2), NULL, false, true, seq),
                     HBI_OK);
    /* 'a',' ', 258 (kw), '!' */
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_count(seq), 4);
    HBI_CHECK_EQ_INT(hbi_token_sequence_get(seq, 2), 258u);

    hbi_token_sequence_clear(seq);
    const char *s3 = "mykw";
    HBI_CHECK_EQ_INT(hbi_hf_encode_with_options(spec, s3, strlen(s3), NULL, false, true, seq),
                     HBI_OK);
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_count(seq), 4);
    for (uint32_t i = 0; i < 4; i++) {
        HBI_CHECK(hbi_token_sequence_get(seq, i) != 258u);
    }

    hbi_token_sequence_destroy(seq);
    hbi_hf_tokenizer_spec_destroy(spec);
    remove(tmp);
}

/* ── PROMT 18 tests: SentencePiece-style BPE, Metaspace, byte fallback ───── */

static void test_spm_expected_cases_and_roundtrip(void) {
    hbi_allocator *alloc = hbi_allocator_system();

    hbi_hf_tokenizer_spec *bl_spec = NULL;
    HBI_CHECK_EQ_INT(
        hbi_tokenizer_hf_load("tests/fixtures/tok_bytelevel/tokenizer.json", alloc, &bl_spec),
        HBI_OK);
    HBI_CHECK(!hbi_hf_spec_is_spm(bl_spec));
    hbi_hf_tokenizer_spec_destroy(bl_spec);

    hbi_hf_tokenizer_spec *spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load("tests/fixtures/tok_spm", alloc, &spec), HBI_OK);
    HBI_CHECK(hbi_hf_spec_is_spm(spec));

    hbi_tokenizer_manager *mgr = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_manager_create(spec, alloc, &mgr), HBI_OK);

    FILE *f = fopen("tests/fixtures/tok_spm/expected.json", "rb");
    HBI_CHECK(f != NULL);
    HBI_CHECK(fseek(f, 0, SEEK_END) == 0);
    long sz = ftell(f);
    HBI_CHECK(sz > 0);
    HBI_CHECK(fseek(f, 0, SEEK_SET) == 0);
    char *jbuf = (char *)hbi_alloc(alloc, (size_t)sz + 1u, 0, HBI_MEM_SCRATCH);
    HBI_CHECK(jbuf != NULL);
    HBI_CHECK(fread(jbuf, 1, (size_t)sz, f) == (size_t)sz);
    jbuf[sz] = '\0';
    fclose(f);

    hbi_json_value *root = NULL;
    HBI_CHECK_EQ_INT(hbi_json_parse(jbuf, (size_t)sz, alloc, &root), HBI_OK);
    hbi_free(alloc, jbuf);

    const hbi_json_value *cases = hbi_json_object_get(root, "cases");
    HBI_CHECK(hbi_json_is_array(cases));
    size_t n = hbi_json_array_count(cases);
    HBI_CHECK(n >= 8u);

    hbi_token_sequence *seq = NULL;
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&seq, alloc), HBI_OK);

    for (size_t i = 0; i < n; i++) {
        const hbi_json_value *c = hbi_json_array_at(cases, i);
        const char *text = hbi_json_as_string(hbi_json_object_get(c, "text"));
        const hbi_json_value *ids = hbi_json_object_get(c, "ids");
        HBI_CHECK(text != NULL);
        HBI_CHECK(hbi_json_is_array(ids));

        hbi_token_sequence_clear(seq);
        HBI_CHECK_EQ_INT(hbi_tokenizer_manager_encode(mgr, text, strlen(text), seq), HBI_OK);

        size_t exp_n = hbi_json_array_count(ids);
        HBI_CHECK_EQ_INT((int)hbi_token_sequence_count(seq), (int)exp_n);
        for (size_t j = 0; j < exp_n; j++) {
            double ev = hbi_json_as_number(hbi_json_array_at(ids, j));
            HBI_CHECK_EQ_INT(hbi_token_sequence_get(seq, (uint32_t)j), (int32_t)ev);
        }

        /* Round-trip decode skipping special tokens (<s>) & stripping leading space. */
        char dec[512];
        size_t dec_len = 0u;
        HBI_CHECK_EQ_INT(hbi_bpe_decode(spec, hbi_token_sequence_data(seq),
                                        hbi_token_sequence_count(seq), true, dec, sizeof(dec),
                                        &dec_len),
                         HBI_OK);
        HBI_CHECK_EQ_INT((int)dec_len, (int)strlen(text));
        HBI_CHECK_STR_EQ(dec, text);

        /* With skip_special=false, BOS token "<s>" is preserved at start. */
        HBI_CHECK_EQ_INT(hbi_tokenizer_manager_decode(mgr, hbi_token_sequence_data(seq),
                                                      hbi_token_sequence_count(seq), dec,
                                                      sizeof(dec), &dec_len),
                         HBI_OK);
        HBI_CHECK(strncmp(dec, "<s>", 3) == 0);
    }

    /* Check leading-space strip on synthetic token slice [id("▁hello"), id("▁world")] without BOS.
     */
    hbi_token_id no_bos[2] = {hbi_vocabulary_lookup(spec->vocab, "\xE2\x96\x81hello"),
                              hbi_vocabulary_lookup(spec->vocab, "\xE2\x96\x81world")};
    HBI_CHECK(no_bos[0] != HBI_TOKEN_INVALID_ID && no_bos[1] != HBI_TOKEN_INVALID_ID);
    char dec_nb[128];
    size_t dec_nb_len = 0u;
    HBI_CHECK_EQ_INT(hbi_bpe_decode(spec, no_bos, 2u, true, dec_nb, sizeof(dec_nb), &dec_nb_len),
                     HBI_OK);
    HBI_CHECK_STR_EQ(dec_nb, "hello world");

    hbi_token_sequence_destroy(seq);
    hbi_json_free(root, alloc);
    hbi_tokenizer_manager_destroy(mgr);
    hbi_hf_tokenizer_spec_destroy(spec);
}

static void run_synthetic_spm_case(hbi_allocator *alloc, const char *path,
                                   const char *prepend_scheme, bool byte_fallback,
                                   const char *input, const hbi_token_id *exp_ids,
                                   size_t exp_count) {
    FILE *f = fopen(path, "wb");
    HBI_CHECK(f != NULL);
    fprintf(f,
            "{\"added_tokens\":[{\"id\":0,\"content\":\"<unk>\",\"special\":true},"
            "{\"id\":9,\"content\":\"<sep>\",\"special\":true}],"
            "\"normalizer\":null,"
            "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\","
            "\"prepend_scheme\":\"%s\",\"split\":true},"
            "\"post_processor\":null,"
            "\"decoder\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\","
            "\"prepend_scheme\":\"%s\",\"split\":true},"
            "\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\","
            "\"byte_fallback\":%s,"
            "\"vocab\":{\"<unk>\":0,\"<0xC3>\":1,\"<0xA9>\":2,\"\\u2581\":3,"
            "\"a\":4,\"b\":5,\"\\u2581a\":6,\"\\u2581b\":7,\"hi\":8,\"<sep>\":9,"
            "\"\\u2581hi\":10},"
            "\"merges\":[[\"h\",\"i\"],[\"\\u2581\",\"a\"],[\"\\u2581\",\"b\"],"
            "[\"\\u2581\",\"hi\"]]}}",
            prepend_scheme, prepend_scheme, byte_fallback ? "true" : "false");
    fclose(f);

    hbi_hf_tokenizer_spec *spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load(path, alloc, &spec), HBI_OK);
    HBI_CHECK(hbi_hf_spec_is_spm(spec));

    hbi_token_sequence *seq = NULL;
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&seq, alloc), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_hf_encode_with_options(spec, input, strlen(input), NULL, false, true, seq),
                     HBI_OK);
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_count(seq), (int)exp_count);
    for (size_t i = 0; i < exp_count; i++) {
        HBI_CHECK_EQ_INT((int)hbi_token_sequence_get(seq, (uint32_t)i), (int)exp_ids[i]);
    }

    hbi_token_sequence_destroy(seq);
    hbi_hf_tokenizer_spec_destroy(spec);
    remove(path);
}

static void test_spm_metaspace_and_byte_fallback_off(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    const char *tmp = HB_TEST_TMP_DIR "/tok_spm_metaspace_tmp.json";

    /* prepend_scheme="first": "a<sep>b" -> segment1="▁a"(6), <sep>(9), segment2="b"(5). */
    const hbi_token_id exp_first[3] = {6, 9, 5};
    run_synthetic_spm_case(alloc, tmp, "first", true, "a<sep>b", exp_first, 3);

    /* prepend_scheme="always": "a<sep>b" -> "▁a"(6), <sep>(9), "▁b"(7). */
    const hbi_token_id exp_always[3] = {6, 9, 7};
    run_synthetic_spm_case(alloc, tmp, "always", true, "a<sep>b", exp_always, 3);

    /* prepend_scheme="never" + split: "a b" -> "a"(4), "▁b"(7). */
    const hbi_token_id exp_never[2] = {4, 7};
    run_synthetic_spm_case(alloc, tmp, "never", true, "a b", exp_never, 2);

    /* byte_fallback=false: "é" emits unk(0) instead of <0xC3><0xA9>. */
    const hbi_token_id exp_unk[2] = {3, 0}; /* "▁"(3), unk(0) for missing 'é' */
    run_synthetic_spm_case(alloc, tmp, "first", false, "\xC3\xA9", exp_unk, 2);
}

/* ── PROMT 19 tests: streaming UTF-8 decode & encode options ─────────────── */

static void test_streaming_decode_and_encode_options(void) {
    hbi_allocator *alloc = hbi_allocator_system();

    /* 1. SPM streaming decode: <s> + "▁hello" + "▁world" + 4 fallback tokens for 😀. */
    hbi_hf_tokenizer_spec *spm_spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load("tests/fixtures/tok_spm", alloc, &spm_spec), HBI_OK);
    hbi_tokenizer_manager *spm_mgr = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_manager_create(spm_spec, alloc, &spm_mgr), HBI_OK);

    hbi_decode_state *st = NULL;
    HBI_CHECK_EQ_INT(hbi_decode_state_create(&st, alloc), HBI_OK);

    hbi_token_id bos = hbi_vocabulary_lookup(spm_spec->vocab, "<s>");
    hbi_token_id t_hello = hbi_vocabulary_lookup(spm_spec->vocab, "\xE2\x96\x81hello");
    hbi_token_id t_world = hbi_vocabulary_lookup(spm_spec->vocab, "\xE2\x96\x81world");
    hbi_token_id fb_f0 = hbi_vocabulary_lookup(spm_spec->vocab, "<0xF0>");
    hbi_token_id fb_9f = hbi_vocabulary_lookup(spm_spec->vocab, "<0x9F>");
    hbi_token_id fb_98 = hbi_vocabulary_lookup(spm_spec->vocab, "<0x98>");
    hbi_token_id fb_80 = hbi_vocabulary_lookup(spm_spec->vocab, "<0x80>");
    HBI_CHECK(bos != HBI_TOKEN_INVALID_ID && t_hello != HBI_TOKEN_INVALID_ID &&
              t_world != HBI_TOKEN_INVALID_ID && fb_f0 != HBI_TOKEN_INVALID_ID &&
              fb_9f != HBI_TOKEN_INVALID_ID && fb_98 != HBI_TOKEN_INVALID_ID &&
              fb_80 != HBI_TOKEN_INVALID_ID);

    const hbi_token_id stream_ids[7] = {bos, t_hello, t_world, fb_f0, fb_9f, fb_98, fb_80};
    const char *exp_chunks[7] = {"", "hello", " world", "", "", "", "\xF0\x9F\x98\x80"};
    char chunk[64];
    size_t chunk_len = 0u;
    char full[128];
    size_t full_len = 0u;
    for (int i = 0; i < 7; i++) {
        HBI_CHECK_EQ_INT(hbi_tokenizer_manager_decode_incremental(spm_mgr, st, stream_ids[i], chunk,
                                                                  sizeof(chunk), &chunk_len),
                         HBI_OK);
        HBI_CHECK_STR_EQ(chunk, exp_chunks[i]);
        HBI_CHECK(hbi_utf8_validate((const uint8_t *)chunk, chunk_len));
        memcpy(full + full_len, chunk, chunk_len);
        full_len += chunk_len;
    }
    HBI_CHECK_EQ_INT(
        hbi_tokenizer_manager_decode_flush(spm_mgr, st, chunk, sizeof(chunk), &chunk_len), HBI_OK);
    HBI_CHECK_EQ_INT((int)chunk_len, 0);
    full[full_len] = '\0';
    HBI_CHECK_STR_EQ(full, "hello world\xF0\x9F\x98\x80");

    /* Incomplete trailing UTF-8 sequence flushes U+FFFD, mid-stream broken byte recovers cleanly.
     */
    hbi_decode_state_reset(st);
    HBI_CHECK_EQ_INT(hbi_tokenizer_manager_decode_incremental(spm_mgr, st, fb_f0, chunk,
                                                              sizeof(chunk), &chunk_len),
                     HBI_OK);
    HBI_CHECK_EQ_INT((int)chunk_len, 0);
    HBI_CHECK_EQ_INT(hbi_tokenizer_manager_decode_incremental(spm_mgr, st, fb_9f, chunk,
                                                              sizeof(chunk), &chunk_len),
                     HBI_OK);
    HBI_CHECK_EQ_INT((int)chunk_len, 0);
    HBI_CHECK_EQ_INT(
        hbi_tokenizer_manager_decode_flush(spm_mgr, st, chunk, sizeof(chunk), &chunk_len), HBI_OK);
    HBI_CHECK_STR_EQ(chunk, "\xEF\xBF\xBD");

    hbi_token_id lit_a = hbi_vocabulary_lookup(spm_spec->vocab, "a");
    HBI_CHECK(lit_a != HBI_TOKEN_INVALID_ID);
    hbi_decode_state_reset(st);
    HBI_CHECK_EQ_INT(hbi_tokenizer_manager_decode_incremental(spm_mgr, st, fb_f0, chunk,
                                                              sizeof(chunk), &chunk_len),
                     HBI_OK);
    HBI_CHECK_EQ_INT((int)chunk_len, 0);
    HBI_CHECK_EQ_INT(hbi_tokenizer_manager_decode_incremental(spm_mgr, st, lit_a, chunk,
                                                              sizeof(chunk), &chunk_len),
                     HBI_OK);
    HBI_CHECK_STR_EQ(chunk, "\xEF\xBF\xBD"
                            "a");

    /* Encode options on tok_spm: add_special_tokens=false suppresses <s>. */
    hbi_token_sequence *seq = NULL;
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&seq, alloc), HBI_OK);
    HBI_CHECK_EQ_INT(
        hbi_tokenizer_manager_encode_with_options(spm_mgr, "hello", 5u, false, true, seq), HBI_OK);
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_count(seq), 1);
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_get(seq, 0u), (int)t_hello);

    /* 2. ByteLevel streaming decode & parse_special option on tok_bytelevel. */
    hbi_hf_tokenizer_spec *bl_spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load("tests/fixtures/tok_bytelevel", alloc, &bl_spec),
                     HBI_OK);
    hbi_tokenizer_manager *bl_mgr = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_manager_create(bl_spec, alloc, &bl_mgr), HBI_OK);

    const char *sample = "hello \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x98\x80";
    hbi_token_sequence_clear(seq);
    HBI_CHECK_EQ_INT(hbi_tokenizer_manager_encode(bl_mgr, sample, strlen(sample), seq), HBI_OK);
    hbi_decode_state_reset(st);
    full_len = 0u;
    for (uint32_t i = 0; i < hbi_token_sequence_count(seq); i++) {
        HBI_CHECK_EQ_INT(hbi_tokenizer_manager_decode_incremental(bl_mgr, st,
                                                                  hbi_token_sequence_get(seq, i),
                                                                  chunk, sizeof(chunk), &chunk_len),
                         HBI_OK);
        HBI_CHECK(hbi_utf8_validate((const uint8_t *)chunk, chunk_len));
        memcpy(full + full_len, chunk, chunk_len);
        full_len += chunk_len;
    }
    HBI_CHECK_EQ_INT(
        hbi_tokenizer_manager_decode_flush(bl_mgr, st, chunk, sizeof(chunk), &chunk_len), HBI_OK);
    HBI_CHECK_EQ_INT((int)chunk_len, 0);
    full[full_len] = '\0';
    HBI_CHECK_STR_EQ(full, sample);

    /* parse_special=true vs false via manager API. */
    const char *with_sp = "<|endoftext|>hi";
    hbi_token_sequence_clear(seq);
    HBI_CHECK_EQ_INT(hbi_tokenizer_manager_encode_with_options(bl_mgr, with_sp, strlen(with_sp),
                                                               false, true, seq),
                     HBI_OK);
    uint32_t count_parsed = hbi_token_sequence_count(seq);
    hbi_token_sequence_clear(seq);
    HBI_CHECK_EQ_INT(hbi_tokenizer_manager_encode_with_options(bl_mgr, with_sp, strlen(with_sp),
                                                               false, false, seq),
                     HBI_OK);
    HBI_CHECK(hbi_token_sequence_count(seq) > count_parsed);

    hbi_token_sequence_destroy(seq);
    hbi_decode_state_destroy(st);
    hbi_tokenizer_manager_destroy(bl_mgr);
    hbi_hf_tokenizer_spec_destroy(bl_spec);
    hbi_tokenizer_manager_destroy(spm_mgr);
    hbi_hf_tokenizer_spec_destroy(spm_spec);
}

static void write_bytelevel_test_json(const char *path, const char *norm_json,
                                      const char *pretok_json, const char *extra_vocab,
                                      const char *merges_json) {
    FILE *f = fopen(path, "wb");
    HBI_CHECK(f != NULL);
    fprintf(f,
            "{\"added_tokens\":[],"
            "\"normalizer\":%s,"
            "\"pre_tokenizer\":%s,"
            "\"post_processor\":null,"
            "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
            "\"trim_offsets\":true,\"use_regex\":false},"
            "\"model\":{\"type\":\"BPE\",\"vocab\":{",
            norm_json, pretok_json);
    for (int b = 0; b < 256; b++) {
        uint16_t cp = 0;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            cp = (uint16_t)b;
        } else {
            int n = 0;
            for (int k = 0; k < b; k++) {
                if (!((k >= 33 && k <= 126) || (k >= 161 && k <= 172) || (k >= 174 && k <= 255))) {
                    n++;
                }
            }
            cp = (uint16_t)(256 + n);
        }
        char sym[8];
        if (cp == '"') {
            snprintf(sym, sizeof(sym), "\\\"");
        } else if (cp == '\\') {
            snprintf(sym, sizeof(sym), "\\\\");
        } else if (cp <= 0x7Fu) {
            sym[0] = (char)cp;
            sym[1] = '\0';
        } else {
            sym[0] = (char)(0xC0u | (cp >> 6u));
            sym[1] = (char)(0x80u | (cp & 0x3Fu));
            sym[2] = '\0';
        }
        fprintf(f, "%s\"%s\":%d", b > 0 ? "," : "", sym, b);
    }
    if (extra_vocab && extra_vocab[0] != '\0') {
        fprintf(f, ",%s", extra_vocab);
    }
    fprintf(f, "},\"merges\":[%s]}}", merges_json ? merges_json : "");
    fclose(f);
}

static void test_nfc_and_digits_pipeline(void) {
    hbi_allocator *alloc = hbi_allocator_system();

    /* Direct Unicode NFC table checks. */
    HBI_CHECK_EQ_INT(hbi_unicode_ccc(0x0301u), 230);
    uint32_t d[2] = {0u, 0u};
    HBI_CHECK_EQ_INT((int)hbi_unicode_canonical_decomp(0x00E9u, d), 2);
    HBI_CHECK_EQ_INT((int)d[0], 0x0065);
    HBI_CHECK_EQ_INT((int)d[1], 0x0301);
    HBI_CHECK_EQ_INT((int)hbi_unicode_canonical_comp(0x0065u, 0x0301u), 0x00E9);

    /* NFC normalizer: NFD "cafe\u0301" encodes identically to NFC "café". */
    const char *nfc_path = HB_TEST_TMP_DIR "/tok_nfc_digits.json";
    write_bytelevel_test_json(
        nfc_path, "{\"type\":\"NFC\"}",
        "{\"type\":\"Sequence\",\"pretokenizers\":["
        "{\"type\":\"Digits\",\"individual_digits\":true},"
        "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,"
        "\"use_regex\":true}]}",
        "\"12\":256,\"\\u00c3\\u00a9\":257", "\"1 2\",\"\\u00c3 \\u00a9\"");

    hbi_hf_tokenizer_spec *spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load(nfc_path, alloc, &spec), HBI_OK);
    hbi_tokenizer_manager *mgr = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_manager_create(spec, alloc, &mgr), HBI_OK);

    hbi_token_sequence *seq_nfc = NULL;
    hbi_token_sequence *seq_nfd = NULL;
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&seq_nfc, alloc), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&seq_nfd, alloc), HBI_OK);

    const char *s_nfc = "caf\xC3\xA9";
    const char *s_nfd = "cafe\xCC\x81";
    HBI_CHECK_EQ_INT(
        hbi_tokenizer_manager_encode_with_options(mgr, s_nfc, strlen(s_nfc), false, true, seq_nfc),
        HBI_OK);
    HBI_CHECK_EQ_INT(
        hbi_tokenizer_manager_encode_with_options(mgr, s_nfd, strlen(s_nfd), false, true, seq_nfd),
        HBI_OK);
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_count(seq_nfc),
                     (int)hbi_token_sequence_count(seq_nfd));
    for (uint32_t i = 0; i < hbi_token_sequence_count(seq_nfc); i++) {
        HBI_CHECK_EQ_INT((int)hbi_token_sequence_get(seq_nfc, i),
                         (int)hbi_token_sequence_get(seq_nfd, i));
    }

    /* Digits individual_digits=true prevents "1 2" merge across "12". */
    hbi_token_sequence_clear(seq_nfc);
    HBI_CHECK_EQ_INT(
        hbi_tokenizer_manager_encode_with_options(mgr, "a12b", 4u, false, true, seq_nfc), HBI_OK);
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_count(seq_nfc), 4);
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_get(seq_nfc, 1), (int)'1');
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_get(seq_nfc, 2), (int)'2');

    hbi_token_sequence_destroy(seq_nfc);
    hbi_token_sequence_destroy(seq_nfd);
    hbi_tokenizer_manager_destroy(mgr);
    hbi_hf_tokenizer_spec_destroy(spec);
}

/* ── main ─────────────────────────────────────────────────────────────────── */

int main(void) {
    HBI_TEST_BEGIN("tokenizer");

    /* UTF-8. */
    HBI_RUN(test_utf8_seq_len);
    HBI_RUN(test_utf8_decode_ascii);
    HBI_RUN(test_utf8_decode_multibyte);
    HBI_RUN(test_utf8_decode_invalid);
    HBI_RUN(test_utf8_encode_roundtrip);
    HBI_RUN(test_utf8_validate);

    /* Special token types. */
    HBI_RUN(test_special_token_type_str);

    /* Token sequence. */
    HBI_RUN(test_token_sequence_basic);
    HBI_RUN(test_token_sequence_grow);

    /* Vocabulary. */
    HBI_RUN(test_vocabulary_basic);
    HBI_RUN(test_vocabulary_special_tokens);
    HBI_RUN(test_vocabulary_duplicates);
    HBI_RUN(test_vocabulary_validate);
    HBI_RUN(test_vocabulary_large);

    /* Decode state. */
    HBI_RUN(test_decode_state);

    /* Registry. */
    HBI_RUN(test_registry_basic);
    HBI_RUN(test_registry_invalid);

    /* Manager. */
    HBI_RUN(test_manager_encode_decode);
    HBI_RUN(test_manager_empty_input);
    HBI_RUN(test_manager_incremental_encode);
    HBI_RUN(test_manager_incremental_decode);
    HBI_RUN(test_manager_statistics);
    HBI_RUN(test_manager_reset);

    /* Error handling. */
    HBI_RUN(test_null_args);

    /* Selftest. */
    HBI_RUN(test_selftest);

    /* PROMT 15: scalability + HF tokenizer.json loader. */
    HBI_RUN(test_vocabulary_300k_scale);
    HBI_RUN(test_hf_load_tok_bytelevel);
    HBI_RUN(test_hf_load_tok_spm);
    HBI_RUN(test_hf_load_metaspace_and_unsupported);

    /* PROMT 16: byte-level BPE encode/decode core. */
    HBI_RUN(test_bpe_expected_cases);
    HBI_RUN(test_bpe_ignore_merges_and_skip_special);
    HBI_RUN(test_bpe_utf8_roundtrip_1000);
    HBI_RUN(test_bpe_throughput_1mb);

    /* PROMT 17: Unicode tables, regex-free pre-tokenizers, added-token splitting. */
    HBI_RUN(test_unicode_tables);
    HBI_RUN(test_pretok_scanners_oracle);
    HBI_RUN(test_added_token_splitting_and_flags);

    /* PROMT 18: SentencePiece-style BPE, Metaspace, byte fallback. */
    HBI_RUN(test_spm_expected_cases_and_roundtrip);
    HBI_RUN(test_spm_metaspace_and_byte_fallback_off);

    /* PROMT 19: Streaming UTF-8 decode & encode options. */
    HBI_RUN(test_streaming_decode_and_encode_options);
    HBI_RUN(test_nfc_and_digits_pipeline);

    return HBI_TEST_END();
}
