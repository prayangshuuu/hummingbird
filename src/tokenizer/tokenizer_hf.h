/* tokenizer_hf.h — HuggingFace tokenizer.json & tokenizer_config.json loader (PROMT 15).
 *
 * Parses vocabulary, BPE merges (both string and pair-array formats), added/special
 * tokens, pipeline descriptors (normalizer, pre_tokenizer, post_processor, decoder),
 * and tokenizer_config.json settings into `hbi_hf_tokenizer_spec`.
 */
#ifndef HB_TOKENIZER_HF_H
#define HB_TOKENIZER_HF_H

#include "common/common.h"
#include "memory/memory.h"
#include "tokenizer/tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum hbi_hf_step_kind {
    HBI_HF_STEP_NONE = 0,
    HBI_HF_STEP_SEQUENCE,
    HBI_HF_STEP_BYTE_LEVEL,
    HBI_HF_STEP_SPLIT,
    HBI_HF_STEP_METASPACE,
    HBI_HF_STEP_NFC,
    HBI_HF_STEP_PREPEND,
    HBI_HF_STEP_REPLACE,
    HBI_HF_STEP_BYTE_FALLBACK,
    HBI_HF_STEP_FUSE,
    HBI_HF_STEP_STRIP,
    HBI_HF_STEP_DIGITS
} hbi_hf_step_kind;

typedef enum hbi_hf_split_pattern_id {
    HBI_HF_PAT_NONE = 0,
    HBI_HF_PAT_GPT2,
    HBI_HF_PAT_LLAMA3,
    HBI_HF_PAT_QWEN2,
    HBI_HF_PAT_OTHER
} hbi_hf_split_pattern_id;

typedef enum hbi_hf_prepend_scheme {
    HBI_HF_PREPEND_ALWAYS = 0,
    HBI_HF_PREPEND_FIRST,
    HBI_HF_PREPEND_NEVER
} hbi_hf_prepend_scheme;

typedef struct hbi_hf_pipeline_step {
    hbi_hf_step_kind kind;

    /* ByteLevel options */
    bool add_prefix_space;
    bool trim_offsets;
    bool use_regex;

    /* Split options */
    char *pattern;
    hbi_hf_split_pattern_id pattern_id;
    char *split_behavior;
    bool split_invert;

    /* Metaspace options */
    char *replacement;
    hbi_hf_prepend_scheme prepend_scheme;
    bool split_flag;

    /* Prepend options */
    char *prepend_str;

    /* Replace options */
    char *replace_pattern;
    bool replace_is_regex;
    char *replace_content;

    /* Strip options */
    char *strip_content;
    uint32_t strip_start;
    uint32_t strip_stop;

    /* Digits options */
    bool individual_digits;

    /* Sequence options */
    struct hbi_hf_pipeline_step *children;
    size_t num_children;
} hbi_hf_pipeline_step;

typedef struct hbi_hf_added_token {
    uint32_t id;
    char *content;
    size_t content_len;
    bool special;
    bool lstrip;
    bool rstrip;
    bool normalized;
    bool single_word;
} hbi_hf_added_token;

typedef struct hbi_bpe_merge_entry {
    uint64_t pair_key; /* ((uint64_t)id_a << 32) | id_b */
    uint32_t rank;
    uint32_t merged_id;
    bool occupied;
} hbi_bpe_merge_entry;

typedef struct hbi_hf_tokenizer_spec hbi_hf_tokenizer_spec;

typedef struct hbi_hf_tokenizer_vtable {
    hbi_tokenizer vtable;
    const hbi_hf_tokenizer_spec *spec;
} hbi_hf_tokenizer_vtable;

typedef struct hbi_hf_added_trie hbi_hf_added_trie;

struct hbi_hf_tokenizer_spec {
    hbi_hf_tokenizer_vtable bpe_handle;
    hbi_allocator *allocator;
    hbi_vocabulary *vocab;
    hbi_hf_added_trie *added_trie;

    char *model_type;
    bool byte_fallback;
    bool ignore_merges;
    char *unk_token;
    uint32_t unk_id;

    /* 64-bit pair-keyed merge hash table: (id_a, id_b) -> (rank, merged_id). */
    hbi_bpe_merge_entry *merge_table;
    size_t merge_table_cap;
    uint32_t merge_count;

    hbi_hf_added_token *added_tokens;
    size_t num_added_tokens;

    hbi_hf_pipeline_step normalizer;
    hbi_hf_pipeline_step pre_tokenizer;
    hbi_hf_pipeline_step decoder;

    /* Post-processor TemplateProcessing BOS/EOS info */
    bool post_has_bos;
    uint32_t post_bos_id;
    char *post_bos_token;
    bool post_has_eos;
    uint32_t post_eos_id;
    char *post_eos_token;

    /* From optional tokenizer_config.json */
    char *cfg_bos_token;
    uint32_t cfg_bos_id;
    char *cfg_eos_token;
    uint32_t cfg_eos_id;
    bool cfg_add_bos_token;
    bool cfg_add_eos_token;
    char *chat_template;
};

typedef struct hbi_hf_bpe_cache hbi_hf_bpe_cache;

/* Load tokenizer.json (and sibling tokenizer_config.json if present) from a model
 * directory or direct tokenizer.json file path. */
hbi_status hbi_tokenizer_hf_load(const char *path_or_dir, hbi_allocator *allocator,
                                 hbi_hf_tokenizer_spec **out);

/* Destroy an hbi_hf_tokenizer_spec and all owned allocations. NULL-safe. */
void hbi_hf_tokenizer_spec_destroy(hbi_hf_tokenizer_spec *spec);

/* Look up merge rank and resulting token ID for adjacent pair (id_a, id_b). */
bool hbi_hf_merge_lookup(const hbi_hf_tokenizer_spec *spec, uint32_t id_a, uint32_t id_b,
                         uint32_t *out_rank, uint32_t *out_merged_id);

/* Register / retrieve the global "hf_bpe" tokenizer vtable. */
hbi_status hbi_tokenizer_hf_bpe_register(void);
const hbi_tokenizer *hbi_tokenizer_hf_bpe_get(void);

/* Create a tokenizer manager bound to a loaded hbi_hf_tokenizer_spec.
 * `spec` is borrowed and must outlive the returned manager. */
hbi_status hbi_tokenizer_hf_manager_create(const hbi_hf_tokenizer_spec *spec,
                                           hbi_allocator *allocator,
                                           hbi_tokenizer_manager **out_mgr);

/* Retrieve the borrowed hbi_hf_tokenizer_spec from an hf_bpe manager, or NULL. */
const hbi_hf_tokenizer_spec *hbi_tokenizer_hf_from_manager(const hbi_tokenizer_manager *mgr);

/* Optional bounded chunk cache for fast repeated chunk encoding. */
hbi_status hbi_bpe_cache_create(hbi_allocator *allocator, hbi_hf_bpe_cache **out);
void hbi_bpe_cache_destroy(hbi_hf_bpe_cache *cache);

/* Encode a single raw UTF-8 chunk via GPT-2 byte-level BPE (O(n log n) min-heap merges). */
hbi_status hbi_bpe_encode_chunk(const hbi_hf_tokenizer_spec *spec, const uint8_t *chunk, size_t len,
                                hbi_hf_bpe_cache *cache, hbi_token_sequence *out_ids);

/* Encode a single UTF-8 chunk via character-level SentencePiece BPE with byte fallback / unk. */
hbi_status hbi_spm_encode_chunk(const hbi_hf_tokenizer_spec *spec, const uint8_t *chunk, size_t len,
                                hbi_token_sequence *out_ids);

/* Decode byte-level or SPM BPE token IDs back to UTF-8 text (dispatches by spec->decoder). */
hbi_status hbi_bpe_decode(const hbi_hf_tokenizer_spec *spec, const hbi_token_id *tokens,
                          uint32_t token_count, bool skip_special, char *out_text,
                          size_t out_capacity, size_t *out_len);

/* Auto-detect whether loaded spec uses SentencePiece/character BPE mode. */
bool hbi_hf_spec_is_spm(const hbi_hf_tokenizer_spec *spec);

/* Pre-tokenization & added-token splitting (PROMT 17). */
typedef hbi_status (*hbi_pretok_chunk_fn)(const char *chunk, size_t len, void *ud);

hbi_status hbi_pretok_split_pattern(hbi_hf_split_pattern_id pat_id, const char *raw_pat,
                                    const char *text, size_t len, hbi_pretok_chunk_fn cb, void *ud);

/* Encode full text using the spec's pipeline + added-token trie. */
hbi_status hbi_hf_encode_with_options(const hbi_hf_tokenizer_spec *spec, const char *text,
                                      size_t len, hbi_hf_bpe_cache *cache, bool add_special_tokens,
                                      bool parse_special, hbi_token_sequence *out_seq);

/* Build/destroy the added-token trie stored on spec (internal). */
hbi_status hbi_hf_added_trie_build(hbi_hf_tokenizer_spec *spec);
void hbi_hf_added_trie_destroy(hbi_allocator *a, hbi_hf_added_trie *trie);

/* Exposed for internal initialization & manager option forwarding. */
hbi_status hbi_hf_bpe_init_handle(hbi_hf_tokenizer_spec *spec);
hbi_status hbi_hf_vtable_encode_with_options(const hbi_tokenizer *self, const char *text,
                                             size_t text_len, bool add_special_tokens,
                                             bool parse_special, hbi_token_sequence *out_seq);
hbi_status hbi_hf_vtable_decode_with_options(const hbi_tokenizer *self, const hbi_token_id *tokens,
                                             uint32_t token_count, bool skip_special_tokens,
                                             char *out_text, size_t out_capacity, size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* HB_TOKENIZER_HF_H */
