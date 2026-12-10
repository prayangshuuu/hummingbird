/* tokenizer_hf.c — HuggingFace tokenizer.json & tokenizer_config.json loader (PROMT 15). */
#include "tokenizer/tokenizer_hf.h"

#include "platform/platform.h"
#include "json/json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Known HF Split regex pattern strings. */
static const char *const k_pat_gpt2 =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";
static const char *const k_pat_llama3 =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char *const k_pat_qwen2 =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static char *dup_str_n(hbi_allocator *a, const char *s, size_t len) {
    if (!s) {
        return NULL;
    }
    char *p = (char *)hbi_alloc(a, len + 1u, 0, HBI_MEM_GENERAL);
    if (!p) {
        return NULL;
    }
    memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

static char *dup_str(hbi_allocator *a, const char *s) {
    return s ? dup_str_n(a, s, strlen(s)) : NULL;
}

static uint64_t hash_pair(uint64_t key) {
    key += 0x9E3779B97F4A7C15ULL;
    key = (key ^ (key >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    key = (key ^ (key >> 27u)) * 0x94D049BB133111EBULL;
    return key ^ (key >> 31u);
}

static size_t next_pow2(size_t n) {
    size_t cap = 16u;
    while (cap < n) {
        cap *= 2u;
    }
    return cap;
}

static void free_pipeline_step(hbi_allocator *a, hbi_hf_pipeline_step *step) {
    if (!step) {
        return;
    }
    hbi_free(a, step->pattern);
    hbi_free(a, step->split_behavior);
    hbi_free(a, step->replacement);
    hbi_free(a, step->prepend_str);
    hbi_free(a, step->replace_pattern);
    hbi_free(a, step->replace_content);
    hbi_free(a, step->strip_content);
    if (step->children) {
        for (size_t i = 0; i < step->num_children; i++) {
            free_pipeline_step(a, &step->children[i]);
        }
        hbi_free(a, step->children);
    }
    memset(step, 0, sizeof(*step));
}

void hbi_hf_tokenizer_spec_destroy(hbi_hf_tokenizer_spec *spec) {
    if (!spec) {
        return;
    }
    hbi_allocator *a = spec->allocator;
    hbi_hf_added_trie_destroy(a, spec->added_trie);
    hbi_vocabulary_destroy(spec->vocab);
    hbi_free(a, spec->model_type);
    hbi_free(a, spec->unk_token);
    hbi_free(a, spec->merge_table);
    if (spec->added_tokens) {
        for (size_t i = 0; i < spec->num_added_tokens; i++) {
            hbi_free(a, spec->added_tokens[i].content);
        }
        hbi_free(a, spec->added_tokens);
    }
    free_pipeline_step(a, &spec->normalizer);
    free_pipeline_step(a, &spec->pre_tokenizer);
    free_pipeline_step(a, &spec->decoder);
    hbi_free(a, spec->post_bos_token);
    hbi_free(a, spec->post_eos_token);
    hbi_free(a, spec->cfg_bos_token);
    hbi_free(a, spec->cfg_eos_token);
    hbi_free(a, spec->chat_template);
    hbi_free(a, spec);
}

/* ── Pipeline descriptor parser ──────────────────────────────────────────── */

static hbi_hf_split_pattern_id classify_split_pattern(const char *pat) {
    if (!pat) {
        return HBI_HF_PAT_NONE;
    }
    if (strcmp(pat, k_pat_gpt2) == 0) {
        return HBI_HF_PAT_GPT2;
    }
    if (strcmp(pat, k_pat_llama3) == 0) {
        return HBI_HF_PAT_LLAMA3;
    }
    if (strcmp(pat, k_pat_qwen2) == 0) {
        return HBI_HF_PAT_QWEN2;
    }
    return HBI_HF_PAT_OTHER;
}

static bool json_get_bool_default(const hbi_json_value *obj, const char *key, bool def_val) {
    const hbi_json_value *v = hbi_json_object_get(obj, key);
    return hbi_json_is_bool(v) ? hbi_json_as_bool(v) : def_val;
}

static hbi_status parse_pattern_field(hbi_allocator *a, const hbi_json_value *obj, char **out_pat,
                                      bool *out_is_regex) {
    const hbi_json_value *pat = hbi_json_object_get(obj, "pattern");
    if (!pat) {
        *out_pat = NULL;
        if (out_is_regex) {
            *out_is_regex = false;
        }
        return HBI_OK;
    }
    if (hbi_json_is_string(pat)) {
        *out_pat = dup_str(a, hbi_json_as_string(pat));
        if (out_is_regex) {
            *out_is_regex = false;
        }
        return *out_pat ? HBI_OK : HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: pattern OOM");
    }
    if (!hbi_json_is_object(pat)) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "tokenizer_hf: invalid pattern object");
    }
    const hbi_json_value *rx = hbi_json_object_get(pat, "Regex");
    const hbi_json_value *st = hbi_json_object_get(pat, "String");
    if (hbi_json_is_string(rx)) {
        *out_pat = dup_str(a, hbi_json_as_string(rx));
        if (out_is_regex) {
            *out_is_regex = true;
        }
        return *out_pat ? HBI_OK : HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: regex OOM");
    }
    if (hbi_json_is_string(st)) {
        *out_pat = dup_str(a, hbi_json_as_string(st));
        if (out_is_regex) {
            *out_is_regex = false;
        }
        return *out_pat ? HBI_OK : HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: string pat OOM");
    }
    return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "tokenizer_hf: unsupported pattern variant");
}

static hbi_status parse_pipeline_step(hbi_allocator *a, const hbi_json_value *node,
                                      const char *role, const char *seq_key,
                                      hbi_hf_pipeline_step *out) {
    memset(out, 0, sizeof(*out));
    if (!node || hbi_json_kind_of(node) == HBI_JSON_NULL) {
        out->kind = HBI_HF_STEP_NONE;
        return HBI_OK;
    }
    if (!hbi_json_is_object(node)) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "tokenizer_hf: %s is not a JSON object", role);
    }
    const char *type = hbi_json_as_string(hbi_json_object_get(node, "type"));
    if (!type) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "tokenizer_hf: %s missing 'type'", role);
    }

    if (strcmp(type, "Sequence") == 0) {
        out->kind = HBI_HF_STEP_SEQUENCE;
        const hbi_json_value *arr = hbi_json_object_get(node, seq_key);
        if (!arr) {
            /* Some exporters omit empty sequences or use generic key fallback */
            return HBI_OK;
        }
        if (!hbi_json_is_array(arr)) {
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "tokenizer_hf: %s Sequence '%s' not array",
                                role, seq_key);
        }
        size_t n = hbi_json_array_count(arr);
        if (n > 0) {
            out->children = (hbi_hf_pipeline_step *)hbi_alloc(a, n * sizeof(hbi_hf_pipeline_step),
                                                              8, HBI_MEM_GENERAL);
            if (!out->children) {
                return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: Sequence alloc failed");
            }
            memset(out->children, 0, n * sizeof(hbi_hf_pipeline_step));
            out->num_children = n;
            for (size_t i = 0; i < n; i++) {
                hbi_status st = parse_pipeline_step(a, hbi_json_array_at(arr, i), role, seq_key,
                                                    &out->children[i]);
                if (st != HBI_OK) {
                    free_pipeline_step(a, out);
                    return st;
                }
            }
        }
        return HBI_OK;
    }

    if (strcmp(type, "ByteLevel") == 0) {
        out->kind = HBI_HF_STEP_BYTE_LEVEL;
        out->add_prefix_space = json_get_bool_default(node, "add_prefix_space", false);
        out->trim_offsets = json_get_bool_default(node, "trim_offsets", true);
        out->use_regex = json_get_bool_default(node, "use_regex", true);
        return HBI_OK;
    }

    if (strcmp(type, "Split") == 0) {
        out->kind = HBI_HF_STEP_SPLIT;
        bool is_regex = false;
        hbi_status st = parse_pattern_field(a, node, &out->pattern, &is_regex);
        if (st != HBI_OK) {
            free_pipeline_step(a, out);
            return st;
        }
        out->pattern_id = is_regex ? classify_split_pattern(out->pattern) : HBI_HF_PAT_OTHER;
        const char *beh = hbi_json_as_string(hbi_json_object_get(node, "behavior"));
        if (beh) {
            out->split_behavior = dup_str(a, beh);
            if (!out->split_behavior) {
                free_pipeline_step(a, out);
                return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: Split behavior OOM");
            }
        }
        out->split_invert = json_get_bool_default(node, "invert", false);
        return HBI_OK;
    }

    if (strcmp(type, "Metaspace") == 0) {
        out->kind = HBI_HF_STEP_METASPACE;
        const char *rep = hbi_json_as_string(hbi_json_object_get(node, "replacement"));
        out->replacement = dup_str(a, rep ? rep : "\xE2\x96\x81");
        if (!out->replacement) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: Metaspace OOM");
        }
        const char *scheme = hbi_json_as_string(hbi_json_object_get(node, "prepend_scheme"));
        if (scheme) {
            if (strcmp(scheme, "always") == 0) {
                out->prepend_scheme = HBI_HF_PREPEND_ALWAYS;
            } else if (strcmp(scheme, "first") == 0) {
                out->prepend_scheme = HBI_HF_PREPEND_FIRST;
            } else if (strcmp(scheme, "never") == 0) {
                out->prepend_scheme = HBI_HF_PREPEND_NEVER;
            } else {
                free_pipeline_step(a, out);
                return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0,
                                    "tokenizer_hf: unsupported Metaspace prepend_scheme '%s'",
                                    scheme);
            }
        } else {
            bool add_ps = json_get_bool_default(node, "add_prefix_space", true);
            out->prepend_scheme = add_ps ? HBI_HF_PREPEND_ALWAYS : HBI_HF_PREPEND_NEVER;
        }
        out->split_flag = json_get_bool_default(node, "split", true);
        return HBI_OK;
    }

    if (strcmp(type, "NFC") == 0) {
        out->kind = HBI_HF_STEP_NFC;
        return HBI_OK;
    }

    if (strcmp(type, "Prepend") == 0) {
        out->kind = HBI_HF_STEP_PREPEND;
        const char *p = hbi_json_as_string(hbi_json_object_get(node, "prepend"));
        out->prepend_str = dup_str(a, p ? p : "");
        return out->prepend_str ? HBI_OK : HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: Prepend OOM");
    }

    if (strcmp(type, "Replace") == 0) {
        out->kind = HBI_HF_STEP_REPLACE;
        hbi_status st = parse_pattern_field(a, node, &out->replace_pattern, &out->replace_is_regex);
        if (st != HBI_OK) {
            free_pipeline_step(a, out);
            return st;
        }
        const char *cnt = hbi_json_as_string(hbi_json_object_get(node, "content"));
        out->replace_content = dup_str(a, cnt ? cnt : "");
        if (!out->replace_content) {
            free_pipeline_step(a, out);
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: Replace OOM");
        }
        return HBI_OK;
    }

    if (strcmp(type, "ByteFallback") == 0) {
        out->kind = HBI_HF_STEP_BYTE_FALLBACK;
        return HBI_OK;
    }
    if (strcmp(type, "Fuse") == 0) {
        out->kind = HBI_HF_STEP_FUSE;
        return HBI_OK;
    }
    if (strcmp(type, "Strip") == 0) {
        out->kind = HBI_HF_STEP_STRIP;
        const char *cnt = hbi_json_as_string(hbi_json_object_get(node, "content"));
        out->strip_content = dup_str(a, cnt ? cnt : " ");
        if (!out->strip_content) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: Strip OOM");
        }
        int64_t v = 0;
        if (hbi_json_as_int(hbi_json_object_get(node, "start"), &v) == HBI_OK && v >= 0) {
            out->strip_start = (uint32_t)v;
        }
        if (hbi_json_as_int(hbi_json_object_get(node, "stop"), &v) == HBI_OK && v >= 0) {
            out->strip_stop = (uint32_t)v;
        }
        return HBI_OK;
    }
    if (strcmp(type, "Digits") == 0) {
        out->kind = HBI_HF_STEP_DIGITS;
        out->individual_digits = json_get_bool_default(node, "individual_digits", false);
        return HBI_OK;
    }

    return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0, "tokenizer_hf: unsupported %s type '%s'", role,
                        type);
}

/* ── Post-processor parser ───────────────────────────────────────────────── */

static hbi_status parse_template_processing(hbi_hf_tokenizer_spec *spec, const hbi_json_value *tp) {
    const hbi_json_value *single = hbi_json_object_get(tp, "single");
    const hbi_json_value *specials = hbi_json_object_get(tp, "special_tokens");
    if (!hbi_json_is_array(single)) {
        return HBI_OK;
    }
    bool seen_seq_a = false;
    size_t n = hbi_json_array_count(single);
    for (size_t i = 0; i < n; i++) {
        const hbi_json_value *elem = hbi_json_array_at(single, i);
        if (!hbi_json_is_object(elem)) {
            continue;
        }
        const hbi_json_value *seq = hbi_json_object_get(elem, "Sequence");
        if (hbi_json_is_object(seq)) {
            const char *sid = hbi_json_as_string(hbi_json_object_get(seq, "id"));
            if (sid && strcmp(sid, "A") == 0) {
                seen_seq_a = true;
            }
            continue;
        }
        const hbi_json_value *st_obj = hbi_json_object_get(elem, "SpecialToken");
        if (hbi_json_is_object(st_obj)) {
            const char *tok_name = hbi_json_as_string(hbi_json_object_get(st_obj, "id"));
            if (!tok_name) {
                continue;
            }
            uint32_t tok_id = hbi_vocabulary_lookup(spec->vocab, tok_name);
            if (hbi_json_is_object(specials)) {
                const hbi_json_value *entry = hbi_json_object_get(specials, tok_name);
                const hbi_json_value *ids_arr = hbi_json_object_get(entry, "ids");
                int64_t parsed_id = 0;
                if (hbi_json_is_array(ids_arr) && hbi_json_array_count(ids_arr) > 0 &&
                    hbi_json_as_int(hbi_json_array_at(ids_arr, 0), &parsed_id) == HBI_OK &&
                    parsed_id >= 0) {
                    tok_id = (uint32_t)parsed_id;
                }
            }
            if (!seen_seq_a && !spec->post_has_bos && tok_id != HBI_TOKEN_INVALID_ID) {
                spec->post_has_bos = true;
                spec->post_bos_id = tok_id;
                spec->post_bos_token = dup_str(spec->allocator, tok_name);
                if (!spec->post_bos_token) {
                    return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: post BOS OOM");
                }
            } else if (seen_seq_a && !spec->post_has_eos && tok_id != HBI_TOKEN_INVALID_ID) {
                spec->post_has_eos = true;
                spec->post_eos_id = tok_id;
                spec->post_eos_token = dup_str(spec->allocator, tok_name);
                if (!spec->post_eos_token) {
                    return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: post EOS OOM");
                }
            }
        }
    }
    return HBI_OK;
}

static hbi_status parse_post_processor(hbi_hf_tokenizer_spec *spec, const hbi_json_value *pp) {
    if (!pp || hbi_json_kind_of(pp) == HBI_JSON_NULL) {
        return HBI_OK;
    }
    if (!hbi_json_is_object(pp)) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "tokenizer_hf: post_processor not object");
    }
    const char *type = hbi_json_as_string(hbi_json_object_get(pp, "type"));
    if (!type) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "tokenizer_hf: post_processor missing type");
    }
    if (strcmp(type, "ByteLevel") == 0) {
        return HBI_OK;
    }
    if (strcmp(type, "TemplateProcessing") == 0) {
        return parse_template_processing(spec, pp);
    }
    if (strcmp(type, "Sequence") == 0) {
        const hbi_json_value *procs = hbi_json_object_get(pp, "processors");
        if (!hbi_json_is_array(procs)) {
            return HBI_OK;
        }
        size_t n = hbi_json_array_count(procs);
        for (size_t i = 0; i < n; i++) {
            hbi_status st = parse_post_processor(spec, hbi_json_array_at(procs, i));
            if (st != HBI_OK) {
                return st;
            }
        }
        return HBI_OK;
    }
    if (strcmp(type, "RobertaProcessing") == 0 || strcmp(type, "BertProcessing") == 0) {
        return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0,
                            "tokenizer_hf: unsupported post_processor type '%s'", type);
    }
    return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0,
                        "tokenizer_hf: unsupported post_processor type '%s'", type);
}

/* ── Merges hash table ───────────────────────────────────────────────────── */

static void insert_merge(hbi_hf_tokenizer_spec *spec, uint32_t id_a, uint32_t id_b, uint32_t rank,
                         uint32_t merged_id) {
    uint64_t key = ((uint64_t)id_a << 32u) | (uint64_t)id_b;
    size_t cap = spec->merge_table_cap;
    size_t idx = (size_t)(hash_pair(key) & (uint64_t)(cap - 1u));
    for (size_t i = 0; i < cap; i++) {
        size_t slot = (idx + i) & (cap - 1u);
        if (!spec->merge_table[slot].occupied) {
            spec->merge_table[slot].pair_key = key;
            spec->merge_table[slot].rank = rank;
            spec->merge_table[slot].merged_id = merged_id;
            spec->merge_table[slot].occupied = true;
            spec->merge_count++;
            return;
        }
        if (spec->merge_table[slot].pair_key == key) {
            return; /* keep first / lowest rank */
        }
    }
}

bool hbi_hf_merge_lookup(const hbi_hf_tokenizer_spec *spec, uint32_t id_a, uint32_t id_b,
                         uint32_t *out_rank, uint32_t *out_merged_id) {
    if (!spec || !spec->merge_table || spec->merge_table_cap == 0) {
        return false;
    }
    uint64_t key = ((uint64_t)id_a << 32u) | (uint64_t)id_b;
    size_t cap = spec->merge_table_cap;
    size_t idx = (size_t)(hash_pair(key) & (uint64_t)(cap - 1u));
    for (size_t i = 0; i < cap; i++) {
        size_t slot = (idx + i) & (cap - 1u);
        if (!spec->merge_table[slot].occupied) {
            return false;
        }
        if (spec->merge_table[slot].pair_key == key) {
            if (out_rank) {
                *out_rank = spec->merge_table[slot].rank;
            }
            if (out_merged_id) {
                *out_merged_id = spec->merge_table[slot].merged_id;
            }
            return true;
        }
    }
    return false;
}

static hbi_status parse_merges(hbi_hf_tokenizer_spec *spec, const hbi_json_value *merges_val) {
    if (!merges_val || hbi_json_kind_of(merges_val) == HBI_JSON_NULL) {
        return HBI_OK;
    }
    if (!hbi_json_is_array(merges_val)) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "tokenizer_hf: model.merges is not an array");
    }
    size_t n = hbi_json_array_count(merges_val);
    if (n == 0) {
        return HBI_OK;
    }

    size_t cap = next_pow2(n * 2u);
    spec->merge_table = (hbi_bpe_merge_entry *)hbi_alloc(
        spec->allocator, cap * sizeof(hbi_bpe_merge_entry), 8, HBI_MEM_GENERAL);
    if (!spec->merge_table) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: merges table OOM");
    }
    memset(spec->merge_table, 0, cap * sizeof(hbi_bpe_merge_entry));
    spec->merge_table_cap = cap;

    size_t concat_cap = 512u;
    char *concat_buf = (char *)hbi_alloc(spec->allocator, concat_cap, 0, HBI_MEM_SCRATCH);
    if (!concat_buf) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: concat scratch OOM");
    }

    for (size_t rank = 0; rank < n; rank++) {
        const hbi_json_value *item = hbi_json_array_at(merges_val, rank);
        const char *a_str = NULL;
        size_t a_len = 0;
        const char *b_str = NULL;
        size_t b_len = 0;

        if (hbi_json_is_string(item)) {
            const char *s = hbi_json_as_string(item);
            const char *sp = strchr(s, ' ');
            if (!sp || sp == s || sp[1] == '\0' || strchr(sp + 1, ' ') != NULL) {
                hbi_free(spec->allocator, concat_buf);
                return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                    "tokenizer_hf: bad string merge entry at rank %zu", rank);
            }
            a_str = s;
            a_len = (size_t)(sp - s);
            b_str = sp + 1;
            b_len = strlen(b_str);
        } else if (hbi_json_is_array(item) && hbi_json_array_count(item) == 2u) {
            a_str = hbi_json_as_string(hbi_json_array_at(item, 0));
            b_str = hbi_json_as_string(hbi_json_array_at(item, 1));
            if (!a_str || !b_str || a_str[0] == '\0' || b_str[0] == '\0') {
                hbi_free(spec->allocator, concat_buf);
                return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                    "tokenizer_hf: bad pair merge entry at rank %zu", rank);
            }
            a_len = strlen(a_str);
            b_len = strlen(b_str);
        } else {
            hbi_free(spec->allocator, concat_buf);
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                "tokenizer_hf: invalid merge format at rank %zu", rank);
        }

        if (a_len + b_len + 1u > concat_cap) {
            size_t ncap = a_len + b_len + 1u;
            char *nb = (char *)hbi_realloc(spec->allocator, concat_buf, ncap, 0, HBI_MEM_SCRATCH);
            if (!nb) {
                hbi_free(spec->allocator, concat_buf);
                return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: merge concat OOM");
            }
            concat_buf = nb;
            concat_cap = ncap;
        }

        /* Look up piece A (needs NUL-terminated copy when parsed from "a b" string). */
        memcpy(concat_buf, a_str, a_len);
        concat_buf[a_len] = '\0';
        hbi_token_id id_a = hbi_vocabulary_lookup(spec->vocab, concat_buf);

        memcpy(concat_buf, b_str, b_len);
        concat_buf[b_len] = '\0';
        hbi_token_id id_b = hbi_vocabulary_lookup(spec->vocab, concat_buf);

        memcpy(concat_buf, a_str, a_len);
        memcpy(concat_buf + a_len, b_str, b_len);
        concat_buf[a_len + b_len] = '\0';
        hbi_token_id merged_id = hbi_vocabulary_lookup(spec->vocab, concat_buf);

        if (id_a != HBI_TOKEN_INVALID_ID && id_b != HBI_TOKEN_INVALID_ID &&
            merged_id != HBI_TOKEN_INVALID_ID) {
            insert_merge(spec, id_a, id_b, (uint32_t)rank, merged_id);
        }
    }

    hbi_free(spec->allocator, concat_buf);
    return HBI_OK;
}

/* ── tokenizer_config.json reader ────────────────────────────────────────── */

static char *extract_config_token_str(hbi_allocator *a, const hbi_json_value *v) {
    if (!v || hbi_json_kind_of(v) == HBI_JSON_NULL) {
        return NULL;
    }
    if (hbi_json_is_string(v)) {
        return dup_str(a, hbi_json_as_string(v));
    }
    if (hbi_json_is_object(v)) {
        const char *c = hbi_json_as_string(hbi_json_object_get(v, "content"));
        return dup_str(a, c);
    }
    return NULL;
}

static void parse_tokenizer_config(hbi_hf_tokenizer_spec *spec, const char *cfg_path) {
    hbi_file_map *map = NULL;
    if (hbi_file_map_open(&map, cfg_path) != HBI_OK) {
        return; /* tokenizer_config.json is optional */
    }
    const char *text = (const char *)hbi_file_map_data(map);
    size_t len = hbi_file_map_size(map);
    if (!text || len == 0) {
        hbi_file_map_close(map);
        return;
    }
    hbi_json_value *root = NULL;
    if (hbi_json_parse(text, len, spec->allocator, &root) != HBI_OK) {
        hbi_file_map_close(map);
        return;
    }
    hbi_file_map_close(map);

    if (hbi_json_is_object(root)) {
        spec->cfg_bos_token =
            extract_config_token_str(spec->allocator, hbi_json_object_get(root, "bos_token"));
        if (spec->cfg_bos_token) {
            spec->cfg_bos_id = hbi_vocabulary_lookup(spec->vocab, spec->cfg_bos_token);
        }
        spec->cfg_eos_token =
            extract_config_token_str(spec->allocator, hbi_json_object_get(root, "eos_token"));
        if (spec->cfg_eos_token) {
            spec->cfg_eos_id = hbi_vocabulary_lookup(spec->vocab, spec->cfg_eos_token);
        }
        spec->cfg_add_bos_token = json_get_bool_default(root, "add_bos_token", false);
        spec->cfg_add_eos_token = json_get_bool_default(root, "add_eos_token", false);
        const hbi_json_value *ct = hbi_json_object_get(root, "chat_template");
        if (hbi_json_is_string(ct)) {
            spec->chat_template = dup_str(spec->allocator, hbi_json_as_string(ct));
        }
    }
    hbi_json_free(root, spec->allocator);
}

/* ── Public loader ───────────────────────────────────────────────────────── */

hbi_status hbi_tokenizer_hf_load(const char *path_or_dir, hbi_allocator *allocator,
                                 hbi_hf_tokenizer_spec **out) {
    if (!path_or_dir || !allocator || !out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "tokenizer_hf_load: NULL arg");
    }
    *out = NULL;

    char tok_path[1024];
    char cfg_path[1024];
    if (hbi_path_is_dir(path_or_dir)) {
        snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", path_or_dir);
        snprintf(cfg_path, sizeof(cfg_path), "%s/tokenizer_config.json", path_or_dir);
    } else {
        snprintf(tok_path, sizeof(tok_path), "%s", path_or_dir);
        const char *slash = strrchr(path_or_dir, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - path_or_dir);
            snprintf(cfg_path, sizeof(cfg_path), "%.*s/tokenizer_config.json", (int)dlen,
                     path_or_dir);
        } else {
            snprintf(cfg_path, sizeof(cfg_path), "tokenizer_config.json");
        }
    }

    hbi_file_map *map = NULL;
    hbi_status st = hbi_file_map_open(&map, tok_path);
    if (st != HBI_OK) {
        return st;
    }
    const char *json_text = (const char *)hbi_file_map_data(map);
    size_t json_len = hbi_file_map_size(map);
    if (!json_text || json_len == 0) {
        hbi_file_map_close(map);
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "tokenizer_hf: empty '%s'", tok_path);
    }

    hbi_json_value *root = NULL;
    st = hbi_json_parse(json_text, json_len, allocator, &root);
    hbi_file_map_close(map);
    if (st != HBI_OK) {
        return st;
    }
    if (!hbi_json_is_object(root)) {
        hbi_json_free(root, allocator);
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "tokenizer_hf: root is not a JSON object");
    }

    hbi_hf_tokenizer_spec *spec = (hbi_hf_tokenizer_spec *)hbi_alloc(
        allocator, sizeof(hbi_hf_tokenizer_spec), 8, HBI_MEM_GENERAL);
    if (!spec) {
        hbi_json_free(root, allocator);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: spec alloc OOM");
    }
    memset(spec, 0, sizeof(*spec));
    spec->allocator = allocator;
    spec->unk_id = HBI_TOKEN_INVALID_ID;
    spec->post_bos_id = HBI_TOKEN_INVALID_ID;
    spec->post_eos_id = HBI_TOKEN_INVALID_ID;
    spec->cfg_bos_id = HBI_TOKEN_INVALID_ID;
    spec->cfg_eos_id = HBI_TOKEN_INVALID_ID;

    /* 1. Model section: type, vocab, merges, flags. */
    const hbi_json_value *model = hbi_json_object_get(root, "model");
    if (!hbi_json_is_object(model)) {
        hbi_json_free(root, allocator);
        hbi_hf_tokenizer_spec_destroy(spec);
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "tokenizer_hf: missing 'model' object");
    }
    const char *mtype = hbi_json_as_string(hbi_json_object_get(model, "type"));
    if (!mtype) {
        hbi_json_free(root, allocator);
        hbi_hf_tokenizer_spec_destroy(spec);
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "tokenizer_hf: missing 'model.type'");
    }
    if (strcmp(mtype, "BPE") != 0) {
        st = HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0,
                          "tokenizer_hf: unsupported model.type '%s' (expected 'BPE')", mtype);
        hbi_json_free(root, allocator);
        hbi_hf_tokenizer_spec_destroy(spec);
        return st;
    }
    spec->model_type = dup_str(allocator, mtype);
    spec->byte_fallback = json_get_bool_default(model, "byte_fallback", false);
    spec->ignore_merges = json_get_bool_default(model, "ignore_merges", false);

    const char *unk = hbi_json_as_string(hbi_json_object_get(model, "unk_token"));
    if (unk && unk[0] != '\0') {
        spec->unk_token = dup_str(allocator, unk);
    }

    const hbi_json_value *jvocab = hbi_json_object_get(model, "vocab");
    if (!hbi_json_is_object(jvocab)) {
        hbi_json_free(root, allocator);
        hbi_hf_tokenizer_spec_destroy(spec);
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "tokenizer_hf: missing 'model.vocab' object");
    }
    size_t vcount = hbi_json_object_count(jvocab);
    size_t added_hint = 0;
    const hbi_json_value *jadded = hbi_json_object_get(root, "added_tokens");
    if (hbi_json_is_array(jadded)) {
        added_hint = hbi_json_array_count(jadded);
    }
    st = hbi_vocabulary_create(&spec->vocab, allocator, vcount + added_hint + 16u);
    if (st != HBI_OK) {
        hbi_json_free(root, allocator);
        hbi_hf_tokenizer_spec_destroy(spec);
        return st;
    }

    for (size_t i = 0; i < vcount; i++) {
        const char *tok_str = NULL;
        const hbi_json_value *tok_val = NULL;
        hbi_json_object_member_at(jvocab, i, &tok_str, &tok_val);
        int64_t tid = 0;
        if (!tok_str || hbi_json_as_int(tok_val, &tid) != HBI_OK || tid < 0 || tid > UINT32_MAX) {
            hbi_json_free(root, allocator);
            hbi_hf_tokenizer_spec_destroy(spec);
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "tokenizer_hf: invalid vocab entry %zu", i);
        }
        if (tok_str[0] != '\0') {
            st = hbi_vocabulary_add(spec->vocab, tok_str, (hbi_token_id)tid);
            if (st != HBI_OK) {
                hbi_json_free(root, allocator);
                hbi_hf_tokenizer_spec_destroy(spec);
                return st;
            }
        }
    }

    /* 2. Added / special tokens (also inserted into vocab). */
    if (hbi_json_is_array(jadded) && added_hint > 0) {
        spec->added_tokens = (hbi_hf_added_token *)hbi_alloc(
            allocator, added_hint * sizeof(hbi_hf_added_token), 8, HBI_MEM_GENERAL);
        if (!spec->added_tokens) {
            hbi_json_free(root, allocator);
            hbi_hf_tokenizer_spec_destroy(spec);
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: added_tokens alloc OOM");
        }
        memset(spec->added_tokens, 0, added_hint * sizeof(hbi_hf_added_token));
        spec->num_added_tokens = added_hint;

        for (size_t i = 0; i < added_hint; i++) {
            const hbi_json_value *at = hbi_json_array_at(jadded, i);
            int64_t tid = 0;
            const char *content = hbi_json_as_string(hbi_json_object_get(at, "content"));
            if (!hbi_json_is_object(at) || !content || content[0] == '\0' ||
                hbi_json_as_int(hbi_json_object_get(at, "id"), &tid) != HBI_OK || tid < 0) {
                hbi_json_free(root, allocator);
                hbi_hf_tokenizer_spec_destroy(spec);
                return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "tokenizer_hf: invalid added_tokens[%zu]",
                                    i);
            }
            hbi_hf_added_token *dst = &spec->added_tokens[i];
            dst->id = (uint32_t)tid;
            dst->content_len = strlen(content);
            dst->content = dup_str_n(allocator, content, dst->content_len);
            if (!dst->content) {
                hbi_json_free(root, allocator);
                hbi_hf_tokenizer_spec_destroy(spec);
                return HBI_ERR_SET(HBI_ERR_OOM, 0, "tokenizer_hf: added_token content OOM");
            }
            dst->special = json_get_bool_default(at, "special", false);
            dst->lstrip = json_get_bool_default(at, "lstrip", false);
            dst->rstrip = json_get_bool_default(at, "rstrip", false);
            dst->normalized = json_get_bool_default(at, "normalized", false);
            dst->single_word = json_get_bool_default(at, "single_word", false);

            st = hbi_vocabulary_add(spec->vocab, dst->content, dst->id);
            if (st != HBI_OK) {
                hbi_json_free(root, allocator);
                hbi_hf_tokenizer_spec_destroy(spec);
                return st;
            }
            if (dst->special) {
                hbi_special_token_type stype = HBI_SPECIAL_UNKNOWN;
                if (spec->unk_token && strcmp(dst->content, spec->unk_token) == 0) {
                    stype = HBI_SPECIAL_UNKNOWN;
                } else if (strcmp(dst->content, "<s>") == 0 ||
                           strcmp(dst->content, "<|begin_of_text|>") == 0) {
                    stype = HBI_SPECIAL_BOS;
                } else if (strcmp(dst->content, "</s>") == 0 ||
                           strcmp(dst->content, "<|end_of_text|>") == 0 ||
                           strcmp(dst->content, "<|endoftext|>") == 0) {
                    stype = HBI_SPECIAL_EOS;
                }
                (void)hbi_vocabulary_set_special(spec->vocab, dst->id, stype);
            }
        }
    }

    if (spec->unk_token) {
        spec->unk_id = hbi_vocabulary_lookup(spec->vocab, spec->unk_token);
        if (spec->unk_id != HBI_TOKEN_INVALID_ID) {
            (void)hbi_vocabulary_set_special(spec->vocab, spec->unk_id, HBI_SPECIAL_UNKNOWN);
        }
    }

    /* 3. Merges table. */
    st = parse_merges(spec, hbi_json_object_get(model, "merges"));
    if (st != HBI_OK) {
        hbi_json_free(root, allocator);
        hbi_hf_tokenizer_spec_destroy(spec);
        return st;
    }

    /* 4. Pipeline descriptors: normalizer, pre_tokenizer, post_processor, decoder. */
    if ((st = parse_pipeline_step(allocator, hbi_json_object_get(root, "normalizer"), "normalizer",
                                  "normalizers", &spec->normalizer)) != HBI_OK ||
        (st = parse_pipeline_step(allocator, hbi_json_object_get(root, "pre_tokenizer"),
                                  "pre_tokenizer", "pretokenizers", &spec->pre_tokenizer)) !=
            HBI_OK ||
        (st = parse_pipeline_step(allocator, hbi_json_object_get(root, "decoder"), "decoder",
                                  "decoders", &spec->decoder)) != HBI_OK ||
        (st = parse_post_processor(spec, hbi_json_object_get(root, "post_processor"))) != HBI_OK) {
        hbi_json_free(root, allocator);
        hbi_hf_tokenizer_spec_destroy(spec);
        return st;
    }

    hbi_json_free(root, allocator);

    /* 5. Optional tokenizer_config.json settings. */
    parse_tokenizer_config(spec, cfg_path);
    if (spec->post_has_bos && !spec->cfg_bos_token) {
        spec->cfg_bos_token = dup_str(allocator, spec->post_bos_token);
        spec->cfg_bos_id = spec->post_bos_id;
    }
    if (spec->post_has_eos && !spec->cfg_eos_token) {
        spec->cfg_eos_token = dup_str(allocator, spec->post_eos_token);
        spec->cfg_eos_id = spec->post_eos_id;
    }

    st = hbi_hf_added_trie_build(spec);
    if (st != HBI_OK) {
        hbi_hf_tokenizer_spec_destroy(spec);
        return st;
    }

    st = hbi_hf_bpe_init_handle(spec);
    if (st != HBI_OK) {
        hbi_hf_tokenizer_spec_destroy(spec);
        return st;
    }

    *out = spec;
    return HBI_OK;
}
