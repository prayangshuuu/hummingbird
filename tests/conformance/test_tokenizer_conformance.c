/* test_tokenizer_conformance.c — HuggingFace tokenizer.json conformance runner (PROMT 19).
 *
 * Usage:
 *   test_tokenizer_conformance <tokenizer_json_or_dir> <cases.json>
 *   test_tokenizer_conformance [--auto]
 *
 * In --auto mode, checks getenv("HB_MODELS_DIR"): if unset/empty, exits 77
 * (CTest SKIP_RETURN_CODE) so default `ctest` is unaffected when models are absent.
 */
#include "common/common.h"
#include "memory/memory.h"
#include "platform/platform.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_hf.h"
#include "json/json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct conf_summary {
    uint32_t total_cases;
    uint32_t encode_mismatches;
    uint32_t decode_mismatches;
    uint32_t stream_mismatches;
} conf_summary;

static int check_token_ids(const char *label, size_t case_idx, const hbi_token_sequence *seq,
                           const hbi_json_value *exp_arr) {
    if (!hbi_json_is_array(exp_arr)) {
        fprintf(stderr, "case %zu (%s): expected JSON array missing\n", case_idx, label);
        return 1;
    }
    size_t got_n = (size_t)hbi_token_sequence_count(seq);
    size_t exp_n = hbi_json_array_count(exp_arr);
    if (got_n != exp_n) {
        fprintf(stderr, "case %zu (%s): len mismatch got=%zu exp=%zu\n", case_idx, label, got_n,
                exp_n);
        return 1;
    }
    for (size_t j = 0; j < exp_n; j++) {
        uint32_t exp_id = (uint32_t)hbi_json_as_number(hbi_json_array_at(exp_arr, j));
        uint32_t got_id = (uint32_t)hbi_token_sequence_get(seq, (uint32_t)j);
        if (got_id != exp_id) {
            fprintf(stderr, "case %zu (%s) idx %zu: id mismatch got=%u exp=%u\n", case_idx, label,
                    j, got_id, exp_id);
            return 1;
        }
    }
    return 0;
}

static int run_conformance_pair(const char *tok_path, const char *cases_path,
                                conf_summary *out_sum) {
    memset(out_sum, 0, sizeof(*out_sum));
    hbi_allocator *alloc = hbi_allocator_system();

    hbi_hf_tokenizer_spec *spec = NULL;
    hbi_status st = hbi_tokenizer_hf_load(tok_path, alloc, &spec);
    if (st != HBI_OK) {
        char ebuf[256];
        hbi_error_format(ebuf, sizeof(ebuf));
        fprintf(stderr, "ERROR loading tokenizer '%s': %s\n", tok_path, ebuf);
        return 1;
    }

    hbi_tokenizer_manager *mgr = NULL;
    st = hbi_tokenizer_hf_manager_create(spec, alloc, &mgr);
    if (st != HBI_OK) {
        char ebuf[256];
        hbi_error_format(ebuf, sizeof(ebuf));
        fprintf(stderr, "ERROR creating manager for '%s': %s\n", tok_path, ebuf);
        hbi_hf_tokenizer_spec_destroy(spec);
        return 1;
    }

    hbi_file_map *map = NULL;
    st = hbi_file_map_open(&map, cases_path);
    if (st != HBI_OK) {
        fprintf(stderr, "ERROR opening cases JSON '%s'\n", cases_path);
        hbi_tokenizer_manager_destroy(mgr);
        hbi_hf_tokenizer_spec_destroy(spec);
        return 1;
    }

    hbi_json_value *root = NULL;
    st = hbi_json_parse((const char *)hbi_file_map_data(map), (size_t)hbi_file_map_size(map), alloc,
                        &root);
    hbi_file_map_close(map);
    if (st != HBI_OK || !root) {
        fprintf(stderr, "ERROR parsing cases JSON '%s'\n", cases_path);
        hbi_tokenizer_manager_destroy(mgr);
        hbi_hf_tokenizer_spec_destroy(spec);
        return 1;
    }

    const hbi_json_value *cases = hbi_json_object_get(root, "cases");
    if (!hbi_json_is_array(cases)) {
        fprintf(stderr, "ERROR '%s': missing 'cases' array\n", cases_path);
        hbi_json_free(root, alloc);
        hbi_tokenizer_manager_destroy(mgr);
        hbi_hf_tokenizer_spec_destroy(spec);
        return 1;
    }

    hbi_token_sequence *seq = NULL;
    hbi_decode_state *dec_state = NULL;
    if (hbi_token_sequence_create(&seq, alloc) != HBI_OK ||
        hbi_decode_state_create(&dec_state, alloc) != HBI_OK) {
        fprintf(stderr, "OOM creating test buffers\n");
        hbi_decode_state_destroy(dec_state);
        hbi_token_sequence_destroy(seq);
        hbi_json_free(root, alloc);
        hbi_tokenizer_manager_destroy(mgr);
        hbi_hf_tokenizer_spec_destroy(spec);
        return 1;
    }

    size_t dec_cap = 65536u;
    char *dec_buf = (char *)hbi_alloc(alloc, dec_cap, 0, HBI_MEM_SCRATCH);
    char *stream_buf = (char *)hbi_alloc(alloc, dec_cap, 0, HBI_MEM_SCRATCH);
    if (!dec_buf || !stream_buf) {
        fprintf(stderr, "OOM creating decode scratch buffers\n");
        hbi_free(alloc, dec_buf);
        hbi_free(alloc, stream_buf);
        hbi_decode_state_destroy(dec_state);
        hbi_token_sequence_destroy(seq);
        hbi_json_free(root, alloc);
        hbi_tokenizer_manager_destroy(mgr);
        hbi_hf_tokenizer_spec_destroy(spec);
        return 1;
    }

    size_t n = hbi_json_array_count(cases);
    out_sum->total_cases = (uint32_t)n;

    for (size_t i = 0; i < n; i++) {
        const hbi_json_value *c = hbi_json_array_at(cases, i);
        const char *text = hbi_json_as_string(hbi_json_object_get(c, "text"));
        if (!text) {
            out_sum->encode_mismatches++;
            continue;
        }
        size_t text_len = strlen(text);

        /* Encode with_special = true */
        hbi_token_sequence_clear(seq);
        if (hbi_tokenizer_manager_encode_with_options(mgr, text, text_len, true, true, seq) !=
                HBI_OK ||
            check_token_ids("with_special", i, seq, hbi_json_object_get(c, "ids_with_special")) !=
                0) {
            out_sum->encode_mismatches++;
        }

        /* Encode with_special = false */
        hbi_token_sequence_clear(seq);
        if (hbi_tokenizer_manager_encode_with_options(mgr, text, text_len, false, true, seq) !=
                HBI_OK ||
            check_token_ids("no_special", i, seq, hbi_json_object_get(c, "ids_no_special")) != 0) {
            out_sum->encode_mismatches++;
        }

        /* Decode ids_with_special (both skip_special=true and skip_special=false) */
        const hbi_json_value *ids_sp = hbi_json_object_get(c, "ids_with_special");
        const char *exp_dec_skip =
            hbi_json_as_string(hbi_json_object_get(c, "decoded_skip_special"));
        const char *exp_dec_keep =
            hbi_json_as_string(hbi_json_object_get(c, "decoded_keep_special"));
        if (hbi_json_is_array(ids_sp) && exp_dec_skip && exp_dec_keep) {
            hbi_token_sequence_clear(seq);
            size_t id_n = hbi_json_array_count(ids_sp);
            for (size_t j = 0; j < id_n; j++) {
                hbi_token_sequence_append(
                    seq, (hbi_token_id)hbi_json_as_number(hbi_json_array_at(ids_sp, j)));
            }

            size_t dlen = 0u;
            if (hbi_tokenizer_manager_decode_with_options(mgr, hbi_token_sequence_data(seq),
                                                          (uint32_t)id_n, true, dec_buf, dec_cap,
                                                          &dlen) != HBI_OK ||
                strcmp(dec_buf, exp_dec_skip) != 0) {
                fprintf(stderr, "case %zu (decode skip_special): got '%s' exp '%s'\n", i, dec_buf,
                        exp_dec_skip);
                out_sum->decode_mismatches++;
            }

            if (hbi_tokenizer_manager_decode_with_options(mgr, hbi_token_sequence_data(seq),
                                                          (uint32_t)id_n, false, dec_buf, dec_cap,
                                                          &dlen) != HBI_OK ||
                strcmp(dec_buf, exp_dec_keep) != 0) {
                fprintf(stderr, "case %zu (decode keep_special): got '%s' exp '%s'\n", i, dec_buf,
                        exp_dec_keep);
                out_sum->decode_mismatches++;
            }

            /* Streaming decode consistency vs skip_special text + per-chunk UTF-8 validity. */
            hbi_decode_state_reset(dec_state);
            size_t spos = 0u;
            bool stream_err = false;
            char piece[4096];
            size_t plen = 0u;
            for (size_t j = 0; j < id_n; j++) {
                if (hbi_tokenizer_manager_decode_incremental(
                        mgr, dec_state, hbi_token_sequence_get(seq, (uint32_t)j), piece,
                        sizeof(piece), &plen) != HBI_OK ||
                    !hbi_utf8_validate((const uint8_t *)piece, plen) || spos + plen >= dec_cap) {
                    stream_err = true;
                    break;
                }
                memcpy(stream_buf + spos, piece, plen);
                spos += plen;
            }
            if (!stream_err) {
                if (hbi_tokenizer_manager_decode_flush(mgr, dec_state, piece, sizeof(piece),
                                                       &plen) != HBI_OK ||
                    !hbi_utf8_validate((const uint8_t *)piece, plen) || spos + plen >= dec_cap) {
                    stream_err = true;
                } else {
                    memcpy(stream_buf + spos, piece, plen);
                    spos += plen;
                    stream_buf[spos] = '\0';
                }
            }
            if (stream_err || strcmp(stream_buf, exp_dec_skip) != 0) {
                fprintf(stderr, "case %zu (stream decode): err=%d got '%s' exp '%s'\n", i,
                        (int)stream_err, stream_buf, exp_dec_skip);
                out_sum->stream_mismatches++;
            }
        }
    }

    printf("conformance [%s vs %s]: %u cases, %u encode_mismatches, %u decode_mismatches, "
           "%u stream_mismatches\n",
           tok_path, cases_path, out_sum->total_cases, out_sum->encode_mismatches,
           out_sum->decode_mismatches, out_sum->stream_mismatches);

    hbi_free(alloc, dec_buf);
    hbi_free(alloc, stream_buf);
    hbi_decode_state_destroy(dec_state);
    hbi_token_sequence_destroy(seq);
    hbi_json_free(root, alloc);
    hbi_tokenizer_manager_destroy(mgr);
    hbi_hf_tokenizer_spec_destroy(spec);

    return (out_sum->encode_mismatches == 0u && out_sum->decode_mismatches == 0u &&
            out_sum->stream_mismatches == 0u)
               ? 0
               : 1;
}

typedef struct known_conformance_target {
    const char *dir_candidates[3];
    const char *cases_file;
} known_conformance_target;

static const known_conformance_target k_targets[3] = {
    {{"smollm2-135m-instruct", "smollm2", "llama3"}, "tests/conformance/cases/llama3_cases.json"},
    {{"qwen2.5-0.5b-instruct", "qwen2.5", "qwen2"}, "tests/conformance/cases/qwen25_cases.json"},
    {{"tinyllama-1.1b-chat-v1.0", "tinyllama", "llama2"},
     "tests/conformance/cases/tinyllama_cases.json"},
};

int main(int argc, char **argv) {
    if (argc == 3) {
        conf_summary sum;
        return run_conformance_pair(argv[1], argv[2], &sum);
    }

    if (argc == 1 || (argc == 2 && strcmp(argv[1], "--auto") == 0)) {
        const char *models_dir = getenv("HB_MODELS_DIR");
        if (!models_dir || models_dir[0] == '\0') {
            printf("conformance: HB_MODELS_DIR not set; skipping real-tokenizer checks.\n");
            return 77;
        }
        if (!hbi_path_is_dir(models_dir)) {
            fprintf(stderr, "conformance: HB_MODELS_DIR '%s' is not a directory\n", models_dir);
            return 1;
        }

        int ran = 0;
        int failed = 0;
        for (size_t t = 0; t < 3; t++) {
            char tok_dir[512];
            bool found_dir = false;
            for (size_t c = 0; c < 3 && k_targets[t].dir_candidates[c]; c++) {
                snprintf(tok_dir, sizeof(tok_dir), "%s/%s", models_dir,
                         k_targets[t].dir_candidates[c]);
                if (hbi_path_is_dir(tok_dir)) {
                    found_dir = true;
                    break;
                }
            }
            if (!found_dir) {
                fprintf(stderr,
                        "conformance: missing model directory under '%s' (expected e.g. %s)\n",
                        models_dir, k_targets[t].dir_candidates[0]);
                failed++;
                continue;
            }
            if (!hbi_path_exists(k_targets[t].cases_file)) {
                fprintf(stderr, "conformance: missing oracle cases JSON '%s'\n",
                        k_targets[t].cases_file);
                failed++;
                continue;
            }
            conf_summary sum;
            if (run_conformance_pair(tok_dir, k_targets[t].cases_file, &sum) != 0) {
                failed++;
            }
            ran++;
        }
        return (failed == 0 && ran == 3) ? 0 : 1;
    }

    fprintf(stderr,
            "Usage:\n"
            "  %s <tokenizer_json_or_dir> <cases.json>\n"
            "  %s [--auto]\n",
            argv[0], argv[0]);
    return 2;
}
