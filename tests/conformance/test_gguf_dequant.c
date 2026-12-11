/* test_gguf_dequant.c — Opt-in real GGUF dequantization cross-check (PROMT 30).
 *
 * Usage:
 *   test_gguf_dequant <model.gguf> <expected_gguf_quant.json>
 *   test_gguf_dequant --auto
 *
 * Skips with exit code 77 in --auto mode when HB_MODELS_DIR is unset or when no
 * matching GGUF + oracle JSON reference file is available yet.
 */
#include "memory/memory.h"
#include "model/model.h"
#include "model/model_internal.h"
#include "platform/platform.h"
#include "quant/quant.h"
#include "json/json.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_gguf_against_json(const char *gguf_path, const char *json_path) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_file_map *jmap = NULL;
    if (hbi_file_map_open(&jmap, json_path) != HBI_OK) {
        fprintf(stderr, "ERROR: cannot open reference JSON '%s'\n", json_path);
        return 1;
    }
    hbi_json_value *root = NULL;
    if (hbi_json_parse((const char *)hbi_file_map_data(jmap), (size_t)hbi_file_map_size(jmap),
                       alloc, &root) != HBI_OK ||
        !root) {
        hbi_file_map_close(jmap);
        fprintf(stderr, "ERROR: cannot parse reference JSON '%s'\n", json_path);
        return 1;
    }
    hbi_file_map_close(jmap);

    hbi_format_handler_registry_clear();
    if (hbi_format_gguf_register() != HBI_OK) {
        hbi_json_free(root, alloc);
        return 1;
    }

    hbi_load_options opts = {
        .model_path = gguf_path, .format_hint = HBI_MODEL_FORMAT_GGUF, .flags = HBI_LOAD_STRICT};
    hbi_load_session *session = NULL;
    if (hbi_model_load(&opts, alloc, &session) != HBI_OK || !session) {
        fprintf(stderr, "ERROR: failed to load GGUF '%s'\n", gguf_path);
        hbi_json_free(root, alloc);
        return 1;
    }

    const hbi_model_manifest *mf = hbi_load_session_manifest(session);
    const hbi_json_value *tensors = hbi_json_object_get(root, "tensors");
    size_t n_tensors = hbi_json_array_count(tensors);
    int failures = 0;

    for (size_t i = 0; i < n_tensors; ++i) {
        const hbi_json_value *item = hbi_json_array_at(tensors, i);
        const char *name = hbi_json_as_string(hbi_json_object_get(item, "name"));
        const hbi_json_value *vals = hbi_json_object_get(item, "values");
        int64_t count = 0;
        (void)hbi_json_as_int(hbi_json_object_get(item, "count"), &count);
        if (!name || !vals || count <= 0 || (count % 32) != 0) {
            fprintf(stderr, "FAIL: invalid JSON entry %zu\n", i);
            failures++;
            continue;
        }
        const hbi_tensor_entry *e = hbi_model_manifest_find(mf, name);
        if (!e) {
            fprintf(stderr, "FAIL: tensor '%s' not found in GGUF\n", name);
            failures++;
            continue;
        }
        uint32_t blk = hbi_dtype_block_size(e->dtype);
        if (blk > 1u && (count % (int64_t)blk) != 0) {
            fprintf(stderr, "FAIL: tensor '%s' count %lld not divisible by block size %u\n", name,
                    (long long)count, blk);
            failures++;
            continue;
        }
        const void *ptr = NULL;
        if (hbi_load_session_tensor_data(session, e, &ptr) != HBI_OK || !ptr) {
            fprintf(stderr, "FAIL: mmap failed for tensor '%s'\n", name);
            failures++;
            continue;
        }
        float *got = (float *)malloc((size_t)count * sizeof(float));
        if (!got) {
            failures++;
            continue;
        }
        if (hbi_quant_dequantize_to_fp32(e->dtype, ptr, (size_t)count, NULL, got) != HBI_OK) {
            fprintf(stderr, "FAIL: dequantize failed for '%s' (%s)\n", name,
                    hbi_dtype_str(e->dtype));
            free(got);
            failures++;
            continue;
        }
        double max_err = 0.0;
        for (int64_t j = 0; j < count; ++j) {
            double ref = hbi_json_as_number(hbi_json_array_at(vals, (size_t)j));
            double diff = fabs((double)got[j] - ref);
            if (diff > max_err) {
                max_err = diff;
            }
            if (diff > 1e-6) {
                fprintf(stderr, "FAIL: '%s'[%lld] got=%.9g ref=%.9g diff=%.9g > 1e-6\n", name,
                        (long long)j, (double)got[j], ref, diff);
                failures++;
                break;
            }
        }
        printf("[pass] %s (%s, %lld elems, max_err=%.3g)\n", name, hbi_dtype_str(e->dtype),
               (long long)count, max_err);
        free(got);
    }

    hbi_model_load_session_destroy(session);
    hbi_format_handler_registry_clear();
    hbi_json_free(root, alloc);
    return failures == 0 ? 0 : 1;
}

typedef struct gguf_auto_case {
    const char *rel_gguf;
    const char *json_path;
} gguf_auto_case;

int main(int argc, char **argv) {
    hbi_error_clear();
    if (argc == 3 && strcmp(argv[1], "--auto") != 0) {
        return check_gguf_against_json(argv[1], argv[2]);
    }
    const char *models_dir = getenv("HB_MODELS_DIR");
    if (!models_dir || models_dir[0] == '\0') {
        fprintf(stderr, "models_quant_gguf skipped: HB_MODELS_DIR not set\n");
        return 77;
    }
    const char *gguf_env = getenv("HB_GGUF_DEQUANT_MODEL");
    const char *json_env = getenv("HB_GGUF_DEQUANT_JSON");
    if (gguf_env && gguf_env[0] && json_env && json_env[0] && hbi_path_exists(gguf_env) &&
        hbi_path_exists(json_env)) {
        return check_gguf_against_json(gguf_env, json_env);
    }

    static const gguf_auto_case cases[] = {
        {"qwen2.5-0.5b-instruct-gguf/qwen2.5-0.5b-instruct-q4_0.gguf",
         "tests/conformance/expected_gguf_q4_0.json"},
        {"qwen2.5-0.5b-instruct-gguf/qwen2.5-0.5b-instruct-q5_0.gguf",
         "tests/conformance/expected_gguf_q5_0.json"},
        {"qwen2.5-0.5b-instruct-gguf/qwen2.5-0.5b-instruct-q8_0.gguf",
         "tests/conformance/expected_gguf_q8_0.json"},
        {"qwen2.5-0.5b-instruct-gguf/qwen2.5-0.5b-instruct-q2_k.gguf",
         "tests/conformance/expected_gguf_q2_k.json"},
        {"qwen2.5-0.5b-instruct-gguf/qwen2.5-0.5b-instruct-q3_k_m.gguf",
         "tests/conformance/expected_gguf_q3_k_m.json"},
        {"qwen2.5-0.5b-instruct-gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf",
         "tests/conformance/expected_gguf_q4_k_m.json"},
        {"qwen2.5-0.5b-instruct-gguf/qwen2.5-0.5b-instruct-q5_k_m.gguf",
         "tests/conformance/expected_gguf_q5_k_m.json"},
    };
    int ran = 0;
    int failures = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        char gguf_path[1024];
        snprintf(gguf_path, sizeof(gguf_path), "%s/%s", models_dir, cases[i].rel_gguf);
        if (!hbi_path_exists(gguf_path) || !hbi_path_exists(cases[i].json_path)) {
            continue;
        }
        printf("=== %s ===\n", gguf_path);
        ran++;
        if (check_gguf_against_json(gguf_path, cases[i].json_path) != 0) {
            failures++;
        }
    }
    if (ran == 0) {
        fprintf(
            stderr,
            "models_quant_gguf skipped: no GGUF model + oracle JSON present in HB_MODELS_DIR\n");
        return 77;
    }
    return failures == 0 ? 0 : 1;
}
