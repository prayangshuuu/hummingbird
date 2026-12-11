/* test_runtime_generate.c — E2E verification of hbi_runtime_generate against oracle greedy_ids.
 *
 * Runs every tiny fixture (tiny_llama, tiny_llama_bf16, tiny_qwen2, tiny_qwen3) through
 * hbi_runtime_session_create + hbi_runtime_generate / hbi_runtime_generate_tokens with no
 * tokenizer and verifies an exact match with expected.json greedy_ids.
 */
#include "adapter/adapter.h"
#include "adapter/adapter_llama.h"
#include "model/model.h"
#include "runtime/generate.h"
#include "runtime/runtime.h"
#include "json/json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

hbi_status hbi_format_safetensors_register(void);

#define CHECK_OK(expr)                                                                             \
    do {                                                                                           \
        hbi_status _st = (expr);                                                                   \
        if (_st != HBI_OK) {                                                                       \
            char _ebuf[256];                                                                       \
            hbi_error_format(_ebuf, sizeof(_ebuf));                                                \
            fprintf(stderr, "FAIL at %s:%d (%s): status=%d (%s)\n", __FILE__, __LINE__, #expr,     \
                    (int)_st, _ebuf);                                                              \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define CHECK_TRUE(cond)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL at %s:%d: condition false: %s\n", __FILE__, __LINE__, #cond);    \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

typedef struct collected_ids {
    uint32_t ids[64];
    uint32_t count;
} collected_ids;

static void on_text_collect(const char *text, void *ud) {
    collected_ids *c = (collected_ids *)ud;
    if (!c || !text || c->count >= 64u) {
        return;
    }
    unsigned int val = 0;
    if (sscanf(text, "<%u>", &val) == 1) {
        c->ids[c->count++] = (uint32_t)val;
    }
}

static void on_tok_collect(uint32_t tok_id, const char *text, void *ud) {
    (void)text;
    collected_ids *c = (collected_ids *)ud;
    if (!c || c->count >= 64u) {
        return;
    }
    c->ids[c->count++] = tok_id;
}

static char *read_file_alloc(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (n != (size_t)sz) {
        free(buf);
        return NULL;
    }
    buf[n] = '\0';
    *out_len = n;
    return buf;
}

static int run_fixture(const char *dir_path) {
    char exp_path[512];
    snprintf(exp_path, sizeof(exp_path), "%s/expected.json", dir_path);
    size_t jlen = 0;
    char *jtxt = read_file_alloc(exp_path, &jlen);
    CHECK_TRUE(jtxt != NULL);

    hbi_allocator *alloc = hbi_allocator_system();
    hbi_json_value *root = NULL;
    CHECK_OK(hbi_json_parse(jtxt, jlen, alloc, &root));
    free(jtxt);

    const hbi_json_value *prompts = hbi_json_object_get(root, "prompts");
    CHECK_TRUE(hbi_json_is_array(prompts));
    size_t n_prompts = hbi_json_array_count(prompts);
    CHECK_TRUE(n_prompts > 0);

    hbi_format_handler_registry_clear();
    CHECK_OK(hbi_format_safetensors_register());
    hbi_adapter_registry_clear();
    CHECK_OK(hbi_adapter_llama_register());

    hbi_load_options lopts = {.model_path = dir_path, .format_hint = HBI_MODEL_FORMAT_UNKNOWN};
    hbi_load_session *model = NULL;
    CHECK_OK(hbi_model_load(&lopts, alloc, &model));

    const hbi_model_adapter *adapter = NULL;
    CHECK_OK(hbi_adapter_resolve(model, &adapter));

    /* Use an unreachable EOS ID so full 16 greedy oracle tokens are generated even if token 2
     * ever appeared; all fixtures use max_new_tokens = 16. */
    uint32_t never_eos = 999999u;
    hbi_runtime_config cfg = {
        .max_new_tokens = 16,
        .greedy = true,
        .eos_ids = &never_eos,
        .n_eos = 1,
    };
    hbi_runtime_session *rt = NULL;
    CHECK_OK(hbi_runtime_session_create(model, adapter, NULL, &cfg, alloc, &rt));

    for (size_t p = 0; p < n_prompts; p++) {
        const hbi_json_value *pobj = hbi_json_array_at(prompts, p);
        const hbi_json_value *j_in = hbi_json_object_get(pobj, "input_ids");
        const hbi_json_value *j_greedy = hbi_json_object_get(pobj, "greedy_ids");
        CHECK_TRUE(hbi_json_is_array(j_in) && hbi_json_is_array(j_greedy));

        size_t n_in = hbi_json_array_count(j_in);
        size_t n_greedy = hbi_json_array_count(j_greedy);
        CHECK_TRUE(n_in > 0 && n_greedy <= 64u);

        uint32_t *in_ids = (uint32_t *)malloc(n_in * sizeof(uint32_t));
        CHECK_TRUE(in_ids != NULL);
        for (size_t i = 0; i < n_in; i++) {
            int64_t val = 0;
            CHECK_OK(hbi_json_as_int(hbi_json_array_at(j_in, i), &val));
            in_ids[i] = (uint32_t)val;
        }

        collected_ids col;
        memset(&col, 0, sizeof(col));

        /* Also exercise hbi_runtime_generate(text) when prompt is single token [1] ("\x01"). */
        if (n_in == 1u && in_ids[0] == 1u) {
            CHECK_OK(hbi_runtime_generate(rt, "\x01", on_text_collect, &col));
        } else {
            CHECK_OK(hbi_runtime_generate_tokens(rt, in_ids, (uint32_t)n_in, on_tok_collect, &col));
        }
        free(in_ids);

        CHECK_TRUE(col.count == (uint32_t)n_greedy);
        for (size_t g = 0; g < n_greedy; g++) {
            int64_t exp_id = 0;
            CHECK_OK(hbi_json_as_int(hbi_json_array_at(j_greedy, g), &exp_id));
            if (col.ids[g] != (uint32_t)exp_id) {
                fprintf(stderr, "FAIL %s prompt %zu step %zu: got=%u != expected=%lld\n", dir_path,
                        p, g, col.ids[g], (long long)exp_id);
                hbi_runtime_session_destroy(rt);
                hbi_model_load_session_destroy(model);
                hbi_json_free(root, alloc);
                return 1;
            }
        }
    }

    hbi_runtime_stats stats;
    CHECK_OK(hbi_runtime_session_stats(rt, &stats));
    CHECK_TRUE(stats.generated_tokens == 16u);
    CHECK_TRUE(stats.stop_reason == HBI_STOP_LENGTH);

    printf("[e2e-runtime] %-32s prompts=%zu exact greedy match OK\n", dir_path, n_prompts);

    hbi_runtime_session_destroy(rt);
    hbi_model_load_session_destroy(model);
    hbi_json_free(root, alloc);
    hbi_adapter_registry_clear();
    hbi_format_handler_registry_clear();
    return 0;
}

int main(void) {
    static const char *const fixtures[] = {
        "tests/fixtures/tiny_llama",     "tests/fixtures/tiny_llama_bf16",
        "tests/fixtures/tiny_llama_f16", "tests/fixtures/tiny_qwen2",
        "tests/fixtures/tiny_qwen3",
    };

    for (size_t i = 0; i < sizeof(fixtures) / sizeof(fixtures[0]); i++) {
        if (run_fixture(fixtures[i]) != 0) {
            return 1;
        }
    }
    return 0;
}
