/* test_tiny_llama_forward.c — Oracle forward-pass verification for tiny llama fixtures.
 *
 * Loads f32 and bf16 fixtures, runs forward() + 16-step greedy decode per prompt in
 * expected.json, checks logit error tolerance and exact greedy token match.
 */
#include "adapter/adapter.h"
#include "adapter/adapter_llama.h"
#include "model/model.h"
#include "json/json.h"

#include <math.h>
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

static char *read_entire_file(const char *path, size_t *out_len) {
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

static uint32_t argmax_f32(const float *vals, uint32_t count) {
    uint32_t best = 0;
    float best_v = vals[0];
    for (uint32_t i = 1; i < count; i++) {
        if (vals[i] > best_v) {
            best_v = vals[i];
            best = i;
        }
    }
    return best;
}

static int run_fixture(const char *dir_path, float max_abs_tol, float *out_max_err) {
    char expected_path[512];
    snprintf(expected_path, sizeof(expected_path), "%s/expected.json", dir_path);

    size_t json_len = 0;
    char *json_text = read_entire_file(expected_path, &json_len);
    CHECK_TRUE(json_text != NULL);

    hbi_allocator *alloc = hbi_allocator_system();
    hbi_json_value *root = NULL;
    CHECK_OK(hbi_json_parse(json_text, json_len, alloc, &root));
    free(json_text);

    const hbi_json_value *prompts = hbi_json_object_get(root, "prompts");
    CHECK_TRUE(hbi_json_is_array(prompts));
    size_t n_prompts = hbi_json_array_count(prompts);
    CHECK_TRUE(n_prompts > 0);

    hbi_format_handler_registry_clear();
    CHECK_OK(hbi_format_safetensors_register());
    hbi_adapter_registry_clear();
    CHECK_OK(hbi_adapter_llama_register());

    hbi_load_options opts = {.model_path = dir_path, .format_hint = HBI_MODEL_FORMAT_UNKNOWN};
    hbi_load_session *session = NULL;
    CHECK_OK(hbi_model_load(&opts, alloc, &session));

    const hbi_model_adapter *adapter = NULL;
    CHECK_OK(hbi_adapter_resolve(session, &adapter));

    hbi_model_descriptor desc;
    hbi_model_statistics stats;
    CHECK_OK(hbi_adapter_init_model(adapter, session, alloc, &desc, &stats));

    hbi_model_context *ctx = NULL;
    CHECK_OK(adapter->create_context(adapter, &desc, alloc, &ctx));
    CHECK_OK(adapter->bind_weights(ctx, session));

    float *logits = (float *)calloc(desc.vocab_size, sizeof(float));
    CHECK_TRUE(logits != NULL);

    float global_max_err = 0.0f;

    for (size_t p = 0; p < n_prompts; p++) {
        CHECK_OK(adapter->reset(ctx));

        const hbi_json_value *pobj = hbi_json_array_at(prompts, p);
        const hbi_json_value *j_in = hbi_json_object_get(pobj, "input_ids");
        const hbi_json_value *j_logits = hbi_json_object_get(pobj, "last_logits");
        const hbi_json_value *j_greedy = hbi_json_object_get(pobj, "greedy_ids");
        CHECK_TRUE(hbi_json_is_array(j_in) && hbi_json_is_array(j_logits) &&
                   hbi_json_is_array(j_greedy));

        size_t n_in = hbi_json_array_count(j_in);
        size_t n_logits = hbi_json_array_count(j_logits);
        size_t n_greedy = hbi_json_array_count(j_greedy);
        CHECK_TRUE(n_in > 0 && n_logits == desc.vocab_size && n_greedy > 0);

        uint32_t *in_ids = (uint32_t *)malloc(n_in * sizeof(uint32_t));
        CHECK_TRUE(in_ids != NULL);
        for (size_t i = 0; i < n_in; i++) {
            int64_t val = 0;
            CHECK_OK(hbi_json_as_int(hbi_json_array_at(j_in, i), &val));
            in_ids[i] = (uint32_t)val;
        }

        CHECK_OK(adapter->forward(ctx, in_ids, (uint32_t)n_in, 0u, logits));
        free(in_ids);

        float prompt_max_err = 0.0f;
        for (size_t v = 0; v < n_logits; v++) {
            const hbi_json_value *jv = hbi_json_array_at(j_logits, v);
            CHECK_TRUE(hbi_json_is_number(jv));
            float exp_v = (float)hbi_json_as_number(jv);
            float diff = fabsf(logits[v] - exp_v);
            if (diff > prompt_max_err) {
                prompt_max_err = diff;
            }
        }
        if (prompt_max_err > global_max_err) {
            global_max_err = prompt_max_err;
        }
        if (prompt_max_err > max_abs_tol) {
            fprintf(stderr, "FAIL %s prompt %zu: max_abs_err=%.6g > tol=%.6g\n", dir_path, p,
                    prompt_max_err, max_abs_tol);
            free(logits);
            adapter->destroy_context(adapter, ctx);
            hbi_model_load_session_destroy(session);
            hbi_json_free(root, alloc);
            return 1;
        }

        uint32_t pos = (uint32_t)n_in;
        for (size_t g = 0; g < n_greedy; g++) {
            uint32_t pred = argmax_f32(logits, desc.vocab_size);
            int64_t exp_tok = 0;
            CHECK_OK(hbi_json_as_int(hbi_json_array_at(j_greedy, g), &exp_tok));
            if (pred != (uint32_t)exp_tok) {
                fprintf(stderr, "FAIL %s prompt %zu step %zu: greedy pred=%u != expected=%lld\n",
                        dir_path, p, g, pred, (long long)exp_tok);
                free(logits);
                adapter->destroy_context(adapter, ctx);
                hbi_model_load_session_destroy(session);
                hbi_json_free(root, alloc);
                return 1;
            }
            if (g + 1u < n_greedy) {
                CHECK_OK(adapter->forward(ctx, &pred, 1u, pos, logits));
                pos++;
            }
        }
    }

    *out_max_err = global_max_err;
    printf("[e2e] %-32s prompts=%zu max_logit_abs_err=%.6e (tol=%.1e) OK\n", dir_path, n_prompts,
           global_max_err, max_abs_tol);

    free(logits);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);
    hbi_json_free(root, alloc);
    hbi_adapter_registry_clear();
    hbi_format_handler_registry_clear();
    return 0;
}

int main(void) {
    struct {
        const char *dir;
        float tol;
    } fixtures[] = {
        {"tests/fixtures/tiny_llama", 1e-3f},     {"tests/fixtures/tiny_llama_bf16", 2e-2f},
        {"tests/fixtures/tiny_llama_f16", 2e-2f}, {"tests/fixtures/tiny_qwen2", 1e-3f},
        {"tests/fixtures/tiny_qwen3", 1e-3f},
    };

    for (size_t i = 0; i < sizeof(fixtures) / sizeof(fixtures[0]); i++) {
        float max_err = 0.0f;
        if (run_fixture(fixtures[i].dir, fixtures[i].tol, &max_err) != 0) {
            return 1;
        }
    }
    return 0;
}
