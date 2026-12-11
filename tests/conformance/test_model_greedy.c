/* test_model_greedy.c — Real dense model greedy conformance runner (PROMT 24).
 *
 * Usage:
 *   test_model_greedy <model_dir> <expected.json>
 *   test_model_greedy [--auto]
 *
 * Uses the public ABI (<hummingbird/hummingbird.h> + <hummingbird/hummingbird_experimental.h>)
 * and skips with exit code 77 when HB_MODELS_DIR is unset in --auto mode.
 */
#include <hummingbird/hummingbird.h>
#include <hummingbird/hummingbird_experimental.h>

#include "common/common.h"
#include "memory/memory.h"
#include "platform/platform.h"
#include "json/json.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double elapsed_ms_since(const struct timespec *t0) {
    struct timespec t1;
    timespec_get(&t1, TIME_UTC);
    return (double)(t1.tv_sec - t0->tv_sec) * 1000.0 + (double)(t1.tv_nsec - t0->tv_nsec) / 1e6;
}

static int verify_model_against_expected(const char *model_dir, const char *expected_json) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_file_map *map = NULL;
    if (hbi_file_map_open(&map, expected_json) != HBI_OK) {
        fprintf(stderr, "ERROR opening '%s'\n", expected_json);
        return 1;
    }
    hbi_json_value *root = NULL;
    if (hbi_json_parse((const char *)hbi_file_map_data(map), (size_t)hbi_file_map_size(map), alloc,
                       &root) != HBI_OK ||
        !root) {
        hbi_file_map_close(map);
        fprintf(stderr, "ERROR parsing '%s'\n", expected_json);
        return 1;
    }
    hbi_file_map_close(map);

    struct timespec t0;
    timespec_get(&t0, TIME_UTC);

    hb_model_params mp;
    hb_model_params_default(&mp);
    mp.path = model_dir;

    hb_model *model = NULL;
    hb_status st = hb_model_load(&mp, &model);
    if (st != HB_OK) {
        fprintf(stderr, "ERROR loading model '%s': %s (%s)\n", model_dir, hb_status_string(st),
                hb_last_error_message());
        hbi_json_free(root, alloc);
        return 1;
    }
    double load_ms = elapsed_ms_since(&t0);

    hb_model_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = (uint32_t)sizeof(info);
    (void)hb_model_get_info(model, &info);

    hb_session *session = NULL;
    st = hb_session_create(model, 0u, &session);
    if (st != HB_OK) {
        fprintf(stderr, "ERROR creating session for '%s': %s (%s)\n", model_dir,
                hb_status_string(st), hb_last_error_message());
        hb_model_free(model);
        hbi_json_free(root, alloc);
        return 1;
    }

    float *logits_buf = (float *)malloc((size_t)info.vocab_size * sizeof(float));
    if (!logits_buf) {
        hb_session_free(session);
        hb_model_free(model);
        hbi_json_free(root, alloc);
        return 1;
    }

    const hbi_json_value *prompts = hbi_json_object_get(root, "prompts");
    size_t n_prompts = hbi_json_array_count(prompts);
    int failures = 0;
    float max_logit_err = 0.0f;
    double sum_pre_tps = 0.0;
    double sum_dec_tps = 0.0;

    for (size_t p = 0u; p < n_prompts; p++) {
        const hbi_json_value *item = hbi_json_array_at(prompts, p);
        const char *pname = hbi_json_as_string(hbi_json_object_get(item, "name"));
        const hbi_json_value *jmsgs = hbi_json_object_get(item, "messages");
        const hbi_json_value *jin = hbi_json_object_get(item, "input_ids");
        const hbi_json_value *jtop5_ids = hbi_json_object_get(item, "top5_ids");
        const hbi_json_value *jtop5_vals = hbi_json_object_get(item, "top5_logits");
        const hbi_json_value *jgreedy = hbi_json_object_get(item, "greedy_ids");

        size_t nm = hbi_json_array_count(jmsgs);
        hb_chat_message msgs[16] = {0};
        if (nm > 16u) {
            failures++;
            continue;
        }
        for (size_t m = 0u; m < nm; m++) {
            const hbi_json_value *jm = hbi_json_array_at(jmsgs, m);
            msgs[m].role = hbi_json_as_string(hbi_json_object_get(jm, "role"));
            msgs[m].content = hbi_json_as_string(hbi_json_object_get(jm, "content"));
        }

        char prompt_buf[16384] = {0};
        size_t plen = 0u;
        if (hb_x_chat_format(model, nm > 0u ? msgs : NULL, nm, 1, prompt_buf, sizeof(prompt_buf),
                             &plen) != HB_OK) {
            fprintf(stderr, "FAIL [%s/%s]: chat format failed\n", model_dir, pname);
            failures++;
            continue;
        }

        uint32_t in_ids[4096] = {0};
        uint32_t n_in = 0u;
        if (hb_x_tokenize(model, prompt_buf, 0, in_ids, 4096u, &n_in) != HB_OK) {
            fprintf(stderr, "FAIL [%s/%s]: tokenize failed\n", model_dir, pname);
            failures++;
            continue;
        }

        size_t exp_in_n = hbi_json_array_count(jin);
        if (n_in != (uint32_t)exp_in_n) {
            fprintf(stderr, "FAIL [%s/%s]: input_ids len got=%u exp=%zu\n", model_dir, pname, n_in,
                    exp_in_n);
            failures++;
            continue;
        }
        bool in_ok = true;
        for (size_t i = 0u; i < exp_in_n; i++) {
            uint32_t eid = (uint32_t)hbi_json_as_number(hbi_json_array_at(jin, i));
            if (in_ids[i] != eid) {
                fprintf(stderr, "FAIL [%s/%s]: input_ids[%zu] got=%u exp=%u\n", model_dir, pname, i,
                        in_ids[i], eid);
                in_ok = false;
                break;
            }
        }
        if (!in_ok) {
            failures++;
            continue;
        }

        uint32_t exp_steps = (uint32_t)hbi_json_array_count(jgreedy);
        uint32_t out_ids[128] = {0};
        if (exp_steps > HB_ARRAY_LEN(out_ids)) {
            fprintf(stderr, "FAIL [%s/%s]: exp_steps %u > buffer %zu\n", model_dir, pname,
                    exp_steps, HB_ARRAY_LEN(out_ids));
            failures++;
            continue;
        }
        uint32_t out_n = 0u;
        uint32_t out_vocab = 0u;
        hb_generate_params gp;
        hb_generate_params_default(&gp);
        gp.max_new_tokens = exp_steps;
        gp.sampling.temperature = 0.0f;

        if (hb_x_generate_ids(session, in_ids, n_in, &gp, out_ids, &out_n, logits_buf,
                              info.vocab_size, &out_vocab) != HB_OK) {
            fprintf(stderr, "FAIL [%s/%s]: generate failed: %s\n", model_dir, pname,
                    hb_last_error_message());
            failures++;
            continue;
        }

        /* Check top-1 token and top-5 logits after prompt prefill */
        uint32_t top1_got = 0u;
        for (uint32_t v = 1u; v < out_vocab; v++) {
            if (logits_buf[v] > logits_buf[top1_got]) {
                top1_got = v;
            }
        }
        uint32_t top1_exp = (uint32_t)hbi_json_as_number(hbi_json_array_at(jtop5_ids, 0));
        if (top1_got != top1_exp) {
            fprintf(stderr, "FAIL [%s/%s]: top1 got=%u (%.5f) exp=%u (%.5f)\n", model_dir, pname,
                    top1_got, (double)logits_buf[top1_got], top1_exp,
                    (double)(top1_exp < out_vocab ? logits_buf[top1_exp] : 0.0f));
            failures++;
        }
        for (size_t k = 0u; k < 5u && k < hbi_json_array_count(jtop5_ids); k++) {
            uint32_t tid = (uint32_t)hbi_json_as_number(hbi_json_array_at(jtop5_ids, k));
            float eval = (float)hbi_json_as_number(hbi_json_array_at(jtop5_vals, k));
            float gval = (tid < out_vocab) ? logits_buf[tid] : 0.0f;
            float diff = fabsf(gval - eval);
            if (diff > max_logit_err) {
                max_logit_err = diff;
            }
            if (diff > 1e-2f) {
                fprintf(stderr, "FAIL [%s/%s]: top5[%zu] id=%u logit got=%.5f exp=%.5f diff=%.5f\n",
                        model_dir, pname, k, tid, (double)gval, (double)eval, (double)diff);
                failures++;
            }
        }

        hb_stats stats;
        memset(&stats, 0, sizeof(stats));
        stats.struct_size = (uint32_t)sizeof(stats);
        (void)hb_session_stats(session, &stats);

        bool early_eos_match =
            (exp_steps < 32u && out_n + 1u == exp_steps && stats.stop_reason == HB_STOP_EOS);
        if (out_n != exp_steps && !early_eos_match) {
            fprintf(stderr, "FAIL [%s/%s]: greedy len got=%u exp=%u (stop=%d)\n", model_dir, pname,
                    out_n, exp_steps, (int)stats.stop_reason);
            failures++;
        } else {
            for (uint32_t i = 0u; i < out_n; i++) {
                uint32_t eid = (uint32_t)hbi_json_as_number(hbi_json_array_at(jgreedy, i));
                if (out_ids[i] != eid) {
                    fprintf(stderr, "FAIL [%s/%s]: greedy[%u] got=%u exp=%u\n", model_dir, pname, i,
                            out_ids[i], eid);
                    failures++;
                    break;
                }
            }
        }

        sum_pre_tps += stats.prefill_tok_per_sec;
        sum_dec_tps += stats.decode_tok_per_sec;
    }

    printf("model [%s]: %zu prompts, failures=%d, max_top5_logit_err=%.5f, load=%.1f ms, "
           "avg_prefill=%.1f tok/s, avg_decode=%.1f tok/s\n",
           model_dir, n_prompts, failures, (double)max_logit_err, load_ms,
           n_prompts ? sum_pre_tps / (double)n_prompts : 0.0,
           n_prompts ? sum_dec_tps / (double)n_prompts : 0.0);

    free(logits_buf);
    hb_session_free(session);
    hb_model_free(model);
    hbi_json_free(root, alloc);
    return failures == 0 ? 0 : 1;
}

typedef struct dense_target {
    const char *dir_name;
    const char *expected_file;
} dense_target;

static const dense_target k_dense_targets[4] = {
    {"smollm2-135m-instruct", "tests/conformance/expected_smollm2.json"},
    {"qwen2.5-0.5b-instruct", "tests/conformance/expected_qwen25.json"},
    {"qwen3-0.6b", "tests/conformance/expected_qwen3.json"},
    {"tinyllama-1.1b-chat-v1.0", "tests/conformance/expected_tinyllama.json"},
};

int main(int argc, char **argv) {
    if (argc == 3) {
        return verify_model_against_expected(argv[1], argv[2]);
    }
    if (argc == 1 || (argc == 2 && strcmp(argv[1], "--auto") == 0)) {
        const char *models_dir = getenv("HB_MODELS_DIR");
        if (!models_dir || models_dir[0] == '\0') {
            printf("models_greedy: HB_MODELS_DIR not set; skipping real-model checks.\n");
            return 77;
        }
        int failed = 0;
        for (size_t i = 0u; i < 4u; i++) {
            char mdir[512];
            snprintf(mdir, sizeof(mdir), "%s/%s", models_dir, k_dense_targets[i].dir_name);
            if (!hbi_path_is_dir(mdir) || !hbi_path_exists(k_dense_targets[i].expected_file)) {
                fprintf(stderr, "models_greedy: missing model '%s' or oracle '%s'\n", mdir,
                        k_dense_targets[i].expected_file);
                failed++;
                continue;
            }
            if (verify_model_against_expected(mdir, k_dense_targets[i].expected_file) != 0) {
                failed++;
            }
        }
        return failed == 0 ? 0 : 1;
    }
    fprintf(stderr, "Usage: %s <model_dir> <expected.json> | [--auto]\n", argv[0]);
    return 2;
}
