/* bench_forward.c — Multi-threaded forward throughput benchmark via the public ABI.
 *
 * Reports prefill and decode tok/s at 1, 2, 4, and auto (physical cores) threads
 * for real models (defaulting to SmolLM2-135M and Qwen2.5-0.5B under models/).
 */
#include <hummingbird/hummingbird.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double elapsed_ms_since(const struct timespec *t0) {
    struct timespec t1;
    timespec_get(&t1, TIME_UTC);
    return (double)(t1.tv_sec - t0->tv_sec) * 1000.0 + (double)(t1.tv_nsec - t0->tv_nsec) / 1e6;
}

static int discard_token(const char *text_utf8, size_t len, void *user) {
    (void)text_utf8;
    (void)len;
    (void)user;
    return 0;
}

static void bench_one_model(const char *label, const char *path, uint32_t max_new_tokens) {
    const int counts[] = {1, 2, 4, 0};
    double baseline_decode = 0.0;

    printf("\n=== %s (%s) ===\n", label, path);
    printf("%-10s %10s %14s %14s %10s\n", "threads", "load_ms", "prefill_tok/s", "decode_tok/s",
           "speedup");

    for (size_t i = 0; i < sizeof(counts) / sizeof(counts[0]); i++) {
        int nt = counts[i];
        hb_model_params mp;
        hb_model_params_default(&mp);
        mp.path = path;
        mp.n_threads = nt;

        struct timespec t_load0;
        timespec_get(&t_load0, TIME_UTC);

        hb_model *model = NULL;
        hb_status st = hb_model_load(&mp, &model);
        double load_ms = elapsed_ms_since(&t_load0);
        if (st != HB_OK) {
            fprintf(stderr, "bench_forward: failed to load %s (%s): %s\n", path,
                    hb_status_string(st), hb_last_error_message());
            return;
        }

        hb_session *session = NULL;
        st = hb_session_create(model, 512u, &session);
        if (st != HB_OK) {
            fprintf(stderr, "bench_forward: session_create failed (%s): %s\n", hb_status_string(st),
                    hb_last_error_message());
            hb_model_free(model);
            return;
        }

        hb_generate_params gp;
        hb_generate_params_default(&gp);
        gp.max_new_tokens = max_new_tokens;
        gp.sampling.temperature = 0.0f;

        hb_chat_message msg = {
            .role = "user",
            .content = "Write a detailed paragraph explaining how CPU caches and memory bandwidth "
                       "affect neural network inference speed.",
        };
        st = hb_chat(session, &msg, 1u, &gp, discard_token, NULL);
        if (st != HB_OK) {
            fprintf(stderr, "bench_forward: generate failed (%s): %s\n", hb_status_string(st),
                    hb_last_error_message());
            hb_session_free(session);
            hb_model_free(model);
            return;
        }

        hb_stats stats;
        memset(&stats, 0, sizeof(stats));
        stats.struct_size = (uint32_t)sizeof(stats);
        if (hb_session_stats(session, &stats) == HB_OK) {
            if (nt == 1) {
                baseline_decode = stats.decode_tok_per_sec;
            }
            double speedup =
                baseline_decode > 0.0 ? stats.decode_tok_per_sec / baseline_decode : 0.0;
            char tlabel[16];
            if (nt == 0) {
                snprintf(tlabel, sizeof(tlabel), "auto");
            } else {
                snprintf(tlabel, sizeof(tlabel), "%d", nt);
            }
            printf("%-10s %10.1f %14.2f %14.2f %9.2fx\n", tlabel, load_ms,
                   stats.prefill_tok_per_sec, stats.decode_tok_per_sec, speedup);
        }

        hb_session_free(session);
        hb_model_free(model);
    }
}

int main(int argc, char **argv) {
    uint32_t max_new_tokens = 32u;
    if (argc >= 2) {
        for (int i = 1; i < argc; i++) {
            bench_one_model(argv[i], argv[i], max_new_tokens);
        }
        return 0;
    }

    const char *models_dir = getenv("HB_MODELS_DIR");
    if (!models_dir || models_dir[0] == '\0') {
        models_dir = "models";
    }

    char smol_path[512];
    char qwen_path[512];
    snprintf(smol_path, sizeof(smol_path), "%s/smollm2-135m-instruct", models_dir);
    snprintf(qwen_path, sizeof(qwen_path), "%s/qwen2.5-0.5b-instruct", models_dir);

    bench_one_model("SmolLM2-135M", smol_path, max_new_tokens);
    bench_one_model("Qwen2.5-0.5B", qwen_path, max_new_tokens);
    return 0;
}
