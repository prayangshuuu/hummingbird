/* cmd_bench.c — `hb bench` prompt-processing and decode benchmark (PROMT 28). */
#include "cli.h"

#include <hummingbird/hummingbird.h>

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct bench_opts {
    const char *model_path;
    int threads;
    uint32_t pp_override;
    uint32_t tg_len;
    uint32_t reps;
    uint32_t ctx_len;
    bool json;
    bool help;
} bench_opts;

typedef struct bench_row {
    char name[16];
    double tok_per_sec;
    double time_ms;
    uint32_t n_tokens;
} bench_row;

static void print_bench_usage(FILE *out) {
    fprintf(out,
            "usage: hb bench -m <path> [options]\n"
            "\n"
            "options:\n"
            "  -m, --model PATH   model directory or file (required)\n"
            "  -t, --threads N    worker threads (0 = auto, default: 0)\n"
            "  -p, --pp N         single prompt-processing length override (default: 128,512)\n"
            "  -n, --tg N         token generation length (default: 128)\n"
            "  -r, --reps N       repetitions per measurement (default: 1)\n"
            "  -c, --ctx N        context length override\n"
            "      --json         emit JSON output instead of ASCII table\n"
            "  -h, --help         show this help and exit\n");
}

static int parse_u32_arg(const char *s, const char *flag, uint32_t *out) {
    if (!s || s[0] == '\0') {
        fprintf(stderr, "hb bench: %s requires a value\n", flag);
        return -1;
    }
    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v > UINT32_MAX) {
        fprintf(stderr, "hb bench: invalid %s value '%s'\n", flag, s);
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int parse_i32_arg(const char *s, const char *flag, int *out) {
    if (!s || s[0] == '\0') {
        fprintf(stderr, "hb bench: %s requires a value\n", flag);
        return -1;
    }
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < 0 || v > INT_MAX) {
        fprintf(stderr, "hb bench: invalid %s value '%s'\n", flag, s);
        return -1;
    }
    *out = (int)v;
    return 0;
}

static int parse_bench_args(int argc, char **argv, bench_opts *out) {
    memset(out, 0, sizeof(*out));
    out->tg_len = 128u;
    out->reps = 1u;

    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            out->help = true;
            return 0;
        }
        if (strcmp(arg, "--json") == 0) {
            out->json = true;
            continue;
        }
        if ((strcmp(arg, "-m") == 0 || strcmp(arg, "--model") == 0) && i + 1 < argc) {
            out->model_path = argv[++i];
            continue;
        }
        if (strncmp(arg, "--model=", 8u) == 0) {
            out->model_path = arg + 8u;
            continue;
        }
        if ((strcmp(arg, "-t") == 0 || strcmp(arg, "--threads") == 0) && i + 1 < argc) {
            if (parse_i32_arg(argv[++i], arg, &out->threads) != 0) {
                return 1;
            }
            continue;
        }
        if ((strcmp(arg, "-p") == 0 || strcmp(arg, "--pp") == 0) && i + 1 < argc) {
            if (parse_u32_arg(argv[++i], arg, &out->pp_override) != 0) {
                return 1;
            }
            continue;
        }
        if ((strcmp(arg, "-n") == 0 || strcmp(arg, "--tg") == 0) && i + 1 < argc) {
            if (parse_u32_arg(argv[++i], arg, &out->tg_len) != 0) {
                return 1;
            }
            continue;
        }
        if ((strcmp(arg, "-r") == 0 || strcmp(arg, "--reps") == 0) && i + 1 < argc) {
            if (parse_u32_arg(argv[++i], arg, &out->reps) != 0) {
                return 1;
            }
            continue;
        }
        if ((strcmp(arg, "-c") == 0 || strcmp(arg, "--ctx") == 0) && i + 1 < argc) {
            if (parse_u32_arg(argv[++i], arg, &out->ctx_len) != 0) {
                return 1;
            }
            continue;
        }
        fprintf(stderr, "hb bench: unknown or incomplete option '%s'\n", arg);
        return 1;
    }

    if (!out->model_path || out->model_path[0] == '\0') {
        fprintf(stderr, "hb bench: --model is required\n");
        return 1;
    }
    if (out->reps == 0u) {
        out->reps = 1u;
    }
    return 0;
}

static int discard_cb(const char *text_utf8, size_t len, void *user) {
    (void)text_utf8;
    (void)len;
    (void)user;
    return 0;
}

static void format_params(uint64_t n_params, char *buf, size_t cap) {
    if (n_params >= 1000000000ULL) {
        snprintf(buf, cap, "%.2fB", (double)n_params / 1e9);
    } else if (n_params >= 1000000ULL) {
        snprintf(buf, cap, "%.1fM", (double)n_params / 1e6);
    } else if (n_params >= 1000ULL) {
        snprintf(buf, cap, "%.1fK", (double)n_params / 1e3);
    } else {
        snprintf(buf, cap, "%llu", (unsigned long long)n_params);
    }
}

static int run_pp(hb_session *session, uint32_t vocab_size, uint32_t pp_len, uint32_t reps,
                  bench_row *out_row) {
    uint32_t *toks = (uint32_t *)malloc((size_t)pp_len * sizeof(uint32_t));
    if (!toks) {
        fprintf(stderr, "hb bench: OOM allocating %u prompt tokens\n", pp_len);
        return 1;
    }
    uint32_t mod = vocab_size > 16u ? (vocab_size - 16u) : vocab_size;
    for (uint32_t i = 0u; i < pp_len; i++) {
        toks[i] = (mod > 8u) ? (8u + ((i * 17u) % mod)) : (i % vocab_size);
    }

    hb_generate_params gp;
    hb_generate_params_default(&gp);
    gp.max_new_tokens = 1u;
    gp.sampling.temperature = 0.0f;

    double sum_tps = 0.0;
    double sum_ms = 0.0;
    for (uint32_t r = 0u; r < reps; r++) {
        hb_status st = hb_session_reset(session);
        if (st != HB_OK) {
            fprintf(stderr, "hb bench: session reset failed: %s\n", hb_last_error_message());
            free(toks);
            return 3;
        }
        st = hb_generate_tokens(session, toks, pp_len, &gp, discard_cb, NULL);
        if (st != HB_OK) {
            fprintf(stderr, "hb bench: prefill failed (%s): %s\n", hb_status_string(st),
                    hb_last_error_message());
            free(toks);
            return 3;
        }
        hb_stats stats;
        memset(&stats, 0, sizeof(stats));
        stats.struct_size = (uint32_t)sizeof(stats);
        if (hb_session_stats(session, &stats) == HB_OK) {
            sum_tps += stats.prefill_tok_per_sec;
            sum_ms += stats.prefill_ms;
        }
    }

    free(toks);
    snprintf(out_row->name, sizeof(out_row->name), "pp%u", pp_len);
    out_row->tok_per_sec = sum_tps / (double)reps;
    out_row->time_ms = sum_ms / (double)reps;
    out_row->n_tokens = pp_len;
    return 0;
}

static int run_tg(hb_session *session, uint32_t vocab_size, uint32_t tg_len, uint32_t reps,
                  bench_row *out_row) {
    static const uint32_t k_seeds[] = {42u, 275u, 198u, 100u, 11u, 1u};
    hb_generate_params gp;
    hb_generate_params_default(&gp);
    gp.max_new_tokens = tg_len;
    gp.sampling.temperature = 0.0f;

    double sum_tps = 0.0;
    double sum_ms = 0.0;
    uint32_t last_gen = 0u;

    for (uint32_t r = 0u; r < reps; r++) {
        hb_stats best_stats;
        memset(&best_stats, 0, sizeof(best_stats));

        for (size_t s = 0u; s < sizeof(k_seeds) / sizeof(k_seeds[0]); s++) {
            uint32_t tok = k_seeds[s] % vocab_size;
            hb_status st = hb_session_reset(session);
            if (st != HB_OK) {
                fprintf(stderr, "hb bench: session reset failed: %s\n", hb_last_error_message());
                return 3;
            }
            st = hb_generate_tokens(session, &tok, 1u, &gp, discard_cb, NULL);
            if (st != HB_OK) {
                fprintf(stderr, "hb bench: decode failed (%s): %s\n", hb_status_string(st),
                        hb_last_error_message());
                return 3;
            }
            hb_stats stats;
            memset(&stats, 0, sizeof(stats));
            stats.struct_size = (uint32_t)sizeof(stats);
            if (hb_session_stats(session, &stats) == HB_OK) {
                if (stats.generated_tokens >= best_stats.generated_tokens) {
                    best_stats = stats;
                }
                if (stats.generated_tokens >= tg_len) {
                    break;
                }
            }
        }
        sum_tps += best_stats.decode_tok_per_sec;
        sum_ms += best_stats.decode_ms;
        last_gen = best_stats.generated_tokens;
    }

    snprintf(out_row->name, sizeof(out_row->name), "tg%u", last_gen > 0u ? last_gen : tg_len);
    out_row->tok_per_sec = sum_tps / (double)reps;
    out_row->time_ms = sum_ms / (double)reps;
    out_row->n_tokens = last_gen;
    return 0;
}

int hb_cmd_bench(int argc, char **argv) {
    bench_opts opts;
    if (parse_bench_args(argc, argv, &opts) != 0) {
        return 1;
    }
    if (opts.help) {
        print_bench_usage(stdout);
        return 0;
    }

    hb_model_params mp;
    hb_model_params_default(&mp);
    mp.path = opts.model_path;
    mp.n_threads = opts.threads;

    hb_model *model = NULL;
    hb_status st = hb_model_load(&mp, &model);
    if (st != HB_OK) {
        fprintf(stderr, "hb bench: model load failed (%s): %s\n", hb_status_string(st),
                hb_last_error_message());
        return 2;
    }

    hb_model_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = (uint32_t)sizeof(info);
    if (hb_model_get_info(model, &info) != HB_OK) {
        hb_model_free(model);
        return 2;
    }

    uint32_t pp_list[2] = {128u, 512u};
    size_t n_pp = 2u;
    if (opts.pp_override > 0u) {
        pp_list[0] = opts.pp_override;
        n_pp = 1u;
    }

    uint32_t ctx_len = opts.ctx_len;
    if (ctx_len == 0u) {
        uint32_t want = (opts.pp_override > 0u ? opts.pp_override : 512u) + opts.tg_len + 16u;
        if (want < 1024u) {
            want = 1024u;
        }
        ctx_len = (info.ctx_len > 0u && want > info.ctx_len) ? info.ctx_len : want;
    }

    hb_session *session = NULL;
    st = hb_session_create(model, ctx_len, &session);
    if (st != HB_OK) {
        fprintf(stderr, "hb bench: session create failed (%s): %s\n", hb_status_string(st),
                hb_last_error_message());
        hb_model_free(model);
        return 3;
    }

    /* Warm up mmap weight pages with a single-token pass before timing. */
    {
        uint32_t warm_tok = 1u % info.vocab_size;
        hb_generate_params warm_gp;
        hb_generate_params_default(&warm_gp);
        warm_gp.max_new_tokens = 1u;
        warm_gp.sampling.temperature = 0.0f;
        (void)hb_generate_tokens(session, &warm_tok, 1u, &warm_gp, discard_cb, NULL);
    }

    bench_row rows[4];
    size_t n_rows = 0u;
    for (size_t i = 0u; i < n_pp; i++) {
        uint32_t pp = pp_list[i];
        if (pp >= ctx_len) {
            if (opts.pp_override == 0u && i == 0u && ctx_len > 4u) {
                pp = ctx_len - 2u;
            } else {
                continue;
            }
        }
        if (run_pp(session, info.vocab_size, pp, opts.reps, &rows[n_rows]) != 0) {
            hb_session_free(session);
            hb_model_free(model);
            return 3;
        }
        n_rows++;
    }

    if (opts.tg_len > 0u) {
        uint32_t tg = opts.tg_len;
        if (tg + 2u >= ctx_len && ctx_len > 4u) {
            tg = ctx_len - 2u;
        }
        if (run_tg(session, info.vocab_size, tg, opts.reps, &rows[n_rows]) != 0) {
            hb_session_free(session);
            hb_model_free(model);
            return 3;
        }
        n_rows++;
    }

    char params_buf[32];
    format_params(info.n_params, params_buf, sizeof(params_buf));
    char threads_buf[16];
    if (opts.threads <= 0) {
        snprintf(threads_buf, sizeof(threads_buf), "auto");
    } else {
        snprintf(threads_buf, sizeof(threads_buf), "%d", opts.threads);
    }

    if (opts.json) {
        printf("{\n  \"model\": \"%s\",\n  \"arch\": \"%s\",\n  \"params\": \"%s\",\n"
               "  \"dtype\": \"%s\",\n  \"threads\": \"%s\",\n  \"results\": [\n",
               opts.model_path, info.architecture, params_buf, info.dtype, threads_buf);
        for (size_t i = 0u; i < n_rows; i++) {
            printf(
                "    {\"test\": \"%s\", \"tokens\": %u, \"tok_per_sec\": %.2f, \"ms\": %.2f}%s\n",
                rows[i].name, rows[i].n_tokens, rows[i].tok_per_sec, rows[i].time_ms,
                (i + 1u < n_rows) ? "," : "");
        }
        printf("  ]\n}\n");
    } else {
        printf("| %-24s | %-8s | %-6s | %-7s | %-8s | %12s | %9s |\n", "model", "params", "dtype",
               "threads", "test", "tok/s", "ms");
        printf(
            "|--------------------------|----------|--------|---------|----------|--------------|"
            "-----------|\n");
        for (size_t i = 0u; i < n_rows; i++) {
            printf("| %-24s | %-8s | %-6s | %7s | %-8s | %12.2f | %9.2f |\n", info.architecture,
                   params_buf, info.dtype, threads_buf, rows[i].name, rows[i].tok_per_sec,
                   rows[i].time_ms);
        }
    }

    hb_session_free(session);
    hb_model_free(model);
    return 0;
}
