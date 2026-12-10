/* cmd_run.c — `hb run` one-shot text generation built solely on the public ABI (PROMT 22). */
#include "cli.h"

#include <hummingbird/hummingbird.h>

#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static atomic_int g_sigint_count = 0;

static void sigint_handler(int sig) {
    (void)sig;
    int prev = atomic_fetch_add_explicit(&g_sigint_count, 1, memory_order_relaxed);
    if (prev >= 1) {
        _Exit(130);
    }
}

static double elapsed_ms_since(const struct timespec *t0) {
    struct timespec t1;
    timespec_get(&t1, TIME_UTC);
    double sec = (double)(t1.tv_sec - t0->tv_sec);
    double nsec = (double)(t1.tv_nsec - t0->tv_nsec);
    return sec * 1000.0 + nsec / 1e6;
}

static char *read_stream_all(FILE *fp, size_t *out_len) {
    size_t cap = 4096u;
    size_t len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        return NULL;
    }
    for (;;) {
        if (len + 1024u > cap) {
            if (cap > SIZE_MAX / 2u) {
                free(buf);
                return NULL;
            }
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) {
                free(buf);
                return NULL;
            }
            buf = nb;
        }
        size_t n = fread(buf + len, 1u, cap - 1u - len, fp);
        len += n;
        if (n == 0u) {
            if (ferror(fp)) {
                free(buf);
                return NULL;
            }
            break;
        }
    }
    buf[len] = '\0';
    if (out_len) {
        *out_len = len;
    }
    return buf;
}

static char *read_prompt_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "hb run: failed to open prompt file '%s'\n", path);
        return NULL;
    }
    char *buf = read_stream_all(fp, out_len);
    fclose(fp);
    if (!buf) {
        fprintf(stderr, "hb run: failed to read prompt file '%s'\n", path);
    }
    return buf;
}

static void print_run_usage(FILE *out) {
    fprintf(out, "usage: hb run -m <path> (-p <text> | -p - | -f <file>) [options]\n"
                 "\n"
                 "options:\n"
                 "  -m, --model PATH         model directory or file (required)\n"
                 "  -p, --prompt TEXT        prompt string, or '-' to read stdin\n"
                 "  -f, --file PATH          read prompt from file\n"
                 "  -n, --max-tokens N       max generated tokens (default: 256)\n"
                 "      --temp F             sampling temperature, 0 = greedy (default: 0)\n"
                 "      --top-k N            top-k cutoff, 0 = off\n"
                 "      --top-p F            nucleus top-p cutoff, 0 = off\n"
                 "      --min-p F            min-p cutoff, 0 = off\n"
                 "      --repeat-penalty F   repetition penalty (default: 1.0)\n"
                 "      --seed N             PRNG seed\n"
                 "  -t, --threads N          worker threads (0 = auto)\n"
                 "  -c, --ctx N              context length override\n"
                 "      --chat               wrap prompt with auto-detected chat template\n"
                 "      --chat-template NAME override chat template (chatml/llama3/...)\n"
                 "      --system TEXT        system prompt (implies --chat)\n"
                 "      --raw                disable chat template\n"
                 "      --no-stats           suppress timing summary on stderr\n"
                 "  -v, --verbose            print model metadata on stderr\n"
                 "  -h, --help               show this help and exit\n");
}

typedef struct run_stream_ctx {
    hb_session *session;
    bool saw_output;
} run_stream_ctx;

static int on_run_token(const char *text_utf8, size_t len, void *user) {
    run_stream_ctx *ctx = (run_stream_ctx *)user;
    if (atomic_load_explicit(&g_sigint_count, memory_order_acquire) > 0) {
        (void)hb_session_cancel(ctx->session);
        return 1;
    }
    if (text_utf8 && len > 0u) {
        fwrite(text_utf8, 1u, len, stdout);
        fflush(stdout);
        ctx->saw_output = true;
    }
    if (atomic_load_explicit(&g_sigint_count, memory_order_acquire) > 0) {
        (void)hb_session_cancel(ctx->session);
        return 1;
    }
    return 0;
}

int hb_cmd_run(int argc, char **argv) {
    hb_cli_run_opts opts;
    if (hb_cli_parse_run_args(argc, argv, &opts) != 0) {
        return 1;
    }
    if (opts.common.help) {
        print_run_usage(stdout);
        return 0;
    }

    char *owned_prompt = NULL;
    const char *prompt = opts.prompt;
    if (opts.prompt_file) {
        owned_prompt = read_prompt_file(opts.prompt_file, NULL);
        if (!owned_prompt) {
            return 1;
        }
        prompt = owned_prompt;
    } else if (opts.prompt && strcmp(opts.prompt, "-") == 0) {
        owned_prompt = read_stream_all(stdin, NULL);
        if (!owned_prompt) {
            fprintf(stderr, "hb run: failed to read stdin\n");
            return 1;
        }
        prompt = owned_prompt;
    }

    struct timespec t_load0;
    timespec_get(&t_load0, TIME_UTC);

    hb_model_params mp;
    hb_model_params_default(&mp);
    mp.path = opts.common.model_path;
    mp.n_threads = opts.common.threads;

    hb_model *model = NULL;
    hb_status st = hb_model_load(&mp, &model);
    if (st != HB_OK) {
        fprintf(stderr, "hb run: model load failed (%s): %s\n", hb_status_string(st),
                hb_last_error_message());
        free(owned_prompt);
        return 2;
    }
    double load_ms = elapsed_ms_since(&t_load0);

    if (opts.common.verbose) {
        hb_model_info info;
        memset(&info, 0, sizeof(info));
        info.struct_size = (uint32_t)sizeof(info);
        if (hb_model_get_info(model, &info) == HB_OK) {
            fprintf(stderr,
                    "model: arch=%s layers=%u hidden=%u vocab=%u ctx=%u params=%llu template=%s "
                    "tok=%s\n",
                    info.architecture, info.n_layers, info.hidden_size, info.vocab_size,
                    info.ctx_len, (unsigned long long)info.n_params, info.chat_template,
                    hb_model_has_tokenizer(model) ? "yes" : "none");
        }
    }

    hb_session *session = NULL;
    st = hb_session_create(model, opts.common.ctx_len, &session);
    if (st != HB_OK) {
        fprintf(stderr, "hb run: session create failed (%s): %s\n", hb_status_string(st),
                hb_last_error_message());
        hb_model_free(model);
        free(owned_prompt);
        return 3;
    }

    hb_generate_params gp;
    hb_generate_params_default(&gp);
    gp.max_new_tokens = opts.common.max_tokens;
    gp.sampling.temperature = opts.common.temperature;
    gp.sampling.top_k = opts.common.top_k;
    gp.sampling.top_p = opts.common.top_p;
    gp.sampling.min_p = opts.common.min_p;
    gp.sampling.repetition_penalty = opts.common.repeat_penalty;
    gp.sampling.seed = opts.common.seed;
    if (opts.common.raw_mode) {
        gp.chat_template = "raw";
    } else if (opts.common.chat_template) {
        gp.chat_template = opts.common.chat_template;
    }

    atomic_store_explicit(&g_sigint_count, 0, memory_order_relaxed);
    void (*prev_sigint)(int) = signal(SIGINT, sigint_handler);

    run_stream_ctx stream_ctx = {.session = session, .saw_output = false};
    if (opts.chat_mode || (opts.common.system_prompt && !opts.common.raw_mode)) {
        hb_chat_message msgs[2];
        size_t n_msgs = 0u;
        if (opts.common.system_prompt) {
            msgs[n_msgs].role = "system";
            msgs[n_msgs].content = opts.common.system_prompt;
            n_msgs++;
        }
        msgs[n_msgs].role = "user";
        msgs[n_msgs].content = prompt;
        n_msgs++;
        st = hb_chat(session, msgs, n_msgs, &gp, on_run_token, &stream_ctx);
    } else {
        st = hb_generate(session, prompt, &gp, on_run_token, &stream_ctx);
    }

    signal(SIGINT, prev_sigint);
    if (stream_ctx.saw_output) {
        fputc('\n', stdout);
        fflush(stdout);
    }

    if (st != HB_OK) {
        fprintf(stderr, "hb run: generation failed (%s): %s\n", hb_status_string(st),
                hb_last_error_message());
        hb_session_free(session);
        hb_model_free(model);
        free(owned_prompt);
        return 3;
    }

    if (!opts.common.no_stats) {
        hb_stats stats;
        memset(&stats, 0, sizeof(stats));
        stats.struct_size = (uint32_t)sizeof(stats);
        if (hb_session_stats(session, &stats) == HB_OK) {
            fprintf(stderr,
                    "stats: prompt=%u (%.1f tok/s) generated=%u (%.1f tok/s) load=%.1f ms\n",
                    stats.prefill_tokens, stats.prefill_tok_per_sec, stats.generated_tokens,
                    stats.decode_tok_per_sec, load_ms);
        }
    }

    hb_session_free(session);
    hb_model_free(model);
    free(owned_prompt);
    return 0;
}
