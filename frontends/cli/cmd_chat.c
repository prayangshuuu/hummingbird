/* cmd_chat.c — `hb chat` interactive multi-turn chat with KV cache reuse (PROMT 23). */
#include "cli.h"

#include <hummingbird/hummingbird.h>

#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static atomic_int g_chat_sigint = 0;

static void chat_sigint_handler(int sig) {
    (void)sig;
    atomic_store_explicit(&g_chat_sigint, 1, memory_order_relaxed);
}

static char *xstrdup(const char *s) {
    if (!s) {
        return NULL;
    }
    size_t n = strlen(s);
    char *p = (char *)malloc(n + 1u);
    if (p) {
        memcpy(p, s, n + 1u);
    }
    return p;
}

typedef struct str_buf {
    char *data;
    size_t len;
    size_t cap;
} str_buf;

static bool sb_append_n(str_buf *b, const char *s, size_t n) {
    if (n == 0u) {
        if (!b->data) {
            b->data = (char *)malloc(64u);
            if (!b->data) {
                return false;
            }
            b->cap = 64u;
            b->data[0] = '\0';
        }
        return true;
    }
    if (b->len + n + 1u > b->cap) {
        size_t ncap = b->cap == 0u ? 128u : b->cap;
        while (ncap < b->len + n + 1u) {
            if (ncap > SIZE_MAX / 2u) {
                return false;
            }
            ncap *= 2u;
        }
        char *nb = (char *)realloc(b->data, ncap);
        if (!nb) {
            return false;
        }
        b->data = nb;
        b->cap = ncap;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

static void sb_free(str_buf *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0u;
    b->cap = 0u;
}

static bool read_raw_line(FILE *fp, str_buf *out) {
    out->len = 0u;
    if (out->data) {
        out->data[0] = '\0';
    }
    char chunk[512];
    bool got_any = false;
    while (fgets(chunk, sizeof(chunk), fp) != NULL) {
        got_any = true;
        size_t n = strlen(chunk);
        if (!sb_append_n(out, chunk, n)) {
            return false;
        }
        if (n > 0u && chunk[n - 1u] == '\n') {
            break;
        }
    }
    return got_any;
}

/* Returns 1 if an input turn was read, 0 on EOF. Strips trailing newline. */
static int read_chat_turn_input(FILE *fp, str_buf *out) {
    out->len = 0u;
    if (out->data) {
        out->data[0] = '\0';
    }

    str_buf line = {0};
    if (!read_raw_line(fp, &line)) {
        sb_free(&line);
        return 0;
    }

    /* Strip trailing \r\n or \n */
    while (line.len > 0u &&
           (line.data[line.len - 1u] == '\n' || line.data[line.len - 1u] == '\r')) {
        line.data[--line.len] = '\0';
    }

    /* Triple-quote multi-line block mode */
    if (strncmp(line.data, "\"\"\"", 3u) == 0) {
        const char *rest = line.data + 3u;
        size_t rlen = strlen(rest);
        if (rlen >= 3u && strcmp(rest + rlen - 3u, "\"\"\"") == 0) {
            if (!sb_append_n(out, rest, rlen - 3u)) {
                sb_free(&line);
                return 0;
            }
            sb_free(&line);
            return 1;
        }
        if (!sb_append_n(out, rest, rlen)) {
            sb_free(&line);
            return 0;
        }
        while (read_raw_line(fp, &line)) {
            while (line.len > 0u &&
                   (line.data[line.len - 1u] == '\n' || line.data[line.len - 1u] == '\r')) {
                line.data[--line.len] = '\0';
            }
            if (line.len >= 3u && strcmp(line.data + line.len - 3u, "\"\"\"") == 0) {
                if (out->len > 0u && !sb_append_n(out, "\n", 1u)) {
                    break;
                }
                if (!sb_append_n(out, line.data, line.len - 3u)) {
                    break;
                }
                break;
            }
            if ((out->len > 0u && !sb_append_n(out, "\n", 1u)) ||
                !sb_append_n(out, line.data, line.len)) {
                break;
            }
        }
        sb_free(&line);
        return 1;
    }

    /* Trailing backslash continuation mode */
    for (;;) {
        bool cont = (line.len > 0u && line.data[line.len - 1u] == '\\');
        size_t copy_len = cont ? (line.len - 1u) : line.len;
        if (out->len > 0u && !sb_append_n(out, "\n", 1u)) {
            sb_free(&line);
            return 0;
        }
        if (!sb_append_n(out, line.data, copy_len)) {
            sb_free(&line);
            return 0;
        }
        if (!cont) {
            break;
        }
        if (!read_raw_line(fp, &line)) {
            break;
        }
        while (line.len > 0u &&
               (line.data[line.len - 1u] == '\n' || line.data[line.len - 1u] == '\r')) {
            line.data[--line.len] = '\0';
        }
    }

    sb_free(&line);
    return 1;
}

typedef struct chat_turn {
    char *user;
    char *assistant;
} chat_turn;

typedef struct chat_history {
    chat_turn *items;
    size_t count;
    size_t cap;
} chat_history;

static void history_clear(chat_history *h) {
    for (size_t i = 0u; i < h->count; i++) {
        free(h->items[i].user);
        free(h->items[i].assistant);
    }
    h->count = 0u;
}

static void history_free(chat_history *h) {
    history_clear(h);
    free(h->items);
    h->items = NULL;
    h->cap = 0u;
}

static bool history_push(chat_history *h, const char *u, const char *a) {
    if (h->count == h->cap) {
        size_t ncap = h->cap == 0u ? 8u : h->cap * 2u;
        chat_turn *ni = (chat_turn *)realloc(h->items, ncap * sizeof(chat_turn));
        if (!ni) {
            return false;
        }
        h->items = ni;
        h->cap = ncap;
    }
    char *uc = xstrdup(u ? u : "");
    char *ac = xstrdup(a ? a : "");
    if (!uc || !ac) {
        free(uc);
        free(ac);
        return false;
    }
    h->items[h->count].user = uc;
    h->items[h->count].assistant = ac;
    h->count++;
    return true;
}

static void history_drop_oldest(chat_history *h) {
    if (h->count == 0u) {
        return;
    }
    free(h->items[0].user);
    free(h->items[0].assistant);
    if (h->count > 1u) {
        memmove(&h->items[0], &h->items[1], (h->count - 1u) * sizeof(chat_turn));
    }
    h->count--;
}

typedef struct chat_stream_ctx {
    hb_session *session;
    str_buf *asst_buf;
    bool stream_to_stdout;
} chat_stream_ctx;

static int on_chat_token(const char *text_utf8, size_t len, void *user) {
    chat_stream_ctx *ctx = (chat_stream_ctx *)user;
    if (atomic_load_explicit(&g_chat_sigint, memory_order_acquire) != 0) {
        (void)hb_session_cancel(ctx->session);
        return 1;
    }
    if (text_utf8 && len > 0u) {
        if (ctx->stream_to_stdout) {
            fwrite(text_utf8, 1u, len, stdout);
            fflush(stdout);
        }
        if (ctx->asst_buf) {
            (void)sb_append_n(ctx->asst_buf, text_utf8, len);
        }
    }
    if (atomic_load_explicit(&g_chat_sigint, memory_order_acquire) != 0) {
        (void)hb_session_cancel(ctx->session);
        return 1;
    }
    return 0;
}

static void print_chat_usage(FILE *out) {
    fprintf(out, "usage: hb chat -m <path> [options]\n"
                 "\n"
                 "options:\n"
                 "  -m, --model PATH         model directory or file (required)\n"
                 "      --system TEXT        initial system prompt\n"
                 "      --chat-template NAME override chat template (chatml/llama3/...)\n"
                 "      --raw                disable chat template\n"
                 "  -n, --max-tokens N       max generated tokens per turn (default: 256)\n"
                 "      --temp F             sampling temperature, 0 = greedy (default: 0)\n"
                 "      --top-k N            top-k cutoff, 0 = off\n"
                 "      --top-p F            nucleus top-p cutoff, 0 = off\n"
                 "      --min-p F            min-p cutoff, 0 = off\n"
                 "      --repeat-penalty F   repetition penalty (default: 1.0)\n"
                 "      --seed N             PRNG seed\n"
                 "  -t, --threads N          worker threads (0 = auto)\n"
                 "  -c, --ctx N              context length override\n"
                 "  -v, --verbose            print model metadata on stderr\n"
                 "  -h, --help               show this help and exit\n"
                 "\n"
                 "interactive commands:\n"
                 "  /reset                   clear conversation history and KV cache\n"
                 "  /system TEXT             set system prompt and reset context\n"
                 "  /stats                   print last turn and KV cache usage\n"
                 "  /exit                    exit chat\n");
}

static hb_status replay_chat_from_history(hb_session *session, const char *system_prompt,
                                          const chat_history *hist, const char *new_user,
                                          const hb_generate_params *gp, str_buf *asst_out) {
    size_t cap = 2u + hist->count * 2u;
    hb_chat_message *msgs = (hb_chat_message *)malloc(cap * sizeof(hb_chat_message));
    if (!msgs) {
        return HB_ERR_NO_MEMORY;
    }
    size_t n = 0u;
    if (system_prompt && system_prompt[0] != '\0') {
        msgs[n].role = "system";
        msgs[n].content = system_prompt;
        n++;
    }
    for (size_t i = 0u; i < hist->count; i++) {
        msgs[n].role = "user";
        msgs[n].content = hist->items[i].user;
        n++;
        msgs[n].role = "assistant";
        msgs[n].content = hist->items[i].assistant;
        n++;
    }
    msgs[n].role = "user";
    msgs[n].content = new_user;
    n++;

    asst_out->len = 0u;
    if (asst_out->data) {
        asst_out->data[0] = '\0';
    }
    chat_stream_ctx sctx = {.session = session, .asst_buf = asst_out, .stream_to_stdout = true};
    hb_status st = hb_chat(session, msgs, n, gp, on_chat_token, &sctx);
    free(msgs);
    return st;
}

int hb_cmd_chat(int argc, char **argv) {
    hb_cli_chat_opts opts;
    if (hb_cli_parse_chat_args(argc, argv, &opts) != 0) {
        return 1;
    }
    if (opts.common.help) {
        print_chat_usage(stdout);
        return 0;
    }

    hb_model_params mp;
    hb_model_params_default(&mp);
    mp.path = opts.common.model_path;
    mp.n_threads = opts.common.threads;

    hb_model *model = NULL;
    hb_status st = hb_model_load(&mp, &model);
    if (st != HB_OK) {
        fprintf(stderr, "hb chat: model load failed (%s): %s\n", hb_status_string(st),
                hb_last_error_message());
        return 2;
    }

    if (opts.common.verbose) {
        hb_model_info info;
        memset(&info, 0, sizeof(info));
        info.struct_size = (uint32_t)sizeof(info);
        if (hb_model_get_info(model, &info) == HB_OK) {
            fprintf(stderr, "model: arch=%s ctx=%u vocab=%u template=%s\n", info.architecture,
                    info.ctx_len, info.vocab_size, info.chat_template);
        }
    }

    hb_session *session = NULL;
    st = hb_session_create(model, opts.common.ctx_len, &session);
    if (st != HB_OK) {
        fprintf(stderr, "hb chat: session create failed (%s): %s\n", hb_status_string(st),
                hb_last_error_message());
        hb_model_free(model);
        return 3;
    }

    const char *tpl_override = NULL;
    if (opts.common.raw_mode) {
        tpl_override = "raw";
    } else if (opts.common.chat_template) {
        tpl_override = opts.common.chat_template;
    }

    hb_generate_params gp;
    hb_generate_params_default(&gp);
    gp.max_new_tokens = opts.common.max_tokens;
    gp.keep_context = 1;
    gp.chat_template = tpl_override;
    gp.sampling.temperature = opts.common.temperature;
    gp.sampling.top_k = opts.common.top_k;
    gp.sampling.top_p = opts.common.top_p;
    gp.sampling.min_p = opts.common.min_p;
    gp.sampling.repetition_penalty = opts.common.repeat_penalty;
    gp.sampling.seed = opts.common.seed;

    char *system_prompt = opts.common.system_prompt ? xstrdup(opts.common.system_prompt) : NULL;
    chat_history hist = {0};
    str_buf input = {0};
    str_buf asst_buf = {0};
    bool has_prev_turn = false;
    int exit_code = 0;

    void (*prev_sigint)(int) = signal(SIGINT, chat_sigint_handler);

    for (;;) {
        atomic_store_explicit(&g_chat_sigint, 0, memory_order_relaxed);
        int r = read_chat_turn_input(stdin, &input);
        if (r == 0) {
            break; /* EOF / Ctrl-D */
        }
        const char *text = input.data ? input.data : "";
        if (text[0] == '\0') {
            continue;
        }

        if (strcmp(text, "/exit") == 0 || strcmp(text, "/quit") == 0) {
            break;
        }
        if (strcmp(text, "/reset") == 0) {
            history_clear(&hist);
            (void)hb_session_reset(session);
            has_prev_turn = false;
            printf("context reset.\n");
            fflush(stdout);
            continue;
        }
        if (strncmp(text, "/system", 7u) == 0 && (text[7] == '\0' || text[7] == ' ')) {
            const char *ns = (text[7] == ' ') ? (text + 8) : "";
            free(system_prompt);
            system_prompt = (ns[0] != '\0') ? xstrdup(ns) : NULL;
            history_clear(&hist);
            (void)hb_session_reset(session);
            has_prev_turn = false;
            printf("system prompt updated (context reset).\n");
            fflush(stdout);
            continue;
        }
        if (strcmp(text, "/stats") == 0) {
            hb_stats stats;
            memset(&stats, 0, sizeof(stats));
            stats.struct_size = (uint32_t)sizeof(stats);
            uint32_t n_past = 0u, ctx_len = 0u;
            (void)hb_session_stats(session, &stats);
            (void)hb_session_context_used(session, &n_past, &ctx_len);
            printf("stats: turns=%zu prompt=%u (%.1f tok/s) generated=%u (%.1f tok/s) ctx=%u/%u\n",
                   hist.count, stats.prefill_tokens, stats.prefill_tok_per_sec,
                   stats.generated_tokens, stats.decode_tok_per_sec, n_past, ctx_len);
            fflush(stdout);
            continue;
        }

        /* Format incremental turn delta. */
        size_t need = 0u;
        st = hb_chat_format_turn(session, tpl_override, system_prompt, text, has_prev_turn ? 0 : 1,
                                 NULL, 0u, &need);
        if (st != HB_OK) {
            fprintf(stderr, "hb chat: format failed (%s): %s\n", hb_status_string(st),
                    hb_last_error_message());
            exit_code = 3;
            break;
        }
        const char *turn_end = has_prev_turn ? hb_chat_format_turn_end(session, tpl_override) : "";
        size_t end_len = strlen(turn_end);
        char *delta = (char *)malloc(end_len + need + 1u);
        if (!delta) {
            exit_code = 3;
            break;
        }
        memcpy(delta, turn_end, end_len);
        st = hb_chat_format_turn(session, tpl_override, system_prompt, text, has_prev_turn ? 0 : 1,
                                 delta + end_len, need + 1u, &need);
        if (st != HB_OK) {
            free(delta);
            exit_code = 3;
            break;
        }

        gp.add_special_tokens = has_prev_turn ? 0 : -1;
        asst_buf.len = 0u;
        if (asst_buf.data) {
            asst_buf.data[0] = '\0';
        }
        chat_stream_ctx sctx = {
            .session = session, .asst_buf = &asst_buf, .stream_to_stdout = true};
        st = hb_generate(session, delta, &gp, on_chat_token, &sctx);
        free(delta);

        /* Check for context overflow during prefill (or full context). */
        if (st != HB_OK) {
            hb_stats err_st;
            memset(&err_st, 0, sizeof(err_st));
            err_st.struct_size = (uint32_t)sizeof(err_st);
            uint32_t n_past = 0u, ctx_len = 0u;
            (void)hb_session_stats(session, &err_st);
            (void)hb_session_context_used(session, &n_past, &ctx_len);

            if (err_st.stop_reason == HB_STOP_CONTEXT_FULL) {
                fprintf(stderr,
                        "notice: context overflow (%u/%u tokens); dropping oldest turn(s) and "
                        "re-prefilling\n",
                        n_past, ctx_len);
                while (st != HB_OK && hist.count > 0u) {
                    history_drop_oldest(&hist);
                    (void)hb_session_reset(session);
                    gp.add_special_tokens = -1;
                    st = replay_chat_from_history(session, system_prompt, &hist, text, &gp,
                                                  &asst_buf);
                }
                if (st != HB_OK && hist.count == 0u) {
                    (void)hb_session_reset(session);
                    gp.add_special_tokens = -1;
                    st = replay_chat_from_history(session, system_prompt, &hist, text, &gp,
                                                  &asst_buf);
                }
            }
        }

        if (st != HB_OK) {
            fprintf(stderr, "hb chat: generation failed (%s): %s\n", hb_status_string(st),
                    hb_last_error_message());
            exit_code = 3;
            break;
        }

        fputc('\n', stdout);
        fflush(stdout);
        (void)history_push(&hist, text, asst_buf.data ? asst_buf.data : "");
        has_prev_turn = true;
    }

    signal(SIGINT, prev_sigint);
    sb_free(&asst_buf);
    sb_free(&input);
    history_free(&hist);
    free(system_prompt);
    hb_session_free(session);
    hb_model_free(model);
    return exit_code;
}
