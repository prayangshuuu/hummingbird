/* cli_args.c — Dependency-free CLI argument parser (PROMT 22–23). */
#include "cli.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool parse_u32_val(const char *cmd, const char *opt, const char *val, uint32_t *out) {
    if (!val || val[0] == '\0' || val[0] == '-') {
        fprintf(stderr, "hb %s: invalid unsigned integer '%s' for %s\n", cmd, val ? val : "", opt);
        return false;
    }
    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(val, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v > (unsigned long)UINT32_MAX) {
        fprintf(stderr, "hb %s: out-of-range integer '%s' for %s\n", cmd, val, opt);
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static bool parse_i32_val(const char *cmd, const char *opt, const char *val, int *out) {
    if (!val || val[0] == '\0') {
        fprintf(stderr, "hb %s: invalid integer '%s' for %s\n", cmd, val ? val : "", opt);
        return false;
    }
    errno = 0;
    char *end = NULL;
    long v = strtol(val, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < INT_MIN || v > INT_MAX) {
        fprintf(stderr, "hb %s: out-of-range integer '%s' for %s\n", cmd, val, opt);
        return false;
    }
    *out = (int)v;
    return true;
}

static bool parse_u64_val(const char *cmd, const char *opt, const char *val, uint64_t *out) {
    if (!val || val[0] == '\0' || val[0] == '-') {
        fprintf(stderr, "hb %s: invalid integer '%s' for %s\n", cmd, val ? val : "", opt);
        return false;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(val, &end, 10);
    if (errno != 0 || !end || *end != '\0') {
        fprintf(stderr, "hb %s: out-of-range integer '%s' for %s\n", cmd, val, opt);
        return false;
    }
    *out = (uint64_t)v;
    return true;
}

static bool parse_f32_val(const char *cmd, const char *opt, const char *val, float *out) {
    if (!val || val[0] == '\0') {
        fprintf(stderr, "hb %s: invalid float '%s' for %s\n", cmd, val ? val : "", opt);
        return false;
    }
    errno = 0;
    char *end = NULL;
    double v = strtod(val, &end);
    if (errno != 0 || !end || *end != '\0') {
        fprintf(stderr, "hb %s: invalid float '%s' for %s\n", cmd, val, opt);
        return false;
    }
    *out = (float)v;
    return true;
}

static bool match_opt_val(const char *cmd, int argc, char **argv, int *idx, const char *long_opt,
                          const char *short_opt, const char **out_val, bool *out_err) {
    const char *arg = argv[*idx];
    *out_err = false;

    if (short_opt && strcmp(arg, short_opt) == 0) {
        if (*idx + 1 >= argc) {
            fprintf(stderr, "hb %s: option '%s' requires a value\n", cmd, arg);
            *out_err = true;
            return false;
        }
        *out_val = argv[++(*idx)];
        return true;
    }
    if (long_opt) {
        size_t llen = strlen(long_opt);
        if (strcmp(arg, long_opt) == 0) {
            if (*idx + 1 >= argc) {
                fprintf(stderr, "hb %s: option '%s' requires a value\n", cmd, arg);
                *out_err = true;
                return false;
            }
            *out_val = argv[++(*idx)];
            return true;
        }
        if (strncmp(arg, long_opt, llen) == 0 && arg[llen] == '=') {
            *out_val = arg + llen + 1u;
            return true;
        }
    }
    return false;
}

static void init_common_defaults(hb_cli_common_opts *c) {
    memset(c, 0, sizeof(*c));
    c->max_tokens = 256u;
    c->temperature = 0.0f;
    c->repeat_penalty = 1.0f;
}

/* Returns: 1 if matched, 0 if not matched, -1 on parse error. */
static int parse_common_opt(const char *cmd, int argc, char **argv, int *idx,
                            hb_cli_common_opts *c) {
    const char *arg = argv[*idx];
    const char *val = NULL;
    bool err = false;

    if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
        c->help = true;
        return 1;
    }
    if (strcmp(arg, "--raw") == 0) {
        c->raw_mode = true;
        return 1;
    }
    if (strcmp(arg, "--no-stats") == 0) {
        c->no_stats = true;
        return 1;
    }
    if (strcmp(arg, "--verbose") == 0 || strcmp(arg, "-v") == 0) {
        c->verbose = true;
        return 1;
    }

    if (match_opt_val(cmd, argc, argv, idx, "--model", "-m", &val, &err)) {
        c->model_path = val;
        return 1;
    }
    if (err) {
        return -1;
    }
    if (match_opt_val(cmd, argc, argv, idx, "--system", NULL, &val, &err)) {
        c->system_prompt = val;
        return 1;
    }
    if (err) {
        return -1;
    }
    if (match_opt_val(cmd, argc, argv, idx, "--chat-template", NULL, &val, &err)) {
        c->chat_template = val;
        return 1;
    }
    if (err) {
        return -1;
    }
    if (match_opt_val(cmd, argc, argv, idx, "--max-tokens", "-n", &val, &err)) {
        return parse_u32_val(cmd, "--max-tokens", val, &c->max_tokens) ? 1 : -1;
    }
    if (err) {
        return -1;
    }
    if (match_opt_val(cmd, argc, argv, idx, "--temp", NULL, &val, &err)) {
        if (!parse_f32_val(cmd, "--temp", val, &c->temperature) || c->temperature < 0.0f) {
            fprintf(stderr, "hb %s: --temp must be >= 0\n", cmd);
            return -1;
        }
        return 1;
    }
    if (err) {
        return -1;
    }
    if (match_opt_val(cmd, argc, argv, idx, "--top-k", NULL, &val, &err)) {
        if (!parse_i32_val(cmd, "--top-k", val, &c->top_k) || c->top_k < 0) {
            fprintf(stderr, "hb %s: --top-k must be >= 0\n", cmd);
            return -1;
        }
        return 1;
    }
    if (err) {
        return -1;
    }
    if (match_opt_val(cmd, argc, argv, idx, "--top-p", NULL, &val, &err)) {
        if (!parse_f32_val(cmd, "--top-p", val, &c->top_p) || c->top_p < 0.0f || c->top_p > 1.0f) {
            fprintf(stderr, "hb %s: --top-p must be in [0, 1]\n", cmd);
            return -1;
        }
        return 1;
    }
    if (err) {
        return -1;
    }
    if (match_opt_val(cmd, argc, argv, idx, "--min-p", NULL, &val, &err)) {
        if (!parse_f32_val(cmd, "--min-p", val, &c->min_p) || c->min_p < 0.0f || c->min_p > 1.0f) {
            fprintf(stderr, "hb %s: --min-p must be in [0, 1]\n", cmd);
            return -1;
        }
        return 1;
    }
    if (err) {
        return -1;
    }
    if (match_opt_val(cmd, argc, argv, idx, "--repeat-penalty", NULL, &val, &err)) {
        if (!parse_f32_val(cmd, "--repeat-penalty", val, &c->repeat_penalty) ||
            c->repeat_penalty < 0.0f) {
            fprintf(stderr, "hb %s: --repeat-penalty must be >= 0\n", cmd);
            return -1;
        }
        return 1;
    }
    if (err) {
        return -1;
    }
    if (match_opt_val(cmd, argc, argv, idx, "--seed", NULL, &val, &err)) {
        return parse_u64_val(cmd, "--seed", val, &c->seed) ? 1 : -1;
    }
    if (err) {
        return -1;
    }
    if (match_opt_val(cmd, argc, argv, idx, "--threads", "-t", &val, &err)) {
        if (!parse_i32_val(cmd, "--threads", val, &c->threads) || c->threads < 0) {
            fprintf(stderr, "hb %s: --threads must be >= 0\n", cmd);
            return -1;
        }
        return 1;
    }
    if (err) {
        return -1;
    }
    if (match_opt_val(cmd, argc, argv, idx, "--ctx", "-c", &val, &err)) {
        return parse_u32_val(cmd, "--ctx", val, &c->ctx_len) ? 1 : -1;
    }
    if (err) {
        return -1;
    }
    return 0;
}

int hb_cli_parse_run_args(int argc, char **argv, hb_cli_run_opts *out) {
    memset(out, 0, sizeof(*out));
    init_common_defaults(&out->common);

    for (int i = 0; i < argc; i++) {
        int rc = parse_common_opt("run", argc, argv, &i, &out->common);
        if (rc < 0) {
            return 1;
        }
        if (out->common.help) {
            return 0;
        }
        if (rc > 0) {
            continue;
        }

        const char *arg = argv[i];
        const char *val = NULL;
        bool err = false;
        if (strcmp(arg, "--chat") == 0) {
            out->chat_mode = true;
            continue;
        }
        if (match_opt_val("run", argc, argv, &i, "--prompt", "-p", &val, &err)) {
            out->prompt = val;
            continue;
        }
        if (err) {
            return 1;
        }
        if (match_opt_val("run", argc, argv, &i, "--file", "-f", &val, &err)) {
            out->prompt_file = val;
            continue;
        }
        if (err) {
            return 1;
        }

        fprintf(stderr, "hb run: unknown option '%s'\n", arg);
        return 1;
    }

    if (!out->common.model_path || out->common.model_path[0] == '\0') {
        fprintf(stderr, "hb run: missing required option -m/--model PATH\n");
        return 1;
    }
    if (out->chat_mode && out->common.raw_mode) {
        fprintf(stderr, "hb run: --chat and --raw cannot be used together\n");
        return 1;
    }
    if (out->prompt && out->prompt_file) {
        fprintf(stderr, "hb run: --prompt and --file cannot be used together\n");
        return 1;
    }
    if (!out->prompt && !out->prompt_file) {
        fprintf(stderr, "hb run: one of -p/--prompt or -f/--file is required\n");
        return 1;
    }
    return 0;
}

int hb_cli_parse_chat_args(int argc, char **argv, hb_cli_chat_opts *out) {
    memset(out, 0, sizeof(*out));
    init_common_defaults(&out->common);

    for (int i = 0; i < argc; i++) {
        int rc = parse_common_opt("chat", argc, argv, &i, &out->common);
        if (rc < 0) {
            return 1;
        }
        if (out->common.help) {
            return 0;
        }
        if (rc > 0) {
            continue;
        }
        fprintf(stderr, "hb chat: unknown option '%s'\n", argv[i]);
        return 1;
    }

    if (!out->common.model_path || out->common.model_path[0] == '\0') {
        fprintf(stderr, "hb chat: missing required option -m/--model PATH\n");
        return 1;
    }
    return 0;
}
