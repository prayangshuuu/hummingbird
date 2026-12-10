/* cli_args.c — Dependency-free CLI argument parser (PROMT 22). */
#include "cli.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool parse_u32_val(const char *opt, const char *val, uint32_t *out) {
    if (!val || val[0] == '\0' || val[0] == '-') {
        fprintf(stderr, "hb run: invalid unsigned integer '%s' for %s\n", val ? val : "", opt);
        return false;
    }
    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(val, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v > (unsigned long)UINT32_MAX) {
        fprintf(stderr, "hb run: out-of-range integer '%s' for %s\n", val, opt);
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static bool parse_i32_val(const char *opt, const char *val, int *out) {
    if (!val || val[0] == '\0') {
        fprintf(stderr, "hb run: invalid integer '%s' for %s\n", val ? val : "", opt);
        return false;
    }
    errno = 0;
    char *end = NULL;
    long v = strtol(val, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < INT_MIN || v > INT_MAX) {
        fprintf(stderr, "hb run: out-of-range integer '%s' for %s\n", val, opt);
        return false;
    }
    *out = (int)v;
    return true;
}

static bool parse_u64_val(const char *opt, const char *val, uint64_t *out) {
    if (!val || val[0] == '\0' || val[0] == '-') {
        fprintf(stderr, "hb run: invalid integer '%s' for %s\n", val ? val : "", opt);
        return false;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(val, &end, 10);
    if (errno != 0 || !end || *end != '\0') {
        fprintf(stderr, "hb run: out-of-range integer '%s' for %s\n", val, opt);
        return false;
    }
    *out = (uint64_t)v;
    return true;
}

static bool parse_f32_val(const char *opt, const char *val, float *out) {
    if (!val || val[0] == '\0') {
        fprintf(stderr, "hb run: invalid float '%s' for %s\n", val ? val : "", opt);
        return false;
    }
    errno = 0;
    char *end = NULL;
    double v = strtod(val, &end);
    if (errno != 0 || !end || *end != '\0') {
        fprintf(stderr, "hb run: invalid float '%s' for %s\n", val, opt);
        return false;
    }
    *out = (float)v;
    return true;
}

static bool match_opt_val(int argc, char **argv, int *idx, const char *long_opt,
                          const char *short_opt, const char **out_val, bool *out_err) {
    const char *arg = argv[*idx];
    *out_err = false;

    if (short_opt && strcmp(arg, short_opt) == 0) {
        if (*idx + 1 >= argc) {
            fprintf(stderr, "hb run: option '%s' requires a value\n", arg);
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
                fprintf(stderr, "hb run: option '%s' requires a value\n", arg);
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

int hb_cli_parse_run_args(int argc, char **argv, hb_cli_run_opts *out) {
    memset(out, 0, sizeof(*out));
    out->max_tokens = 256u;
    out->temperature = 0.0f;
    out->repeat_penalty = 1.0f;

    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        const char *val = NULL;
        bool err = false;

        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            out->help = true;
            return 0;
        }
        if (strcmp(arg, "--chat") == 0) {
            out->chat_mode = true;
            continue;
        }
        if (strcmp(arg, "--raw") == 0) {
            out->raw_mode = true;
            continue;
        }
        if (strcmp(arg, "--no-stats") == 0) {
            out->no_stats = true;
            continue;
        }
        if (strcmp(arg, "--verbose") == 0 || strcmp(arg, "-v") == 0) {
            out->verbose = true;
            continue;
        }

        if (match_opt_val(argc, argv, &i, "--model", "-m", &val, &err)) {
            out->model_path = val;
            continue;
        }
        if (err) {
            return 1;
        }

        if (match_opt_val(argc, argv, &i, "--prompt", "-p", &val, &err)) {
            out->prompt = val;
            continue;
        }
        if (err) {
            return 1;
        }

        if (match_opt_val(argc, argv, &i, "--file", "-f", &val, &err)) {
            out->prompt_file = val;
            continue;
        }
        if (err) {
            return 1;
        }

        if (match_opt_val(argc, argv, &i, "--system", NULL, &val, &err)) {
            out->system_prompt = val;
            continue;
        }
        if (err) {
            return 1;
        }

        if (match_opt_val(argc, argv, &i, "--max-tokens", "-n", &val, &err)) {
            if (!parse_u32_val("--max-tokens", val, &out->max_tokens)) {
                return 1;
            }
            continue;
        }
        if (err) {
            return 1;
        }

        if (match_opt_val(argc, argv, &i, "--temp", NULL, &val, &err)) {
            if (!parse_f32_val("--temp", val, &out->temperature) || out->temperature < 0.0f) {
                fprintf(stderr, "hb run: --temp must be >= 0\n");
                return 1;
            }
            continue;
        }
        if (err) {
            return 1;
        }

        if (match_opt_val(argc, argv, &i, "--top-k", NULL, &val, &err)) {
            if (!parse_i32_val("--top-k", val, &out->top_k) || out->top_k < 0) {
                fprintf(stderr, "hb run: --top-k must be >= 0\n");
                return 1;
            }
            continue;
        }
        if (err) {
            return 1;
        }

        if (match_opt_val(argc, argv, &i, "--top-p", NULL, &val, &err)) {
            if (!parse_f32_val("--top-p", val, &out->top_p) || out->top_p < 0.0f ||
                out->top_p > 1.0f) {
                fprintf(stderr, "hb run: --top-p must be in [0, 1]\n");
                return 1;
            }
            continue;
        }
        if (err) {
            return 1;
        }

        if (match_opt_val(argc, argv, &i, "--min-p", NULL, &val, &err)) {
            if (!parse_f32_val("--min-p", val, &out->min_p) || out->min_p < 0.0f ||
                out->min_p > 1.0f) {
                fprintf(stderr, "hb run: --min-p must be in [0, 1]\n");
                return 1;
            }
            continue;
        }
        if (err) {
            return 1;
        }

        if (match_opt_val(argc, argv, &i, "--repeat-penalty", NULL, &val, &err)) {
            if (!parse_f32_val("--repeat-penalty", val, &out->repeat_penalty) ||
                out->repeat_penalty < 0.0f) {
                fprintf(stderr, "hb run: --repeat-penalty must be >= 0\n");
                return 1;
            }
            continue;
        }
        if (err) {
            return 1;
        }

        if (match_opt_val(argc, argv, &i, "--seed", NULL, &val, &err)) {
            if (!parse_u64_val("--seed", val, &out->seed)) {
                return 1;
            }
            continue;
        }
        if (err) {
            return 1;
        }

        if (match_opt_val(argc, argv, &i, "--threads", "-t", &val, &err)) {
            if (!parse_i32_val("--threads", val, &out->threads) || out->threads < 0) {
                fprintf(stderr, "hb run: --threads must be >= 0\n");
                return 1;
            }
            continue;
        }
        if (err) {
            return 1;
        }

        if (match_opt_val(argc, argv, &i, "--ctx", "-c", &val, &err)) {
            if (!parse_u32_val("--ctx", val, &out->ctx_len)) {
                return 1;
            }
            continue;
        }
        if (err) {
            return 1;
        }

        fprintf(stderr, "hb run: unknown option '%s'\n", arg);
        return 1;
    }

    if (!out->model_path || out->model_path[0] == '\0') {
        fprintf(stderr, "hb run: missing required option -m/--model PATH\n");
        return 1;
    }
    if (out->chat_mode && out->raw_mode) {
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
