/* cli.h — Shared CLI declarations and argument parser (PROMT 22). */
#ifndef HB_CLI_H
#define HB_CLI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct hb_cli_run_opts {
    const char *model_path;
    const char *prompt;
    const char *prompt_file;
    const char *system_prompt;
    uint32_t max_tokens;
    float temperature;
    int top_k;
    float top_p;
    float min_p;
    float repeat_penalty;
    uint64_t seed;
    int threads;
    uint32_t ctx_len;
    bool chat_mode;
    bool raw_mode;
    bool no_stats;
    bool verbose;
    bool help;
} hb_cli_run_opts;

/* Parse `hb run` options (argv[0..argc-1] starting after `run`).
 * Returns 0 on success, 1 on usage error (prints message to stderr). */
int hb_cli_parse_run_args(int argc, char **argv, hb_cli_run_opts *out);

/* Execute `hb run` subcommand. Returns 0=ok, 1=usage, 2=load, 3=generate. */
int hb_cmd_run(int argc, char **argv);

#endif /* HB_CLI_H */
