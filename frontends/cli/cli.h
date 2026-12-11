/* cli.h — Shared CLI declarations and argument parser (PROMT 22–23). */
#ifndef HB_CLI_H
#define HB_CLI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct hb_cli_common_opts {
    const char *model_path;
    const char *system_prompt;
    const char *chat_template;
    uint32_t max_tokens;
    float temperature;
    int top_k;
    float top_p;
    float min_p;
    float repeat_penalty;
    uint64_t seed;
    int threads;
    uint32_t ctx_len;
    bool raw_mode;
    bool no_stats;
    bool verbose;
    bool help;
} hb_cli_common_opts;

typedef struct hb_cli_run_opts {
    hb_cli_common_opts common;
    const char *prompt;
    const char *prompt_file;
    bool chat_mode;
} hb_cli_run_opts;

typedef struct hb_cli_chat_opts {
    hb_cli_common_opts common;
} hb_cli_chat_opts;

/* Parse `hb run` options (argv[0..argc-1] starting after `run`). */
int hb_cli_parse_run_args(int argc, char **argv, hb_cli_run_opts *out);

/* Parse `hb chat` options (argv[0..argc-1] starting after `chat`). */
int hb_cli_parse_chat_args(int argc, char **argv, hb_cli_chat_opts *out);

/* Execute `hb run` / `hb chat` / `hb bench` subcommands. Returns 0=ok, 1=usage, 2=load, 3=exec. */
int hb_cmd_run(int argc, char **argv);
int hb_cmd_chat(int argc, char **argv);
int hb_cmd_bench(int argc, char **argv);

#endif /* HB_CLI_H */
