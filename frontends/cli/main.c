/* main.c — the `hb` command-line frontend (uses ONLY <hummingbird/hummingbird.h>). */
#include "cli.h"

#include <hummingbird/hummingbird.h>

#include <stdio.h>
#include <string.h>

static int usage(FILE *out) {
    fprintf(out,
            "hb — Hummingbird inference runtime (v%s)\n"
            "\n"
            "usage: hb <command> [options]\n"
            "\n"
            "commands:\n"
            "  run       one-shot prompt completion\n"
            "  chat      interactive multi-turn session\n"
            "  bench     prompt-processing and decode benchmark\n"
            "  serve     OpenAI-compatible HTTP server (not yet implemented)\n"
            "  convert   produce a .hbm model container (not yet implemented)\n"
            "  doctor    inspect environment and model fit (not yet implemented)\n"
            "  plan      show the placement/memory plan (not yet implemented)\n"
            "\n"
            "options:\n"
            "  -h, --help       show this help and exit\n"
            "  -V, --version    print version and exit\n",
            hb_version_string());
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        usage(stderr);
        return 1;
    }

    const char *cmd = argv[1];

    if (strcmp(cmd, "-h") == 0 || strcmp(cmd, "--help") == 0) {
        return usage(stdout);
    }
    if (strcmp(cmd, "-V") == 0 || strcmp(cmd, "--version") == 0) {
        printf("hb %s (ABI %d)\n", hb_version_string(), hb_version());
        return 0;
    }
    if (strcmp(cmd, "run") == 0) {
        return hb_cmd_run(argc - 2, argv + 2);
    }
    if (strcmp(cmd, "chat") == 0) {
        return hb_cmd_chat(argc - 2, argv + 2);
    }
    if (strcmp(cmd, "bench") == 0) {
        return hb_cmd_bench(argc - 2, argv + 2);
    }

    static const char *const stubbed[] = {"serve", "convert", "doctor", "plan"};
    for (size_t i = 0; i < sizeof(stubbed) / sizeof(stubbed[0]); ++i) {
        if (strcmp(cmd, stubbed[i]) == 0) {
            fprintf(stderr, "hb: '%s' is not implemented yet.\n", cmd);
            return (int)HB_ERR_NOT_IMPLEMENTED;
        }
    }

    fprintf(stderr, "hb: unknown command '%s'\n\n", cmd);
    usage(stderr);
    return 1;
}
