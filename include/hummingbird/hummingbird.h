/* hummingbird.h — Stable public C ABI for libhummingbird.
 *
 * This is the ONLY header external embedders should include:
 *
 *     #include <hummingbird/hummingbird.h>
 *
 * Stability contract (see docs/architecture/04-public-api.md, ADR DD-014):
 *   - Every symbol here is prefixed `hb_` and is semver-stable. It will not be
 *     removed or changed incompatibly without a major-version bump and an ADR.
 *   - Experimental, opt-in API lives in <hummingbird/hummingbird_experimental.h>
 *     under the `hb_x_` prefix and carries no stability guarantee.
 *   - Internal engine symbols use the `hbi_` prefix and are never installed.
 *   - C89, C17, and C++ compatible declarations only.
 *
 * Changelog:
 *   - ABI v2 (0.2.0): Added opaque model/session lifecycle, parameter structs
 *     with `struct_size`, text/token/chat generation, cancellation, stats, and
 *     thread-local error message query; appended HB_ERR_STATE and HB_ERR_AGAIN.
 *   - ABI v1 (0.1.0): Version and status-string surface.
 */
#ifndef HUMMINGBIRD_H
#define HUMMINGBIRD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Semantic version & ABI revision ─────────────────────────────────────── */
#include "hummingbird/hummingbird_version.h"

/* Packed integer form: MAJOR*10000 + MINOR*100 + PATCH. */
#define HB_VERSION (HB_VERSION_MAJOR * 10000 + HB_VERSION_MINOR * 100 + HB_VERSION_PATCH)

/* Monotonic ABI revision bumped whenever the public C ABI grows. */
#define HB_ABI_VERSION 2

/* ── Status codes ──────────────────────────────────────────────────────────
 * Stable numeric contract: values never change once assigned (append only).
 * Mirrors the internal `hbi_status` (src/common/common.h).
 */
typedef enum hb_status {
    HB_OK = 0,                  /* success */
    HB_ERR_UNKNOWN = 1,         /* unclassified failure */
    HB_ERR_INVALID_ARG = 2,     /* caller passed an invalid argument */
    HB_ERR_NO_MEMORY = 3,       /* allocation failed */
    HB_ERR_IO = 4,              /* filesystem / device I/O error */
    HB_ERR_NOT_FOUND = 5,       /* requested entity does not exist */
    HB_ERR_UNSUPPORTED = 6,     /* operation not supported in this build/config */
    HB_ERR_CORRUPT = 7,         /* malformed data (bad container, bounds check) */
    HB_ERR_NOT_IMPLEMENTED = 8, /* declared but not yet built (scaffold) */
    HB_ERR_STATE = 9,           /* called in an invalid lifecycle state */
    HB_ERR_AGAIN = 10           /* transient: resource busy / would block */
} hb_status;

typedef enum hb_stop_reason {
    HB_STOP_NONE = 0,
    HB_STOP_EOS = 1,
    HB_STOP_LENGTH = 2,
    HB_STOP_CANCELLED = 3,
    HB_STOP_CONTEXT_FULL = 4
} hb_stop_reason;

/* ── Opaque handles ──────────────────────────────────────────────────────── */

typedef struct hb_model hb_model;
typedef struct hb_session hb_session;

/* ── Parameter and diagnostic structs ────────────────────────────────────── */

typedef struct hb_model_params {
    uint32_t struct_size;
    const char *path;          /* directory (HF safetensors) or model file */
    int n_threads;             /* 0 = auto */
    const char *device;        /* NULL or "auto" or "cpu" */
    uint64_t ram_budget_bytes; /* 0 = unlimited */
} hb_model_params;

typedef struct hb_model_info {
    uint32_t struct_size;
    char architecture[64];
    char chat_template[32];
    char dtype[16];
    uint64_t n_params;
    uint32_t ctx_len;
    uint32_t vocab_size;
    uint32_t n_layers;
    uint32_t hidden_size;
} hb_model_info;

typedef struct hb_sampling_params {
    uint32_t struct_size;
    float temperature;        /* 0.0f = greedy argmax */
    float top_p;              /* <= 0 or >= 1.0f = off */
    float min_p;              /* 0.0f = off */
    float repetition_penalty; /* <= 0 or 1.0f = off */
    float presence_penalty;   /* 0.0f = off */
    float frequency_penalty;  /* 0.0f = off */
    int top_k;                /* 0 = off */
    uint32_t penalty_last_n;  /* 0 = all tokens when penalties active */
    uint64_t seed;            /* deterministic PRNG seed */
} hb_sampling_params;

typedef struct hb_generate_params {
    uint32_t struct_size;
    uint32_t max_new_tokens;   /* 0 = default (128) */
    int keep_context;          /* 0 = reset KV per call, nonzero = keep */
    int add_special_tokens;    /* -1 = auto, 0 = false, 1 = true */
    const char *chat_template; /* NULL = auto-detected, or "chatml"/"llama3"/... */
    hb_sampling_params sampling;
} hb_generate_params;

typedef struct hb_chat_message {
    const char *role;
    const char *content;
} hb_chat_message;

typedef struct hb_stats {
    uint32_t struct_size;
    uint32_t prefill_tokens;
    uint32_t generated_tokens;
    double prefill_ms;
    double decode_ms;
    double prefill_tok_per_sec;
    double decode_tok_per_sec;
    hb_stop_reason stop_reason;
} hb_stats;

/* Streaming token callback. Return nonzero to cancel generation early. */
typedef int (*hb_token_callback)(const char *text_utf8, size_t len, void *user);

/* ── Version / diagnostics ───────────────────────────────────────────────── */

/* Runtime library version (may differ from the compile-time HB_VERSION the
 * caller built against). Never NULL; e.g. "0.2.0". */
const char *hb_version_string(void);

/* Packed runtime version integer (see HB_VERSION). */
int hb_version(void);

/* Human-readable, non-localized description of a status code. Never NULL. */
const char *hb_status_string(hb_status status);

/* Thread-local diagnostic message from the most recent error on this thread.
 * Never NULL; returns "" when no error is recorded. */
const char *hb_last_error_message(void);

/* ── Parameter initializers ──────────────────────────────────────────────── */

void hb_model_params_default(hb_model_params *p);
void hb_sampling_params_default(hb_sampling_params *p);
void hb_generate_params_default(hb_generate_params *p);

/* ── Model lifecycle ─────────────────────────────────────────────────────── */

hb_status hb_model_load(const hb_model_params *p, hb_model **out);
void hb_model_free(hb_model *m); /* NULL-safe */
hb_status hb_model_get_info(const hb_model *m, hb_model_info *out);
int hb_model_has_tokenizer(const hb_model *m);

/* ── Session lifecycle and inference ─────────────────────────────────────── */

hb_status hb_session_create(hb_model *m, uint32_t ctx_len, hb_session **out);
void hb_session_free(hb_session *s); /* NULL-safe */
hb_status hb_session_reset(hb_session *s);

hb_status hb_generate(hb_session *s, const char *prompt, const hb_generate_params *p,
                      hb_token_callback cb, void *user);

hb_status hb_generate_tokens(hb_session *s, const uint32_t *tokens, uint32_t n_tokens,
                             const hb_generate_params *p, hb_token_callback cb, void *user);

hb_status hb_chat(hb_session *s, const hb_chat_message *msgs, size_t n, const hb_generate_params *p,
                  hb_token_callback cb, void *user);

/* Thread-safe cancellation of an active generation on `s`. */
hb_status hb_session_cancel(hb_session *s);

/* Performance and stop-reason statistics from the most recent generate/chat. */
hb_status hb_session_stats(const hb_session *s, hb_stats *out);

/* Query current KV cache cursor (`n_past`) and maximum context length (`ctx_len`). */
hb_status hb_session_context_used(const hb_session *s, uint32_t *out_n_past, uint32_t *out_ctx_len);

/* Format one incremental turn for KV-reusing chat (`chat_template` NULL = session default). */
hb_status hb_chat_format_turn(const hb_session *s, const char *chat_template,
                              const char *system_prompt, const char *user_prompt, int is_first_turn,
                              char *out, size_t cap, size_t *out_len);

/* Return static end-of-turn suffix for `s` (or `chat_template` override). */
const char *hb_chat_format_turn_end(const hb_session *s, const char *chat_template);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* HUMMINGBIRD_H */
