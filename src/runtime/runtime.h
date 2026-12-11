/* runtime.h — Orchestrator: owns the forward loop, sequences layers, drives the scheduler, produces
 * logits.
 *
 * Core-public header for the `runtime` module. Other modules include this;
 * external embedders use <hummingbird.h> instead. Symbols are prefixed
 * `hbi_` (internal, no stability guarantee). See docs/architecture.
 */
#ifndef HB_RUNTIME_H
#define HB_RUNTIME_H

#include "common/common.h"
#include "runtime/chat_template.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum hbi_sampler_type {
    HBI_SAMPLER_GREEDY = 0,
    HBI_SAMPLER_TOP_K = 1,
    HBI_SAMPLER_TOP_P = 2
} hbi_sampler_type;

typedef enum hbi_stop_reason {
    HBI_STOP_NONE = 0,
    HBI_STOP_EOS,
    HBI_STOP_LENGTH,
    HBI_STOP_CANCELLED,
    HBI_STOP_CONTEXT_FULL
} hbi_stop_reason;

typedef struct hbi_runtime_stats {
    uint32_t prefill_tokens;
    uint32_t generated_tokens;
    uint64_t prefill_time_ns;
    uint64_t decode_time_ns;
    hbi_stop_reason stop_reason;
} hbi_runtime_stats;

typedef struct hbi_sampler_config {
    float temperature;        /* 0.0f = greedy argmax */
    uint32_t top_k;           /* 0 = off */
    float top_p;              /* <=0 or >=1.0 = off */
    float min_p;              /* 0.0f = off */
    float repetition_penalty; /* <=0 or 1.0f = off */
    float presence_penalty;   /* 0.0f = off */
    float frequency_penalty;  /* 0.0f = off */
    uint32_t penalty_last_n;  /* 0 = all accepted tokens when penalties active */
    uint64_t seed;            /* deterministic PRNG seed */
} hbi_sampler_config;

typedef struct hbi_runtime_config {
    uint32_t max_new_tokens;
    bool greedy;
    bool keep_context;
    uint32_t eos_token_id;
    const uint32_t *eos_ids;
    uint32_t n_eos;
    hbi_sampler_type sampler; /* Added for HBI_SAMPLER_GREEDY etc. */
    hbi_sampler_config sampler_config;
    hbi_chat_template_id chat_template; /* HBI_CHAT_TEMPLATE_AUTO = auto-detect */
    uint32_t max_seq_len_override;      /* 0 = model default; caps KV allocation if smaller */
    int n_threads;                      /* <= 0 = auto (physical cores) */
} hbi_runtime_config;

/* Forward declarations */
typedef struct hbi_load_session hbi_load_session;
typedef struct hbi_allocator hbi_allocator;
typedef struct hbi_runtime_session hbi_runtime_session;
typedef struct hbi_model_adapter hbi_model_adapter;
typedef struct hbi_tokenizer_manager hbi_tokenizer_manager;

hbi_status hbi_runtime_session_create(const hbi_load_session *model,
                                      const hbi_model_adapter *adapter,
                                      const hbi_tokenizer_manager *tok_mgr,
                                      const hbi_runtime_config *config, hbi_allocator *allocator,
                                      hbi_runtime_session **out_session);

void hbi_runtime_session_destroy(hbi_runtime_session *s);
hbi_status hbi_session_cancel(hbi_runtime_session *s);
hbi_status hbi_session_reset(hbi_runtime_session *s);
void hbi_session_clear_cancel(hbi_runtime_session *s);
hbi_status hbi_runtime_session_stats(const hbi_runtime_session *s, hbi_runtime_stats *out);
hbi_status hbi_runtime_session_context_used(const hbi_runtime_session *s, uint32_t *out_n_past,
                                            uint32_t *out_ctx_len);
hbi_status hbi_runtime_session_copy_logits(const hbi_runtime_session *s, float *out, uint32_t cap,
                                           uint32_t *out_vocab);
hbi_chat_template_id hbi_runtime_session_chat_template(const hbi_runtime_session *s);
hbi_status hbi_runtime_session_set_ctx_len(hbi_runtime_session *s, uint32_t ctx_len);
hbi_status hbi_runtime_session_configure_generate(hbi_runtime_session *s, uint32_t max_new_tokens,
                                                  bool keep_context,
                                                  const hbi_sampler_config *sampler_cfg,
                                                  hbi_chat_template_id chat_template);

/* Human-readable module name. Never NULL. */
const char *hbi_runtime_name(void);

/* Compile-time self-check. Returns HBI_OK when the module is well-formed. */
hbi_status hbi_runtime_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* HB_RUNTIME_H */
