/* session.c — Runtime session lifecycle (RFC-019).
 *
 * Implements:
 *   hbi_runtime_session_create()
 *   hbi_runtime_session_destroy()
 *   hbi_session_cancel()
 *   hbi_session_reset()
 *   hbi_session_pipeline_reset()  [internal helper]
 */
#include "runtime/session.h"
#include "model/model_internal.h"
#include "runtime/chat_template.h"
#include "runtime/runtime.h"
#include "runtime/runtime_internal.h"
#include "runtime/sampler.h"
#include "stream/stream.h"
#include "tokenizer/tokenizer_hf.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/* ── Default config ───────────────────────────────────────────────────── */

static void apply_default_config(hbi_runtime_config *cfg) {
    if (cfg->max_new_tokens == 0) {
        cfg->max_new_tokens = 128u;
    }
    /* greedy shorthand overrides the sampler field */
    if (cfg->greedy) {
        cfg->sampler = HBI_SAMPLER_GREEDY;
    }
}

static void add_eos_id(hbi_runtime_session *s, uint32_t id) {
    if (s->eos_count >= HB_ARRAY_LEN(s->eos_list)) {
        return;
    }
    for (uint32_t i = 0; i < s->eos_count; i++) {
        if (s->eos_list[i] == id) {
            return;
        }
    }
    s->eos_list[s->eos_count++] = id;
}

static void parse_eos_csv(hbi_runtime_session *s, const char *str) {
    if (!str || str[0] == '\0') {
        return;
    }
    const char *p = str;
    while (*p != '\0' && s->eos_count < HB_ARRAY_LEN(s->eos_list)) {
        while (*p == ' ' || *p == ',' || *p == '\t') {
            p++;
        }
        if (*p == '\0') {
            break;
        }
        char *end = NULL;
        unsigned long val = strtoul(p, &end, 10);
        if (end == p) {
            break;
        }
        add_eos_id(s, (uint32_t)val);
        p = end;
    }
}

static void populate_chat_template(hbi_runtime_session *s, const hbi_load_session *model) {
    const hbi_hf_tokenizer_spec *hf_spec = hbi_tokenizer_hf_from_manager(s->tok_mgr);
    const hbi_model_metadata *md = model ? hbi_load_session_metadata(model) : NULL;
    const char *arch = md ? hbi_model_metadata_get(md, "architecture") : NULL;
    const char *ct_str = hf_spec ? hf_spec->chat_template : NULL;
    if (s->config.chat_template != HBI_CHAT_TEMPLATE_AUTO) {
        s->chat_template = s->config.chat_template;
    } else if (ct_str || arch) {
        s->chat_template = hbi_chat_template_detect(ct_str, arch);
    } else {
        s->chat_template = HBI_CHAT_TEMPLATE_RAW;
    }
    const char *def_sys = hbi_chat_template_default_system(ct_str);
    if (def_sys && (s->config.chat_template == HBI_CHAT_TEMPLATE_AUTO ||
                    (ct_str && hbi_chat_template_detect(ct_str, arch) == s->chat_template))) {
        s->default_system_prompt = def_sys;
    }
}

static void populate_eos_ids(hbi_runtime_session *s, const hbi_load_session *model) {
    s->eos_count = 0;
    if (s->config.eos_ids && s->config.n_eos > 0) {
        for (uint32_t i = 0; i < s->config.n_eos; i++) {
            add_eos_id(s, s->config.eos_ids[i]);
        }
    }
    if (s->config.eos_token_id != 0) {
        add_eos_id(s, s->config.eos_token_id);
    }
    if (s->eos_count == 0) {
        if (model) {
            const hbi_model_metadata *md = hbi_load_session_metadata(model);
            if (md) {
                parse_eos_csv(s, hbi_model_metadata_get(md, "eos_token_id"));
                parse_eos_csv(s, hbi_model_metadata_get(md, "generation.eos_token_id"));
            }
        }
        if (s->tok_mgr) {
            const hbi_vocabulary *vocab = hbi_tokenizer_manager_vocabulary(s->tok_mgr);
            uint32_t tpl_stops[8] = {0};
            size_t n_tpl = hbi_chat_template_stop_tokens(s->chat_template, vocab, tpl_stops,
                                                         HB_ARRAY_LEN(tpl_stops));
            for (size_t i = 0; i < n_tpl; i++) {
                add_eos_id(s, tpl_stops[i]);
            }
        }
        if (s->eos_count > 0 && s->config.eos_token_id == 0) {
            s->config.eos_token_id = s->eos_list[0];
        }
    }
    s->config.eos_ids = s->eos_count > 0 ? s->eos_list : NULL;
    s->config.n_eos = s->eos_count;
}

static void populate_sampler_defaults(hbi_runtime_session *s, const hbi_load_session *model) {
    hbi_sampler_config *sc = &s->config.sampler_config;
    if (!s->config.greedy && model) {
        const hbi_model_metadata *md = hbi_load_session_metadata(model);
        if (md) {
            float opt_f = 0.0f;
            if (sc->temperature == 0.0f &&
                hbi_model_metadata_get_f32(md, "generation.temperature", &opt_f) == HBI_OK &&
                opt_f >= 0.0f) {
                sc->temperature = opt_f;
            }
            if (sc->top_p == 0.0f &&
                hbi_model_metadata_get_f32(md, "generation.top_p", &opt_f) == HBI_OK &&
                opt_f > 0.0f && opt_f <= 1.0f) {
                sc->top_p = opt_f;
            }
            uint32_t opt_k = 0;
            if (sc->top_k == 0 &&
                hbi_model_metadata_get_u32(md, "generation.top_k", &opt_k) == HBI_OK) {
                sc->top_k = opt_k;
            }
        }
    }
    if (s->config.greedy) {
        sc->temperature = 0.0f;
    }
}

/* ── Internal pipeline-state teardown ───────────────────────────────────
 * Releases the objects that are rebuilt on each hbi_runtime_generate() call.
 * Does NOT touch the long-lived objects (kv_manager, kv_ctx, model_ctx). */
void hbi_session_pipeline_reset(hbi_runtime_session *s) {
    if (!s)
        return;

    if (s->plan_memory) {
        hbi_memory_plan_destroy(s->plan_memory);
        s->plan_memory = NULL;
    }
    if (s->planner) {
        hbi_memory_planner_destroy(s->planner);
        s->planner = NULL;
    }
    if (s->plan) {
        if (s->scheduler) {
            hbi_execution_plan_destroy(s->scheduler, s->plan);
        }
        s->plan = NULL;
    }
    if (s->scheduler) {
        hbi_scheduler_destroy(s->scheduler);
        s->scheduler = NULL;
    }
    if (s->graph) {
        hbi_graph_destroy(s->graph);
        s->graph = NULL;
    }
    if (s->backend_mgr) {
        hbi_backend_manager_destroy(s->backend_mgr);
        s->backend_mgr = NULL;
    }
}

/* ── hbi_runtime_session_create ─────────────────────────────────────────
 *
 * Ownership contract:
 *   model, adapter, tok_mgr  — BORROWED; caller guarantees they outlive s.
 *   allocator                — BORROWED for the session's lifetime.
 *   s->kv_manager            — OWNED; created here, destroyed in destroy().
 *   s->model_ctx             — OWNED; created here if adapter != NULL.
 */
hbi_status hbi_runtime_session_create(const hbi_load_session *model,
                                      const hbi_model_adapter *adapter,
                                      const hbi_tokenizer_manager *tok_mgr,
                                      const hbi_runtime_config *config, hbi_allocator *allocator,
                                      hbi_runtime_session **out) {
    if (!allocator) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "runtime_session_create: allocator is NULL");
    }
    if (!out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "runtime_session_create: out is NULL");
    }

    hbi_runtime_session *s = (hbi_runtime_session *)hbi_alloc(
        allocator, sizeof(hbi_runtime_session), 8, HBI_MEM_GENERAL);
    if (!s) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "runtime_session_create: session alloc failed");
    }
    memset(s, 0, sizeof(*s));

    /* Store borrowed references. */
    s->model = model;
    s->adapter = adapter;
    s->tok_mgr = tok_mgr;
    s->allocator = allocator;

    /* Copy (or default) configuration. */
    if (config) {
        s->config = *config;
    } else {
        memset(&s->config, 0, sizeof(s->config));
        s->config.greedy = true;
    }
    apply_default_config(&s->config);
    populate_chat_template(s, model);
    populate_eos_ids(s, model);
    populate_sampler_defaults(s, model);

    /* Initialise the atomic cancel flag to false. */
    atomic_store_explicit(&s->cancel_flag, false, memory_order_relaxed);

    /* Create the KV cache manager backed by the session allocator.
     * NULL kv_alloc_override → use the default contiguous allocator. */
    hbi_status st = hbi_kv_manager_create(allocator, NULL, &s->kv_manager);
    if (st != HBI_OK) {
        hbi_free(allocator, s);
        return st; /* error already set by kv module */
    }

    /* If the caller provided an adapter, run the full adapter init pipeline,
     * create s->model_ctx, bind weights, and allocate reusable logits buffer.
     * This is optional: test code may pass NULL adapter. */
    if (adapter && model) {
        hbi_model_statistics stats;
        memset(&stats, 0, sizeof(stats));
        st = hbi_adapter_init_model(adapter, model, allocator, &s->descriptor, &stats);
        if (st != HBI_OK) {
            hbi_kv_manager_destroy(s->kv_manager);
            hbi_free(allocator, s);
            return st;
        }
        if (s->config.max_seq_len_override > 0u &&
            (s->descriptor.max_seq_length == 0u ||
             s->config.max_seq_len_override < s->descriptor.max_seq_length)) {
            s->descriptor.max_seq_length = s->config.max_seq_len_override;
        }

        st = adapter->create_context(adapter, &s->descriptor, allocator, &s->model_ctx);
        if (st != HBI_OK) {
            hbi_kv_manager_destroy(s->kv_manager);
            hbi_free(allocator, s);
            return st;
        }
        if (adapter->set_threads) {
            st = adapter->set_threads(s->model_ctx, s->config.n_threads);
            if (st != HBI_OK) {
                hbi_runtime_session_destroy(s);
                return st;
            }
        }

        if (adapter->bind_weights) {
            st = adapter->bind_weights(s->model_ctx, model);
            if (st != HBI_OK) {
                hbi_runtime_session_destroy(s);
                return st;
            }
        }

        if (s->descriptor.vocab_size > 0) {
            s->logits = (float *)hbi_alloc(
                allocator, (size_t)s->descriptor.vocab_size * sizeof(float), 64, HBI_MEM_SCRATCH);
            if (!s->logits) {
                hbi_runtime_session_destroy(s);
                return HBI_ERR_SET(HBI_ERR_OOM, 0, "runtime_session_create: logits alloc failed");
            }
            s->logits_vocab = s->descriptor.vocab_size;

            st = hbi_sampler_create(&s->config.sampler_config, s->logits_vocab, allocator,
                                    &s->sampler);
            if (st != HBI_OK) {
                hbi_runtime_session_destroy(s);
                return st;
            }
        }
    }

    /* Instantiate Stream Engine and register blocks from the manifest */
    if (model) {
        st = hbi_stream_engine_create(4ULL * 1024 * 1024 * 1024, 0, HB_CACHE_POLICY_LRU, NULL,
                                      &s->stream_engine);
        if (st != HBI_OK) {
            hbi_runtime_session_destroy(s);
            return st;
        }

        const hbi_model_manifest *manifest = hbi_load_session_manifest(model);
        if (manifest) {
            for (uint32_t i = 0; i < hbi_model_manifest_count(manifest); i++) {
                const hbi_tensor_entry *entry = hbi_model_manifest_entry(manifest, i);

                hbi_stream_block_desc desc;
                memset(&desc, 0, sizeof(desc));
                desc.tensor_id = i;
                const char *shard_path = hbi_load_session_shard_path(model, entry->shard_index);
                desc.file_path = shard_path ? shard_path : model->options.model_path;
                desc.handler = model->handler;
                desc.entry = entry;
                desc.dtype = entry->dtype;
                desc.shape = entry->shape;

                if (entry->residency == HBI_RESIDENCY_RESIDENT) {
                    desc.initial_status = HB_RESIDENCY_RESIDENT;
                    desc.initial_tier = HB_TIER_RAM;
                } else {
                    desc.initial_status = HB_RESIDENCY_EVICTED;
                    desc.initial_tier = HB_TIER_DISK;
                }

                hbi_stream_block *out_block = NULL;
                st = hbi_stream_register_block(s->stream_engine, &desc, &out_block);
                if (st != HBI_OK) {
                    hbi_runtime_session_destroy(s);
                    return st;
                }
            }
        }
    }

    *out = s;
    return HBI_OK;
}

/* ── hbi_runtime_session_destroy ────────────────────────────────────────── */

void hbi_runtime_session_destroy(hbi_runtime_session *s) {
    if (!s)
        return;

    /* Tear down per-generate pipeline state first. */
    hbi_session_pipeline_reset(s);

    if (s->sampler) {
        hbi_sampler_destroy(s->sampler);
        s->sampler = NULL;
    }

    if (s->logits) {
        hbi_free(s->allocator, s->logits);
        s->logits = NULL;
    }

    /* Destroy adapter model context. */
    if (s->model_ctx && s->adapter && s->adapter->destroy_context) {
        s->adapter->destroy_context(s->adapter, s->model_ctx);
        s->model_ctx = NULL;
    }

    /* Destroy Stream Engine. */
    if (s->stream_engine) {
        hbi_stream_engine_destroy(s->stream_engine);
        s->stream_engine = NULL;
    }

    /* Destroy KV context, then manager. */
    if (s->kv_ctx && s->kv_manager) {
        hbi_kv_context_destroy(s->kv_manager, s->kv_ctx);
        s->kv_ctx = NULL;
    }
    if (s->kv_manager) {
        hbi_kv_manager_destroy(s->kv_manager);
        s->kv_manager = NULL;
    }

    hbi_free(s->allocator, s);
}

/* ── hbi_session_cancel / hbi_session_reset ─────────────────────────────── */

hbi_status hbi_session_cancel(hbi_runtime_session *s) {
    if (!s) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "session_cancel: NULL session");
    }
    atomic_store_explicit(&s->cancel_flag, true, memory_order_release);
    return HBI_OK;
}

hbi_status hbi_session_reset(hbi_runtime_session *s) {
    if (!s) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "session_reset: NULL session");
    }
    atomic_store_explicit(&s->cancel_flag, false, memory_order_release);
    s->n_past = 0;
    hbi_sampler_reset(s->sampler);
    if (s->model_ctx && s->adapter && s->adapter->reset) {
        return s->adapter->reset(s->model_ctx);
    }
    return HBI_OK;
}

hbi_status hbi_runtime_session_stats(const hbi_runtime_session *s, hbi_runtime_stats *out) {
    if (!s || !out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "runtime_session_stats: NULL arg");
    }
    *out = s->stats;
    return HBI_OK;
}

hbi_status hbi_runtime_session_context_used(const hbi_runtime_session *s, uint32_t *out_n_past,
                                            uint32_t *out_ctx_len) {
    if (!s) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "runtime_session_context_used: NULL session");
    }
    if (out_n_past) {
        *out_n_past = s->n_past;
    }
    if (out_ctx_len) {
        *out_ctx_len = s->descriptor.max_seq_length;
    }
    return HBI_OK;
}

hbi_chat_template_id hbi_runtime_session_chat_template(const hbi_runtime_session *s) {
    return s ? s->chat_template : HBI_CHAT_TEMPLATE_RAW;
}

hbi_status hbi_runtime_session_copy_logits(const hbi_runtime_session *s, float *out, uint32_t cap,
                                           uint32_t *out_vocab) {
    if (!s || !s->logits || s->logits_vocab == 0u) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "copy_logits: logits unavailable");
    }
    if (out_vocab) {
        *out_vocab = s->logits_vocab;
    }
    if (out) {
        if (cap < s->logits_vocab) {
            return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "copy_logits: cap %u < vocab %u", cap,
                                s->logits_vocab);
        }
        memcpy(out, s->logits, (size_t)s->logits_vocab * sizeof(float));
    }
    return HBI_OK;
}

void hbi_session_clear_cancel(hbi_runtime_session *s) {
    if (s) {
        atomic_store_explicit(&s->cancel_flag, false, memory_order_release);
    }
}

hbi_status hbi_runtime_session_set_ctx_len(hbi_runtime_session *s, uint32_t ctx_len) {
    if (!s) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "session_set_ctx_len: NULL session");
    }
    if (ctx_len == 0u) {
        return HBI_OK;
    }
    if (s->descriptor.max_seq_length > 0u && ctx_len > s->descriptor.max_seq_length) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                            "requested ctx_len %u exceeds model max_seq_length %u", ctx_len,
                            s->descriptor.max_seq_length);
    }
    s->descriptor.max_seq_length = ctx_len;
    return HBI_OK;
}

hbi_status hbi_runtime_session_configure_generate(hbi_runtime_session *s, uint32_t max_new_tokens,
                                                  bool keep_context,
                                                  const hbi_sampler_config *sampler_cfg,
                                                  hbi_chat_template_id chat_template) {
    if (!s) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "session_configure_generate: NULL session");
    }
    s->config.max_new_tokens = max_new_tokens > 0u ? max_new_tokens : 128u;
    s->config.keep_context = keep_context;
    if (chat_template != HBI_CHAT_TEMPLATE_AUTO) {
        s->chat_template = chat_template;
    }
    if (sampler_cfg) {
        bool changed = memcmp(&s->config.sampler_config, sampler_cfg, sizeof(*sampler_cfg)) != 0;
        s->config.sampler_config = *sampler_cfg;
        s->config.greedy = (sampler_cfg->temperature <= 0.0f);
        if (changed && s->logits_vocab > 0u) {
            hbi_sampler *next_sampler = NULL;
            hbi_status st =
                hbi_sampler_create(sampler_cfg, s->logits_vocab, s->allocator, &next_sampler);
            if (st != HBI_OK) {
                return st;
            }
            hbi_sampler_destroy(s->sampler);
            s->sampler = next_sampler;
        }
    }
    return HBI_OK;
}
