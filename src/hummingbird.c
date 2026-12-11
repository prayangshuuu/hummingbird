/* hummingbird.c — implementation of the stable public C ABI.
 *
 * This translation unit is the bridge between the installed public header
 * (<hummingbird/hummingbird.h>) and the internal engine modules (hbi_*). It is
 * the only place allowed to translate internal `hbi_status` values into the
 * stable public `hb_status` numbering. Keep it thin: real work lives in the
 * modules under src/.
 */
#include "hummingbird/hummingbird.h"
#include "hummingbird/hummingbird_experimental.h"

#include "adapter/adapter.h"
#include "adapter/adapter_gpt_oss.h"
#include "adapter/adapter_llama.h"
#include "backend/backend.h"
#include "common/common.h"
#include "memory/memory.h"
#include "model/model.h"
#include "model/model_internal.h"
#include "platform/platform.h"
#include "runtime/chat_template.h"
#include "runtime/generate.h"
#include "runtime/runtime.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_hf.h"

#ifdef HB_HAS_BACKEND_CPU
#include "../backends/cpu/backend_cpu.h"
#endif

#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

struct hb_model {
    hbi_allocator *allocator;
    hbi_load_session *load_session;
    const hbi_model_adapter *adapter;
    hbi_hf_tokenizer_spec *hf_spec;
    hbi_tokenizer_manager *tok_mgr;
    hbi_chat_template_id chat_template;
    const char *default_system_prompt;
    hb_model_info info;
    int n_threads;
    uint64_t ram_budget_bytes;
};

struct hb_session {
    hb_model *model;
    hbi_runtime_session *rt;
};

/* ── Status & error translation ──────────────────────────────────────────── */

static hb_status map_status(hbi_status st) {
    switch (st) {
    case HBI_OK:
        return HB_OK;
    case HBI_ERR_INVALID_ARG:
        return HB_ERR_INVALID_ARG;
    case HBI_ERR_OOM:
        return HB_ERR_NO_MEMORY;
    case HBI_ERR_IO:
        return HB_ERR_IO;
    case HBI_ERR_NOT_FOUND:
        return HB_ERR_NOT_FOUND;
    case HBI_ERR_UNSUPPORTED:
        return HB_ERR_UNSUPPORTED;
    case HBI_ERR_CORRUPT:
        return HB_ERR_CORRUPT;
    case HBI_ERR_STATE:
        return HB_ERR_STATE;
    case HBI_ERR_AGAIN:
        return HB_ERR_AGAIN;
    case HBI_ERR_INTERNAL:
    default:
        return HB_ERR_UNKNOWN;
    }
}

static hb_stop_reason map_stop_reason(hbi_stop_reason r) {
    switch (r) {
    case HBI_STOP_EOS:
        return HB_STOP_EOS;
    case HBI_STOP_LENGTH:
        return HB_STOP_LENGTH;
    case HBI_STOP_CANCELLED:
        return HB_STOP_CANCELLED;
    case HBI_STOP_CONTEXT_FULL:
        return HB_STOP_CONTEXT_FULL;
    case HBI_STOP_NONE:
    default:
        return HB_STOP_NONE;
    }
}

const char *hb_version_string(void) {
    return HB_VERSION_STRING;
}

int hb_version(void) {
    return HB_VERSION;
}

const char *hb_status_string(hb_status status) {
    switch (status) {
    case HB_OK:
        return "HB_OK";
    case HB_ERR_UNKNOWN:
        return "HB_ERR_UNKNOWN";
    case HB_ERR_INVALID_ARG:
        return "HB_ERR_INVALID_ARG";
    case HB_ERR_NO_MEMORY:
        return "HB_ERR_NO_MEMORY";
    case HB_ERR_IO:
        return "HB_ERR_IO";
    case HB_ERR_NOT_FOUND:
        return "HB_ERR_NOT_FOUND";
    case HB_ERR_UNSUPPORTED:
        return "HB_ERR_UNSUPPORTED";
    case HB_ERR_CORRUPT:
        return "HB_ERR_CORRUPT";
    case HB_ERR_NOT_IMPLEMENTED:
        return "HB_ERR_NOT_IMPLEMENTED";
    case HB_ERR_STATE:
        return "HB_ERR_STATE";
    case HB_ERR_AGAIN:
        return "HB_ERR_AGAIN";
    }
    return "HB_ERR_UNKNOWN";
}

const char *hb_last_error_message(void) {
    const hbi_error *err = hbi_error_last();
    if (!err || err->status == HBI_OK) {
        return "";
    }
    return err->message;
}

/* ── Thread-safe one-time subsystem registration ─────────────────────────── */

static atomic_int g_init_state = 0; /* 0=uninit, 1=in-progress, 2=done */

static hbi_status ensure_registered(void) {
    int state = atomic_load_explicit(&g_init_state, memory_order_acquire);
    if (state == 2) {
        return HBI_OK;
    }

    int expected = 0;
    if (atomic_compare_exchange_strong(&g_init_state, &expected, 1)) {
        hbi_status st = HBI_OK;
#ifdef HB_HAS_BACKEND_CPU
        if (!hbi_backend_find("cpu")) {
            st = hb_backend_cpu_register();
            if (st == HBI_ERR_STATE) {
                st = HBI_OK;
            }
        }
#endif
        if (st == HBI_OK && !hbi_format_handler_find(HBI_MODEL_FORMAT_SAFETENSORS)) {
            st = hbi_format_safetensors_register();
            if (st == HBI_ERR_STATE) {
                st = HBI_OK;
            }
        }
        if (st == HBI_OK && !hbi_format_handler_find(HBI_MODEL_FORMAT_GGUF)) {
            st = hbi_format_gguf_register();
            if (st == HBI_ERR_STATE) {
                st = HBI_OK;
            }
        }
        if (st == HBI_OK && !hbi_adapter_find("llama")) {
            st = hbi_adapter_llama_register();
            if (st == HBI_ERR_STATE) {
                st = HBI_OK;
            }
        }
        if (st == HBI_OK && !hbi_adapter_find("gpt_oss")) {
            st = hbi_adapter_gpt_oss_register();
            if (st == HBI_ERR_STATE) {
                st = HBI_OK;
            }
        }
        if (st == HBI_OK && !hbi_tokenizer_find("hf_bpe")) {
            st = hbi_tokenizer_hf_bpe_register();
            if (st == HBI_ERR_STATE) {
                st = HBI_OK;
            }
        }
        atomic_store_explicit(&g_init_state, (st == HBI_OK) ? 2 : 0, memory_order_release);
        return st;
    }

    while (atomic_load_explicit(&g_init_state, memory_order_acquire) == 1) {
        hbi_sleep_ns(0u);
    }
    return atomic_load_explicit(&g_init_state, memory_order_acquire) == 2
               ? HBI_OK
               : HBI_ERR_SET(HBI_ERR_INTERNAL, 0, "hummingbird: subsystem init failed");
}

/* ── Parameter defaults ──────────────────────────────────────────────────── */

void hb_model_params_default(hb_model_params *p) {
    if (!p) {
        return;
    }
    memset(p, 0, sizeof(*p));
    p->struct_size = (uint32_t)sizeof(*p);
}

void hb_sampling_params_default(hb_sampling_params *p) {
    if (!p) {
        return;
    }
    memset(p, 0, sizeof(*p));
    p->struct_size = (uint32_t)sizeof(*p);
    p->repetition_penalty = 1.0f;
}

void hb_generate_params_default(hb_generate_params *p) {
    if (!p) {
        return;
    }
    memset(p, 0, sizeof(*p));
    p->struct_size = (uint32_t)sizeof(*p);
    p->max_new_tokens = 128u;
    p->add_special_tokens = -1;
    hb_sampling_params_default(&p->sampling);
}

/* ── Model lifecycle ─────────────────────────────────────────────────────── */

static void try_find_tokenizer_path(const char *model_path, char *out, size_t cap) {
    out[0] = '\0';
    if (!model_path || model_path[0] == '\0') {
        return;
    }
    if (hbi_path_is_dir(model_path)) {
        snprintf(out, cap, "%s/tokenizer.json", model_path);
        if (hbi_path_exists(out)) {
            return;
        }
        out[0] = '\0';
        return;
    }
    const char *slash = strrchr(model_path, '/');
    const char *bslash = strrchr(model_path, '\\');
    if (bslash && (!slash || bslash > slash)) {
        slash = bslash;
    }
    if (slash) {
        size_t dir_len = (size_t)(slash - model_path);
        if (dir_len + sizeof("/tokenizer.json") < cap) {
            memcpy(out, model_path, dir_len);
            memcpy(out + dir_len, "/tokenizer.json", sizeof("/tokenizer.json"));
            if (hbi_path_exists(out)) {
                return;
            }
        }
    }
    out[0] = '\0';
}

hb_status hb_model_load(const hb_model_params *p, hb_model **out) {
    if (!p || !out) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_model_load: NULL parameter or out pointer");
        return HB_ERR_INVALID_ARG;
    }
    *out = NULL;
    if (p->struct_size != (uint32_t)sizeof(*p)) {
        HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "hb_model_load: invalid struct_size %u",
                     p->struct_size);
        return HB_ERR_INVALID_ARG;
    }
    if (!p->path || p->path[0] == '\0') {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_model_load: path is empty");
        return HB_ERR_INVALID_ARG;
    }
    if (p->n_threads < 0) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_model_load: n_threads < 0");
        return HB_ERR_INVALID_ARG;
    }

    hbi_status st = ensure_registered();
    if (st != HBI_OK) {
        return map_status(st);
    }

    if (p->device && p->device[0] != '\0' && strcmp(p->device, "auto") != 0 &&
        strcmp(p->device, "cpu") != 0) {
        if (!hbi_backend_find(p->device)) {
            HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0, "hb_model_load: unsupported device '%s'",
                         p->device);
            return HB_ERR_UNSUPPORTED;
        }
    }

    hbi_allocator *alloc = hbi_allocator_system();
    hb_model *m = (hb_model *)hbi_alloc(alloc, sizeof(hb_model), 8, HBI_MEM_GENERAL);
    if (!m) {
        HBI_ERR_SET(HBI_ERR_OOM, 0, "hb_model_load: OOM");
        return HB_ERR_NO_MEMORY;
    }
    memset(m, 0, sizeof(*m));
    m->allocator = alloc;
    m->n_threads = p->n_threads;
    m->ram_budget_bytes = p->ram_budget_bytes;

    hbi_load_options lopts;
    memset(&lopts, 0, sizeof(lopts));
    lopts.model_path = p->path;
    lopts.format_hint = HBI_MODEL_FORMAT_UNKNOWN;

    st = hbi_model_load(&lopts, alloc, &m->load_session);
    if (st != HBI_OK) {
        hb_model_free(m);
        return map_status(st);
    }

    st = hbi_adapter_resolve(m->load_session, &m->adapter);
    if (st != HBI_OK) {
        hb_model_free(m);
        return map_status(st);
    }

    hbi_model_descriptor desc;
    hbi_model_statistics mstats;
    memset(&desc, 0, sizeof(desc));
    memset(&mstats, 0, sizeof(mstats));
    st = hbi_adapter_init_model(m->adapter, m->load_session, alloc, &desc, &mstats);
    if (st != HBI_OK) {
        hb_model_free(m);
        return map_status(st);
    }

    char tok_path[1024];
    try_find_tokenizer_path(p->path, tok_path, sizeof(tok_path));
    if (tok_path[0] != '\0') {
        const char *load_target = hbi_path_is_dir(p->path) ? p->path : tok_path;
        st = hbi_tokenizer_hf_load(load_target, alloc, &m->hf_spec);
        if (st != HBI_OK) {
            hb_model_free(m);
            return map_status(st);
        }
        st = hbi_tokenizer_hf_manager_create(m->hf_spec, alloc, &m->tok_mgr);
        if (st != HBI_OK) {
            hb_model_free(m);
            return map_status(st);
        }
    }

    const hbi_model_metadata *md = hbi_load_session_metadata(m->load_session);
    const char *arch = md ? hbi_model_metadata_get(md, "architecture") : NULL;
    const char *ct_str = m->hf_spec ? m->hf_spec->chat_template : NULL;
    m->chat_template = hbi_chat_template_detect(ct_str, arch);
    m->default_system_prompt = hbi_chat_template_default_system(ct_str);

    uint64_t total_params = 0u;
    hbi_dtype seen_dtype = HBI_DTYPE_INVALID;
    bool mixed_dtype = false;
    const hbi_model_manifest *manifest = hbi_load_session_manifest(m->load_session);
    if (manifest) {
        for (uint32_t i = 0u; i < hbi_model_manifest_count(manifest); i++) {
            const hbi_tensor_entry *e = hbi_model_manifest_entry(manifest, i);
            int64_t numel = 0;
            if (hbi_shape_elem_count(&e->shape, &numel) == HBI_OK && numel > 0) {
                total_params += (uint64_t)numel;
            }
            if (e->shape.rank >= 2u) {
                if (seen_dtype == HBI_DTYPE_INVALID) {
                    seen_dtype = e->dtype;
                } else if (seen_dtype != e->dtype) {
                    mixed_dtype = true;
                }
            }
        }
    }

    m->info.struct_size = (uint32_t)sizeof(m->info);
    snprintf(m->info.architecture, sizeof(m->info.architecture), "%s",
             arch ? arch : desc.architecture_name);
    snprintf(m->info.chat_template, sizeof(m->info.chat_template), "%s",
             hbi_chat_template_name(m->chat_template));
    if (mixed_dtype) {
        snprintf(m->info.dtype, sizeof(m->info.dtype), "mixed");
    } else if (seen_dtype == HBI_DTYPE_FP32) {
        snprintf(m->info.dtype, sizeof(m->info.dtype), "f32");
    } else if (seen_dtype != HBI_DTYPE_INVALID) {
        snprintf(m->info.dtype, sizeof(m->info.dtype), "%s", hbi_dtype_str(seen_dtype));
    } else {
        snprintf(m->info.dtype, sizeof(m->info.dtype), "unknown");
    }
    m->info.n_params = total_params;
    m->info.ctx_len = desc.max_seq_length;
    m->info.vocab_size = desc.vocab_size;
    m->info.n_layers = desc.num_layers;
    m->info.hidden_size = desc.hidden_size;

    *out = m;
    return HB_OK;
}

void hb_model_free(hb_model *m) {
    if (!m) {
        return;
    }
    hbi_allocator *alloc = m->allocator;
    if (m->tok_mgr) {
        hbi_tokenizer_manager_destroy(m->tok_mgr);
    }
    if (m->hf_spec) {
        hbi_hf_tokenizer_spec_destroy(m->hf_spec);
    }
    if (m->load_session) {
        hbi_model_load_session_destroy(m->load_session);
    }
    hbi_free(alloc, m);
}

hb_status hb_model_get_info(const hb_model *m, hb_model_info *out) {
    if (!m || !out) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_model_get_info: NULL arg");
        return HB_ERR_INVALID_ARG;
    }
    if (out->struct_size != 0u && out->struct_size != (uint32_t)sizeof(*out)) {
        HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "hb_model_get_info: invalid struct_size %u",
                     out->struct_size);
        return HB_ERR_INVALID_ARG;
    }
    *out = m->info;
    return HB_OK;
}

int hb_model_has_tokenizer(const hb_model *m) {
    return (m && m->tok_mgr != NULL) ? 1 : 0;
}

/* ── Session lifecycle and inference ─────────────────────────────────────── */

hb_status hb_session_create(hb_model *m, uint32_t ctx_len, hb_session **out) {
    if (!m || !out) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_session_create: NULL model or out pointer");
        return HB_ERR_INVALID_ARG;
    }
    *out = NULL;

    hb_session *s = (hb_session *)hbi_alloc(m->allocator, sizeof(hb_session), 8, HBI_MEM_GENERAL);
    if (!s) {
        HBI_ERR_SET(HBI_ERR_OOM, 0, "hb_session_create: OOM");
        return HB_ERR_NO_MEMORY;
    }
    memset(s, 0, sizeof(*s));
    s->model = m;

    hbi_runtime_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_new_tokens = 128u;
    cfg.greedy = true;
    cfg.chat_template = m->chat_template;
    cfg.n_threads = m->n_threads;
    if (ctx_len > 0u) {
        if (m->info.ctx_len > 0u && ctx_len > m->info.ctx_len) {
            HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                         "requested ctx_len %u exceeds model max_seq_length %u", ctx_len,
                         m->info.ctx_len);
            hbi_free(m->allocator, s);
            return HB_ERR_INVALID_ARG;
        }
        cfg.max_seq_len_override = ctx_len;
    } else if (m->info.ctx_len > 4096u) {
        cfg.max_seq_len_override = 4096u;
    }

    hbi_status st = hbi_runtime_session_create(m->load_session, m->adapter, m->tok_mgr, &cfg,
                                               m->allocator, &s->rt);
    if (st != HBI_OK) {
        hbi_free(m->allocator, s);
        return map_status(st);
    }

    *out = s;
    return HB_OK;
}

void hb_session_free(hb_session *s) {
    if (!s) {
        return;
    }
    hbi_allocator *alloc = s->model ? s->model->allocator : hbi_allocator_system();
    if (s->rt) {
        hbi_runtime_session_destroy(s->rt);
    }
    hbi_free(alloc, s);
}

hb_status hb_session_reset(hb_session *s) {
    if (!s || !s->rt) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_session_reset: NULL session");
        return HB_ERR_INVALID_ARG;
    }
    return map_status(hbi_session_reset(s->rt));
}

typedef struct cb_bridge {
    hbi_runtime_session *rt;
    hb_token_callback cb;
    void *user;
    bool stopped_by_cb;
} cb_bridge;

static void on_text_bridge(const char *text, void *ud) {
    cb_bridge *b = (cb_bridge *)ud;
    if (!b || !b->cb || b->stopped_by_cb || !text) {
        return;
    }
    if (b->cb(text, strlen(text), b->user) != 0) {
        b->stopped_by_cb = true;
        (void)hbi_session_cancel(b->rt);
    }
}

static void on_token_bridge(uint32_t token_id, const char *text, void *ud) {
    HB_UNUSED(token_id);
    on_text_bridge(text, ud);
}

static hb_status validate_and_apply_gen_params(hb_session *s, const hb_generate_params *p,
                                               hb_generate_params *out_eff) {
    hb_generate_params_default(out_eff);
    if (p) {
        if (p->struct_size != (uint32_t)sizeof(*p)) {
            HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "hb_generate: invalid params struct_size %u",
                         p->struct_size);
            return HB_ERR_INVALID_ARG;
        }
        *out_eff = *p;
        if (p->sampling.struct_size != 0u &&
            p->sampling.struct_size != (uint32_t)sizeof(p->sampling)) {
            HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "hb_generate: invalid sampling struct_size %u",
                         p->sampling.struct_size);
            return HB_ERR_INVALID_ARG;
        }
    }

    hbi_chat_template_id tpl = s->model->chat_template;
    if (out_eff->chat_template && out_eff->chat_template[0] != '\0') {
        hbi_status st = hbi_chat_template_parse(out_eff->chat_template, &tpl);
        if (st != HBI_OK) {
            return map_status(st);
        }
        if (tpl == HBI_CHAT_TEMPLATE_AUTO) {
            tpl = s->model->chat_template;
        }
    }

    if (out_eff->sampling.top_k < 0) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_generate: top_k < 0");
        return HB_ERR_INVALID_ARG;
    }

    hbi_sampler_config sc;
    memset(&sc, 0, sizeof(sc));
    sc.temperature = out_eff->sampling.temperature;
    sc.top_k = (uint32_t)out_eff->sampling.top_k;
    sc.top_p = out_eff->sampling.top_p;
    sc.min_p = out_eff->sampling.min_p;
    sc.repetition_penalty = out_eff->sampling.repetition_penalty;
    sc.presence_penalty = out_eff->sampling.presence_penalty;
    sc.frequency_penalty = out_eff->sampling.frequency_penalty;
    sc.penalty_last_n = out_eff->sampling.penalty_last_n;
    sc.seed = out_eff->sampling.seed;

    hbi_status st = hbi_runtime_session_configure_generate(s->rt, out_eff->max_new_tokens,
                                                           out_eff->keep_context != 0, &sc, tpl);
    return map_status(st);
}

hb_status hb_generate(hb_session *s, const char *prompt, const hb_generate_params *p,
                      hb_token_callback cb, void *user) {
    if (!s || !s->rt || !prompt) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_generate: NULL session or prompt");
        return HB_ERR_INVALID_ARG;
    }

    hb_generate_params eff;
    hb_status pub_st = validate_and_apply_gen_params(s, p, &eff);
    if (pub_st != HB_OK) {
        return pub_st;
    }

    cb_bridge bridge = {.rt = s->rt, .cb = cb, .user = user, .stopped_by_cb = false};
    hbi_status st;
    if (eff.add_special_tokens >= 0) {
        st = hbi_runtime_generate_with_options(s->rt, prompt, eff.add_special_tokens != 0,
                                               cb ? on_text_bridge : NULL, &bridge);
    } else {
        st = hbi_runtime_generate(s->rt, prompt, cb ? on_text_bridge : NULL, &bridge);
    }
    if (bridge.stopped_by_cb) {
        hbi_session_clear_cancel(s->rt);
    }
    return map_status(st);
}

hb_status hb_generate_tokens(hb_session *s, const uint32_t *tokens, uint32_t n_tokens,
                             const hb_generate_params *p, hb_token_callback cb, void *user) {
    if (!s || !s->rt || !tokens || n_tokens == 0u) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_generate_tokens: NULL or empty tokens");
        return HB_ERR_INVALID_ARG;
    }

    hb_generate_params eff;
    hb_status pub_st = validate_and_apply_gen_params(s, p, &eff);
    if (pub_st != HB_OK) {
        return pub_st;
    }

    cb_bridge bridge = {.rt = s->rt, .cb = cb, .user = user, .stopped_by_cb = false};
    hbi_status st =
        hbi_runtime_generate_tokens(s->rt, tokens, n_tokens, cb ? on_token_bridge : NULL, &bridge);
    if (bridge.stopped_by_cb) {
        hbi_session_clear_cancel(s->rt);
    }
    return map_status(st);
}

hb_status hb_chat(hb_session *s, const hb_chat_message *msgs, size_t n, const hb_generate_params *p,
                  hb_token_callback cb, void *user) {
    if (!s || !s->rt || (n > 0u && !msgs)) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_chat: NULL session or messages");
        return HB_ERR_INVALID_ARG;
    }

    hb_generate_params eff;
    hb_status pub_st = validate_and_apply_gen_params(s, p, &eff);
    if (pub_st != HB_OK) {
        return pub_st;
    }

    hbi_chat_message stack_msgs[32];
    hbi_chat_message *im = stack_msgs;
    hbi_allocator *alloc = s->model->allocator;
    if (n > 32u) {
        im = (hbi_chat_message *)hbi_alloc(alloc, n * sizeof(hbi_chat_message), 8, HBI_MEM_SCRATCH);
        if (!im) {
            HBI_ERR_SET(HBI_ERR_OOM, 0, "hb_chat: OOM");
            return HB_ERR_NO_MEMORY;
        }
    }
    for (size_t i = 0u; i < n; i++) {
        im[i].role = msgs[i].role;
        im[i].content = msgs[i].content;
    }

    cb_bridge bridge = {.rt = s->rt, .cb = cb, .user = user, .stopped_by_cb = false};
    hbi_status st =
        hbi_runtime_generate_chat(s->rt, im, n, true, cb ? on_text_bridge : NULL, &bridge);
    if (bridge.stopped_by_cb) {
        hbi_session_clear_cancel(s->rt);
    }
    if (n > 32u) {
        hbi_free(alloc, im);
    }
    return map_status(st);
}

hb_status hb_session_cancel(hb_session *s) {
    if (!s || !s->rt) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_session_cancel: NULL session");
        return HB_ERR_INVALID_ARG;
    }
    return map_status(hbi_session_cancel(s->rt));
}

hb_status hb_session_stats(const hb_session *s, hb_stats *out) {
    if (!s || !s->rt || !out) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_session_stats: NULL session or out");
        return HB_ERR_INVALID_ARG;
    }
    if (out->struct_size != 0u && out->struct_size != (uint32_t)sizeof(*out)) {
        HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "hb_session_stats: invalid struct_size %u",
                     out->struct_size);
        return HB_ERR_INVALID_ARG;
    }

    hbi_runtime_stats rs;
    hbi_status st = hbi_runtime_session_stats(s->rt, &rs);
    if (st != HBI_OK) {
        return map_status(st);
    }

    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->prefill_tokens = rs.prefill_tokens;
    out->generated_tokens = rs.generated_tokens;
    out->prefill_ms = (double)rs.prefill_time_ns / 1e6;
    out->decode_ms = (double)rs.decode_time_ns / 1e6;
    if (rs.prefill_time_ns > 0u) {
        out->prefill_tok_per_sec = ((double)rs.prefill_tokens * 1e9) / (double)rs.prefill_time_ns;
    }
    if (rs.decode_time_ns > 0u) {
        out->decode_tok_per_sec = ((double)rs.generated_tokens * 1e9) / (double)rs.decode_time_ns;
    }
    out->stop_reason = map_stop_reason(rs.stop_reason);
    return HB_OK;
}

hb_status hb_session_context_used(const hb_session *s, uint32_t *out_n_past,
                                  uint32_t *out_ctx_len) {
    if (!s || !s->rt) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_session_context_used: NULL session");
        return HB_ERR_INVALID_ARG;
    }
    return map_status(hbi_runtime_session_context_used(s->rt, out_n_past, out_ctx_len));
}

static hbi_status resolve_session_tpl(const hb_session *s, const char *chat_template,
                                      hbi_chat_template_id *out_tpl) {
    if (!s || !s->rt || !s->model) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "resolve_session_tpl: NULL session");
    }
    hbi_chat_template_id tpl = hbi_runtime_session_chat_template(s->rt);
    if (chat_template && chat_template[0] != '\0') {
        hbi_status st = hbi_chat_template_parse(chat_template, &tpl);
        if (st != HBI_OK) {
            return st;
        }
        if (tpl == HBI_CHAT_TEMPLATE_AUTO) {
            tpl = s->model->chat_template;
        }
    }
    *out_tpl = tpl;
    return HBI_OK;
}

hb_status hb_chat_format_turn(const hb_session *s, const char *chat_template,
                              const char *system_prompt, const char *user_prompt, int is_first_turn,
                              char *out, size_t cap, size_t *out_len) {
    hbi_chat_template_id tpl = HBI_CHAT_TEMPLATE_RAW;
    hbi_status st = resolve_session_tpl(s, chat_template, &tpl);
    if (st != HBI_OK) {
        return map_status(st);
    }
    const char *eff_sys = system_prompt;
    if (is_first_turn != 0 && (!eff_sys || eff_sys[0] == '\0') && s->model &&
        s->model->default_system_prompt && (!chat_template || chat_template[0] == '\0')) {
        eff_sys = s->model->default_system_prompt;
    }
    return map_status(
        hbi_chat_format_turn(tpl, eff_sys, user_prompt, is_first_turn != 0, out, cap, out_len));
}

const char *hb_chat_format_turn_end(const hb_session *s, const char *chat_template) {
    hbi_chat_template_id tpl = HBI_CHAT_TEMPLATE_RAW;
    if (resolve_session_tpl(s, chat_template, &tpl) != HBI_OK) {
        return "";
    }
    return hbi_chat_format_turn_end(tpl);
}

/* ── Experimental API (hummingbird_experimental.h) ───────────────────────── */

int hb_x_available(void) {
    return 1;
}

hb_status hb_x_tokenize(const hb_model *m, const char *text, int add_special_tokens,
                        uint32_t *out_ids, uint32_t max_ids, uint32_t *out_count) {
    if (!m || !text || !out_count) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_x_tokenize: NULL arg");
        return HB_ERR_INVALID_ARG;
    }
    *out_count = 0u;
    size_t len = strlen(text);
    if (!m->tok_mgr) {
        *out_count = (uint32_t)len;
        if (out_ids) {
            if (max_ids < len) {
                HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_x_tokenize: buffer too small");
                return HB_ERR_INVALID_ARG;
            }
            for (size_t i = 0u; i < len; i++) {
                out_ids[i] = (uint32_t)(uint8_t)text[i];
            }
        }
        return HB_OK;
    }

    hbi_token_sequence *seq = NULL;
    hbi_status st = hbi_token_sequence_create(&seq, m->allocator);
    if (st != HBI_OK) {
        return map_status(st);
    }
    bool add_sp = true;
    if (add_special_tokens >= 0) {
        add_sp = (add_special_tokens != 0);
    } else if (m->hf_spec) {
        const char *bos =
            m->hf_spec->post_has_bos ? m->hf_spec->post_bos_token : m->hf_spec->cfg_bos_token;
        if (bos && bos[0] != '\0' && strncmp(text, bos, strlen(bos)) == 0) {
            add_sp = false;
        }
    }
    st = hbi_tokenizer_manager_encode_with_options(m->tok_mgr, text, len, add_sp, true, seq);
    if (st == HBI_OK) {
        uint32_t n = hbi_token_sequence_count(seq);
        *out_count = n;
        if (out_ids) {
            if (max_ids < n) {
                hbi_token_sequence_destroy(seq);
                HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_x_tokenize: buffer too small");
                return HB_ERR_INVALID_ARG;
            }
            const hbi_token_id *src = hbi_token_sequence_data(seq);
            memcpy(out_ids, src, (size_t)n * sizeof(uint32_t));
        }
    }
    hbi_token_sequence_destroy(seq);
    return map_status(st);
}

hb_status hb_x_chat_format(const hb_model *m, const hb_chat_message *msgs, size_t n,
                           int add_generation_prompt, char *out, size_t cap, size_t *out_len) {
    if (!m || (n > 0u && !msgs)) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_x_chat_format: NULL arg");
        return HB_ERR_INVALID_ARG;
    }
    hbi_chat_message stack_msgs[32] = {0};
    hbi_chat_message *im = (n > 0u) ? stack_msgs : NULL;
    if (n > 32u) {
        im = (hbi_chat_message *)hbi_alloc(m->allocator, n * sizeof(hbi_chat_message), 8,
                                           HBI_MEM_SCRATCH);
        if (!im) {
            HBI_ERR_SET(HBI_ERR_OOM, 0, "hb_x_chat_format: OOM");
            return HB_ERR_NO_MEMORY;
        }
    }
    for (size_t i = 0u; i < n; i++) {
        im[i].role = msgs[i].role;
        im[i].content = msgs[i].content;
    }
    hbi_status st =
        hbi_chat_format_with_default(m->chat_template, m->default_system_prompt, im, n,
                                     add_generation_prompt != 0, m->allocator, out, cap, out_len);
    if (n > 32u) {
        hbi_free(m->allocator, im);
    }
    return map_status(st);
}

typedef struct exp_ids_ctx {
    const hbi_runtime_session *rt;
    uint32_t *out_ids;
    uint32_t max_ids;
    uint32_t count;
    float *first_logits;
    uint32_t logits_cap;
    uint32_t *out_vocab;
    bool captured_logits;
} exp_ids_ctx;

static void on_exp_token_id(uint32_t token_id, const char *text, void *ud) {
    HB_UNUSED(text);
    exp_ids_ctx *ctx = (exp_ids_ctx *)ud;
    if (!ctx) {
        return;
    }
    if (!ctx->captured_logits && ctx->first_logits && ctx->logits_cap > 0u) {
        (void)hbi_runtime_session_copy_logits(ctx->rt, ctx->first_logits, ctx->logits_cap,
                                              ctx->out_vocab);
        ctx->captured_logits = true;
    }
    if (token_id != HBI_TOKEN_INVALID_ID && ctx->out_ids && ctx->count < ctx->max_ids) {
        ctx->out_ids[ctx->count++] = token_id;
    }
}

hb_status hb_x_generate_ids(hb_session *s, const uint32_t *in_ids, uint32_t n_in,
                            const hb_generate_params *p, uint32_t *out_ids, uint32_t *out_n,
                            float *out_first_logits, uint32_t logits_cap, uint32_t *out_vocab) {
    if (!s || !s->rt || !in_ids || n_in == 0u || !out_n) {
        HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "hb_x_generate_ids: NULL arg");
        return HB_ERR_INVALID_ARG;
    }
    hb_generate_params eff;
    hb_status pub_st = validate_and_apply_gen_params(s, p, &eff);
    if (pub_st != HB_OK) {
        return pub_st;
    }
    *out_n = 0u;
    exp_ids_ctx ctx = {
        .rt = s->rt,
        .out_ids = out_ids,
        .max_ids = eff.max_new_tokens > 0u ? eff.max_new_tokens : 128u,
        .count = 0u,
        .first_logits = out_first_logits,
        .logits_cap = logits_cap,
        .out_vocab = out_vocab,
        .captured_logits = false,
    };
    hbi_status st = hbi_runtime_generate_tokens(s->rt, in_ids, n_in, on_exp_token_id, &ctx);
    if (st == HBI_OK && !ctx.captured_logits && out_first_logits && logits_cap > 0u) {
        (void)hbi_runtime_session_copy_logits(s->rt, out_first_logits, logits_cap, out_vocab);
    }
    *out_n = ctx.count;
    return map_status(st);
}
