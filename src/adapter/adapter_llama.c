/* adapter_llama.c — Dense Transformer Adapter (Llama / Mistral / Qwen2 / Qwen3).
 *
 * Implements the hbi_model_adapter vtable and direct forward path for dense
 * RMSNorm + RoPE + GQA + SwiGLU transformers. All mutable state lives inside
 * per-context `llama_context`; no process-global mutable state.
 */
#include "adapter/adapter_llama.h"

#include "adapter/adapter_internal.h"
#include "kv/kv.h"
#include "memory/memory.h"
#include "model/model.h"
#include "platform/platform.h"
#include "tensor/tensor.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LLAMA_DEFAULT_EPS 1e-5f
#define LLAMA_DEFAULT_ROPE_THETA 10000.0f

typedef struct llama_layer_weights {
    hbi_tensor q_proj;
    hbi_tensor k_proj;
    hbi_tensor v_proj;
    hbi_tensor o_proj;
    hbi_tensor input_norm;
    hbi_tensor post_norm;
    hbi_tensor gate_proj;
    hbi_tensor up_proj;
    hbi_tensor down_proj;
} llama_layer_weights;

typedef struct llama_context {
    hbi_allocator *allocator;
    hbi_model_descriptor descriptor;

    hbi_tensor embed_tokens;
    hbi_tensor final_norm;
    hbi_tensor lm_head;

    llama_layer_weights *layers;
    uint32_t num_layers;

    uint32_t hidden_size;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t intermediate_size;
    uint32_t vocab_size;
    float rms_norm_eps;
    float rope_theta;
    bool tie_word_embeddings;

    float *scratch_a;
    float *scratch_b;
    float *scratch_c;
    float *scratch_d;
    float *attn_q;
    float *attn_k;
    float *attn_v;
    float *attn_out;
    float *logits;

    hbi_kv_manager *kv_manager;
    hbi_context_handle *kv_handle;

    hbi_model_statistics stats;
    bool initialized;
} llama_context;

/* ── Scalar reference compute helpers ────────────────────────────────────── */

static void ref_rmsnorm(const float *x, const float *w, float *out, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        ss += (double)x[i] * (double)x[i];
    }
    float rms = (float)sqrt(ss / (double)n + (double)eps);
    float inv_rms = 1.0f / rms;
    for (uint32_t i = 0; i < n; i++) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

static inline float ref_silu(float x) {
    return x / (1.0f + expf(-x));
}

static void ref_rope_head(float *x, uint32_t head_dim, uint32_t pos, float theta) {
    for (uint32_t i = 0; i < head_dim / 2; i++) {
        float freq = (float)pos / powf(theta, (float)(2 * i) / (float)head_dim);
        float cos_f = cosf(freq);
        float sin_f = sinf(freq);
        float x0 = x[i];
        float x1 = x[i + head_dim / 2];
        x[i] = x0 * cos_f - x1 * sin_f;
        x[i + head_dim / 2] = x0 * sin_f + x1 * cos_f;
    }
}

static void ref_linear(const float *x, const float *W, float *out, uint32_t M, uint32_t K) {
    for (uint32_t m = 0; m < M; m++) {
        float acc = 0.0f;
        const float *row = W + (size_t)m * K;
        for (uint32_t k = 0; k < K; k++) {
            acc += x[k] * row[k];
        }
        out[m] = acc;
    }
}

static void ref_attention(const float *q, const float *k, const float *v, float *out,
                          uint32_t num_q, uint32_t num_kv, uint32_t head_dim, uint32_t kv_len,
                          float *scores_scratch) {
    uint32_t q_per_kv = num_q / num_kv;
    float scale = 1.0f / sqrtf((float)head_dim);

    for (uint32_t qh = 0; qh < num_q; qh++) {
        uint32_t kvh = qh / q_per_kv;
        const float *qi = q + (size_t)qh * head_dim;
        float *oi = out + (size_t)qh * head_dim;

        float max_score = -1e30f;
        for (uint32_t t = 0; t < kv_len; t++) {
            const float *kt = k + (size_t)(t * num_kv + kvh) * head_dim;
            float s = 0.0f;
            for (uint32_t d = 0; d < head_dim; d++) {
                s += qi[d] * kt[d];
            }
            s *= scale;
            scores_scratch[t] = s;
            if (s > max_score) {
                max_score = s;
            }
        }

        float sum = 0.0f;
        for (uint32_t t = 0; t < kv_len; t++) {
            scores_scratch[t] = expf(scores_scratch[t] - max_score);
            sum += scores_scratch[t];
        }
        float inv_sum = 1.0f / sum;
        for (uint32_t t = 0; t < kv_len; t++) {
            scores_scratch[t] *= inv_sum;
        }

        memset(oi, 0, (size_t)head_dim * sizeof(float));
        for (uint32_t t = 0; t < kv_len; t++) {
            const float *vt = v + (size_t)(t * num_kv + kvh) * head_dim;
            float w = scores_scratch[t];
            for (uint32_t d = 0; d < head_dim; d++) {
                oi[d] += w * vt[d];
            }
        }
    }
}

/* ── Forward helper (single token) ───────────────────────────────────────── */

static hbi_status forward_one_token(llama_context *ctx, uint32_t token_id, uint32_t pos) {
    if (!ctx || !ctx->initialized) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama forward: NULL/uninit context");
    }
    if (token_id >= ctx->vocab_size) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "llama forward: token_id %u >= vocab_size %u",
                            token_id, ctx->vocab_size);
    }

    uint32_t H = ctx->hidden_size;
    uint32_t QH = ctx->num_q_heads;
    uint32_t KH = ctx->num_kv_heads;
    uint32_t HD = ctx->head_dim;
    uint32_t IS = ctx->intermediate_size;
    float eps = ctx->rms_norm_eps;
    float theta = ctx->rope_theta;

    const float *emb_table = (const float *)hbi_tensor_cdata(&ctx->embed_tokens);
    if (!emb_table) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama forward: embed_tokens not bound");
    }
    memcpy(ctx->scratch_a, emb_table + (size_t)token_id * H, (size_t)H * sizeof(float));

    const hbi_kv_page *page = NULL;
    hbi_status st = hbi_kv_context_get_page(ctx->kv_manager, ctx->kv_handle, 0, &page);
    if (st != HBI_OK) {
        return st;
    }

    hbi_tensor k_view;
    hbi_tensor v_view;
    const void *k_ro = hbi_tensor_cdata(&page->k_tensor);
    const void *v_ro = hbi_tensor_cdata(&page->v_tensor);
    void *k_mut = (void *)(uintptr_t)k_ro;
    void *v_mut = (void *)(uintptr_t)v_ro;
    hbi_tensor_wrap(&k_view, page->k_tensor.dtype, &page->k_tensor.shape, k_mut,
                    hbi_tensor_nbytes(&page->k_tensor));
    hbi_tensor_wrap(&v_view, page->v_tensor.dtype, &page->v_tensor.shape, v_mut,
                    hbi_tensor_nbytes(&page->v_tensor));
    float *k_cache = (float *)hbi_tensor_data_mut(&k_view);
    float *v_cache = (float *)hbi_tensor_data_mut(&v_view);

    uint32_t kv_len = pos + 1u;
    float *scores =
        (float *)hbi_alloc(ctx->allocator, (size_t)kv_len * sizeof(float), 16, HBI_MEM_SCRATCH);
    if (!scores) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "llama forward: scores alloc");
    }

    for (uint32_t layer = 0; layer < ctx->num_layers; layer++) {
        const llama_layer_weights *lw = &ctx->layers[layer];
        const float *in_norm_w = (const float *)hbi_tensor_cdata(&lw->input_norm);
        const float *post_norm_w = (const float *)hbi_tensor_cdata(&lw->post_norm);
        const float *q_w = (const float *)hbi_tensor_cdata(&lw->q_proj);
        const float *k_w = (const float *)hbi_tensor_cdata(&lw->k_proj);
        const float *v_w = (const float *)hbi_tensor_cdata(&lw->v_proj);
        const float *o_w = (const float *)hbi_tensor_cdata(&lw->o_proj);
        const float *gate_w = (const float *)hbi_tensor_cdata(&lw->gate_proj);
        const float *up_w = (const float *)hbi_tensor_cdata(&lw->up_proj);
        const float *down_w = (const float *)hbi_tensor_cdata(&lw->down_proj);

        if (!in_norm_w || !post_norm_w || !q_w || !k_w || !v_w || !o_w || !gate_w || !up_w ||
            !down_w) {
            hbi_free(ctx->allocator, scores);
            return HBI_ERR_SETF(HBI_ERR_STATE, 0, "llama forward: layer %u has unbound weights",
                                layer);
        }

        ref_rmsnorm(ctx->scratch_a, in_norm_w, ctx->scratch_b, H, eps);
        ref_linear(ctx->scratch_b, q_w, ctx->attn_q, QH * HD, H);
        ref_linear(ctx->scratch_b, k_w, ctx->attn_k, KH * HD, H);
        ref_linear(ctx->scratch_b, v_w, ctx->attn_v, KH * HD, H);

        for (uint32_t h = 0; h < QH; h++) {
            ref_rope_head(ctx->attn_q + (size_t)h * HD, HD, pos, theta);
        }
        for (uint32_t h = 0; h < KH; h++) {
            ref_rope_head(ctx->attn_k + (size_t)h * HD, HD, pos, theta);
        }

        size_t kv_pos_offset = (size_t)pos * KH * HD;
        memcpy(k_cache + kv_pos_offset, ctx->attn_k, (size_t)KH * HD * sizeof(float));
        memcpy(v_cache + kv_pos_offset, ctx->attn_v, (size_t)KH * HD * sizeof(float));

        ref_attention(ctx->attn_q, k_cache, v_cache, ctx->attn_out, QH, KH, HD, kv_len, scores);
        ref_linear(ctx->attn_out, o_w, ctx->scratch_b, H, QH * HD);

        for (uint32_t i = 0; i < H; i++) {
            ctx->scratch_a[i] += ctx->scratch_b[i];
        }

        ref_rmsnorm(ctx->scratch_a, post_norm_w, ctx->scratch_b, H, eps);
        ref_linear(ctx->scratch_b, gate_w, ctx->scratch_c, IS, H);
        ref_linear(ctx->scratch_b, up_w, ctx->scratch_d, IS, H);
        for (uint32_t i = 0; i < IS; i++) {
            ctx->scratch_c[i] = ref_silu(ctx->scratch_c[i]) * ctx->scratch_d[i];
        }
        ref_linear(ctx->scratch_c, down_w, ctx->scratch_b, H, IS);

        for (uint32_t i = 0; i < H; i++) {
            ctx->scratch_a[i] += ctx->scratch_b[i];
        }
    }

    hbi_free(ctx->allocator, scores);

    const float *final_norm_w = (const float *)hbi_tensor_cdata(&ctx->final_norm);
    if (!final_norm_w) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama forward: final_norm not bound");
    }
    ref_rmsnorm(ctx->scratch_a, final_norm_w, ctx->scratch_b, H, eps);

    const float *lm_head_w = (const float *)hbi_tensor_cdata(&ctx->lm_head);
    if (!lm_head_w && ctx->tie_word_embeddings) {
        lm_head_w = emb_table;
    }
    if (!lm_head_w) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama forward: lm_head not bound");
    }
    ref_linear(ctx->scratch_b, lm_head_w, ctx->logits, ctx->vocab_size, H);
    return HBI_OK;
}

/* ── Vtable implementation ───────────────────────────────────────────────── */

static bool is_supported_dense_arch(const char *arch) {
    if (!arch) {
        return false;
    }
    return strcmp(arch, "llama") == 0 || strcmp(arch, "mistral") == 0 ||
           strcmp(arch, "qwen2") == 0 || strcmp(arch, "qwen3") == 0;
}

static hbi_status llama_init(const hbi_model_adapter *self, const hbi_load_session *session,
                             hbi_allocator *allocator) {
    HB_UNUSED(self);
    HB_UNUSED(allocator);
    if (!session) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama init: NULL session");
    }
    return HBI_OK;
}

static hbi_status llama_validate_metadata(const hbi_model_adapter *self,
                                          const hbi_model_metadata *md) {
    HB_UNUSED(self);
    if (!md) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama validate: NULL metadata");
    }
    const char *arch = hbi_model_metadata_get(md, "architecture");
    if (!is_supported_dense_arch(arch)) {
        return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0,
                            "llama validate: unsupported architecture '%s'",
                            arch ? arch : "(null)");
    }

    static const char *const k_required[] = {
        "num_hidden_layers", "hidden_size", "intermediate_size",
        "num_attention_heads", "vocab_size", "max_position_embeddings",
    };
    for (size_t i = 0; i < HB_ARRAY_LEN(k_required); i++) {
        uint32_t v = 0;
        hbi_status st = hbi_model_metadata_get_u32(md, k_required[i], &v);
        if (st != HBI_OK) {
            return st;
        }
        if (v == 0) {
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "llama validate: '%s' must be > 0",
                                k_required[i]);
        }
    }

    uint32_t opt_u = 0;
    hbi_status st = hbi_model_metadata_get_u32(md, "num_key_value_heads", &opt_u);
    if (st != HBI_OK && st != HBI_ERR_NOT_FOUND) {
        return st;
    }
    if (st == HBI_OK && opt_u == 0) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "llama validate: num_key_value_heads must be > 0");
    }

    st = hbi_model_metadata_get_u32(md, "head_dim", &opt_u);
    if (st != HBI_OK && st != HBI_ERR_NOT_FOUND) {
        return st;
    }
    if (st == HBI_OK && opt_u == 0) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "llama validate: head_dim must be > 0");
    }

    float opt_f = 0.0f;
    st = hbi_model_metadata_get_f32(md, "rms_norm_eps", &opt_f);
    if (st != HBI_OK && st != HBI_ERR_NOT_FOUND) {
        return st;
    }
    st = hbi_model_metadata_get_f32(md, "rope_theta", &opt_f);
    if (st != HBI_OK && st != HBI_ERR_NOT_FOUND) {
        return st;
    }

    bool opt_b = false;
    st = hbi_model_metadata_get_bool(md, "tie_word_embeddings", &opt_b);
    if (st != HBI_OK && st != HBI_ERR_NOT_FOUND) {
        return st;
    }

    return HBI_OK;
}

static hbi_status llama_build_descriptor(const hbi_model_adapter *self,
                                         const hbi_model_metadata *md,
                                         hbi_model_descriptor *out) {
    if (!md || !out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama build_descriptor: NULL arg");
    }
    memset(out, 0, sizeof(*out));

    const char *arch = hbi_model_metadata_get(md, "architecture");
    const char *name = (arch && arch[0] != '\0') ? arch : (self ? self->name : "llama");
    strncpy(out->architecture_name, name, HBI_ADAPTER_NAME_MAX - 1);
    out->architecture = HBI_ADAPTER_ARCH_TRANSFORMER_DENSE;

    hbi_status st;
    if ((st = hbi_model_metadata_get_u32(md, "num_hidden_layers", &out->num_layers)) != HBI_OK ||
        (st = hbi_model_metadata_get_u32(md, "hidden_size", &out->hidden_size)) != HBI_OK ||
        (st = hbi_model_metadata_get_u32(md, "intermediate_size", &out->intermediate_size)) !=
            HBI_OK ||
        (st = hbi_model_metadata_get_u32(md, "num_attention_heads", &out->num_attention_heads)) !=
            HBI_OK ||
        (st = hbi_model_metadata_get_u32(md, "vocab_size", &out->vocab_size)) != HBI_OK ||
        (st = hbi_model_metadata_get_u32(md, "max_position_embeddings", &out->max_seq_length)) !=
            HBI_OK) {
        return st;
    }

    if (out->num_layers > HBI_LLAMA_MAX_LAYERS) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "llama build_descriptor: num_layers %u > max %u",
                            out->num_layers, HBI_LLAMA_MAX_LAYERS);
    }

    st = hbi_model_metadata_get_u32(md, "num_key_value_heads", &out->num_kv_heads);
    if (st == HBI_ERR_NOT_FOUND) {
        out->num_kv_heads = out->num_attention_heads;
    } else if (st != HBI_OK) {
        return st;
    }

    st = hbi_model_metadata_get_u32(md, "head_dim", &out->head_dim);
    if (st == HBI_ERR_NOT_FOUND) {
        out->head_dim = out->hidden_size / out->num_attention_heads;
    } else if (st != HBI_OK) {
        return st;
    }

    st = hbi_model_metadata_get_f32(md, "rms_norm_eps", &out->rms_norm_eps);
    if (st == HBI_ERR_NOT_FOUND) {
        out->rms_norm_eps = LLAMA_DEFAULT_EPS;
    } else if (st != HBI_OK) {
        return st;
    }

    st = hbi_model_metadata_get_f32(md, "rope_theta", &out->rope_theta);
    if (st == HBI_ERR_NOT_FOUND) {
        out->rope_theta = LLAMA_DEFAULT_ROPE_THETA;
    } else if (st != HBI_OK) {
        return st;
    }

    st = hbi_model_metadata_get_bool(md, "tie_word_embeddings", &out->tie_word_embeddings);
    if (st == HBI_ERR_NOT_FOUND) {
        out->tie_word_embeddings = false;
    } else if (st != HBI_OK) {
        return st;
    }

    out->attention_variant =
        (out->num_kv_heads < out->num_attention_heads) ? HBI_ATTENTION_GQA : HBI_ATTENTION_MHA;
    out->norm_type = HBI_NORM_RMSNORM;
    out->activation = HBI_ADAPTER_ACT_SWIGLU;

    hbi_descriptor_set_layer(out, HBI_LAYER_EMBEDDING);
    hbi_descriptor_set_layer(out, HBI_LAYER_NORMALIZATION);
    hbi_descriptor_set_layer(out, HBI_LAYER_ATTENTION);
    hbi_descriptor_set_layer(out, HBI_LAYER_FEED_FORWARD);
    hbi_descriptor_set_layer(out, HBI_LAYER_RESIDUAL);
    hbi_descriptor_set_layer(out, HBI_LAYER_OUTPUT_HEAD);
    return HBI_OK;
}

static hbi_status llama_build_graph(const hbi_model_adapter *self, hbi_graph_builder *b,
                                    const hbi_model_descriptor *desc) {
    HB_UNUSED(self);
    HB_UNUSED(b);
    HB_UNUSED(desc);
    return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "direct forward path");
}

static void layer_tensor_name(char *buf, size_t bufsz, uint32_t layer, const char *suffix) {
    snprintf(buf, bufsz, "model.layers.%u.%s", layer, suffix);
}

static hbi_status require_tensor(const hbi_model_manifest *m, const char *name,
                                 const hbi_tensor_entry **out) {
    const hbi_tensor_entry *e = hbi_model_manifest_find(m, name);
    if (!e) {
        return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "llama: missing tensor '%s'", name);
    }
    if (out) {
        *out = e;
    }
    return HBI_OK;
}

static hbi_status check_shape_2d(const hbi_tensor_entry *e, int64_t rows, int64_t cols) {
    if (e->shape.rank != 2 || e->shape.dims[0] != rows || e->shape.dims[1] != cols) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "llama: tensor '%s' shape mismatch (expected [%lld,%lld])", e->name,
                            (long long)rows, (long long)cols);
    }
    return HBI_OK;
}

static hbi_status check_shape_1d(const hbi_tensor_entry *e, int64_t n) {
    if (e->shape.rank != 1 || e->shape.dims[0] != n) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "llama: tensor '%s' shape mismatch (expected [%lld])", e->name,
                            (long long)n);
    }
    return HBI_OK;
}

static hbi_status llama_register_tensors(const hbi_model_adapter *self,
                                         const hbi_model_manifest *m,
                                         const hbi_model_descriptor *desc) {
    HB_UNUSED(self);
    if (!m || !desc) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama register_tensors: NULL arg");
    }

    uint32_t H = desc->hidden_size;
    uint32_t QH = desc->num_attention_heads;
    uint32_t KH = desc->num_kv_heads;
    uint32_t HD = desc->head_dim ? desc->head_dim : (H / QH);
    uint32_t IS = desc->intermediate_size;
    uint32_t V = desc->vocab_size;
    uint32_t L = desc->num_layers;

    const hbi_tensor_entry *e = NULL;
    hbi_status st;

    if ((st = require_tensor(m, "model.embed_tokens.weight", &e)) != HBI_OK ||
        (st = check_shape_2d(e, (int64_t)V, (int64_t)H)) != HBI_OK ||
        (st = require_tensor(m, "model.norm.weight", &e)) != HBI_OK ||
        (st = check_shape_1d(e, (int64_t)H)) != HBI_OK) {
        return st;
    }

    if (!desc->tie_word_embeddings) {
        if ((st = require_tensor(m, "lm_head.weight", &e)) != HBI_OK ||
            (st = check_shape_2d(e, (int64_t)V, (int64_t)H)) != HBI_OK) {
            return st;
        }
    }

    char name[HBI_TENSOR_NAME_MAX];
    for (uint32_t layer = 0; layer < L; layer++) {
        layer_tensor_name(name, sizeof(name), layer, "input_layernorm.weight");
        if ((st = require_tensor(m, name, &e)) != HBI_OK ||
            (st = check_shape_1d(e, (int64_t)H)) != HBI_OK)
            return st;

        layer_tensor_name(name, sizeof(name), layer, "post_attention_layernorm.weight");
        if ((st = require_tensor(m, name, &e)) != HBI_OK ||
            (st = check_shape_1d(e, (int64_t)H)) != HBI_OK)
            return st;

        layer_tensor_name(name, sizeof(name), layer, "self_attn.q_proj.weight");
        if ((st = require_tensor(m, name, &e)) != HBI_OK ||
            (st = check_shape_2d(e, (int64_t)(QH * HD), (int64_t)H)) != HBI_OK)
            return st;

        layer_tensor_name(name, sizeof(name), layer, "self_attn.k_proj.weight");
        if ((st = require_tensor(m, name, &e)) != HBI_OK ||
            (st = check_shape_2d(e, (int64_t)(KH * HD), (int64_t)H)) != HBI_OK)
            return st;

        layer_tensor_name(name, sizeof(name), layer, "self_attn.v_proj.weight");
        if ((st = require_tensor(m, name, &e)) != HBI_OK ||
            (st = check_shape_2d(e, (int64_t)(KH * HD), (int64_t)H)) != HBI_OK)
            return st;

        layer_tensor_name(name, sizeof(name), layer, "self_attn.o_proj.weight");
        if ((st = require_tensor(m, name, &e)) != HBI_OK ||
            (st = check_shape_2d(e, (int64_t)H, (int64_t)(QH * HD))) != HBI_OK)
            return st;

        layer_tensor_name(name, sizeof(name), layer, "mlp.gate_proj.weight");
        if ((st = require_tensor(m, name, &e)) != HBI_OK ||
            (st = check_shape_2d(e, (int64_t)IS, (int64_t)H)) != HBI_OK)
            return st;

        layer_tensor_name(name, sizeof(name), layer, "mlp.up_proj.weight");
        if ((st = require_tensor(m, name, &e)) != HBI_OK ||
            (st = check_shape_2d(e, (int64_t)IS, (int64_t)H)) != HBI_OK)
            return st;

        layer_tensor_name(name, sizeof(name), layer, "mlp.down_proj.weight");
        if ((st = require_tensor(m, name, &e)) != HBI_OK ||
            (st = check_shape_2d(e, (int64_t)H, (int64_t)IS)) != HBI_OK)
            return st;
    }

    return HBI_OK;
}

static hbi_status llama_create_context(const hbi_model_adapter *self,
                                       const hbi_model_descriptor *desc, hbi_allocator *allocator,
                                       hbi_model_context **out_ctx) {
    if (!desc || !allocator || !out_ctx) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama create_context: NULL arg");
    }
    *out_ctx = NULL;

    hbi_model_context *fctx =
        (hbi_model_context *)hbi_alloc(allocator, sizeof(hbi_model_context), 8, HBI_MEM_GENERAL);
    if (!fctx) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "llama create_context: outer alloc");
    }
    memset(fctx, 0, sizeof(*fctx));
    fctx->allocator = allocator;
    fctx->adapter = self;
    fctx->descriptor = *desc;

    llama_context *ctx =
        (llama_context *)hbi_alloc(allocator, sizeof(llama_context), 8, HBI_MEM_GENERAL);
    if (!ctx) {
        hbi_free(allocator, fctx);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "llama create_context: private alloc");
    }
    memset(ctx, 0, sizeof(*ctx));

    ctx->allocator = allocator;
    ctx->descriptor = *desc;
    ctx->hidden_size = desc->hidden_size;
    ctx->num_q_heads = desc->num_attention_heads;
    ctx->num_kv_heads = desc->num_kv_heads ? desc->num_kv_heads : desc->num_attention_heads;
    ctx->head_dim = desc->head_dim ? desc->head_dim : (desc->hidden_size / desc->num_attention_heads);
    ctx->intermediate_size = desc->intermediate_size;
    ctx->vocab_size = desc->vocab_size;
    ctx->rms_norm_eps = desc->rms_norm_eps > 0.0f ? desc->rms_norm_eps : LLAMA_DEFAULT_EPS;
    ctx->rope_theta = desc->rope_theta > 0.0f ? desc->rope_theta : LLAMA_DEFAULT_ROPE_THETA;
    ctx->tie_word_embeddings = desc->tie_word_embeddings;
    ctx->num_layers = desc->num_layers;

    uint32_t H = ctx->hidden_size;
    uint32_t QH = ctx->num_q_heads;
    uint32_t KH = ctx->num_kv_heads;
    uint32_t HD = ctx->head_dim;
    uint32_t IS = ctx->intermediate_size;
    uint32_t V = ctx->vocab_size;

#define ALLOC_SCRATCH(field, nelems)                                                               \
    ctx->field =                                                                                   \
        (float *)hbi_alloc(allocator, (size_t)(nelems) * sizeof(float), 64, HBI_MEM_SCRATCH);      \
    if (!ctx->field) {                                                                             \
        goto oom;                                                                                  \
    }

    ALLOC_SCRATCH(scratch_a, H);
    ALLOC_SCRATCH(scratch_b, H);
    ALLOC_SCRATCH(scratch_c, IS);
    ALLOC_SCRATCH(scratch_d, IS);
    ALLOC_SCRATCH(attn_q, QH * HD);
    ALLOC_SCRATCH(attn_k, KH * HD);
    ALLOC_SCRATCH(attn_v, KH * HD);
    ALLOC_SCRATCH(attn_out, QH * HD);
    ALLOC_SCRATCH(logits, V);
#undef ALLOC_SCRATCH

    ctx->layers = (llama_layer_weights *)hbi_alloc(
        allocator, (size_t)desc->num_layers * sizeof(llama_layer_weights), 8, HBI_MEM_GENERAL);
    if (!ctx->layers) {
        goto oom;
    }
    memset(ctx->layers, 0, (size_t)desc->num_layers * sizeof(llama_layer_weights));

    hbi_status st = hbi_kv_manager_create(allocator, NULL, &ctx->kv_manager);
    if (st != HBI_OK) {
        goto cleanup;
    }

    uint32_t max_seq = desc->max_seq_length;
    hbi_shape kv_shape = {.rank = 3, .dims = {(int64_t)max_seq, (int64_t)KH, (int64_t)HD}};
    st = hbi_kv_context_create(ctx->kv_manager, max_seq, HBI_DTYPE_FP32, &kv_shape, &kv_shape,
                               &ctx->kv_handle);
    if (st != HBI_OK) {
        goto cleanup;
    }

    ctx->stats.adapter_memory_bytes =
        sizeof(llama_context) +
        (size_t)(H + H + IS + IS + QH * HD + KH * HD + KH * HD + QH * HD + V) * sizeof(float) +
        (size_t)desc->num_layers * sizeof(llama_layer_weights);
    ctx->initialized = true;
    fctx->private_data = ctx;
    fctx->private_data_size = sizeof(llama_context);
    fctx->stats = ctx->stats;
    fctx->initialized = true;

    *out_ctx = fctx;
    return HBI_OK;

oom:
    st = HBI_ERR_SET(HBI_ERR_OOM, 0, "llama create_context: scratch alloc");
cleanup:
    hbi_free(allocator, ctx->scratch_a);
    hbi_free(allocator, ctx->scratch_b);
    hbi_free(allocator, ctx->scratch_c);
    hbi_free(allocator, ctx->scratch_d);
    hbi_free(allocator, ctx->attn_q);
    hbi_free(allocator, ctx->attn_k);
    hbi_free(allocator, ctx->attn_v);
    hbi_free(allocator, ctx->attn_out);
    hbi_free(allocator, ctx->logits);
    hbi_free(allocator, ctx->layers);
    if (ctx->kv_handle && ctx->kv_manager) {
        hbi_kv_context_destroy(ctx->kv_manager, ctx->kv_handle);
    }
    if (ctx->kv_manager) {
        hbi_kv_manager_destroy(ctx->kv_manager);
    }
    hbi_free(allocator, ctx);
    hbi_free(allocator, fctx);
    return st;
}

static void llama_destroy_context(const hbi_model_adapter *self, hbi_model_context *fctx) {
    HB_UNUSED(self);
    if (!fctx) {
        return;
    }
    llama_context *ctx = (llama_context *)fctx->private_data;
    if (ctx) {
        hbi_allocator *a = ctx->allocator;
        hbi_free(a, ctx->scratch_a);
        hbi_free(a, ctx->scratch_b);
        hbi_free(a, ctx->scratch_c);
        hbi_free(a, ctx->scratch_d);
        hbi_free(a, ctx->attn_q);
        hbi_free(a, ctx->attn_k);
        hbi_free(a, ctx->attn_v);
        hbi_free(a, ctx->attn_out);
        hbi_free(a, ctx->logits);
        hbi_free(a, ctx->layers);
        if (ctx->kv_handle && ctx->kv_manager) {
            hbi_kv_context_destroy(ctx->kv_manager, ctx->kv_handle);
        }
        if (ctx->kv_manager) {
            hbi_kv_manager_destroy(ctx->kv_manager);
        }
        hbi_free(a, ctx);
    }
    hbi_free(fctx->allocator, fctx);
}

static hbi_status llama_bind_weights(hbi_model_context *ctx, const hbi_load_session *s) {
    HB_UNUSED(ctx);
    HB_UNUSED(s);
    return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0,
                       "llama bind_weights from load_session deferred to PROMT 10");
}

static hbi_status llama_forward(hbi_model_context *fctx, const uint32_t *tokens, uint32_t n_tokens,
                                uint32_t start_pos, float *logits_out) {
    if (!fctx || !tokens || n_tokens == 0 || !logits_out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama forward: invalid args");
    }
    llama_context *ctx = (llama_context *)fctx->private_data;
    if (!ctx || !ctx->initialized) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama forward: uninitialized context");
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        hbi_status st = forward_one_token(ctx, tokens[i], start_pos + i);
        if (st != HBI_OK) {
            return st;
        }
    }
    memcpy(logits_out, ctx->logits, (size_t)ctx->vocab_size * sizeof(float));
    return HBI_OK;
}

static hbi_status llama_reset(hbi_model_context *fctx) {
    if (!fctx || !fctx->private_data) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama reset: NULL context");
    }
    llama_context *ctx = (llama_context *)fctx->private_data;
    return hbi_kv_context_reset(ctx->kv_manager, ctx->kv_handle);
}

static uint32_t llama_get_capabilities(const hbi_model_adapter *self) {
    HB_UNUSED(self);
    return HBI_CAP_SUPPORTS_BATCHED_INFERENCE | HBI_CAP_SUPPORTS_QUANTIZED_WEIGHTS |
           HBI_CAP_SUPPORTS_LONG_CONTEXT;
}

static hbi_status llama_get_statistics(const hbi_model_adapter *self, hbi_model_statistics *out) {
    HB_UNUSED(self);
    if (!out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama get_statistics: NULL out");
    }
    memset(out, 0, sizeof(*out));
    return HBI_OK;
}

static void llama_shutdown(const hbi_model_adapter *self) {
    HB_UNUSED(self);
}

#define DEFINE_LLAMA_ADAPTER(arch_name)                                                            \
    {                                                                                              \
        .name = (arch_name),                                                                       \
        .architecture = HBI_ADAPTER_ARCH_TRANSFORMER_DENSE,                                        \
        .init = llama_init,                                                                        \
        .validate_metadata = llama_validate_metadata,                                              \
        .build_descriptor = llama_build_descriptor,                                                \
        .build_graph = llama_build_graph,                                                          \
        .register_tensors = llama_register_tensors,                                                \
        .create_context = llama_create_context,                                                    \
        .destroy_context = llama_destroy_context,                                                  \
        .bind_weights = llama_bind_weights,                                                        \
        .forward = llama_forward,                                                                  \
        .reset = llama_reset,                                                                      \
        .get_capabilities = llama_get_capabilities,                                                \
        .get_statistics = llama_get_statistics,                                                    \
        .shutdown = llama_shutdown,                                                                \
    }

static const hbi_model_adapter k_llama_adapters[] = {
    DEFINE_LLAMA_ADAPTER("llama"),
    DEFINE_LLAMA_ADAPTER("mistral"),
    DEFINE_LLAMA_ADAPTER("qwen2"),
    DEFINE_LLAMA_ADAPTER("qwen3"),
};

hbi_status hbi_adapter_llama_register(void) {
    for (size_t i = 0; i < HB_ARRAY_LEN(k_llama_adapters); i++) {
        hbi_status st = hbi_adapter_register(&k_llama_adapters[i]);
        if (st != HBI_OK) {
            return st;
        }
    }
    return HBI_OK;
}

const hbi_model_adapter *hbi_adapter_llama_get(void) {
    return &k_llama_adapters[0];
}

/* ── Weight binding helper for unit tests ────────────────────────────────── */

static hbi_status bind_weight_tensor(hbi_tensor *t, const void *data, hbi_dtype dtype,
                                     const hbi_shape *shape) {
    int64_t n_elems = 0;
    hbi_status st = hbi_shape_elem_count(shape, &n_elems);
    if (st != HBI_OK) {
        return st;
    }
    size_t nbytes = (size_t)n_elems * ((size_t)hbi_dtype_bits(dtype) / 8u);
    return hbi_tensor_wrap_readonly(t, dtype, shape, data, nbytes);
}

hbi_status hbi_adapter_llama_bind_weight_raw(hbi_model_context *fctx, const char *name,
                                             const void *data, const hbi_shape *shape) {
    if (!fctx || !name || !data || !shape) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama bind_weight_raw: NULL arg");
    }
    llama_context *ctx = (llama_context *)fctx->private_data;
    if (!ctx || !ctx->initialized) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama bind_weight_raw: context not initialized");
    }

    if (strcmp(name, "model.embed_tokens.weight") == 0) {
        return bind_weight_tensor(&ctx->embed_tokens, data, HBI_DTYPE_FP32, shape);
    }
    if (strcmp(name, "model.norm.weight") == 0) {
        return bind_weight_tensor(&ctx->final_norm, data, HBI_DTYPE_FP32, shape);
    }
    if (strcmp(name, "lm_head.weight") == 0) {
        return bind_weight_tensor(&ctx->lm_head, data, HBI_DTYPE_FP32, shape);
    }

    const char *layers_prefix = "model.layers.";
    if (strncmp(name, layers_prefix, strlen(layers_prefix)) != 0) {
        return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "llama bind_weight_raw: unrecognized '%s'",
                            name);
    }

    const char *rest = name + strlen(layers_prefix);
    char *end_ptr = NULL;
    long layer_num = strtol(rest, &end_ptr, 10);
    if (!end_ptr || *end_ptr != '.' || layer_num < 0) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "llama bind_weight_raw: bad layer index in '%s'",
                            name);
    }
    uint32_t layer_idx = (uint32_t)layer_num;
    if (layer_idx >= ctx->num_layers) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                            "llama bind_weight_raw: layer %u >= num_layers %u", layer_idx,
                            ctx->num_layers);
    }

    llama_layer_weights *lw = &ctx->layers[layer_idx];
    const char *suffix = end_ptr + 1;

    if (strcmp(suffix, "input_layernorm.weight") == 0)
        return bind_weight_tensor(&lw->input_norm, data, HBI_DTYPE_FP32, shape);
    if (strcmp(suffix, "post_attention_layernorm.weight") == 0)
        return bind_weight_tensor(&lw->post_norm, data, HBI_DTYPE_FP32, shape);
    if (strcmp(suffix, "self_attn.q_proj.weight") == 0)
        return bind_weight_tensor(&lw->q_proj, data, HBI_DTYPE_FP32, shape);
    if (strcmp(suffix, "self_attn.k_proj.weight") == 0)
        return bind_weight_tensor(&lw->k_proj, data, HBI_DTYPE_FP32, shape);
    if (strcmp(suffix, "self_attn.v_proj.weight") == 0)
        return bind_weight_tensor(&lw->v_proj, data, HBI_DTYPE_FP32, shape);
    if (strcmp(suffix, "self_attn.o_proj.weight") == 0)
        return bind_weight_tensor(&lw->o_proj, data, HBI_DTYPE_FP32, shape);
    if (strcmp(suffix, "mlp.gate_proj.weight") == 0)
        return bind_weight_tensor(&lw->gate_proj, data, HBI_DTYPE_FP32, shape);
    if (strcmp(suffix, "mlp.up_proj.weight") == 0)
        return bind_weight_tensor(&lw->up_proj, data, HBI_DTYPE_FP32, shape);
    if (strcmp(suffix, "mlp.down_proj.weight") == 0)
        return bind_weight_tensor(&lw->down_proj, data, HBI_DTYPE_FP32, shape);

    return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0,
                        "llama bind_weight_raw: unrecognized suffix '%s' in '%s'", suffix, name);
}
