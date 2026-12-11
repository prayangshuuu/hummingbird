/* adapter_llama.c — Dense Transformer Adapter (Llama / Mistral / Qwen2 / Qwen3).
 *
 * Implements the hbi_model_adapter vtable and direct forward path for dense
 * RMSNorm + RoPE + GQA + SwiGLU transformers. All mutable state lives inside
 * per-context `llama_context`; no process-global mutable state.
 */
#include "adapter/adapter_llama.h"

#include "adapter/adapter_internal.h"
#include "kernel/cpu_parallel.h"
#include "kernel/cpu_simd/cpu_simd.h"
#include "kv/kv.h"
#include "logging/logging.h"
#include "memory/memory.h"
#include "model/model.h"
#include "platform/platform.h"
#include "quant/quant.h"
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
#define LLAMA_PREFILL_BATCH_SIZE 256u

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
    hbi_tensor q_bias;
    hbi_tensor k_bias;
    hbi_tensor v_bias;
    hbi_tensor q_norm;
    hbi_tensor k_norm;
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
    uint32_t max_seq;
    float rms_norm_eps;
    float rope_theta;
    bool tie_word_embeddings;
    bool tied_embeddings;

    float *scratch_a;
    float *scratch_b;
    float *scratch_c;
    float *scratch_d;
    float *attn_q;
    float *attn_k;
    float *attn_v;
    float *attn_out;
    float *attn_scores;
    size_t attn_scores_stride;
    float *logits;

    /* Preallocated prefill scratch buffers sized for `batch_cap` (<= 256). */
    uint32_t batch_cap;
    uint32_t n_batch;
    float *batch_x;
    float *batch_b;
    float *batch_c;
    float *batch_d;
    float *batch_q;
    float *batch_k;
    float *batch_v;
    float *batch_attn_out;

    hbi_cpu_parallel *parallel;
    int n_threads;

    hbi_kv_manager *kv_manager;
    hbi_context_handle *kv_handle;

    bool has_qkv_bias;
    bool has_qk_norm;
    uint32_t unknown_tensors_ignored;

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
    uint32_t half = head_dim / 2u;
    for (uint32_t i = 0; i < half; i++) {
        double inv_freq = 1.0 / pow((double)theta, (double)(2u * i) / (double)head_dim);
        double angle = (double)pos * inv_freq;
        float cos_f = (float)cos(angle);
        float sin_f = (float)sin(angle);
        float x0 = x[i];
        float x1 = x[i + half];
        x[i] = x0 * cos_f - x1 * sin_f;
        x[i + half] = x1 * cos_f + x0 * sin_f;
    }
}

static void ref_attention_range(const hbi_cpu_simd_ops *simd, const float *q, const float *k,
                                const float *v, float *out, uint32_t num_q, uint32_t num_kv,
                                uint32_t head_dim, uint32_t kv_len, float *scores_scratch,
                                uint32_t qh_start, uint32_t qh_end) {
    uint32_t q_per_kv = num_q / num_kv;
    float scale = 1.0f / sqrtf((float)head_dim);
    hbi_dot_f32_fn dot_f32 = simd->dot_f32;
    hbi_axpy_f32_fn axpy_f32 = simd->axpy_f32;

    for (uint32_t qh = qh_start; qh < qh_end; qh++) {
        uint32_t kvh = qh / q_per_kv;
        const float *qi = q + (size_t)qh * head_dim;
        float *oi = out + (size_t)qh * head_dim;

        float max_score = -1e30f;
        for (uint32_t t = 0; t < kv_len; t++) {
            const float *kt = k + (size_t)(t * num_kv + kvh) * head_dim;
            float s = dot_f32(qi, kt, head_dim) * scale;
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
            axpy_f32(oi, vt, scores_scratch[t], head_dim);
        }
    }
}

typedef struct attn_task_ctx {
    const hbi_cpu_simd_ops *simd;
    const float *q;
    const float *k;
    const float *v;
    float *out;
    uint32_t num_q;
    uint32_t num_kv;
    uint32_t head_dim;
    uint32_t kv_len;
    float *scores_buf;
    size_t scores_stride;
} attn_task_ctx;

static void attn_worker(void *user, size_t start, size_t end, int worker_id) {
    const attn_task_ctx *args = (const attn_task_ctx *)user;
    float *scores = args->scores_buf + (size_t)worker_id * args->scores_stride;
    ref_attention_range(args->simd, args->q, args->k, args->v, args->out, args->num_q, args->num_kv,
                        args->head_dim, args->kv_len, scores, (uint32_t)start, (uint32_t)end);
}

static void parallel_attention(llama_context *ctx, const hbi_cpu_simd_ops *simd, const float *q,
                               const float *k, const float *v, float *out, uint32_t num_q,
                               uint32_t num_kv, uint32_t head_dim, uint32_t kv_len) {
    if (!ctx->parallel || hbi_cpu_parallel_threads(ctx->parallel) <= 1 || num_q <= 1u) {
        ref_attention_range(simd, q, k, v, out, num_q, num_kv, head_dim, kv_len, ctx->attn_scores,
                            0u, num_q);
        return;
    }
    size_t cache_floats = hbi_cpu_parallel_cacheline_bytes(ctx->parallel) / sizeof(float);
    size_t align_heads =
        (head_dim > 0u && head_dim < cache_floats) ? (cache_floats + head_dim - 1u) / head_dim : 1u;
    attn_task_ctx args = {
        .simd = simd,
        .q = q,
        .k = k,
        .v = v,
        .out = out,
        .num_q = num_q,
        .num_kv = num_kv,
        .head_dim = head_dim,
        .kv_len = kv_len,
        .scores_buf = ctx->attn_scores,
        .scores_stride = ctx->attn_scores_stride,
    };
    hbi_cpu_parallel_for(ctx->parallel, num_q, align_heads, attn_worker, &args);
}

typedef struct swiglu_task_ctx {
    float *c;
    const float *d;
} swiglu_task_ctx;

static void swiglu_worker(void *user, size_t start, size_t end, int worker_id) {
    HB_UNUSED(worker_id);
    const swiglu_task_ctx *args = (const swiglu_task_ctx *)user;
    for (size_t i = start; i < end; i++) {
        args->c[i] = ref_silu(args->c[i]) * args->d[i];
    }
}

static void parallel_swiglu(hbi_cpu_parallel *par, float *c, const float *d, uint32_t n) {
    if (!par || hbi_cpu_parallel_threads(par) <= 1 || n < 1024u) {
        for (uint32_t i = 0; i < n; i++) {
            c[i] = ref_silu(c[i]) * d[i];
        }
        return;
    }
    size_t align = hbi_cpu_parallel_cacheline_bytes(par) / sizeof(float);
    swiglu_task_ctx args = {.c = c, .d = d};
    hbi_cpu_parallel_for(par, n, align, swiglu_worker, &args);
}

typedef struct rmsnorm_batch_ctx {
    const float *x;
    const float *w;
    float *out;
    uint32_t H;
    float eps;
} rmsnorm_batch_ctx;

static void rmsnorm_batch_worker(void *user, size_t start, size_t end, int worker_id) {
    HB_UNUSED(worker_id);
    const rmsnorm_batch_ctx *c = (const rmsnorm_batch_ctx *)user;
    uint32_t H = c->H;
    for (size_t i = start; i < end; i++) {
        ref_rmsnorm(c->x + i * H, c->w, c->out + i * H, H, c->eps);
    }
}

static void parallel_rmsnorm_batch(hbi_cpu_parallel *par, const float *x, const float *w,
                                   float *out, uint32_t t, uint32_t H, float eps) {
    if (!par || hbi_cpu_parallel_threads(par) <= 1 || t <= 1u) {
        for (uint32_t i = 0u; i < t; i++) {
            ref_rmsnorm(x + (size_t)i * H, w, out + (size_t)i * H, H, eps);
        }
        return;
    }
    rmsnorm_batch_ctx args = {.x = x, .w = w, .out = out, .H = H, .eps = eps};
    hbi_cpu_parallel_for(par, t, 1u, rmsnorm_batch_worker, &args);
}

typedef struct attn_batch_ctx {
    const hbi_cpu_simd_ops *simd;
    const float *q;
    const float *k_cache;
    const float *v_cache;
    float *out;
    uint32_t start_pos;
    uint32_t num_q;
    uint32_t num_kv;
    uint32_t head_dim;
    float *scores_buf;
    size_t scores_stride;
} attn_batch_ctx;

static void attn_batch_one(const attn_batch_ctx *c, uint32_t tok_idx, uint32_t qh,
                           float *scores_scratch) {
    uint32_t QH = c->num_q;
    uint32_t KH = c->num_kv;
    uint32_t HD = c->head_dim;
    uint32_t q_per_kv = QH / KH;
    uint32_t kvh = qh / q_per_kv;
    uint32_t kv_len = c->start_pos + tok_idx + 1u;
    float scale = 1.0f / sqrtf((float)HD);

    const float *qi = c->q + ((size_t)tok_idx * QH + qh) * HD;
    float *oi = c->out + ((size_t)tok_idx * QH + qh) * HD;
    hbi_dot_f32_fn dot_f32 = c->simd->dot_f32;
    hbi_axpy_f32_fn axpy_f32 = c->simd->axpy_f32;

    float max_score = -1e30f;
    for (uint32_t t = 0u; t < kv_len; t++) {
        const float *kt = c->k_cache + ((size_t)t * KH + kvh) * HD;
        float s = dot_f32(qi, kt, HD) * scale;
        scores_scratch[t] = s;
        if (s > max_score) {
            max_score = s;
        }
    }

    float sum = 0.0f;
    for (uint32_t t = 0u; t < kv_len; t++) {
        scores_scratch[t] = expf(scores_scratch[t] - max_score);
        sum += scores_scratch[t];
    }
    float inv_sum = 1.0f / sum;
    for (uint32_t t = 0u; t < kv_len; t++) {
        scores_scratch[t] *= inv_sum;
    }

    memset(oi, 0, (size_t)HD * sizeof(float));
    for (uint32_t t = 0u; t < kv_len; t++) {
        const float *vt = c->v_cache + ((size_t)t * KH + kvh) * HD;
        axpy_f32(oi, vt, scores_scratch[t], HD);
    }
}

static void attn_batch_worker(void *user, size_t start, size_t end, int worker_id) {
    const attn_batch_ctx *c = (const attn_batch_ctx *)user;
    float *scores = c->scores_buf + (size_t)worker_id * c->scores_stride;
    uint32_t QH = c->num_q;
    for (size_t idx = start; idx < end; idx++) {
        uint32_t tok_idx = (uint32_t)(idx / QH);
        uint32_t qh = (uint32_t)(idx % QH);
        attn_batch_one(c, tok_idx, qh, scores);
    }
}

static void parallel_attention_batch(llama_context *ctx, const hbi_cpu_simd_ops *simd,
                                     const float *q, const float *k_cache, const float *v_cache,
                                     float *out, uint32_t t, uint32_t start_pos, uint32_t num_q,
                                     uint32_t num_kv, uint32_t head_dim) {
    attn_batch_ctx args = {
        .simd = simd,
        .q = q,
        .k_cache = k_cache,
        .v_cache = v_cache,
        .out = out,
        .start_pos = start_pos,
        .num_q = num_q,
        .num_kv = num_kv,
        .head_dim = head_dim,
        .scores_buf = ctx->attn_scores,
        .scores_stride = ctx->attn_scores_stride,
    };
    size_t total_heads = (size_t)t * num_q;
    if (!ctx->parallel || hbi_cpu_parallel_threads(ctx->parallel) <= 1 || total_heads <= 1u) {
        attn_batch_worker(&args, 0u, total_heads, 0);
        return;
    }
    size_t cache_floats = hbi_cpu_parallel_cacheline_bytes(ctx->parallel) / sizeof(float);
    size_t align_heads =
        (head_dim > 0u && head_dim < cache_floats) ? (cache_floats + head_dim - 1u) / head_dim : 1u;
    hbi_cpu_parallel_for(ctx->parallel, total_heads, align_heads, attn_batch_worker, &args);
}

typedef struct add_batch_ctx {
    float *dst;
    const float *src;
} add_batch_ctx;

static void add_batch_worker(void *user, size_t start, size_t end, int worker_id) {
    HB_UNUSED(worker_id);
    const add_batch_ctx *c = (const add_batch_ctx *)user;
    for (size_t i = start; i < end; i++) {
        c->dst[i] += c->src[i];
    }
}

static void parallel_add_batch(hbi_cpu_parallel *par, float *dst, const float *src, size_t n) {
    if (!par || hbi_cpu_parallel_threads(par) <= 1 || n < 4096u) {
        for (size_t i = 0u; i < n; i++) {
            dst[i] += src[i];
        }
        return;
    }
    size_t align = hbi_cpu_parallel_cacheline_bytes(par) / sizeof(float);
    add_batch_ctx args = {.dst = dst, .src = src};
    hbi_cpu_parallel_for(par, n, align, add_batch_worker, &args);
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
    if (pos >= ctx->max_seq) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "llama forward: pos %u >= max_seq %u", pos,
                            ctx->max_seq);
    }

    uint32_t H = ctx->hidden_size;
    uint32_t QH = ctx->num_q_heads;
    uint32_t KH = ctx->num_kv_heads;
    uint32_t HD = ctx->head_dim;
    uint32_t IS = ctx->intermediate_size;
    float eps = ctx->rms_norm_eps;
    float theta = ctx->rope_theta;

    const void *emb_table = hbi_tensor_cdata(&ctx->embed_tokens);
    if (!emb_table) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama forward: embed_tokens not bound");
    }
    if (ctx->embed_tokens.dtype == HBI_DTYPE_FP32) {
        memcpy(ctx->scratch_a, (const float *)emb_table + (size_t)token_id * H,
               (size_t)H * sizeof(float));
    } else {
        hbi_status emb_st = hbi_quant_dequantize_to_fp32(
            ctx->embed_tokens.dtype, (const uint16_t *)emb_table + (size_t)token_id * H, H, NULL,
            ctx->scratch_a);
        if (emb_st != HBI_OK) {
            return emb_st;
        }
    }

    const hbi_kv_page *page = NULL;
    hbi_status st = hbi_kv_context_get_page(ctx->kv_manager, ctx->kv_handle, 0, &page);
    if (st != HBI_OK) {
        return st;
    }

    float *k_base = (float *)(uintptr_t)hbi_tensor_cdata(&page->k_tensor);
    float *v_base = (float *)(uintptr_t)hbi_tensor_cdata(&page->v_tensor);
    if (!k_base || !v_base) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama forward: KV cache backing buffer missing");
    }

    uint32_t kv_len = pos + 1u;
    size_t kv_layer_stride = (size_t)ctx->max_seq * KH * HD;
    const hbi_cpu_simd_ops *simd = hbi_cpu_simd_get();

    for (uint32_t layer = 0; layer < ctx->num_layers; layer++) {
        const llama_layer_weights *lw = &ctx->layers[layer];
        const float *in_norm_w = (const float *)hbi_tensor_cdata(&lw->input_norm);
        const float *post_norm_w = (const float *)hbi_tensor_cdata(&lw->post_norm);

        if (!in_norm_w || !post_norm_w || !hbi_tensor_cdata(&lw->q_proj) ||
            !hbi_tensor_cdata(&lw->k_proj) || !hbi_tensor_cdata(&lw->v_proj) ||
            !hbi_tensor_cdata(&lw->o_proj) || !hbi_tensor_cdata(&lw->gate_proj) ||
            !hbi_tensor_cdata(&lw->up_proj) || !hbi_tensor_cdata(&lw->down_proj)) {
            return HBI_ERR_SETF(HBI_ERR_STATE, 0, "llama forward: layer %u has unbound weights",
                                layer);
        }

        ref_rmsnorm(ctx->scratch_a, in_norm_w, ctx->scratch_b, H, eps);
        if ((st = hbi_cpu_matvec(ctx->parallel, simd, &lw->q_proj, ctx->scratch_b, ctx->attn_q)) !=
                HBI_OK ||
            (st = hbi_cpu_matvec(ctx->parallel, simd, &lw->k_proj, ctx->scratch_b, ctx->attn_k)) !=
                HBI_OK ||
            (st = hbi_cpu_matvec(ctx->parallel, simd, &lw->v_proj, ctx->scratch_b, ctx->attn_v)) !=
                HBI_OK) {
            return st;
        }

        if (ctx->has_qkv_bias) {
            const float *qb = (const float *)hbi_tensor_cdata(&lw->q_bias);
            const float *kb = (const float *)hbi_tensor_cdata(&lw->k_bias);
            const float *vb = (const float *)hbi_tensor_cdata(&lw->v_bias);
            if (!qb || !kb || !vb) {
                return HBI_ERR_SETF(HBI_ERR_STATE, 0, "llama forward: layer %u missing QKV bias",
                                    layer);
            }
            for (uint32_t i = 0; i < QH * HD; i++) {
                ctx->attn_q[i] += qb[i];
            }
            for (uint32_t i = 0; i < KH * HD; i++) {
                ctx->attn_k[i] += kb[i];
                ctx->attn_v[i] += vb[i];
            }
        }

        if (ctx->has_qk_norm) {
            const float *qn_w = (const float *)hbi_tensor_cdata(&lw->q_norm);
            const float *kn_w = (const float *)hbi_tensor_cdata(&lw->k_norm);
            if (!qn_w || !kn_w) {
                return HBI_ERR_SETF(HBI_ERR_STATE, 0, "llama forward: layer %u missing QK norm",
                                    layer);
            }
            for (uint32_t h = 0; h < QH; h++) {
                ref_rmsnorm(ctx->attn_q + (size_t)h * HD, qn_w, ctx->attn_q + (size_t)h * HD, HD,
                            eps);
            }
            for (uint32_t h = 0; h < KH; h++) {
                ref_rmsnorm(ctx->attn_k + (size_t)h * HD, kn_w, ctx->attn_k + (size_t)h * HD, HD,
                            eps);
            }
        }

        for (uint32_t h = 0; h < QH; h++) {
            ref_rope_head(ctx->attn_q + (size_t)h * HD, HD, pos, theta);
        }
        for (uint32_t h = 0; h < KH; h++) {
            ref_rope_head(ctx->attn_k + (size_t)h * HD, HD, pos, theta);
        }

        float *k_cache = k_base + (size_t)layer * kv_layer_stride;
        float *v_cache = v_base + (size_t)layer * kv_layer_stride;
        size_t kv_pos_offset = (size_t)pos * KH * HD;
        memcpy(k_cache + kv_pos_offset, ctx->attn_k, (size_t)KH * HD * sizeof(float));
        memcpy(v_cache + kv_pos_offset, ctx->attn_v, (size_t)KH * HD * sizeof(float));

        parallel_attention(ctx, simd, ctx->attn_q, k_cache, v_cache, ctx->attn_out, QH, KH, HD,
                           kv_len);
        st = hbi_cpu_matvec(ctx->parallel, simd, &lw->o_proj, ctx->attn_out, ctx->scratch_b);
        if (st != HBI_OK) {
            return st;
        }

        for (uint32_t i = 0; i < H; i++) {
            ctx->scratch_a[i] += ctx->scratch_b[i];
        }

        ref_rmsnorm(ctx->scratch_a, post_norm_w, ctx->scratch_b, H, eps);
        if ((st = hbi_cpu_matvec(ctx->parallel, simd, &lw->gate_proj, ctx->scratch_b,
                                 ctx->scratch_c)) != HBI_OK ||
            (st = hbi_cpu_matvec(ctx->parallel, simd, &lw->up_proj, ctx->scratch_b,
                                 ctx->scratch_d)) != HBI_OK) {
            return st;
        }
        parallel_swiglu(ctx->parallel, ctx->scratch_c, ctx->scratch_d, IS);
        st = hbi_cpu_matvec(ctx->parallel, simd, &lw->down_proj, ctx->scratch_c, ctx->scratch_b);
        if (st != HBI_OK) {
            return st;
        }

        for (uint32_t i = 0; i < H; i++) {
            ctx->scratch_a[i] += ctx->scratch_b[i];
        }
    }

    const float *final_norm_w = (const float *)hbi_tensor_cdata(&ctx->final_norm);
    if (!final_norm_w) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama forward: final_norm not bound");
    }
    ref_rmsnorm(ctx->scratch_a, final_norm_w, ctx->scratch_b, H, eps);

    const hbi_tensor *lm_head_t = &ctx->lm_head;
    if (!hbi_tensor_cdata(lm_head_t) && (ctx->tied_embeddings || ctx->tie_word_embeddings)) {
        lm_head_t = &ctx->embed_tokens;
    }
    if (!hbi_tensor_cdata(lm_head_t)) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama forward: lm_head not bound");
    }
    return hbi_cpu_matvec(ctx->parallel, simd, lm_head_t, ctx->scratch_b, ctx->logits);
}

static hbi_status forward_batch_chunk(llama_context *ctx, const uint32_t *tokens, uint32_t t,
                                      uint32_t start_pos, bool compute_logits) {
    if (!ctx || !ctx->initialized || !tokens || t == 0u) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama forward_batch: invalid args");
    }
    if (t > ctx->batch_cap) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "llama forward_batch: chunk %u > cap %u", t,
                            ctx->batch_cap);
    }
    for (uint32_t i = 0u; i < t; i++) {
        if (tokens[i] >= ctx->vocab_size) {
            return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                                "llama forward_batch: token_id %u >= vocab_size %u", tokens[i],
                                ctx->vocab_size);
        }
    }
    if (t > ctx->max_seq || start_pos > ctx->max_seq - t) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                            "llama forward_batch: start_pos=%u + t=%u > max_seq=%u", start_pos, t,
                            ctx->max_seq);
    }

    uint32_t H = ctx->hidden_size;
    uint32_t QH = ctx->num_q_heads;
    uint32_t KH = ctx->num_kv_heads;
    uint32_t HD = ctx->head_dim;
    uint32_t IS = ctx->intermediate_size;
    float eps = ctx->rms_norm_eps;
    float theta = ctx->rope_theta;

    const void *emb_table = hbi_tensor_cdata(&ctx->embed_tokens);
    if (!emb_table) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama forward_batch: embed_tokens not bound");
    }
    for (uint32_t i = 0u; i < t; i++) {
        float *row_dst = ctx->batch_x + (size_t)i * H;
        if (ctx->embed_tokens.dtype == HBI_DTYPE_FP32) {
            memcpy(row_dst, (const float *)emb_table + (size_t)tokens[i] * H,
                   (size_t)H * sizeof(float));
        } else {
            hbi_status est = hbi_quant_dequantize_to_fp32(
                ctx->embed_tokens.dtype, (const uint16_t *)emb_table + (size_t)tokens[i] * H, H,
                NULL, row_dst);
            if (est != HBI_OK) {
                return est;
            }
        }
    }

    const hbi_kv_page *page = NULL;
    hbi_status st = hbi_kv_context_get_page(ctx->kv_manager, ctx->kv_handle, 0, &page);
    if (st != HBI_OK) {
        return st;
    }

    float *k_base = (float *)(uintptr_t)hbi_tensor_cdata(&page->k_tensor);
    float *v_base = (float *)(uintptr_t)hbi_tensor_cdata(&page->v_tensor);
    if (!k_base || !v_base) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0,
                           "llama forward_batch: KV cache backing buffer missing");
    }

    size_t kv_layer_stride = (size_t)ctx->max_seq * KH * HD;
    const hbi_cpu_simd_ops *simd = hbi_cpu_simd_get();
    uint32_t q_dim = QH * HD;
    uint32_t kv_dim = KH * HD;

    for (uint32_t layer = 0u; layer < ctx->num_layers; layer++) {
        const llama_layer_weights *lw = &ctx->layers[layer];
        const float *in_norm_w = (const float *)hbi_tensor_cdata(&lw->input_norm);
        const float *post_norm_w = (const float *)hbi_tensor_cdata(&lw->post_norm);

        if (!in_norm_w || !post_norm_w || !hbi_tensor_cdata(&lw->q_proj) ||
            !hbi_tensor_cdata(&lw->k_proj) || !hbi_tensor_cdata(&lw->v_proj) ||
            !hbi_tensor_cdata(&lw->o_proj) || !hbi_tensor_cdata(&lw->gate_proj) ||
            !hbi_tensor_cdata(&lw->up_proj) || !hbi_tensor_cdata(&lw->down_proj)) {
            return HBI_ERR_SETF(HBI_ERR_STATE, 0,
                                "llama forward_batch: layer %u has unbound weights", layer);
        }

        parallel_rmsnorm_batch(ctx->parallel, ctx->batch_x, in_norm_w, ctx->batch_b, t, H, eps);

        if ((st = hbi_cpu_gemm(ctx->parallel, simd, &lw->q_proj, ctx->batch_b, ctx->batch_q, t)) !=
                HBI_OK ||
            (st = hbi_cpu_gemm(ctx->parallel, simd, &lw->k_proj, ctx->batch_b, ctx->batch_k, t)) !=
                HBI_OK ||
            (st = hbi_cpu_gemm(ctx->parallel, simd, &lw->v_proj, ctx->batch_b, ctx->batch_v, t)) !=
                HBI_OK) {
            return st;
        }

        if (ctx->has_qkv_bias) {
            const float *qb = (const float *)hbi_tensor_cdata(&lw->q_bias);
            const float *kb = (const float *)hbi_tensor_cdata(&lw->k_bias);
            const float *vb = (const float *)hbi_tensor_cdata(&lw->v_bias);
            if (!qb || !kb || !vb) {
                return HBI_ERR_SETF(HBI_ERR_STATE, 0,
                                    "llama forward_batch: layer %u missing QKV bias", layer);
            }
            for (uint32_t tok = 0u; tok < t; tok++) {
                float *qt = ctx->batch_q + (size_t)tok * q_dim;
                float *kt = ctx->batch_k + (size_t)tok * kv_dim;
                float *vt = ctx->batch_v + (size_t)tok * kv_dim;
                for (uint32_t i = 0u; i < q_dim; i++) {
                    qt[i] += qb[i];
                }
                for (uint32_t i = 0u; i < kv_dim; i++) {
                    kt[i] += kb[i];
                    vt[i] += vb[i];
                }
            }
        }

        if (ctx->has_qk_norm) {
            const float *qn_w = (const float *)hbi_tensor_cdata(&lw->q_norm);
            const float *kn_w = (const float *)hbi_tensor_cdata(&lw->k_norm);
            if (!qn_w || !kn_w) {
                return HBI_ERR_SETF(HBI_ERR_STATE, 0,
                                    "llama forward_batch: layer %u missing QK norm", layer);
            }
            for (uint32_t tok = 0u; tok < t; tok++) {
                float *qt = ctx->batch_q + (size_t)tok * q_dim;
                float *kt = ctx->batch_k + (size_t)tok * kv_dim;
                for (uint32_t h = 0u; h < QH; h++) {
                    ref_rmsnorm(qt + (size_t)h * HD, qn_w, qt + (size_t)h * HD, HD, eps);
                }
                for (uint32_t h = 0u; h < KH; h++) {
                    ref_rmsnorm(kt + (size_t)h * HD, kn_w, kt + (size_t)h * HD, HD, eps);
                }
            }
        }

        for (uint32_t tok = 0u; tok < t; tok++) {
            uint32_t pos_i = start_pos + tok;
            float *qt = ctx->batch_q + (size_t)tok * q_dim;
            float *kt = ctx->batch_k + (size_t)tok * kv_dim;
            for (uint32_t h = 0u; h < QH; h++) {
                ref_rope_head(qt + (size_t)h * HD, HD, pos_i, theta);
            }
            for (uint32_t h = 0u; h < KH; h++) {
                ref_rope_head(kt + (size_t)h * HD, HD, pos_i, theta);
            }
        }

        float *k_cache = k_base + (size_t)layer * kv_layer_stride;
        float *v_cache = v_base + (size_t)layer * kv_layer_stride;
        size_t kv_pos_offset = (size_t)start_pos * kv_dim;
        memcpy(k_cache + kv_pos_offset, ctx->batch_k, (size_t)t * kv_dim * sizeof(float));
        memcpy(v_cache + kv_pos_offset, ctx->batch_v, (size_t)t * kv_dim * sizeof(float));

        parallel_attention_batch(ctx, simd, ctx->batch_q, k_cache, v_cache, ctx->batch_attn_out, t,
                                 start_pos, QH, KH, HD);

        st = hbi_cpu_gemm(ctx->parallel, simd, &lw->o_proj, ctx->batch_attn_out, ctx->batch_b, t);
        if (st != HBI_OK) {
            return st;
        }
        parallel_add_batch(ctx->parallel, ctx->batch_x, ctx->batch_b, (size_t)t * H);

        parallel_rmsnorm_batch(ctx->parallel, ctx->batch_x, post_norm_w, ctx->batch_b, t, H, eps);
        if ((st = hbi_cpu_gemm(ctx->parallel, simd, &lw->gate_proj, ctx->batch_b, ctx->batch_c,
                               t)) != HBI_OK ||
            (st = hbi_cpu_gemm(ctx->parallel, simd, &lw->up_proj, ctx->batch_b, ctx->batch_d, t)) !=
                HBI_OK) {
            return st;
        }
        parallel_swiglu(ctx->parallel, ctx->batch_c, ctx->batch_d, t * IS);
        st = hbi_cpu_gemm(ctx->parallel, simd, &lw->down_proj, ctx->batch_c, ctx->batch_b, t);
        if (st != HBI_OK) {
            return st;
        }
        parallel_add_batch(ctx->parallel, ctx->batch_x, ctx->batch_b, (size_t)t * H);
    }

    if (!compute_logits) {
        return HBI_OK;
    }

    const float *final_norm_w = (const float *)hbi_tensor_cdata(&ctx->final_norm);
    if (!final_norm_w) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama forward_batch: final_norm not bound");
    }
    const float *last_hidden = ctx->batch_x + (size_t)(t - 1u) * H;
    ref_rmsnorm(last_hidden, final_norm_w, ctx->scratch_b, H, eps);

    const hbi_tensor *lm_head_t = &ctx->lm_head;
    if (!hbi_tensor_cdata(lm_head_t) && (ctx->tied_embeddings || ctx->tie_word_embeddings)) {
        lm_head_t = &ctx->embed_tokens;
    }
    if (!hbi_tensor_cdata(lm_head_t)) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama forward_batch: lm_head not bound");
    }
    return hbi_cpu_matvec(ctx->parallel, simd, lm_head_t, ctx->scratch_b, ctx->logits);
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
        return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "llama validate: unsupported architecture '%s'",
                            arch ? arch : "(null)");
    }

    static const char *const k_required[] = {
        "num_hidden_layers",   "hidden_size", "intermediate_size",
        "num_attention_heads", "vocab_size",  "max_position_embeddings",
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
                                         const hbi_model_metadata *md, hbi_model_descriptor *out) {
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

static void format_shape(const hbi_shape *s, char *buf, size_t bufsz) {
    if (!s || s->rank == 0) {
        snprintf(buf, bufsz, "[]");
        return;
    }
    size_t pos = 0;
    pos += (size_t)snprintf(buf + pos, pos < bufsz ? bufsz - pos : 0, "[");
    for (uint32_t i = 0; i < s->rank && i < HB_ARRAY_LEN(s->dims); i++) {
        pos += (size_t)snprintf(buf + pos, pos < bufsz ? bufsz - pos : 0, "%s%lld",
                                i > 0 ? "," : "", (long long)s->dims[i]);
    }
    snprintf(buf + pos, pos < bufsz ? bufsz - pos : 0, "]");
}

static hbi_status check_entry_shape(const hbi_tensor_entry *e, const hbi_shape *expected) {
    bool match = (e->shape.rank == expected->rank);
    if (match) {
        for (uint32_t i = 0; i < expected->rank; i++) {
            if (e->shape.dims[i] != expected->dims[i]) {
                match = false;
                break;
            }
        }
    }
    if (!match) {
        char exp_buf[64];
        char act_buf[64];
        format_shape(expected, exp_buf, sizeof(exp_buf));
        format_shape(&e->shape, act_buf, sizeof(act_buf));
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "llama: tensor '%s' shape mismatch: expected %s, actual %s", e->name,
                            exp_buf, act_buf);
    }
    return HBI_OK;
}

static hbi_status check_shape_2d(const hbi_tensor_entry *e, int64_t rows, int64_t cols) {
    hbi_shape expected = {.rank = 2, .dims = {rows, cols}};
    return check_entry_shape(e, &expected);
}

static hbi_status check_shape_1d(const hbi_tensor_entry *e, int64_t n) {
    hbi_shape expected = {.rank = 1, .dims = {n}};
    return check_entry_shape(e, &expected);
}

typedef struct llama_layer_spec {
    const char *suffix;
    uint32_t rank;
    int64_t dim0;
    int64_t dim1;
    size_t offset;
} llama_layer_spec;

static size_t build_required_layer_specs(const hbi_model_descriptor *desc,
                                         llama_layer_spec out[9]) {
    int64_t H = (int64_t)desc->hidden_size;
    int64_t Q = (int64_t)(desc->num_attention_heads *
                          (desc->head_dim ? desc->head_dim
                                          : desc->hidden_size / desc->num_attention_heads));
    int64_t KV = (int64_t)(desc->num_kv_heads *
                           (desc->head_dim ? desc->head_dim
                                           : desc->hidden_size / desc->num_attention_heads));
    int64_t IS = (int64_t)desc->intermediate_size;

    const llama_layer_spec specs[9] = {
        {"input_layernorm.weight", 1, H, 0, offsetof(llama_layer_weights, input_norm)},
        {"post_attention_layernorm.weight", 1, H, 0, offsetof(llama_layer_weights, post_norm)},
        {"self_attn.q_proj.weight", 2, Q, H, offsetof(llama_layer_weights, q_proj)},
        {"self_attn.k_proj.weight", 2, KV, H, offsetof(llama_layer_weights, k_proj)},
        {"self_attn.v_proj.weight", 2, KV, H, offsetof(llama_layer_weights, v_proj)},
        {"self_attn.o_proj.weight", 2, H, Q, offsetof(llama_layer_weights, o_proj)},
        {"mlp.gate_proj.weight", 2, IS, H, offsetof(llama_layer_weights, gate_proj)},
        {"mlp.up_proj.weight", 2, IS, H, offsetof(llama_layer_weights, up_proj)},
        {"mlp.down_proj.weight", 2, H, IS, offsetof(llama_layer_weights, down_proj)},
    };
    memcpy(out, specs, sizeof(specs));
    return 9;
}

static size_t build_optional_layer_specs(const hbi_model_descriptor *desc,
                                         llama_layer_spec out[5]) {
    int64_t HD =
        (int64_t)(desc->head_dim ? desc->head_dim : desc->hidden_size / desc->num_attention_heads);
    int64_t Q = (int64_t)desc->num_attention_heads * HD;
    int64_t KV = (int64_t)desc->num_kv_heads * HD;

    const llama_layer_spec specs[5] = {
        {"self_attn.q_proj.bias", 1, Q, 0, offsetof(llama_layer_weights, q_bias)},
        {"self_attn.k_proj.bias", 1, KV, 0, offsetof(llama_layer_weights, k_bias)},
        {"self_attn.v_proj.bias", 1, KV, 0, offsetof(llama_layer_weights, v_bias)},
        {"self_attn.q_norm.weight", 1, HD, 0, offsetof(llama_layer_weights, q_norm)},
        {"self_attn.k_norm.weight", 1, HD, 0, offsetof(llama_layer_weights, k_norm)},
    };
    memcpy(out, specs, sizeof(specs));
    return 5;
}

static hbi_status llama_register_tensors(const hbi_model_adapter *self, const hbi_model_manifest *m,
                                         const hbi_model_descriptor *desc) {
    HB_UNUSED(self);
    if (!m || !desc) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama register_tensors: NULL arg");
    }

    int64_t H = (int64_t)desc->hidden_size;
    int64_t V = (int64_t)desc->vocab_size;
    uint32_t L = desc->num_layers;

    const hbi_tensor_entry *e = NULL;
    hbi_status st;

    if ((st = require_tensor(m, "model.embed_tokens.weight", &e)) != HBI_OK ||
        (st = check_shape_2d(e, V, H)) != HBI_OK ||
        (st = require_tensor(m, "model.norm.weight", &e)) != HBI_OK ||
        (st = check_shape_1d(e, H)) != HBI_OK) {
        return st;
    }

    e = hbi_model_manifest_find(m, "lm_head.weight");
    if (e) {
        if ((st = check_shape_2d(e, V, H)) != HBI_OK) {
            return st;
        }
    } else if (!desc->tie_word_embeddings) {
        return HBI_ERR_SET(HBI_ERR_NOT_FOUND, 0, "llama: missing tensor 'lm_head.weight'");
    }

    llama_layer_spec req_specs[9];
    size_t n_req = build_required_layer_specs(desc, req_specs);

    char name[HBI_TENSOR_NAME_MAX];
    for (uint32_t layer = 0; layer < L; layer++) {
        for (size_t s = 0; s < n_req; s++) {
            layer_tensor_name(name, sizeof(name), layer, req_specs[s].suffix);
            st = require_tensor(m, name, &e);
            if (st != HBI_OK) {
                return st;
            }
            hbi_shape expected = {.rank = req_specs[s].rank,
                                  .dims = {req_specs[s].dim0, req_specs[s].dim1}};
            st = check_entry_shape(e, &expected);
            if (st != HBI_OK) {
                return st;
            }
        }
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
    ctx->head_dim =
        desc->head_dim ? desc->head_dim : (desc->hidden_size / desc->num_attention_heads);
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
    uint32_t max_seq = desc->max_seq_length;
    ctx->max_seq = max_seq;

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
    ALLOC_SCRATCH(attn_scores, max_seq);
    ctx->attn_scores_stride = max_seq;
    ctx->n_threads = 1;
    ALLOC_SCRATCH(logits, V);

    uint32_t batch_cap = (max_seq < LLAMA_PREFILL_BATCH_SIZE) ? max_seq : LLAMA_PREFILL_BATCH_SIZE;
    if (batch_cap == 0u) {
        batch_cap = 1u;
    }
    ctx->batch_cap = batch_cap;
    ctx->n_batch = batch_cap;
    ALLOC_SCRATCH(batch_x, (size_t)batch_cap * H);
    ALLOC_SCRATCH(batch_b, (size_t)batch_cap * H);
    ALLOC_SCRATCH(batch_c, (size_t)batch_cap * IS);
    ALLOC_SCRATCH(batch_d, (size_t)batch_cap * IS);
    ALLOC_SCRATCH(batch_q, (size_t)batch_cap * QH * HD);
    ALLOC_SCRATCH(batch_k, (size_t)batch_cap * KH * HD);
    ALLOC_SCRATCH(batch_v, (size_t)batch_cap * KH * HD);
    ALLOC_SCRATCH(batch_attn_out, (size_t)batch_cap * QH * HD);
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

    /* Per-layer KV layout: [num_layers, max_seq, kv_heads, head_dim]. */
    hbi_shape kv_shape = {
        .rank = 4, .dims = {(int64_t)desc->num_layers, (int64_t)max_seq, (int64_t)KH, (int64_t)HD}};
    st = hbi_kv_context_create(ctx->kv_manager, max_seq, HBI_DTYPE_FP32, &kv_shape, &kv_shape,
                               &ctx->kv_handle);
    if (st != HBI_OK) {
        goto cleanup;
    }

    ctx->stats.adapter_memory_bytes =
        sizeof(llama_context) +
        (size_t)(H + H + IS + IS + QH * HD + KH * HD + KH * HD + QH * HD + max_seq + V) *
            sizeof(float) +
        (size_t)batch_cap * (size_t)(H + H + IS + IS + QH * HD + KH * HD + KH * HD + QH * HD) *
            sizeof(float) +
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
    hbi_free(allocator, ctx->attn_scores);
    hbi_free(allocator, ctx->logits);
    hbi_free(allocator, ctx->batch_x);
    hbi_free(allocator, ctx->batch_b);
    hbi_free(allocator, ctx->batch_c);
    hbi_free(allocator, ctx->batch_d);
    hbi_free(allocator, ctx->batch_q);
    hbi_free(allocator, ctx->batch_k);
    hbi_free(allocator, ctx->batch_v);
    hbi_free(allocator, ctx->batch_attn_out);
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

static void free_bound_weights(llama_context *ctx) {
    if (!ctx) {
        return;
    }
    hbi_tensor_destroy(&ctx->embed_tokens);
    hbi_tensor_destroy(&ctx->final_norm);
    hbi_tensor_destroy(&ctx->lm_head);
    if (ctx->layers) {
        for (uint32_t i = 0; i < ctx->num_layers; i++) {
            llama_layer_weights *lw = &ctx->layers[i];
            hbi_tensor_destroy(&lw->input_norm);
            hbi_tensor_destroy(&lw->post_norm);
            hbi_tensor_destroy(&lw->q_proj);
            hbi_tensor_destroy(&lw->k_proj);
            hbi_tensor_destroy(&lw->v_proj);
            hbi_tensor_destroy(&lw->o_proj);
            hbi_tensor_destroy(&lw->gate_proj);
            hbi_tensor_destroy(&lw->up_proj);
            hbi_tensor_destroy(&lw->down_proj);
            hbi_tensor_destroy(&lw->q_bias);
            hbi_tensor_destroy(&lw->k_bias);
            hbi_tensor_destroy(&lw->v_bias);
            hbi_tensor_destroy(&lw->q_norm);
            hbi_tensor_destroy(&lw->k_norm);
        }
    }
    ctx->has_qkv_bias = false;
    ctx->has_qk_norm = false;
    ctx->tied_embeddings = ctx->tie_word_embeddings;
    ctx->unknown_tensors_ignored = 0;
    ctx->stats.bound_borrowed_bytes = 0;
    ctx->stats.bound_owned_bytes = 0;
}

static void llama_destroy_context(const hbi_model_adapter *self, hbi_model_context *fctx) {
    HB_UNUSED(self);
    if (!fctx) {
        return;
    }
    llama_context *ctx = (llama_context *)fctx->private_data;
    if (ctx) {
        hbi_allocator *a = ctx->allocator;
        hbi_cpu_parallel_destroy(ctx->parallel);
        ctx->parallel = NULL;
        free_bound_weights(ctx);
        hbi_free(a, ctx->scratch_a);
        hbi_free(a, ctx->scratch_b);
        hbi_free(a, ctx->scratch_c);
        hbi_free(a, ctx->scratch_d);
        hbi_free(a, ctx->attn_q);
        hbi_free(a, ctx->attn_k);
        hbi_free(a, ctx->attn_v);
        hbi_free(a, ctx->attn_out);
        hbi_free(a, ctx->attn_scores);
        hbi_free(a, ctx->logits);
        hbi_free(a, ctx->batch_x);
        hbi_free(a, ctx->batch_b);
        hbi_free(a, ctx->batch_c);
        hbi_free(a, ctx->batch_d);
        hbi_free(a, ctx->batch_q);
        hbi_free(a, ctx->batch_k);
        hbi_free(a, ctx->batch_v);
        hbi_free(a, ctx->batch_attn_out);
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

static hbi_status bind_one_tensor(llama_context *ctx, const hbi_load_session *s,
                                  const hbi_tensor_entry *e, const hbi_shape *expected,
                                  bool keep_native_dtype, hbi_tensor *dst, uint64_t *borrowed_bytes,
                                  uint64_t *owned_bytes) {
    hbi_status st = check_entry_shape(e, expected);
    if (st != HBI_OK) {
        return st;
    }
    if (e->dtype != HBI_DTYPE_FP32 && e->dtype != HBI_DTYPE_BF16 && e->dtype != HBI_DTYPE_FP16) {
        return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0,
                            "llama bind_weights: unsupported dtype '%s' for '%s'",
                            hbi_dtype_str(e->dtype), e->name);
    }

    int64_t n_elems = 0;
    st = hbi_shape_elem_count(&e->shape, &n_elems);
    if (st != HBI_OK || n_elems <= 0) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "llama bind_weights: invalid element count for '%s'", e->name);
    }

    size_t packed_need = 0;
    st = hbi_dtype_packed_nbytes(e->dtype, n_elems, &packed_need);
    if (st != HBI_OK || e->byte_size < packed_need) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "llama bind_weights: truncated byte_size %llu < %zu for '%s'",
                            (unsigned long long)e->byte_size, packed_need, e->name);
    }

    const void *raw_ptr = NULL;
    void *scratch_raw = NULL;
    st = hbi_load_session_tensor_data(s, e, &raw_ptr);
    if (st == HBI_ERR_UNSUPPORTED) {
        scratch_raw = hbi_alloc(ctx->allocator, (size_t)e->byte_size, 16, HBI_MEM_SCRATCH);
        if (!scratch_raw) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "llama bind_weights: raw read alloc");
        }
        st = hbi_load_session_read_tensor(s, e, scratch_raw, (size_t)e->byte_size);
        if (st != HBI_OK) {
            hbi_free(ctx->allocator, scratch_raw);
            return st;
        }
        raw_ptr = scratch_raw;
    } else if (st != HBI_OK) {
        return st;
    }

    if (keep_native_dtype || e->dtype == HBI_DTYPE_FP32) {
        size_t align = hbi_dtype_align(e->dtype);
        if (!scratch_raw && (align == 0u || ((uintptr_t)raw_ptr % align) == 0u)) {
            st = hbi_tensor_wrap_readonly(dst, e->dtype, &e->shape, raw_ptr, packed_need);
            if (st == HBI_OK) {
                *borrowed_bytes += packed_need;
            }
            return st;
        }
        st = hbi_tensor_alloc(dst, e->dtype, &e->shape);
        if (st == HBI_OK) {
            memcpy(dst->data, raw_ptr, packed_need);
            *owned_bytes += dst->nbytes;
        }
        hbi_free(ctx->allocator, scratch_raw);
        return st;
    }

    /* Small 1D norms/biases: decode BF16/FP16 to FP32 once at load. */
    st = hbi_tensor_alloc(dst, HBI_DTYPE_FP32, &e->shape);
    if (st != HBI_OK) {
        hbi_free(ctx->allocator, scratch_raw);
        return st;
    }
    st = hbi_quant_dequantize_to_fp32(e->dtype, raw_ptr, (size_t)n_elems, NULL, (float *)dst->data);
    hbi_free(ctx->allocator, scratch_raw);
    if (st != HBI_OK) {
        hbi_tensor_destroy(dst);
        return st;
    }
    *owned_bytes += dst->nbytes;
    return HBI_OK;
}

static bool is_known_llama_tensor(const char *name, uint32_t num_layers,
                                  const llama_layer_spec *req_specs, size_t n_req,
                                  const llama_layer_spec *opt_specs, size_t n_opt) {
    if (strcmp(name, "model.embed_tokens.weight") == 0 || strcmp(name, "model.norm.weight") == 0 ||
        strcmp(name, "lm_head.weight") == 0) {
        return true;
    }
    const char *prefix = "model.layers.";
    size_t plen = strlen(prefix);
    if (strncmp(name, prefix, plen) != 0) {
        return false;
    }
    const char *rest = name + plen;
    if (*rest < '0' || *rest > '9') {
        return false;
    }
    char *end_ptr = NULL;
    unsigned long layer_idx = strtoul(rest, &end_ptr, 10);
    if (!end_ptr || *end_ptr != '.' || layer_idx >= (unsigned long)num_layers) {
        return false;
    }
    const char *suffix = end_ptr + 1;
    for (size_t i = 0; i < n_req; i++) {
        if (strcmp(suffix, req_specs[i].suffix) == 0) {
            return true;
        }
    }
    for (size_t i = 0; i < n_opt; i++) {
        if (strcmp(suffix, opt_specs[i].suffix) == 0) {
            return true;
        }
    }
    return false;
}

static hbi_status llama_bind_weights(hbi_model_context *fctx, const hbi_load_session *s) {
    if (!fctx || !s) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama bind_weights: NULL arg");
    }
    llama_context *ctx = (llama_context *)fctx->private_data;
    if (!ctx || !ctx->initialized) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama bind_weights: context not initialized");
    }
    const hbi_model_manifest *m = hbi_load_session_manifest(s);
    if (!m) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama bind_weights: NULL manifest");
    }

    free_bound_weights(ctx);

    uint64_t borrowed_bytes = 0;
    uint64_t owned_bytes = 0;
    const hbi_tensor_entry *e = NULL;
    hbi_status st;

    hbi_shape s_embed = {.rank = 2, .dims = {(int64_t)ctx->vocab_size, (int64_t)ctx->hidden_size}};
    hbi_shape s_norm = {.rank = 1, .dims = {(int64_t)ctx->hidden_size}};

    if ((st = require_tensor(m, "model.embed_tokens.weight", &e)) != HBI_OK ||
        (st = bind_one_tensor(ctx, s, e, &s_embed, true, &ctx->embed_tokens, &borrowed_bytes,
                              &owned_bytes)) != HBI_OK ||
        (st = require_tensor(m, "model.norm.weight", &e)) != HBI_OK ||
        (st = bind_one_tensor(ctx, s, e, &s_norm, false, &ctx->final_norm, &borrowed_bytes,
                              &owned_bytes)) != HBI_OK) {
        free_bound_weights(ctx);
        return st;
    }

    bool tied_embeddings = false;
    e = hbi_model_manifest_find(m, "lm_head.weight");
    if (e) {
        st = bind_one_tensor(ctx, s, e, &s_embed, true, &ctx->lm_head, &borrowed_bytes,
                             &owned_bytes);
        if (st != HBI_OK) {
            free_bound_weights(ctx);
            return st;
        }
        tied_embeddings = false;
    } else if (ctx->tie_word_embeddings) {
        st = hbi_tensor_wrap_readonly(
            &ctx->lm_head, ctx->embed_tokens.dtype, &ctx->embed_tokens.shape,
            hbi_tensor_cdata(&ctx->embed_tokens), ctx->embed_tokens.nbytes);
        if (st != HBI_OK) {
            free_bound_weights(ctx);
            return st;
        }
        tied_embeddings = true;
    } else {
        free_bound_weights(ctx);
        return HBI_ERR_SET(HBI_ERR_NOT_FOUND, 0, "llama bind_weights: missing 'lm_head.weight'");
    }

    llama_layer_spec req_specs[9];
    llama_layer_spec opt_specs[5];
    size_t n_req = build_required_layer_specs(&ctx->descriptor, req_specs);
    size_t n_opt = build_optional_layer_specs(&ctx->descriptor, opt_specs);

    uint32_t qkv_bias_layers = 0;
    uint32_t qk_norm_layers = 0;
    char name[HBI_TENSOR_NAME_MAX];

    for (uint32_t layer = 0; layer < ctx->num_layers; layer++) {
        llama_layer_weights *lw = &ctx->layers[layer];
        uint8_t *lw_base = (uint8_t *)lw;

        for (size_t i = 0; i < n_req; i++) {
            layer_tensor_name(name, sizeof(name), layer, req_specs[i].suffix);
            st = require_tensor(m, name, &e);
            if (st != HBI_OK) {
                free_bound_weights(ctx);
                return st;
            }
            hbi_shape expected = {.rank = req_specs[i].rank,
                                  .dims = {req_specs[i].dim0, req_specs[i].dim1}};
            hbi_tensor *dst = (hbi_tensor *)(lw_base + req_specs[i].offset);
            bool keep_native = (req_specs[i].rank == 2u);
            st = bind_one_tensor(ctx, s, e, &expected, keep_native, dst, &borrowed_bytes,
                                 &owned_bytes);
            if (st != HBI_OK) {
                free_bound_weights(ctx);
                return st;
            }
        }

        uint32_t layer_bias_present = 0;
        uint32_t layer_qk_present = 0;
        for (size_t i = 0; i < n_opt; i++) {
            layer_tensor_name(name, sizeof(name), layer, opt_specs[i].suffix);
            e = hbi_model_manifest_find(m, name);
            if (!e) {
                continue;
            }
            hbi_shape expected = {.rank = opt_specs[i].rank,
                                  .dims = {opt_specs[i].dim0, opt_specs[i].dim1}};
            hbi_tensor *dst = (hbi_tensor *)(lw_base + opt_specs[i].offset);
            st = bind_one_tensor(ctx, s, e, &expected, false, dst, &borrowed_bytes, &owned_bytes);
            if (st != HBI_OK) {
                free_bound_weights(ctx);
                return st;
            }
            if (i < 3) {
                layer_bias_present++;
            } else {
                layer_qk_present++;
            }
        }

        if (layer_bias_present == 3) {
            qkv_bias_layers++;
        } else if (layer_bias_present != 0) {
            free_bound_weights(ctx);
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                "llama bind_weights: incomplete QKV bias in layer %u", layer);
        }

        if (layer_qk_present == 2) {
            qk_norm_layers++;
        } else if (layer_qk_present != 0) {
            free_bound_weights(ctx);
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                "llama bind_weights: incomplete QK norm in layer %u", layer);
        }
    }

    if (qkv_bias_layers != 0 && qkv_bias_layers != ctx->num_layers) {
        free_bound_weights(ctx);
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0,
                           "llama bind_weights: inconsistent QKV bias presence across layers");
    }
    if (qk_norm_layers != 0 && qk_norm_layers != ctx->num_layers) {
        free_bound_weights(ctx);
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0,
                           "llama bind_weights: inconsistent QK norm presence across layers");
    }

    bool has_qkv_bias = (qkv_bias_layers == ctx->num_layers);
    bool has_qk_norm = (qk_norm_layers == ctx->num_layers);

    /* Cross-check config `attention_bias` (if present) against QKV bias tensor presence. */
    const hbi_model_metadata *md = hbi_load_session_metadata(s);
    if (md) {
        bool cfg_attn_bias = false;
        hbi_status bias_st = hbi_model_metadata_get_bool(md, "attention_bias", &cfg_attn_bias);
        if (bias_st == HBI_OK && cfg_attn_bias != has_qkv_bias) {
            free_bound_weights(ctx);
            return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                "llama bind_weights: config attention_bias=%s mismatches tensor "
                                "presence (qkv_bias=%s)",
                                cfg_attn_bias ? "true" : "false", has_qkv_bias ? "true" : "false");
        }
        if (bias_st != HBI_OK && bias_st != HBI_ERR_NOT_FOUND) {
            free_bound_weights(ctx);
            return bias_st;
        }
    }

    ctx->has_qkv_bias = has_qkv_bias;
    ctx->has_qk_norm = has_qk_norm;
    ctx->tied_embeddings = tied_embeddings;

    uint32_t extra_count = 0;
    uint32_t total_manifest = hbi_model_manifest_count(m);
    for (uint32_t i = 0; i < total_manifest; i++) {
        const hbi_tensor_entry *me = hbi_model_manifest_entry(m, i);
        if (me &&
            !is_known_llama_tensor(me->name, ctx->num_layers, req_specs, n_req, opt_specs, n_opt)) {
            extra_count++;
            HB_LOG_DEBUG("llama bind_weights: ignoring unknown extra tensor '%s'", me->name);
        }
    }
    if (extra_count > 0) {
        HB_LOG_DEBUG("llama bind_weights: ignored %u extra tensor(s)", extra_count);
    }

    ctx->unknown_tensors_ignored = extra_count;
    ctx->stats.bound_borrowed_bytes = borrowed_bytes;
    ctx->stats.bound_owned_bytes = owned_bytes;
    fctx->stats = ctx->stats;
    return HBI_OK;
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
    if (n_tokens > ctx->max_seq || start_pos > ctx->max_seq - n_tokens) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                            "llama forward: start_pos=%u + n_tokens=%u exceeds max_seq=%u",
                            start_pos, n_tokens, ctx->max_seq);
    }
    if (n_tokens == 1u) {
        hbi_status st = forward_one_token(ctx, tokens[0], start_pos);
        if (st != HBI_OK) {
            return st;
        }
    } else {
        uint32_t batch = ctx->n_batch > 0u ? ctx->n_batch : 1u;
        if (batch > ctx->batch_cap) {
            batch = ctx->batch_cap;
        }
        uint32_t done = 0u;
        while (done < n_tokens) {
            uint32_t rem = n_tokens - done;
            uint32_t chunk = (rem < batch) ? rem : batch;
            bool is_last = (done + chunk == n_tokens);
            hbi_status st =
                forward_batch_chunk(ctx, tokens + done, chunk, start_pos + done, is_last);
            if (st != HBI_OK) {
                return st;
            }
            done += chunk;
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
    const hbi_kv_page *page = NULL;
    if (hbi_kv_context_get_page(ctx->kv_manager, ctx->kv_handle, 0, &page) == HBI_OK && page) {
        void *k_buf = (void *)(uintptr_t)hbi_tensor_cdata(&page->k_tensor);
        void *v_buf = (void *)(uintptr_t)hbi_tensor_cdata(&page->v_tensor);
        if (k_buf) {
            memset(k_buf, 0, hbi_tensor_nbytes(&page->k_tensor));
        }
        if (v_buf) {
            memset(v_buf, 0, hbi_tensor_nbytes(&page->v_tensor));
        }
    }
    return hbi_kv_context_reset(ctx->kv_manager, ctx->kv_handle);
}

hbi_status hbi_adapter_llama_set_threads(hbi_model_context *fctx, int n_threads) {
    if (!fctx || !fctx->private_data) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama set_threads: NULL context");
    }
    llama_context *ctx = (llama_context *)fctx->private_data;
    if (!ctx->initialized) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama set_threads: context not initialized");
    }
    int eff = (n_threads <= 0) ? hbi_cpu_parallel_default_threads() : n_threads;
    if (eff == ctx->n_threads && (eff == 1 || ctx->parallel != NULL)) {
        return HBI_OK;
    }

    hbi_cpu_parallel *next_par = NULL;
    if (eff > 1) {
        hbi_status st = hbi_cpu_parallel_create(&next_par, eff);
        if (st != HBI_OK) {
            return st;
        }
        eff = hbi_cpu_parallel_threads(next_par);
    }

    size_t align_floats =
        next_par ? (hbi_cpu_parallel_cacheline_bytes(next_par) / sizeof(float)) : 16u;
    if (align_floats == 0u) {
        align_floats = 16u;
    }
    size_t next_stride = ((size_t)ctx->max_seq + align_floats - 1u) / align_floats * align_floats;
    if (next_stride == 0u) {
        next_stride = align_floats;
    }
    float *next_scores = (float *)hbi_alloc(
        ctx->allocator, (size_t)eff * next_stride * sizeof(float), 64, HBI_MEM_SCRATCH);
    if (!next_scores) {
        hbi_cpu_parallel_destroy(next_par);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "llama set_threads: attn_scores alloc failed");
    }

    hbi_cpu_parallel_destroy(ctx->parallel);
    hbi_free(ctx->allocator, ctx->attn_scores);
    ctx->parallel = next_par;
    ctx->attn_scores = next_scores;
    ctx->attn_scores_stride = next_stride;
    ctx->n_threads = eff;
    return HBI_OK;
}

hbi_status hbi_adapter_llama_set_batch_size(hbi_model_context *fctx, uint32_t n_batch) {
    if (!fctx || !fctx->private_data) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama set_batch_size: NULL context");
    }
    llama_context *ctx = (llama_context *)fctx->private_data;
    if (!ctx->initialized) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama set_batch_size: context not initialized");
    }
    if (n_batch == 0u || n_batch > ctx->batch_cap) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                            "llama set_batch_size: n_batch %u out of range [1, %u]", n_batch,
                            ctx->batch_cap);
    }
    ctx->n_batch = n_batch;
    return HBI_OK;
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
        .set_threads = hbi_adapter_llama_set_threads,                                              \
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

static hbi_status resolve_weight_slot(llama_context *ctx, const char *name, hbi_tensor **out_slot) {
    if (strcmp(name, "model.embed_tokens.weight") == 0) {
        *out_slot = &ctx->embed_tokens;
        return HBI_OK;
    }
    if (strcmp(name, "model.norm.weight") == 0) {
        *out_slot = &ctx->final_norm;
        return HBI_OK;
    }
    if (strcmp(name, "lm_head.weight") == 0) {
        *out_slot = &ctx->lm_head;
        return HBI_OK;
    }

    const char *layers_prefix = "model.layers.";
    size_t plen = strlen(layers_prefix);
    if (strncmp(name, layers_prefix, plen) != 0) {
        return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "llama weight: unrecognized '%s'", name);
    }

    const char *rest = name + plen;
    if (*rest < '0' || *rest > '9') {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "llama weight: bad layer index in '%s'", name);
    }
    char *end_ptr = NULL;
    long layer_num = strtol(rest, &end_ptr, 10);
    if (!end_ptr || *end_ptr != '.' || layer_num < 0) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "llama weight: bad layer index in '%s'", name);
    }
    uint32_t layer_idx = (uint32_t)layer_num;
    if (layer_idx >= ctx->num_layers) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "llama weight: layer %u >= num_layers %u",
                            layer_idx, ctx->num_layers);
    }

    uint8_t *lw_base = (uint8_t *)&ctx->layers[layer_idx];
    const char *suffix = end_ptr + 1;

    llama_layer_spec req_specs[9];
    size_t n_req = build_required_layer_specs(&ctx->descriptor, req_specs);
    for (size_t i = 0; i < n_req; i++) {
        if (strcmp(suffix, req_specs[i].suffix) == 0) {
            *out_slot = (hbi_tensor *)(lw_base + req_specs[i].offset);
            return HBI_OK;
        }
    }

    llama_layer_spec opt_specs[5];
    size_t n_opt = build_optional_layer_specs(&ctx->descriptor, opt_specs);
    for (size_t i = 0; i < n_opt; i++) {
        if (strcmp(suffix, opt_specs[i].suffix) == 0) {
            *out_slot = (hbi_tensor *)(lw_base + opt_specs[i].offset);
            return HBI_OK;
        }
    }

    return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "llama weight: unrecognized suffix '%s' in '%s'",
                        suffix, name);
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
    hbi_tensor *slot = NULL;
    hbi_status st = resolve_weight_slot(ctx, name, &slot);
    if (st != HBI_OK) {
        return st;
    }
    return bind_weight_tensor(slot, data, HBI_DTYPE_FP32, shape);
}

const hbi_tensor *hbi_adapter_llama_get_weight(const hbi_model_context *fctx, const char *name) {
    if (!fctx || !name) {
        return NULL;
    }
    llama_context *ctx = (llama_context *)fctx->private_data;
    if (!ctx || !ctx->initialized) {
        return NULL;
    }
    hbi_tensor *slot = NULL;
    if (resolve_weight_slot(ctx, name, &slot) != HBI_OK) {
        return NULL;
    }
    if (!hbi_tensor_cdata(slot)) {
        return NULL;
    }
    return slot;
}

static const float *layer_kv_ptr(const hbi_model_context *fctx, uint32_t layer, bool is_v) {
    if (!fctx) {
        return NULL;
    }
    const llama_context *ctx = (const llama_context *)fctx->private_data;
    if (!ctx || !ctx->initialized || layer >= ctx->num_layers) {
        return NULL;
    }
    const hbi_kv_page *page = NULL;
    if (hbi_kv_context_get_page(ctx->kv_manager, ctx->kv_handle, 0, &page) != HBI_OK || !page) {
        return NULL;
    }
    const float *base = (const float *)hbi_tensor_cdata(is_v ? &page->v_tensor : &page->k_tensor);
    if (!base) {
        return NULL;
    }
    size_t layer_stride = (size_t)ctx->max_seq * ctx->num_kv_heads * ctx->head_dim;
    return base + (size_t)layer * layer_stride;
}

const float *hbi_adapter_llama_layer_kv_k(const hbi_model_context *fctx, uint32_t layer) {
    return layer_kv_ptr(fctx, layer, false);
}

const float *hbi_adapter_llama_layer_kv_v(const hbi_model_context *fctx, uint32_t layer) {
    return layer_kv_ptr(fctx, layer, true);
}

hbi_status hbi_adapter_llama_get_flags(const hbi_model_context *fctx,
                                       hbi_llama_feature_flags *out) {
    if (!fctx || !out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "llama get_flags: NULL arg");
    }
    const llama_context *ctx = (const llama_context *)fctx->private_data;
    if (!ctx || !ctx->initialized) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "llama get_flags: context not initialized");
    }
    out->has_qkv_bias = ctx->has_qkv_bias;
    out->has_qk_norm = ctx->has_qk_norm;
    out->tied_embeddings = ctx->tied_embeddings;
    return HBI_OK;
}
