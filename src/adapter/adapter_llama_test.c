/* adapter_llama_test.c — Unit tests for the dense Llama/Mistral/Qwen adapter. */
#include "adapter/adapter_internal.h"
#include "adapter/adapter_llama.h"
#include "cpu/backend_cpu.h"
#include "hbi_test.h"
#include "memory/memory.h"
#include "model/model.h"
#include "quant/quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

hbi_status hbi_format_safetensors_register(void);

static float *allocate_weight(hbi_allocator *alloc, size_t count) {
    float *ptr = hbi_alloc(alloc, count * sizeof(float), 64, HBI_MEM_GENERAL);
    for (size_t i = 0; i < count; i++) {
        ptr[i] = 0.01f;
    }
    return ptr;
}

static void test_llama_aliases_and_descriptor(void) {
    hbi_adapter_registry_clear();
    HBI_CHECK_EQ_INT(hbi_adapter_llama_register(), HBI_OK);

    const hbi_model_adapter *a_llama = hbi_adapter_find("llama");
    const hbi_model_adapter *a_mistral = hbi_adapter_find("mistral");
    const hbi_model_adapter *a_qwen2 = hbi_adapter_find("qwen2");
    const hbi_model_adapter *a_qwen3 = hbi_adapter_find("qwen3");
    HBI_CHECK(a_llama != NULL);
    HBI_CHECK(a_mistral != NULL);
    HBI_CHECK(a_qwen2 != NULL);
    HBI_CHECK(a_qwen3 != NULL);
    HBI_CHECK(a_qwen2->forward == a_llama->forward);
    HBI_CHECK(a_qwen2->create_context == a_llama->create_context);

    /* Validate descriptor defaults from HF metadata keys. */
    hbi_model_metadata *md = NULL;
    HBI_CHECK_EQ_INT(hbi_model_metadata_create(hbi_allocator_system(), &md), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "architecture", "qwen2"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "hidden_size", "64"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "intermediate_size", "128"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "num_attention_heads", "4"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "num_hidden_layers", "2"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "vocab_size", "256"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "max_position_embeddings", "128"), HBI_OK);

    HBI_CHECK_EQ_INT(a_qwen2->validate_metadata(a_qwen2, md), HBI_OK);
    hbi_model_descriptor desc;
    HBI_CHECK_EQ_INT(a_qwen2->build_descriptor(a_qwen2, md, &desc), HBI_OK);
    HBI_CHECK_EQ_INT(desc.num_kv_heads, 4);
    HBI_CHECK_EQ_INT(desc.head_dim, 16);
    HBI_CHECK(!desc.tie_word_embeddings);
    HBI_CHECK(desc.rms_norm_eps > 0.9e-5f && desc.rms_norm_eps < 1.1e-5f);
    HBI_CHECK(desc.rope_theta == 10000.0f);

    hbi_graph_builder *gb = NULL;
    HBI_CHECK_EQ_INT(hbi_graph_builder_create(&gb), HBI_OK);
    HBI_CHECK_EQ_INT(a_qwen2->build_graph(a_qwen2, gb, &desc), HBI_ERR_UNSUPPORTED);
    char ebuf[256];
    hbi_error_format(ebuf, sizeof(ebuf));
    HBI_CHECK(strstr(ebuf, "direct forward path") != NULL);
    hbi_graph_builder_destroy(gb);

    hbi_model_metadata_destroy(md);
    hbi_adapter_registry_clear();
}

static void test_llama_forward_reference(void) {
    hbi_adapter_registry_clear();
    HBI_CHECK_EQ_INT(hbi_adapter_llama_register(), HBI_OK);
    const hbi_model_adapter *adapter = hbi_adapter_llama_get();
    HBI_CHECK(adapter != NULL);

    hbi_model_metadata *md = NULL;
    HBI_CHECK_EQ_INT(hbi_model_metadata_create(hbi_allocator_system(), &md), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "architecture", "llama"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "hidden_size", "64"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "intermediate_size", "256"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "num_attention_heads", "4"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "num_key_value_heads", "4"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "num_hidden_layers", "2"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "vocab_size", "256"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "max_position_embeddings", "64"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "rms_norm_eps", "1e-5"), HBI_OK);

    HBI_CHECK_EQ_INT(adapter->validate_metadata(adapter, md), HBI_OK);
    hbi_model_descriptor desc;
    HBI_CHECK_EQ_INT(adapter->build_descriptor(adapter, md, &desc), HBI_OK);
    hbi_model_metadata_destroy(md);

    hbi_allocator *alloc = hbi_allocator_system();
    hbi_model_context *ctx = NULL;
    HBI_CHECK_EQ_INT(adapter->create_context(adapter, &desc, alloc, &ctx), HBI_OK);

    uint32_t H = 64, IS = 256, V = 256, L = 2;
    hbi_shape s_embed = {.rank = 2, .dims = {V, H}};
    hbi_shape s_norm = {.rank = 1, .dims = {H}};
    hbi_shape s_q = {.rank = 2, .dims = {H, H}};
    hbi_shape s_o = {.rank = 2, .dims = {H, H}};
    hbi_shape s_gate = {.rank = 2, .dims = {IS, H}};
    hbi_shape s_down = {.rank = 2, .dims = {H, IS}};

    float *w_embed = allocate_weight(alloc, V * H);
    float *w_norm = allocate_weight(alloc, H);
    float *w_head = allocate_weight(alloc, V * H);

    HBI_CHECK_EQ_INT(
        hbi_adapter_llama_bind_weight_raw(ctx, "model.embed_tokens.weight", w_embed, &s_embed),
        HBI_OK);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, "model.norm.weight", w_norm, &s_norm),
                     HBI_OK);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, "lm_head.weight", w_head, &s_embed),
                     HBI_OK);

    float **w_layers = hbi_alloc(alloc, L * 9 * sizeof(float *), 8, HBI_MEM_GENERAL);
    for (uint32_t i = 0; i < L; i++) {
        char name[128];

        w_layers[i * 9 + 0] = allocate_weight(alloc, H);
        snprintf(name, sizeof(name), "model.layers.%u.input_layernorm.weight", i);
        HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 0], &s_norm),
                         HBI_OK);

        w_layers[i * 9 + 1] = allocate_weight(alloc, H);
        snprintf(name, sizeof(name), "model.layers.%u.post_attention_layernorm.weight", i);
        HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 1], &s_norm),
                         HBI_OK);

        w_layers[i * 9 + 2] = allocate_weight(alloc, H * H);
        snprintf(name, sizeof(name), "model.layers.%u.self_attn.q_proj.weight", i);
        HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 2], &s_q),
                         HBI_OK);

        w_layers[i * 9 + 3] = allocate_weight(alloc, H * H);
        snprintf(name, sizeof(name), "model.layers.%u.self_attn.k_proj.weight", i);
        HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 3], &s_q),
                         HBI_OK);

        w_layers[i * 9 + 4] = allocate_weight(alloc, H * H);
        snprintf(name, sizeof(name), "model.layers.%u.self_attn.v_proj.weight", i);
        HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 4], &s_q),
                         HBI_OK);

        w_layers[i * 9 + 5] = allocate_weight(alloc, H * H);
        snprintf(name, sizeof(name), "model.layers.%u.self_attn.o_proj.weight", i);
        HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 5], &s_o),
                         HBI_OK);

        w_layers[i * 9 + 6] = allocate_weight(alloc, IS * H);
        snprintf(name, sizeof(name), "model.layers.%u.mlp.gate_proj.weight", i);
        HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 6], &s_gate),
                         HBI_OK);

        w_layers[i * 9 + 7] = allocate_weight(alloc, IS * H);
        snprintf(name, sizeof(name), "model.layers.%u.mlp.up_proj.weight", i);
        HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 7], &s_gate),
                         HBI_OK);

        w_layers[i * 9 + 8] = allocate_weight(alloc, H * IS);
        snprintf(name, sizeof(name), "model.layers.%u.mlp.down_proj.weight", i);
        HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 8], &s_down),
                         HBI_OK);
    }

    uint32_t tokens[] = {0, 1, 2};
    float logits[256];
    HBI_CHECK_EQ_INT(adapter->forward(ctx, tokens, 3, 0, logits), HBI_OK);
    for (uint32_t v = 0; v < V; v++) {
        HBI_CHECK(!isnan(logits[v]));
        HBI_CHECK(!isinf(logits[v]));
    }
    HBI_CHECK_EQ_INT(adapter->reset(ctx), HBI_OK);

    adapter->destroy_context(adapter, ctx);
    hbi_free(alloc, w_embed);
    hbi_free(alloc, w_norm);
    hbi_free(alloc, w_head);
    for (uint32_t i = 0; i < L; i++) {
        for (uint32_t j = 0; j < 9; j++) {
            hbi_free(alloc, w_layers[i * 9 + j]);
        }
    }
    hbi_free(alloc, w_layers);
    hbi_adapter_registry_clear();
}

static void init_and_bind_dir(const char *path, hbi_load_session **out_session,
                              const hbi_model_adapter **out_adapter, hbi_model_context **out_ctx) {
    hbi_format_handler_registry_clear();
    HBI_CHECK_EQ_INT(hbi_format_safetensors_register(), HBI_OK);
    hbi_adapter_registry_clear();
    HBI_CHECK_EQ_INT(hbi_adapter_llama_register(), HBI_OK);

    hbi_allocator *alloc = hbi_allocator_system();
    hbi_load_options opts = {.model_path = path, .format_hint = HBI_MODEL_FORMAT_UNKNOWN};
    hbi_load_session *session = NULL;
    HBI_CHECK_EQ_INT(hbi_model_load(&opts, alloc, &session), HBI_OK);

    const hbi_model_adapter *adapter = NULL;
    HBI_CHECK_EQ_INT(hbi_adapter_resolve(session, &adapter), HBI_OK);
    HBI_CHECK(adapter != NULL);

    hbi_model_descriptor desc;
    hbi_model_statistics init_stats;
    HBI_CHECK_EQ_INT(hbi_adapter_init_model(adapter, session, alloc, &desc, &init_stats), HBI_OK);

    hbi_model_context *ctx = NULL;
    HBI_CHECK_EQ_INT(adapter->create_context(adapter, &desc, alloc, &ctx), HBI_OK);
    HBI_CHECK_EQ_INT(adapter->bind_weights(ctx, session), HBI_OK);

    *out_session = session;
    *out_adapter = adapter;
    *out_ctx = ctx;
}

static void test_bind_weights_tiny_llama_f32(void) {
    hbi_load_session *session = NULL;
    const hbi_model_adapter *adapter = NULL;
    hbi_model_context *ctx = NULL;
    init_and_bind_dir("tests/fixtures/tiny_llama", &session, &adapter, &ctx);

    HBI_CHECK(ctx->stats.bound_borrowed_bytes > 0);
    HBI_CHECK_EQ_INT((int)ctx->stats.bound_owned_bytes, 0);

    const hbi_tensor *t_embed = hbi_adapter_llama_get_weight(ctx, "model.embed_tokens.weight");
    const hbi_tensor *t_head = hbi_adapter_llama_get_weight(ctx, "lm_head.weight");
    const hbi_tensor *t_q0 =
        hbi_adapter_llama_get_weight(ctx, "model.layers.0.self_attn.q_proj.weight");
    HBI_CHECK(t_embed != NULL);
    HBI_CHECK(t_head != NULL);
    HBI_CHECK(t_q0 != NULL);
    HBI_CHECK_EQ_INT(t_embed->dtype, HBI_DTYPE_FP32);
    HBI_CHECK_EQ_INT(t_embed->ownership, HBI_TENSOR_BORROWED);

    const hbi_model_manifest *m = hbi_load_session_manifest(session);
    const hbi_tensor_entry *e_embed = hbi_model_manifest_find(m, "model.embed_tokens.weight");
    HBI_CHECK(e_embed != NULL);
    const void *raw_ptr = NULL;
    HBI_CHECK_EQ_INT(hbi_load_session_tensor_data(session, e_embed, &raw_ptr), HBI_OK);
    HBI_CHECK(hbi_tensor_cdata(t_embed) == raw_ptr);
    HBI_CHECK(hbi_tensor_cdata(t_head) != hbi_tensor_cdata(t_embed));

    const float *bound_vals = (const float *)hbi_tensor_cdata(t_embed);
    float raw_val = 0.0f;
    memcpy(&raw_val, raw_ptr, sizeof(float));
    HBI_CHECK(bound_vals[0] == raw_val);

    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);
    hbi_adapter_registry_clear();
    hbi_format_handler_registry_clear();
}

static void test_bind_weights_tiny_llama_bf16(void) {
    hbi_load_session *session = NULL;
    const hbi_model_adapter *adapter = NULL;
    hbi_model_context *ctx = NULL;
    init_and_bind_dir("tests/fixtures/tiny_llama_bf16", &session, &adapter, &ctx);

    HBI_CHECK(ctx->stats.bound_borrowed_bytes > 0);
    HBI_CHECK(ctx->stats.bound_owned_bytes > 0);

    const hbi_tensor *t_embed = hbi_adapter_llama_get_weight(ctx, "model.embed_tokens.weight");
    const hbi_tensor *t_q0 =
        hbi_adapter_llama_get_weight(ctx, "model.layers.0.self_attn.q_proj.weight");
    const hbi_tensor *t_norm = hbi_adapter_llama_get_weight(ctx, "model.norm.weight");
    HBI_CHECK(t_embed != NULL && t_q0 != NULL && t_norm != NULL);
    HBI_CHECK_EQ_INT(t_embed->dtype, HBI_DTYPE_BF16);
    HBI_CHECK_EQ_INT(t_embed->ownership, HBI_TENSOR_BORROWED);
    HBI_CHECK_EQ_INT(t_q0->dtype, HBI_DTYPE_BF16);
    HBI_CHECK_EQ_INT(t_q0->ownership, HBI_TENSOR_BORROWED);
    HBI_CHECK_EQ_INT(t_norm->dtype, HBI_DTYPE_FP32);
    HBI_CHECK_EQ_INT(t_norm->ownership, HBI_TENSOR_OWNED);

    const hbi_model_manifest *m = hbi_load_session_manifest(session);
    const hbi_tensor_entry *e_embed = hbi_model_manifest_find(m, "model.embed_tokens.weight");
    HBI_CHECK(e_embed != NULL);
    const void *raw_ptr = NULL;
    HBI_CHECK_EQ_INT(hbi_load_session_tensor_data(session, e_embed, &raw_ptr), HBI_OK);
    HBI_CHECK(hbi_tensor_cdata(t_embed) == raw_ptr);

    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);
    hbi_adapter_registry_clear();
    hbi_format_handler_registry_clear();
}

static void test_bind_weights_tiny_llama_f16(void) {
    hbi_load_session *session = NULL;
    const hbi_model_adapter *adapter = NULL;
    hbi_model_context *ctx = NULL;
    init_and_bind_dir("tests/fixtures/tiny_llama_f16", &session, &adapter, &ctx);

    HBI_CHECK(ctx->stats.bound_borrowed_bytes > 0);
    HBI_CHECK(ctx->stats.bound_owned_bytes > 0);

    const hbi_tensor *t_embed = hbi_adapter_llama_get_weight(ctx, "model.embed_tokens.weight");
    const hbi_tensor *t_q0 =
        hbi_adapter_llama_get_weight(ctx, "model.layers.0.self_attn.q_proj.weight");
    const hbi_tensor *t_norm = hbi_adapter_llama_get_weight(ctx, "model.norm.weight");
    HBI_CHECK(t_embed != NULL && t_q0 != NULL && t_norm != NULL);
    HBI_CHECK_EQ_INT(t_embed->dtype, HBI_DTYPE_FP16);
    HBI_CHECK_EQ_INT(t_embed->ownership, HBI_TENSOR_BORROWED);
    HBI_CHECK_EQ_INT(t_q0->dtype, HBI_DTYPE_FP16);
    HBI_CHECK_EQ_INT(t_q0->ownership, HBI_TENSOR_BORROWED);
    HBI_CHECK_EQ_INT(t_norm->dtype, HBI_DTYPE_FP32);
    HBI_CHECK_EQ_INT(t_norm->ownership, HBI_TENSOR_OWNED);

    const hbi_model_manifest *m = hbi_load_session_manifest(session);
    const hbi_tensor_entry *e_embed = hbi_model_manifest_find(m, "model.embed_tokens.weight");
    HBI_CHECK(e_embed != NULL);
    const void *raw_ptr = NULL;
    HBI_CHECK_EQ_INT(hbi_load_session_tensor_data(session, e_embed, &raw_ptr), HBI_OK);
    HBI_CHECK(hbi_tensor_cdata(t_embed) == raw_ptr);

    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);
    hbi_adapter_registry_clear();
    hbi_format_handler_registry_clear();
}

static void write_synthetic_safetensors(const char *path, const char *arch, const char *q_shape,
                                        const char *norm_dtype, const char *attn_bias_meta,
                                        int include_qkv_bias, int include_lm_head,
                                        int include_v_proj, int include_extra, int bad_dtype_k) {
    /* Tiny 1-layer dims: H=4, QH=2, KH=2, HD=2, IS=8, V=6. */
    char json[4096];
    size_t pos = 0;
    size_t off = 0;

    pos += (size_t)snprintf(json + pos, sizeof(json) - pos,
                            "{\"__metadata__\":{\"architecture\":\"%s\",\"hidden_size\":\"4\","
                            "\"intermediate_size\":\"8\",\"num_attention_heads\":\"2\","
                            "\"num_key_value_heads\":\"2\",\"num_hidden_layers\":\"1\","
                            "\"vocab_size\":\"6\",\"max_position_embeddings\":\"16\","
                            "\"tie_word_embeddings\":\"%s\"%s%s%s}",
                            arch, include_lm_head ? "false" : "true",
                            attn_bias_meta ? ",\"attention_bias\":\"" : "",
                            attn_bias_meta ? attn_bias_meta : "", attn_bias_meta ? "\"" : "");

    struct {
        const char *name;
        const char *dtype;
        const char *shape;
        size_t nbytes;
        int enabled;
    } specs[] = {
        {"model.embed_tokens.weight", "F32", "[6,4]", 96, 1},
        {"model.norm.weight", norm_dtype, "[4]", strcmp(norm_dtype, "BF16") == 0 ? 8u : 16u, 1},
        {"lm_head.weight", "F32", "[6,4]", 96, include_lm_head},
        {"model.layers.0.input_layernorm.weight", "F32", "[4]", 16, 1},
        {"model.layers.0.post_attention_layernorm.weight", "F32", "[4]", 16, 1},
        {"model.layers.0.self_attn.q_proj.weight", "F32", q_shape,
         strcmp(q_shape, "[2,4]") == 0 ? 32u : 64u, 1},
        {"model.layers.0.self_attn.k_proj.weight", bad_dtype_k ? "I8" : "F32", "[4,4]",
         bad_dtype_k ? 16u : 64u, 1},
        {"model.layers.0.self_attn.v_proj.weight", "F32", "[4,4]", 64, include_v_proj},
        {"model.layers.0.self_attn.o_proj.weight", "F32", "[4,4]", 64, 1},
        {"model.layers.0.self_attn.q_proj.bias", "F32", "[4]", 16, include_qkv_bias},
        {"model.layers.0.self_attn.k_proj.bias", "F32", "[4]", 16, include_qkv_bias},
        {"model.layers.0.self_attn.v_proj.bias", "F32", "[4]", 16, include_qkv_bias},
        {"model.layers.0.mlp.gate_proj.weight", "F32", "[8,4]", 128, 1},
        {"model.layers.0.mlp.up_proj.weight", "F32", "[8,4]", 128, 1},
        {"model.layers.0.mlp.down_proj.weight", "F32", "[4,8]", 128, 1},
        {"model.layers.0.self_attn.rotary_emb.inv_freq", "F32", "[1]", 4, include_extra},
    };

    for (size_t i = 0; i < HB_ARRAY_LEN(specs); i++) {
        if (!specs[i].enabled) {
            continue;
        }
        size_t start = (off + 7u) & ~7u;
        size_t end = start + specs[i].nbytes;
        pos +=
            (size_t)snprintf(json + pos, sizeof(json) - pos,
                             ",\"%s\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[%zu,%zu]}",
                             specs[i].name, specs[i].dtype, specs[i].shape, start, end);
        off = end;
    }
    pos += (size_t)snprintf(json + pos, sizeof(json) - pos, "}");

    /* Pad header with spaces so (8 + hlen) is divisible by 8 (ensuring 4/8B data alignment). */
    while (pos % 8u != 0u) {
        json[pos++] = ' ';
    }
    json[pos] = '\0';

    FILE *f = fopen(path, "wb");
    HBI_CHECK(f != NULL);
    uint64_t hlen = (uint64_t)pos;
    uint8_t lenbuf[8];
    for (int i = 0; i < 8; i++) {
        lenbuf[i] = (uint8_t)((hlen >> (8 * i)) & 0xFFu);
    }
    HBI_CHECK(fwrite(lenbuf, 1, 8, f) == 8);
    HBI_CHECK(fwrite(json, 1, pos, f) == pos);
    uint8_t *zeros = calloc(1, off + 8u);
    HBI_CHECK(zeros != NULL);
    HBI_CHECK(fwrite(zeros, 1, off, f) == off);
    free(zeros);
    fclose(f);
}

static void setup_ctx_from_file(const char *path, hbi_load_session **out_session,
                                const hbi_model_adapter **out_adapter, hbi_model_context **out_ctx,
                                hbi_model_descriptor *out_desc) {
    hbi_format_handler_registry_clear();
    HBI_CHECK_EQ_INT(hbi_format_safetensors_register(), HBI_OK);
    hbi_adapter_registry_clear();
    HBI_CHECK_EQ_INT(hbi_adapter_llama_register(), HBI_OK);

    hbi_allocator *alloc = hbi_allocator_system();
    hbi_load_options opts = {.model_path = path, .format_hint = HBI_MODEL_FORMAT_UNKNOWN};
    hbi_load_session *session = NULL;
    HBI_CHECK_EQ_INT(hbi_model_load(&opts, alloc, &session), HBI_OK);

    const hbi_model_adapter *adapter = NULL;
    HBI_CHECK_EQ_INT(hbi_adapter_resolve(session, &adapter), HBI_OK);

    const hbi_model_metadata *md = hbi_load_session_metadata(session);
    HBI_CHECK_EQ_INT(adapter->validate_metadata(adapter, md), HBI_OK);
    HBI_CHECK_EQ_INT(adapter->build_descriptor(adapter, md, out_desc), HBI_OK);

    hbi_model_context *ctx = NULL;
    HBI_CHECK_EQ_INT(adapter->create_context(adapter, out_desc, alloc, &ctx), HBI_OK);

    *out_session = session;
    *out_adapter = adapter;
    *out_ctx = ctx;
}

static void test_bind_weights_errors_and_tied_embeddings(void) {
    const char *tmp_path = HB_TEST_TMP_DIR "/llama_bind_tmp.safetensors";
    hbi_load_session *session = NULL;
    const hbi_model_adapter *adapter = NULL;
    hbi_model_context *ctx = NULL;
    hbi_model_descriptor desc;
    char ebuf[512];

    /* 1. Tied embeddings + BF16 norm + extra unknown tensor -> succeeds cleanly. */
    write_synthetic_safetensors(tmp_path, "llama", "[4,4]", "BF16", NULL, 0, 0, 1, 1, 0);
    setup_ctx_from_file(tmp_path, &session, &adapter, &ctx, &desc);
    HBI_CHECK_EQ_INT(adapter->register_tensors(adapter, hbi_load_session_manifest(session), &desc),
                     HBI_OK);
    HBI_CHECK_EQ_INT(adapter->bind_weights(ctx, session), HBI_OK);
    const hbi_tensor *t_emb = hbi_adapter_llama_get_weight(ctx, "model.embed_tokens.weight");
    const hbi_tensor *t_head = hbi_adapter_llama_get_weight(ctx, "lm_head.weight");
    HBI_CHECK(t_emb != NULL && t_head != NULL);
    HBI_CHECK(hbi_tensor_cdata(t_head) == hbi_tensor_cdata(t_emb));
    HBI_CHECK(ctx->stats.bound_borrowed_bytes > 0);
    HBI_CHECK(ctx->stats.bound_owned_bytes == 4u * sizeof(float));
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);

    /* 2. Shape mismatch (q_proj [2,4] instead of [4,4]) -> HBI_ERR_CORRUPT with both shapes. */
    write_synthetic_safetensors(tmp_path, "llama", "[2,4]", "BF16", NULL, 0, 1, 1, 0, 0);
    setup_ctx_from_file(tmp_path, &session, &adapter, &ctx, &desc);
    HBI_CHECK_EQ_INT(adapter->bind_weights(ctx, session), HBI_ERR_CORRUPT);
    hbi_error_format(ebuf, sizeof(ebuf));
    HBI_CHECK(strstr(ebuf, "[4,4]") != NULL);
    HBI_CHECK(strstr(ebuf, "[2,4]") != NULL);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);

    /* 3. Missing required tensor (v_proj absent) -> HBI_ERR_NOT_FOUND naming it. */
    write_synthetic_safetensors(tmp_path, "llama", "[4,4]", "BF16", NULL, 0, 1, 0, 0, 0);
    setup_ctx_from_file(tmp_path, &session, &adapter, &ctx, &desc);
    HBI_CHECK_EQ_INT(adapter->bind_weights(ctx, session), HBI_ERR_NOT_FOUND);
    hbi_error_format(ebuf, sizeof(ebuf));
    HBI_CHECK(strstr(ebuf, "v_proj.weight") != NULL);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);

    /* 4. Missing lm_head when tie_word_embeddings=false -> HBI_ERR_NOT_FOUND. */
    write_synthetic_safetensors(tmp_path, "llama", "[4,4]", "F32", NULL, 0, 0, 1, 0, 0);
    setup_ctx_from_file(tmp_path, &session, &adapter, &ctx, &desc);
    desc.tie_word_embeddings = false;
    adapter->destroy_context(adapter, ctx);
    HBI_CHECK_EQ_INT(adapter->create_context(adapter, &desc, hbi_allocator_system(), &ctx), HBI_OK);
    HBI_CHECK_EQ_INT(adapter->bind_weights(ctx, session), HBI_ERR_NOT_FOUND);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);

    /* 5. Unsupported dtype (I8) -> HBI_ERR_UNSUPPORTED without leaking owned BF16 norm. */
    write_synthetic_safetensors(tmp_path, "llama", "[4,4]", "BF16", NULL, 0, 1, 1, 0, 1);
    setup_ctx_from_file(tmp_path, &session, &adapter, &ctx, &desc);
    HBI_CHECK_EQ_INT(adapter->bind_weights(ctx, session), HBI_ERR_UNSUPPORTED);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);

    /* 6. attention_bias config vs tensor presence mismatch -> HBI_ERR_CORRUPT. */
    write_synthetic_safetensors(tmp_path, "qwen2", "[4,4]", "F32", "true", 0, 1, 1, 0, 0);
    setup_ctx_from_file(tmp_path, &session, &adapter, &ctx, &desc);
    HBI_CHECK_EQ_INT(adapter->bind_weights(ctx, session), HBI_ERR_CORRUPT);
    hbi_error_format(ebuf, sizeof(ebuf));
    HBI_CHECK(strstr(ebuf, "attention_bias") != NULL);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);

    write_synthetic_safetensors(tmp_path, "qwen2", "[4,4]", "F32", "false", 1, 1, 1, 0, 0);
    setup_ctx_from_file(tmp_path, &session, &adapter, &ctx, &desc);
    HBI_CHECK_EQ_INT(adapter->bind_weights(ctx, session), HBI_ERR_CORRUPT);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);

    remove(tmp_path);
    hbi_adapter_registry_clear();
    hbi_format_handler_registry_clear();
}

static void test_qwen_flags_and_geometry(void) {
    hbi_load_session *session = NULL;
    const hbi_model_adapter *adapter = NULL;
    hbi_model_context *ctx = NULL;
    hbi_llama_feature_flags flags;

    init_and_bind_dir("tests/fixtures/tiny_llama", &session, &adapter, &ctx);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_get_flags(ctx, &flags), HBI_OK);
    HBI_CHECK(!flags.has_qkv_bias);
    HBI_CHECK(!flags.has_qk_norm);
    HBI_CHECK(!flags.tied_embeddings);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);

    init_and_bind_dir("tests/fixtures/tiny_qwen2", &session, &adapter, &ctx);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_get_flags(ctx, &flags), HBI_OK);
    HBI_CHECK(flags.has_qkv_bias);
    HBI_CHECK(!flags.has_qk_norm);
    HBI_CHECK(flags.tied_embeddings);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);

    init_and_bind_dir("tests/fixtures/tiny_qwen3", &session, &adapter, &ctx);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_get_flags(ctx, &flags), HBI_OK);
    HBI_CHECK(!flags.has_qkv_bias);
    HBI_CHECK(flags.has_qk_norm);
    HBI_CHECK(!flags.tied_embeddings);
    HBI_CHECK_EQ_INT(ctx->descriptor.head_dim, 32);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);

    hbi_adapter_registry_clear();
    hbi_format_handler_registry_clear();
}

static void test_per_layer_kv_isolation_and_bounds(void) {
    hbi_load_session *session = NULL;
    const hbi_model_adapter *adapter = NULL;
    hbi_model_context *ctx = NULL;
    init_and_bind_dir("tests/fixtures/tiny_llama", &session, &adapter, &ctx);

    const hbi_model_descriptor *desc = &ctx->descriptor;
    uint32_t H = desc->hidden_size;
    uint32_t KH = desc->num_kv_heads;
    uint32_t HD = desc->head_dim;
    uint32_t kv_dim = KH * HD;

    float *logits = calloc(desc->vocab_size, sizeof(float));
    HBI_CHECK(logits != NULL);

    /* Bounds check: start_pos + n_tokens > max_seq must fail without reading OOB. */
    uint32_t tok0 = 1;
    HBI_CHECK_EQ_INT(adapter->forward(ctx, &tok0, 1, desc->max_seq_length, logits),
                     HBI_ERR_INVALID_ARG);
    HBI_CHECK_EQ_INT(adapter->forward(ctx, &tok0, 2, desc->max_seq_length - 1u, logits),
                     HBI_ERR_INVALID_ARG);

    /* Forward token 1 at pos 0 across all 2 layers. */
    HBI_CHECK_EQ_INT(adapter->forward(ctx, &tok0, 1, 0, logits), HBI_OK);

    const float *l0_k = hbi_adapter_llama_layer_kv_k(ctx, 0);
    const float *l0_v = hbi_adapter_llama_layer_kv_v(ctx, 0);
    const float *l1_k = hbi_adapter_llama_layer_kv_k(ctx, 1);
    const float *l1_v = hbi_adapter_llama_layer_kv_v(ctx, 1);
    HBI_CHECK(l0_k != NULL && l0_v != NULL && l1_k != NULL && l1_v != NULL);
    HBI_CHECK(l0_k != l1_k);
    HBI_CHECK(l0_v != l1_v);

    /* Compute expected layer-0 V[pos=0] independently from input_norm(embed[tok0]) @ v_proj.
     * Since V has no RoPE, this proves layer 1's write did not overwrite layer 0's KV cache. */
    const float *emb = (const float *)hbi_tensor_cdata(
        hbi_adapter_llama_get_weight(ctx, "model.embed_tokens.weight"));
    const float *in_norm0 = (const float *)hbi_tensor_cdata(
        hbi_adapter_llama_get_weight(ctx, "model.layers.0.input_layernorm.weight"));
    const float *v_proj0 = (const float *)hbi_tensor_cdata(
        hbi_adapter_llama_get_weight(ctx, "model.layers.0.self_attn.v_proj.weight"));

    const float *x = emb + (size_t)tok0 * H;
    double ss = 0.0;
    for (uint32_t i = 0; i < H; i++) {
        ss += (double)x[i] * (double)x[i];
    }
    float inv_rms = 1.0f / (float)sqrt(ss / (double)H + (double)desc->rms_norm_eps);
    float norm_x[64];
    for (uint32_t i = 0; i < H; i++) {
        norm_x[i] = x[i] * inv_rms * in_norm0[i];
    }
    int k_differs = 0;
    for (uint32_t m = 0; m < kv_dim; m++) {
        float acc = 0.0f;
        const float *row = v_proj0 + (size_t)m * H;
        for (uint32_t i = 0; i < H; i++) {
            acc += norm_x[i] * row[i];
        }
        HBI_CHECK(fabsf(l0_v[m] - acc) < 1e-6f);
        if (fabsf(l0_k[m] - l1_k[m]) > 1e-6f) {
            k_differs = 1;
        }
    }
    HBI_CHECK(k_differs != 0);

    free(logits);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);
    hbi_adapter_registry_clear();
    hbi_format_handler_registry_clear();
}

static void check_fixture_thread_determinism(const char *fixture_dir) {
    hbi_load_session *session = NULL;
    const hbi_model_adapter *adapter = NULL;
    hbi_model_context *ctx = NULL;
    init_and_bind_dir(fixture_dir, &session, &adapter, &ctx);

    uint32_t V = ctx->descriptor.vocab_size;
    const uint32_t prompt_toks[] = {1, 2, 3, 4};
    const uint32_t decode_tok = 5;

    float *ref_prefill = (float *)calloc(V, sizeof(float));
    float *ref_decode = (float *)calloc(V, sizeof(float));
    float *cur_prefill = (float *)calloc(V, sizeof(float));
    float *cur_decode = (float *)calloc(V, sizeof(float));
    HBI_CHECK(ref_prefill && ref_decode && cur_prefill && cur_decode);

    HBI_CHECK_EQ_INT(adapter->set_threads(ctx, 1), HBI_OK);
    HBI_CHECK_EQ_INT(adapter->forward(ctx, prompt_toks, 4u, 0u, ref_prefill), HBI_OK);
    HBI_CHECK_EQ_INT(adapter->forward(ctx, &decode_tok, 1u, 4u, ref_decode), HBI_OK);

    const int thread_counts[] = {2, 4, 8};
    for (size_t i = 0; i < HB_ARRAY_LEN(thread_counts); i++) {
        HBI_CHECK_EQ_INT(adapter->reset(ctx), HBI_OK);
        HBI_CHECK_EQ_INT(adapter->set_threads(ctx, thread_counts[i]), HBI_OK);
        HBI_CHECK_EQ_INT(adapter->forward(ctx, prompt_toks, 4u, 0u, cur_prefill), HBI_OK);
        HBI_CHECK_EQ_INT(adapter->forward(ctx, &decode_tok, 1u, 4u, cur_decode), HBI_OK);
        HBI_CHECK(memcmp(ref_prefill, cur_prefill, (size_t)V * sizeof(float)) == 0);
        HBI_CHECK(memcmp(ref_decode, cur_decode, (size_t)V * sizeof(float)) == 0);
    }

    free(ref_prefill);
    free(ref_decode);
    free(cur_prefill);
    free(cur_decode);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);
    hbi_adapter_registry_clear();
    hbi_format_handler_registry_clear();
}

static void test_thread_determinism_tiny_fixtures(void) {
    check_fixture_thread_determinism("tests/fixtures/tiny_llama");
    check_fixture_thread_determinism("tests/fixtures/tiny_llama_bf16");
    check_fixture_thread_determinism("tests/fixtures/tiny_llama_f16");
    check_fixture_thread_determinism("tests/fixtures/tiny_qwen2");
    check_fixture_thread_determinism("tests/fixtures/tiny_qwen3");
}

static uint32_t argmax_vec(const float *v, uint32_t n) {
    uint32_t best = 0u;
    float best_val = v[0];
    for (uint32_t i = 1u; i < n; i++) {
        if (v[i] > best_val) {
            best_val = v[i];
            best = i;
        }
    }
    return best;
}

static void check_batched_vs_sequential(const char *fixture_dir) {
    hbi_load_session *session = NULL;
    const hbi_model_adapter *adapter = NULL;
    hbi_model_context *ctx = NULL;
    init_and_bind_dir(fixture_dir, &session, &adapter, &ctx);

    uint32_t V = ctx->descriptor.vocab_size;
    const uint32_t prompt_toks[11] = {1u, 7u, 13u, 4u, 9u, 22u, 3u, 15u, 8u, 11u, 5u};
    float *seq_logits = (float *)calloc(V, sizeof(float));
    float *bat_logits = (float *)calloc(V, sizeof(float));
    float *chk_logits = (float *)calloc(V, sizeof(float));
    HBI_CHECK(seq_logits && bat_logits && chk_logits);

    HBI_CHECK_EQ_INT(adapter->set_threads(ctx, 4), HBI_OK);

    /* 1. Sequential 1-token-at-a-time prefill + 8 greedy decode steps. */
    HBI_CHECK_EQ_INT(adapter->reset(ctx), HBI_OK);
    for (uint32_t i = 0u; i < 11u; i++) {
        HBI_CHECK_EQ_INT(adapter->forward(ctx, &prompt_toks[i], 1u, i, seq_logits), HBI_OK);
    }
    uint32_t seq_gen[8];
    uint32_t pos = 11u;
    float *tmp_logits = (float *)calloc(V, sizeof(float));
    HBI_CHECK(tmp_logits != NULL);
    memcpy(tmp_logits, seq_logits, (size_t)V * sizeof(float));
    for (uint32_t g = 0u; g < 8u; g++) {
        seq_gen[g] = argmax_vec(tmp_logits, V);
        HBI_CHECK_EQ_INT(adapter->forward(ctx, &seq_gen[g], 1u, pos++, tmp_logits), HBI_OK);
    }

    /* 2. Batched prefill (n_batch = default) + 8 greedy decode steps. */
    HBI_CHECK_EQ_INT(adapter->reset(ctx), HBI_OK);
    HBI_CHECK_EQ_INT(adapter->forward(ctx, prompt_toks, 11u, 0u, bat_logits), HBI_OK);
    for (uint32_t v = 0u; v < V; v++) {
        float denom = fmaxf(1.0f, fabsf(seq_logits[v]));
        float rel_err = fabsf(bat_logits[v] - seq_logits[v]) / denom;
        HBI_CHECK(rel_err <= 1e-4f);
    }
    pos = 11u;
    memcpy(tmp_logits, bat_logits, (size_t)V * sizeof(float));
    for (uint32_t g = 0u; g < 8u; g++) {
        uint32_t tok = argmax_vec(tmp_logits, V);
        HBI_CHECK_EQ_INT(tok, seq_gen[g]);
        HBI_CHECK_EQ_INT(adapter->forward(ctx, &tok, 1u, pos++, tmp_logits), HBI_OK);
    }

    /* 3. Chunked prefill across n_batch boundary (n_batch = 3 on 11 tokens: 3+3+3+2). */
    HBI_CHECK_EQ_INT(adapter->reset(ctx), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_set_batch_size(ctx, 3u), HBI_OK);
    HBI_CHECK_EQ_INT(adapter->forward(ctx, prompt_toks, 11u, 0u, chk_logits), HBI_OK);
    for (uint32_t v = 0u; v < V; v++) {
        float denom = fmaxf(1.0f, fabsf(bat_logits[v]));
        float rel_err = fabsf(chk_logits[v] - bat_logits[v]) / denom;
        HBI_CHECK(rel_err <= 1e-4f);
    }
    pos = 11u;
    memcpy(tmp_logits, chk_logits, (size_t)V * sizeof(float));
    for (uint32_t g = 0u; g < 8u; g++) {
        uint32_t tok = argmax_vec(tmp_logits, V);
        HBI_CHECK_EQ_INT(tok, seq_gen[g]);
        HBI_CHECK_EQ_INT(adapter->forward(ctx, &tok, 1u, pos++, tmp_logits), HBI_OK);
    }

    free(tmp_logits);
    free(seq_logits);
    free(bat_logits);
    free(chk_logits);
    adapter->destroy_context(adapter, ctx);
    hbi_model_load_session_destroy(session);
    hbi_adapter_registry_clear();
    hbi_format_handler_registry_clear();
}

static void test_batched_prefill_and_chunking(void) {
    check_batched_vs_sequential("tests/fixtures/tiny_llama");
    check_batched_vs_sequential("tests/fixtures/tiny_llama_bf16");
    check_batched_vs_sequential("tests/fixtures/tiny_llama_f16");
    check_batched_vs_sequential("tests/fixtures/tiny_qwen2");
    check_batched_vs_sequential("tests/fixtures/tiny_qwen3");

    /* Also exercise > 256 tokens (default n_batch=256) on a synthetic 320-ctx model. */
    hbi_adapter_registry_clear();
    HBI_CHECK_EQ_INT(hbi_adapter_llama_register(), HBI_OK);
    const hbi_model_adapter *adapter = hbi_adapter_llama_get();

    hbi_model_metadata *md = NULL;
    HBI_CHECK_EQ_INT(hbi_model_metadata_create(hbi_allocator_system(), &md), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "architecture", "llama"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "hidden_size", "16"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "intermediate_size", "32"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "num_attention_heads", "2"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "num_key_value_heads", "2"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "num_hidden_layers", "1"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "vocab_size", "32"), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "max_position_embeddings", "320"), HBI_OK);

    hbi_model_descriptor desc;
    HBI_CHECK_EQ_INT(adapter->build_descriptor(adapter, md, &desc), HBI_OK);
    hbi_model_metadata_destroy(md);

    hbi_allocator *alloc = hbi_allocator_system();
    hbi_model_context *ctx = NULL;
    HBI_CHECK_EQ_INT(adapter->create_context(adapter, &desc, alloc, &ctx), HBI_OK);
    HBI_CHECK_EQ_INT(adapter->set_threads(ctx, 2), HBI_OK);

    uint32_t H = 16u, IS = 32u, V = 32u;
    hbi_shape s_emb = {.rank = 2, .dims = {V, H}};
    hbi_shape s_norm = {.rank = 1, .dims = {H}};
    hbi_shape s_hh = {.rank = 2, .dims = {H, H}};
    hbi_shape s_ih = {.rank = 2, .dims = {IS, H}};
    hbi_shape s_hi = {.rank = 2, .dims = {H, IS}};

    float *w_emb = allocate_weight(alloc, V * H);
    float *w_norm = allocate_weight(alloc, H);
    float *w_head = allocate_weight(alloc, V * H);
    float *w_in = allocate_weight(alloc, H);
    float *w_post = allocate_weight(alloc, H);
    float *w_q = allocate_weight(alloc, H * H);
    float *w_k = allocate_weight(alloc, H * H);
    float *w_v = allocate_weight(alloc, H * H);
    float *w_o = allocate_weight(alloc, H * H);
    float *w_g = allocate_weight(alloc, IS * H);
    float *w_u = allocate_weight(alloc, IS * H);
    float *w_d = allocate_weight(alloc, H * IS);

    HBI_CHECK_EQ_INT(
        hbi_adapter_llama_bind_weight_raw(ctx, "model.embed_tokens.weight", w_emb, &s_emb), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, "model.norm.weight", w_norm, &s_norm),
                     HBI_OK);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, "lm_head.weight", w_head, &s_emb),
                     HBI_OK);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(ctx, "model.layers.0.input_layernorm.weight",
                                                       w_in, &s_norm),
                     HBI_OK);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(
                         ctx, "model.layers.0.post_attention_layernorm.weight", w_post, &s_norm),
                     HBI_OK);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(
                         ctx, "model.layers.0.self_attn.q_proj.weight", w_q, &s_hh),
                     HBI_OK);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(
                         ctx, "model.layers.0.self_attn.k_proj.weight", w_k, &s_hh),
                     HBI_OK);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(
                         ctx, "model.layers.0.self_attn.v_proj.weight", w_v, &s_hh),
                     HBI_OK);
    HBI_CHECK_EQ_INT(hbi_adapter_llama_bind_weight_raw(
                         ctx, "model.layers.0.self_attn.o_proj.weight", w_o, &s_hh),
                     HBI_OK);
    HBI_CHECK_EQ_INT(
        hbi_adapter_llama_bind_weight_raw(ctx, "model.layers.0.mlp.gate_proj.weight", w_g, &s_ih),
        HBI_OK);
    HBI_CHECK_EQ_INT(
        hbi_adapter_llama_bind_weight_raw(ctx, "model.layers.0.mlp.up_proj.weight", w_u, &s_ih),
        HBI_OK);
    HBI_CHECK_EQ_INT(
        hbi_adapter_llama_bind_weight_raw(ctx, "model.layers.0.mlp.down_proj.weight", w_d, &s_hi),
        HBI_OK);

    uint32_t long_toks[280];
    for (uint32_t i = 0u; i < 280u; i++) {
        long_toks[i] = (i * 5u + 1u) % V;
    }
    float logits_seq[32] = {0};
    float logits_chunk[32] = {0};
    for (uint32_t i = 0u; i < 280u; i++) {
        HBI_CHECK_EQ_INT(adapter->forward(ctx, &long_toks[i], 1u, i, logits_seq), HBI_OK);
    }
    HBI_CHECK_EQ_INT(adapter->reset(ctx), HBI_OK);
    HBI_CHECK_EQ_INT(adapter->forward(ctx, long_toks, 280u, 0u, logits_chunk), HBI_OK);
    for (uint32_t v = 0u; v < V; v++) {
        float denom = fmaxf(1.0f, fabsf(logits_seq[v]));
        HBI_CHECK(fabsf(logits_chunk[v] - logits_seq[v]) / denom <= 1e-4f);
    }

    hbi_free(alloc, w_emb);
    hbi_free(alloc, w_norm);
    hbi_free(alloc, w_head);
    hbi_free(alloc, w_in);
    hbi_free(alloc, w_post);
    hbi_free(alloc, w_q);
    hbi_free(alloc, w_k);
    hbi_free(alloc, w_v);
    hbi_free(alloc, w_o);
    hbi_free(alloc, w_g);
    hbi_free(alloc, w_u);
    hbi_free(alloc, w_d);
    adapter->destroy_context(adapter, ctx);
    hbi_adapter_registry_clear();
}

int main(void) {
    HBI_TEST_BEGIN("adapter_llama");
    HBI_CHECK_EQ_INT(hb_backend_cpu_register(), HBI_OK);
    HBI_RUN(test_llama_aliases_and_descriptor);
    HBI_RUN(test_llama_forward_reference);
    HBI_RUN(test_bind_weights_tiny_llama_f32);
    HBI_RUN(test_bind_weights_tiny_llama_bf16);
    HBI_RUN(test_bind_weights_tiny_llama_f16);
    HBI_RUN(test_bind_weights_errors_and_tied_embeddings);
    HBI_RUN(test_per_layer_kv_isolation_and_bounds);
    HBI_RUN(test_qwen_flags_and_geometry);
    HBI_RUN(test_thread_determinism_tiny_fixtures);
    HBI_RUN(test_batched_prefill_and_chunking);
    return HBI_TEST_END();
}
