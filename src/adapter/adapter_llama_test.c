/* adapter_llama_test.c — Unit tests for the dense Llama/Mistral/Qwen adapter. */
#include "adapter/adapter_internal.h"
#include "adapter/adapter_llama.h"
#include "cpu/backend_cpu.h"
#include "hbi_test.h"
#include "memory/memory.h"
#include "model/model.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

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
        HBI_CHECK_EQ_INT(
            hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 0], &s_norm), HBI_OK);

        w_layers[i * 9 + 1] = allocate_weight(alloc, H);
        snprintf(name, sizeof(name), "model.layers.%u.post_attention_layernorm.weight", i);
        HBI_CHECK_EQ_INT(
            hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 1], &s_norm), HBI_OK);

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
        HBI_CHECK_EQ_INT(
            hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 6], &s_gate), HBI_OK);

        w_layers[i * 9 + 7] = allocate_weight(alloc, IS * H);
        snprintf(name, sizeof(name), "model.layers.%u.mlp.up_proj.weight", i);
        HBI_CHECK_EQ_INT(
            hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 7], &s_gate), HBI_OK);

        w_layers[i * 9 + 8] = allocate_weight(alloc, H * IS);
        snprintf(name, sizeof(name), "model.layers.%u.mlp.down_proj.weight", i);
        HBI_CHECK_EQ_INT(
            hbi_adapter_llama_bind_weight_raw(ctx, name, w_layers[i * 9 + 8], &s_down), HBI_OK);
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

int main(void) {
    HBI_TEST_BEGIN("adapter_llama");
    HBI_CHECK_EQ_INT(hb_backend_cpu_register(), HBI_OK);
    HBI_RUN(test_llama_aliases_and_descriptor);
    HBI_RUN(test_llama_forward_reference);
    return HBI_TEST_END();
}
