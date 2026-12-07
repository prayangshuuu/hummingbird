#include "adapter/adapter.h"
#include "adapter/adapter_llama.h"
#include "backend/backend.h"
#include "executor/executor_internal.h"
#include "graph/graph.h"
#include "hbi_test.h"
#include "kernel/kernel.h"
#include "kv/kv_internal.h"
#include "memory/memory.h"
#include "model/model.h"
#include "runtime/generate.h"
#include "runtime/pipeline.h"
#include "runtime/runtime.h"
#include "runtime/runtime_internal.h"
#include "runtime/sampler.h"
#include "runtime/session.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

hbi_status hbi_format_safetensors_register(void);

static void test_session_create_invalid_args(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, NULL, &session),
                     HBI_ERR_INVALID_ARG);
    HBI_CHECK(session == NULL);

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, alloc, NULL),
                     HBI_ERR_INVALID_ARG);
}

static void test_session_create_destroy_empty(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, alloc, &session), HBI_OK);
    HBI_CHECK(session != NULL);
    HBI_CHECK(session->kv_manager != NULL);

    hbi_runtime_session_destroy(session);
    hbi_runtime_session_destroy(NULL);
}

static void test_generate_without_model_returns_state_err(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, alloc, &session), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_runtime_generate(session, "hello", NULL, NULL), HBI_ERR_STATE);
    HBI_CHECK_EQ_INT(hbi_runtime_generate(NULL, "hello", NULL, NULL), HBI_ERR_INVALID_ARG);

    hbi_runtime_session_destroy(session);
}

static void test_cancel_and_reset(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, alloc, &session), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_session_cancel(NULL), HBI_ERR_INVALID_ARG);
    HBI_CHECK_EQ_INT(hbi_session_reset(NULL), HBI_ERR_INVALID_ARG);

    HBI_CHECK(!atomic_load(&session->cancel_flag));
    HBI_CHECK_EQ_INT(hbi_session_cancel(session), HBI_OK);
    HBI_CHECK(atomic_load(&session->cancel_flag));
    HBI_CHECK_EQ_INT(hbi_runtime_generate(session, "hello", NULL, NULL), HBI_ERR_STATE);

    HBI_CHECK_EQ_INT(hbi_session_reset(session), HBI_OK);
    HBI_CHECK(!atomic_load(&session->cancel_flag));

    hbi_runtime_session_destroy(session);
}

static void test_config_defaults(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;

    hbi_runtime_config cfg = {
        .max_new_tokens = 0,
        .greedy = true,
        .eos_token_id = 2,
        .sampler = HBI_SAMPLER_TOP_P,
    };

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, &cfg, alloc, &session), HBI_OK);
    HBI_CHECK_EQ_INT(session->config.max_new_tokens, 128);
    HBI_CHECK_EQ_INT(session->config.sampler, HBI_SAMPLER_GREEDY);
    HBI_CHECK_EQ_INT(session->config.eos_token_id, 2);
    hbi_runtime_session_destroy(session);

    /* Non-NULL config with explicit max_new_tokens and greedy=false keeps sampler. */
    session = NULL;
    hbi_runtime_config custom = {
        .max_new_tokens = 32,
        .greedy = false,
        .eos_token_id = 9,
        .sampler = HBI_SAMPLER_TOP_K,
    };
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, &custom, alloc, &session),
                     HBI_OK);
    HBI_CHECK_EQ_INT(session->config.max_new_tokens, 32);
    HBI_CHECK_EQ_INT(session->config.sampler, HBI_SAMPLER_TOP_K);
    hbi_runtime_session_destroy(session);
}

static hbi_status stub_adapter_build_graph(const hbi_model_adapter *self, hbi_graph_builder *b,
                                           const hbi_model_descriptor *desc) {
    (void)self;
    (void)desc;
    hbi_shape s;
    hbi_status st = hbi_shape_init(&s, (int64_t[]){1, 4}, 2);
    if (st != HBI_OK) {
        return st;
    }
    uint32_t in_id = 0, out_id = 0;
    st = hbi_graph_add_input(b, "in", &s, HBI_DTYPE_FP16, &in_id);
    if (st != HBI_OK) {
        return st;
    }
    hbi_kernel_params params = {0};
    return hbi_graph_add_node(b, "copy", HBI_KERNEL_OP_COPY, &params, &in_id, 1, &out_id, 1);
}

static const hbi_model_adapter g_stub_adapter = {
    .name = "runtime_test_stub",
    .build_graph = stub_adapter_build_graph,
};

static void test_session_destroy_with_single_matmul_no_leak(void) {
    hbi_format_handler_registry_clear();
    HBI_CHECK_EQ_INT(hbi_format_safetensors_register(), HBI_OK);

    hbi_allocator *alloc = hbi_allocator_system();
    hbi_load_options opts = {
        .model_path = "tests/fixtures/single_matmul/model.safetensors",
        .format_hint = HBI_MODEL_FORMAT_SAFETENSORS,
        .flags = 0,
    };
    hbi_load_session *model = NULL;
    HBI_CHECK_EQ_INT(hbi_model_load(&opts, alloc, &model), HBI_OK);
    HBI_CHECK(model != NULL);

    hbi_runtime_session *session = NULL;
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(model, NULL, NULL, NULL, alloc, &session), HBI_OK);
    HBI_CHECK(session != NULL);
    HBI_CHECK(session->stream_engine != NULL);

    hbi_runtime_session_destroy(session);
    hbi_model_load_session_destroy(model);
}

static void test_pipeline_reset_frees_planner_no_leak(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, alloc, &session), HBI_OK);
    session->adapter = &g_stub_adapter;

    for (int i = 0; i < 3; ++i) {
        HBI_CHECK_EQ_INT(hbi_runtime_pipeline_build(session), HBI_OK);
        HBI_CHECK(session->planner != NULL);
        hbi_session_pipeline_reset(session);
        HBI_CHECK(session->planner == NULL);
        HBI_CHECK(session->plan_memory == NULL);
    }

    hbi_runtime_session_destroy(session);
}

typedef struct tok_collector {
    uint32_t ids[64];
    uint32_t count;
    hbi_runtime_session *cancel_after_session;
    uint32_t cancel_at_count;
} tok_collector;

static void collect_text_cb(const char *text, void *ud) {
    tok_collector *c = (tok_collector *)ud;
    if (!c || !text || c->count >= 64) {
        return;
    }
    unsigned int val = 0;
    if (sscanf(text, "<%u>", &val) == 1) {
        c->ids[c->count++] = (uint32_t)val;
    }
    if (c->cancel_after_session && c->count >= c->cancel_at_count) {
        hbi_session_cancel(c->cancel_after_session);
    }
}

static void collect_token_cb(uint32_t tok_id, const char *text, void *ud) {
    (void)text;
    tok_collector *c = (tok_collector *)ud;
    if (!c || c->count >= 64) {
        return;
    }
    c->ids[c->count++] = tok_id;
    if (c->cancel_after_session && c->count >= c->cancel_at_count) {
        hbi_session_cancel(c->cancel_after_session);
    }
}

static void test_sampler_and_unsupported_adapter(void) {
    /* hbi_sampler_greedy fails with HBI_ERR_UNSUPPORTED on non-FP32 logits. */
    hbi_tensor fp16_logits = {0};
    uint16_t raw[4] = {0};
    hbi_shape s14;
    HBI_CHECK_EQ_INT(hbi_shape_init(&s14, (int64_t[]){1, 4}, 2), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_tensor_wrap(&fp16_logits, HBI_DTYPE_FP16, &s14, raw, sizeof(raw)),
                     HBI_OK);
    uint32_t out_tok = 0;
    HBI_CHECK_EQ_INT(hbi_sampler_greedy(&fp16_logits, &out_tok), HBI_ERR_UNSUPPORTED);

    /* Session whose adapter lacks direct forward() rejects hbi_runtime_generate. */
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, alloc, &session), HBI_OK);
    session->model = (const hbi_load_session *)0x1;
    session->adapter = &g_stub_adapter;
    session->model_ctx = (hbi_model_context *)0x1;

    HBI_CHECK_EQ_INT(hbi_runtime_generate(session, "hi", NULL, NULL), HBI_ERR_UNSUPPORTED);

    session->model = NULL;
    session->adapter = NULL;
    session->model_ctx = NULL;
    hbi_runtime_session_destroy(session);
}

static void test_runtime_generate_controls_tiny_llama(void) {
    hbi_format_handler_registry_clear();
    HBI_CHECK_EQ_INT(hbi_format_safetensors_register(), HBI_OK);
    hbi_adapter_registry_clear();
    HBI_CHECK_EQ_INT(hbi_adapter_llama_register(), HBI_OK);

    hbi_allocator *alloc = hbi_allocator_system();
    hbi_load_options opts = {.model_path = "tests/fixtures/tiny_llama",
                           .format_hint = HBI_MODEL_FORMAT_UNKNOWN};
    hbi_load_session *model = NULL;
    HBI_CHECK_EQ_INT(hbi_model_load(&opts, alloc, &model), HBI_OK);

    const hbi_model_adapter *adapter = NULL;
    HBI_CHECK_EQ_INT(hbi_adapter_resolve(model, &adapter), HBI_OK);

    /* 1. Default EOS resolved from config.json + empty prompt rejection + text <id> generation. */
    hbi_runtime_config cfg = {
        .max_new_tokens = 6,
        .greedy = true,
    };
    hbi_runtime_session *s = NULL;
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(model, adapter, NULL, &cfg, alloc, &s), HBI_OK);
    HBI_CHECK_EQ_INT(s->eos_count, 1);
    HBI_CHECK_EQ_INT(s->eos_list[0], 2);

    HBI_CHECK_EQ_INT(hbi_runtime_generate(s, "", NULL, NULL), HBI_ERR_INVALID_ARG);
    HBI_CHECK_EQ_INT(hbi_runtime_generate(s, NULL, NULL, NULL), HBI_ERR_INVALID_ARG);

    /* Run 6 greedy steps for prompt token [1] via "\x01" text path and check stats. */
    tok_collector col_text;
    memset(&col_text, 0, sizeof(col_text));
    HBI_CHECK_EQ_INT(hbi_runtime_generate(s, "\x01", collect_text_cb, &col_text), HBI_OK);
    HBI_CHECK_EQ_INT(col_text.count, 6);
    hbi_runtime_stats stats;
    HBI_CHECK_EQ_INT(hbi_runtime_session_stats(s, &stats), HBI_OK);
    HBI_CHECK_EQ_INT(stats.prefill_tokens, 1);
    HBI_CHECK_EQ_INT(stats.generated_tokens, 6);
    HBI_CHECK_EQ_INT(stats.stop_reason, HBI_STOP_LENGTH);

    /* 2. Cancel from inside callback stops cleanly at count == 3. */
    tok_collector col_cancel;
    memset(&col_cancel, 0, sizeof(col_cancel));
    col_cancel.cancel_after_session = s;
    col_cancel.cancel_at_count = 3;
    uint32_t tok1 = 1u;
    HBI_CHECK_EQ_INT(hbi_runtime_generate_tokens(s, &tok1, 1, collect_token_cb, &col_cancel),
                     HBI_OK);
    HBI_CHECK_EQ_INT(col_cancel.count, 3);
    HBI_CHECK_EQ_INT(col_cancel.ids[0], col_text.ids[0]);
    HBI_CHECK_EQ_INT(col_cancel.ids[2], col_text.ids[2]);
    HBI_CHECK_EQ_INT(hbi_runtime_session_stats(s, &stats), HBI_OK);
    HBI_CHECK_EQ_INT(stats.stop_reason, HBI_STOP_CANCELLED);
    HBI_CHECK_EQ_INT(hbi_session_reset(s), HBI_OK);
    hbi_runtime_session_destroy(s);

    /* 3. EOS set stops early when generated token hits col_text.ids[2]. */
    uint32_t eos_arr[2] = {999u, col_text.ids[2]};
    hbi_runtime_config eos_cfg = {
        .max_new_tokens = 10,
        .greedy = true,
        .eos_ids = eos_arr,
        .n_eos = 2,
    };
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(model, adapter, NULL, &eos_cfg, alloc, &s),
                     HBI_OK);
    tok_collector col_eos;
    memset(&col_eos, 0, sizeof(col_eos));
    HBI_CHECK_EQ_INT(hbi_runtime_generate_tokens(s, &tok1, 1, collect_token_cb, &col_eos), HBI_OK);
    HBI_CHECK_EQ_INT(col_eos.count, 2);
    HBI_CHECK_EQ_INT(col_eos.ids[0], col_text.ids[0]);
    HBI_CHECK_EQ_INT(col_eos.ids[1], col_text.ids[1]);
    HBI_CHECK_EQ_INT(hbi_runtime_session_stats(s, &stats), HBI_OK);
    HBI_CHECK_EQ_INT(stats.stop_reason, HBI_STOP_EOS);
    hbi_runtime_session_destroy(s);

    /* 4. Continue mode: two keep_context calls == single call over concatenation. */
    uint32_t unused_eos = 9999u;
    hbi_runtime_config cont_cfg = {
        .max_new_tokens = 2,
        .greedy = true,
        .keep_context = true,
        .eos_ids = &unused_eos,
        .n_eos = 1,
    };
    hbi_runtime_session *sc = NULL;
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(model, adapter, NULL, &cont_cfg, alloc, &sc),
                     HBI_OK);

    uint32_t part1[] = {1, 42};
    tok_collector c_p1;
    memset(&c_p1, 0, sizeof(c_p1));
    HBI_CHECK_EQ_INT(hbi_runtime_generate_tokens(sc, part1, 2, collect_token_cb, &c_p1), HBI_OK);
    HBI_CHECK_EQ_INT(c_p1.count, 2);
    HBI_CHECK_EQ_INT(sc->n_past, 4);

    sc->config.max_new_tokens = 5;
    uint32_t part2[] = {7, 128, 19};
    tok_collector c_p2;
    memset(&c_p2, 0, sizeof(c_p2));
    HBI_CHECK_EQ_INT(hbi_runtime_generate_tokens(sc, part2, 3, collect_token_cb, &c_p2), HBI_OK);
    HBI_CHECK_EQ_INT(c_p2.count, 5);

    uint32_t concat[] = {1, 42, c_p1.ids[0], c_p1.ids[1], 7, 128, 19};
    hbi_runtime_config ref_cfg = {
        .max_new_tokens = 5,
        .greedy = true,
        .keep_context = false,
        .eos_ids = &unused_eos,
        .n_eos = 1,
    };
    hbi_runtime_session *sr = NULL;
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(model, adapter, NULL, &ref_cfg, alloc, &sr),
                     HBI_OK);
    tok_collector c_ref;
    memset(&c_ref, 0, sizeof(c_ref));
    HBI_CHECK_EQ_INT(hbi_runtime_generate_tokens(sr, concat, 7, collect_token_cb, &c_ref), HBI_OK);
    HBI_CHECK_EQ_INT(c_ref.count, 5);
    for (uint32_t i = 0; i < 5; i++) {
        HBI_CHECK_EQ_INT(c_p2.ids[i], c_ref.ids[i]);
    }
    hbi_runtime_session_destroy(sr);

    /* 5. Context-full stop: fill up to max_seq_length (128). */
    HBI_CHECK_EQ_INT(hbi_session_reset(sc), HBI_OK);
    uint32_t big_prompt[125];
    for (uint32_t i = 0; i < 125; i++) {
        big_prompt[i] = (i % 10u) + 1u;
    }
    sc->config.max_new_tokens = 10;
    tok_collector c_full;
    memset(&c_full, 0, sizeof(c_full));
    HBI_CHECK_EQ_INT(hbi_runtime_generate_tokens(sc, big_prompt, 125, collect_token_cb, &c_full),
                     HBI_OK);
    HBI_CHECK_EQ_INT(c_full.count, 4); /* prefill 125, emits at n_past=125,126,127,128 -> stop */
    HBI_CHECK_EQ_INT(hbi_runtime_session_stats(sc, &stats), HBI_OK);
    HBI_CHECK_EQ_INT(stats.stop_reason, HBI_STOP_CONTEXT_FULL);
    HBI_CHECK_EQ_INT(sc->n_past, 128);
    /* Subsequent generate on full context rejects excess prompt cleanly. */
    HBI_CHECK_EQ_INT(hbi_runtime_generate_tokens(sc, &tok1, 1, collect_token_cb, &c_full),
                     HBI_ERR_INVALID_ARG);

    hbi_runtime_session_destroy(sc);
    hbi_model_load_session_destroy(model);
    hbi_adapter_registry_clear();
    hbi_format_handler_registry_clear();
}

int main(void) {
    HBI_TEST_BEGIN("runtime");
    HBI_CHECK_EQ_INT(hbi_runtime_selftest(), HBI_OK);
    HBI_CHECK_STR_EQ(hbi_runtime_name(), "runtime");
    HBI_RUN(test_session_create_invalid_args);
    HBI_RUN(test_session_create_destroy_empty);
    HBI_RUN(test_generate_without_model_returns_state_err);
    HBI_RUN(test_cancel_and_reset);
    HBI_RUN(test_config_defaults);
    HBI_RUN(test_session_destroy_with_single_matmul_no_leak);
    HBI_RUN(test_pipeline_reset_frees_planner_no_leak);
    HBI_RUN(test_sampler_and_unsupported_adapter);
    HBI_RUN(test_runtime_generate_controls_tiny_llama);
    return HBI_TEST_END();
}
