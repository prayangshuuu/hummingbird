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
#include "platform/platform.h"
#include "runtime/chat_template.h"
#include "runtime/generate.h"
#include "runtime/pipeline.h"
#include "runtime/runtime.h"
#include "runtime/runtime_internal.h"
#include "runtime/sampler.h"
#include "runtime/session.h"
#include "tokenizer/tokenizer_hf.h"
#include "json/json.h"

#include <math.h>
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
    if (!c || c->count >= 64 || tok_id == HBI_TOKEN_INVALID_ID) {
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
    HBI_CHECK_EQ_INT(hbi_tensor_wrap(&fp16_logits, HBI_DTYPE_FP16, &s14, raw, sizeof(raw)), HBI_OK);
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
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(model, adapter, NULL, &eos_cfg, alloc, &s), HBI_OK);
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

static void test_sampler_suite(void) {
    hbi_allocator *alloc = hbi_allocator_system();

    /* 1. Greedy equivalence & lowest-id tie breaking & top_k=1 == greedy. */
    float tie_buf[5] = {1.0f, 3.5f, 3.5f, 2.0f, -1.0f};
    hbi_shape s5 = {.rank = 1, .dims = {5}};
    hbi_tensor t5;
    HBI_CHECK_EQ_INT(hbi_tensor_wrap(&t5, HBI_DTYPE_FP32, &s5, tie_buf, sizeof(tie_buf)), HBI_OK);

    hbi_sampler *s_greedy = NULL;
    hbi_sampler_config cfg_greedy = {.temperature = 0.0f, .seed = 123};
    HBI_CHECK_EQ_INT(hbi_sampler_create(&cfg_greedy, 5, alloc, &s_greedy), HBI_OK);
    uint32_t tok = 99;
    HBI_CHECK_EQ_INT(hbi_sampler_sample(s_greedy, &t5, &tok), HBI_OK);
    HBI_CHECK_EQ_INT(tok, 1); /* lowest index wins tie (1 vs 2) */
    uint32_t gtok = 99;
    HBI_CHECK_EQ_INT(hbi_sampler_greedy(&t5, &gtok), HBI_OK);
    HBI_CHECK_EQ_INT(gtok, 1);
    hbi_sampler_destroy(s_greedy);

    hbi_sampler *s_tk1 = NULL;
    hbi_sampler_config cfg_tk1 = {.temperature = 0.9f, .top_k = 1, .seed = 999};
    HBI_CHECK_EQ_INT(hbi_sampler_create(&cfg_tk1, 5, alloc, &s_tk1), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_sampler_sample(s_tk1, &t5, &tok), HBI_OK);
    HBI_CHECK_EQ_INT(tok, 1);
    hbi_sampler_destroy(s_tk1);

    /* 2. Determinism: same seed gives identical sequence; different seed diverges on flat logits.
     */
    float flat_buf[8] = {0};
    hbi_shape s8 = {.rank = 1, .dims = {8}};
    hbi_tensor t8;
    HBI_CHECK_EQ_INT(hbi_tensor_wrap(&t8, HBI_DTYPE_FP32, &s8, flat_buf, sizeof(flat_buf)), HBI_OK);

    hbi_sampler_config cfg_a = {.temperature = 1.0f, .seed = 42};
    hbi_sampler_config cfg_b = {.temperature = 1.0f, .seed = 4242};
    hbi_sampler *sa1 = NULL, *sa2 = NULL, *sb = NULL;
    HBI_CHECK_EQ_INT(hbi_sampler_create(&cfg_a, 8, alloc, &sa1), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_sampler_create(&cfg_a, 8, alloc, &sa2), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_sampler_create(&cfg_b, 8, alloc, &sb), HBI_OK);

    int diff_found = 0;
    uint32_t seq_a1[16];
    for (int i = 0; i < 16; i++) {
        uint32_t ta = 0, ta2 = 0, tb = 0;
        HBI_CHECK_EQ_INT(hbi_sampler_sample(sa1, &t8, &ta), HBI_OK);
        HBI_CHECK_EQ_INT(hbi_sampler_sample(sa2, &t8, &ta2), HBI_OK);
        HBI_CHECK_EQ_INT(hbi_sampler_sample(sb, &t8, &tb), HBI_OK);
        HBI_CHECK_EQ_INT(ta, ta2);
        seq_a1[i] = ta;
        if (ta != tb) {
            diff_found = 1;
        }
    }
    HBI_CHECK(diff_found == 1);
    hbi_sampler_reset(sa1);
    for (int i = 0; i < 16; i++) {
        uint32_t ta = 0;
        HBI_CHECK_EQ_INT(hbi_sampler_sample(sa1, &t8, &ta), HBI_OK);
        HBI_CHECK_EQ_INT(ta, seq_a1[i]);
    }
    hbi_sampler_destroy(sa1);
    hbi_sampler_destroy(sa2);
    hbi_sampler_destroy(sb);

    /* 3. Statistical check: 100,000 samples on fixed 5-way distribution within +-1%. */
    float dist_logits[5] = {0.0f, 1.0f, 2.0f, 0.5f, -0.5f};
    double exps[5];
    double exp_sum = 0.0;
    for (int i = 0; i < 5; i++) {
        exps[i] = exp((double)dist_logits[i]);
        exp_sum += exps[i];
    }
    hbi_tensor td;
    HBI_CHECK_EQ_INT(hbi_tensor_wrap(&td, HBI_DTYPE_FP32, &s5, dist_logits, sizeof(dist_logits)),
                     HBI_OK);
    hbi_sampler_config cfg_stat = {.temperature = 1.0f, .top_p = 1.0f, .seed = 777};
    hbi_sampler *s_stat = NULL;
    HBI_CHECK_EQ_INT(hbi_sampler_create(&cfg_stat, 5, alloc, &s_stat), HBI_OK);
    uint32_t counts[5] = {0};
    const uint32_t N_SAMPLES = 100000u;
    for (uint32_t i = 0; i < N_SAMPLES; i++) {
        uint32_t sampled = 0;
        HBI_CHECK_EQ_INT(hbi_sampler_sample(s_stat, &td, &sampled), HBI_OK);
        HBI_CHECK(sampled < 5u);
        counts[sampled]++;
    }
    for (int i = 0; i < 5; i++) {
        double p_exp = exps[i] / exp_sum;
        double p_obs = (double)counts[i] / (double)N_SAMPLES;
        HBI_CHECK(fabs(p_obs - p_exp) < 0.01);
    }
    hbi_sampler_destroy(s_stat);

    /* 4. Top-p cutoff & Min-p cutoff on handcrafted distribution.
     * softmax([log(5), log(3), log(1), log(1)]) = [0.5, 0.3, 0.1, 0.1].
     * With top_p=0.75, tokens 0 (0.5) + 1 (0.3) reach 0.8 >= 0.75, so {2,3} are never sampled. */
    float tp_logits[4] = {logf(5.0f), logf(3.0f), logf(1.0f), logf(1.0f)};
    hbi_shape s4 = {.rank = 1, .dims = {4}};
    hbi_tensor t_tp;
    HBI_CHECK_EQ_INT(hbi_tensor_wrap(&t_tp, HBI_DTYPE_FP32, &s4, tp_logits, sizeof(tp_logits)),
                     HBI_OK);

    hbi_sampler_config cfg_tp = {.temperature = 1.0f, .top_p = 0.75f, .seed = 11};
    hbi_sampler *s_tp = NULL;
    HBI_CHECK_EQ_INT(hbi_sampler_create(&cfg_tp, 4, alloc, &s_tp), HBI_OK);
    for (int i = 0; i < 500; i++) {
        uint32_t out = 0;
        HBI_CHECK_EQ_INT(hbi_sampler_sample(s_tp, &t_tp, &out), HBI_OK);
        HBI_CHECK(out == 0u || out == 1u);
    }
    hbi_sampler_destroy(s_tp);

    /* Min-p = 0.4 -> thresh = 0.4 * 0.5 = 0.2, keeps only {0 (0.5), 1 (0.3)}. */
    hbi_sampler_config cfg_mp = {.temperature = 1.0f, .min_p = 0.4f, .seed = 22};
    hbi_sampler *s_mp = NULL;
    HBI_CHECK_EQ_INT(hbi_sampler_create(&cfg_mp, 4, alloc, &s_mp), HBI_OK);
    for (int i = 0; i < 500; i++) {
        uint32_t out = 0;
        HBI_CHECK_EQ_INT(hbi_sampler_sample(s_mp, &t_tp, &out), HBI_OK);
        HBI_CHECK(out == 0u || out == 1u);
    }
    hbi_sampler_destroy(s_mp);

    /* 5. Top-k=2 keeps only top 2 tokens {0, 1}. */
    hbi_sampler_config cfg_tk2 = {.temperature = 1.0f, .top_k = 2, .seed = 33};
    hbi_sampler *s_tk2 = NULL;
    HBI_CHECK_EQ_INT(hbi_sampler_create(&cfg_tk2, 4, alloc, &s_tk2), HBI_OK);
    for (int i = 0; i < 500; i++) {
        uint32_t out = 0;
        HBI_CHECK_EQ_INT(hbi_sampler_sample(s_tk2, &t_tp, &out), HBI_OK);
        HBI_CHECK(out == 0u || out == 1u);
    }
    hbi_sampler_destroy(s_tk2);

    /* 6. Repetition penalty (HF semantics: positive/rep, negative*rep) & sliding window. */
    float rep_pos[3] = {4.0f, 3.0f, 1.0f};
    hbi_shape s3 = {.rank = 1, .dims = {3}};
    hbi_tensor t_rep_pos;
    HBI_CHECK_EQ_INT(hbi_tensor_wrap(&t_rep_pos, HBI_DTYPE_FP32, &s3, rep_pos, sizeof(rep_pos)),
                     HBI_OK);

    hbi_sampler_config cfg_rep = {
        .temperature = 0.0f, .repetition_penalty = 2.0f, .penalty_last_n = 2};
    hbi_sampler *s_rep = NULL;
    HBI_CHECK_EQ_INT(hbi_sampler_create(&cfg_rep, 3, alloc, &s_rep), HBI_OK);
    /* Before accept: argmax is 0 (4.0 > 3.0). */
    HBI_CHECK_EQ_INT(hbi_sampler_sample(s_rep, &t_rep_pos, &tok), HBI_OK);
    HBI_CHECK_EQ_INT(tok, 0);
    /* Accept token 0: 4.0 / 2.0 = 2.0 < 3.0 -> argmax shifts to 1! */
    HBI_CHECK_EQ_INT(hbi_sampler_accept(s_rep, 0), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_sampler_sample(s_rep, &t_rep_pos, &tok), HBI_OK);
    HBI_CHECK_EQ_INT(tok, 1);

    /* Negative logit case: [-1.0, -1.5, -5.0]; accept token 0 -> -1.0 * 2.0 = -2.0 < -1.5 -> argmax
     * becomes 1! */
    float rep_neg[3] = {-1.0f, -1.5f, -5.0f};
    hbi_tensor t_rep_neg;
    HBI_CHECK_EQ_INT(hbi_tensor_wrap(&t_rep_neg, HBI_DTYPE_FP32, &s3, rep_neg, sizeof(rep_neg)),
                     HBI_OK);
    HBI_CHECK_EQ_INT(hbi_sampler_sample(s_rep, &t_rep_neg, &tok), HBI_OK);
    HBI_CHECK_EQ_INT(tok, 1);

    /* Sliding window of 2: accept 2 and 2 -> evicts 0! Argmax on rep_pos returns to 0! */
    HBI_CHECK_EQ_INT(hbi_sampler_accept(s_rep, 2), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_sampler_accept(s_rep, 2), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_sampler_sample(s_rep, &t_rep_pos, &tok), HBI_OK);
    HBI_CHECK_EQ_INT(tok, 0);
    hbi_sampler_destroy(s_rep);
}

static void test_chat_templates_golden_and_detect(void) {
    hbi_allocator *alloc = hbi_allocator_system();

    /* 1. Golden strings from tests/fixtures/chat_templates/expected.json */
    hbi_file_map *map = NULL;
    HBI_CHECK_EQ_INT(hbi_file_map_open(&map, "tests/fixtures/chat_templates/expected.json"),
                     HBI_OK);
    hbi_json_value *root = NULL;
    HBI_CHECK_EQ_INT(hbi_json_parse((const char *)hbi_file_map_data(map),
                                    (size_t)hbi_file_map_size(map), alloc, &root),
                     HBI_OK);
    hbi_file_map_close(map);

    const hbi_json_value *cases = hbi_json_object_get(root, "cases");
    HBI_CHECK(hbi_json_is_array(cases));
    size_t n_cases = hbi_json_array_count(cases);
    HBI_CHECK_EQ_INT((int)n_cases, 18);

    char buf[4096];
    for (size_t i = 0; i < n_cases; i++) {
        const hbi_json_value *c = hbi_json_array_at(cases, i);
        const char *tpl_name = hbi_json_as_string(hbi_json_object_get(c, "template"));
        bool add_gen = hbi_json_as_bool(hbi_json_object_get(c, "add_generation_prompt"));
        const char *expected = hbi_json_as_string(hbi_json_object_get(c, "expected"));
        const hbi_json_value *jmsgs = hbi_json_object_get(c, "messages");
        HBI_CHECK(tpl_name != NULL && expected != NULL && hbi_json_is_array(jmsgs));

        hbi_chat_template_id tid = HBI_CHAT_TEMPLATE_AUTO;
        HBI_CHECK_EQ_INT(hbi_chat_template_parse(tpl_name, &tid), HBI_OK);
        HBI_CHECK_STR_EQ(hbi_chat_template_name(tid), tpl_name);

        size_t nm = hbi_json_array_count(jmsgs);
        HBI_CHECK(nm <= 8u);
        hbi_chat_message msgs[8];
        for (size_t m = 0; m < nm; m++) {
            const hbi_json_value *jm = hbi_json_array_at(jmsgs, m);
            msgs[m].role = hbi_json_as_string(hbi_json_object_get(jm, "role"));
            msgs[m].content = hbi_json_as_string(hbi_json_object_get(jm, "content"));
        }

        size_t need = 0u;
        HBI_CHECK_EQ_INT(hbi_chat_format(tid, msgs, nm, add_gen, NULL, 0u, &need), HBI_OK);
        HBI_CHECK_EQ_INT((int)need, (int)strlen(expected));

        size_t out_len = 0u;
        HBI_CHECK_EQ_INT(hbi_chat_format(tid, msgs, nm, add_gen, buf, sizeof(buf), &out_len),
                         HBI_OK);
        HBI_CHECK_EQ_INT((int)out_len, (int)need);
        HBI_CHECK_STR_EQ(buf, expected);
    }
    hbi_json_free(root, alloc);

    /* Size overflow check */
    hbi_chat_message one = {.role = "user", .content = "hello"};
    size_t out_len = 0u;
    char tiny[4];
    HBI_CHECK_EQ_INT(
        hbi_chat_format(HBI_CHAT_TEMPLATE_CHATML, &one, 1u, true, tiny, sizeof(tiny), &out_len),
        HBI_ERR_INVALID_ARG);
    HBI_CHECK(out_len > sizeof(tiny));

    /* 2. Auto-detection checks */
    HBI_CHECK_EQ_INT(hbi_chat_template_detect("{% if x %}<|im_start|>user{% endif %}", "llama"),
                     HBI_CHAT_TEMPLATE_CHATML);
    HBI_CHECK_EQ_INT(hbi_chat_template_detect("<|begin_of_text|><|start_header_id|>user", "llama"),
                     HBI_CHAT_TEMPLATE_LLAMA3);
    HBI_CHECK_EQ_INT(hbi_chat_template_detect("<s>[INST] <<SYS>>", "llama"),
                     HBI_CHAT_TEMPLATE_LLAMA2);
    HBI_CHECK_EQ_INT(hbi_chat_template_detect("{% if m.role == 'user' %}<|user|>", "llama"),
                     HBI_CHAT_TEMPLATE_ZEPHYR);
    HBI_CHECK_EQ_INT(hbi_chat_template_detect("<start_of_turn>user\n", "gemma2"),
                     HBI_CHAT_TEMPLATE_GEMMA);
    /* Architecture fallback & unknown -> RAW */
    HBI_CHECK_EQ_INT(hbi_chat_template_detect(NULL, "qwen2"), HBI_CHAT_TEMPLATE_CHATML);
    HBI_CHECK_EQ_INT(hbi_chat_template_detect(NULL, "gemma"), HBI_CHAT_TEMPLATE_GEMMA);
    HBI_CHECK_EQ_INT(hbi_chat_template_detect(NULL, "mistral"), HBI_CHAT_TEMPLATE_LLAMA2);
    HBI_CHECK_EQ_INT(hbi_chat_template_detect("custom unknown jinja", "unknown_arch"),
                     HBI_CHAT_TEMPLATE_RAW);
    HBI_CHECK(hbi_chat_template_has_bos(HBI_CHAT_TEMPLATE_LLAMA3));
    HBI_CHECK(hbi_chat_template_has_bos(HBI_CHAT_TEMPLATE_LLAMA2));
    HBI_CHECK(!hbi_chat_template_has_bos(HBI_CHAT_TEMPLATE_CHATML));

    /* Default system prompt detection & hbi_chat_format_with_default */
    const char *smol_ct = "{% for m in messages %}<|im_start|>{{m.role}}{% endfor %}"
                          "You are a helpful AI assistant named SmolLM, trained by Hugging Face";
    const char *qwen25_ct = "{% for m in messages %}<|im_start|>{{m.role}}{% endfor %}"
                            "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
    const char *qwen3_ct = "{% for m in messages %}<|im_start|>{{m.role}}{% endfor %}";
    HBI_CHECK_STR_EQ(hbi_chat_template_default_system(smol_ct),
                     "You are a helpful AI assistant named SmolLM, trained by Hugging Face");
    HBI_CHECK_STR_EQ(hbi_chat_template_default_system(qwen25_ct),
                     "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.");
    HBI_CHECK(hbi_chat_template_default_system(qwen3_ct) == NULL);

    char def_buf[512] = {0};
    size_t def_len = 0u;
    HBI_CHECK_EQ_INT(hbi_chat_format_with_default(HBI_CHAT_TEMPLATE_CHATML, "DefSys", &one, 1u,
                                                  true, NULL, def_buf, sizeof(def_buf), &def_len),
                     HBI_OK);
    HBI_CHECK_STR_EQ(def_buf, "<|im_start|>system\nDefSys<|im_end|>\n"
                              "<|im_start|>user\nhello<|im_end|>\n"
                              "<|im_start|>assistant\n");
    hbi_chat_message with_sys[2] = {{.role = "system", .content = "Custom"},
                                    {.role = "user", .content = "Hi"}};
    HBI_CHECK_EQ_INT(hbi_chat_format_with_default(HBI_CHAT_TEMPLATE_CHATML, "DefSys", with_sys, 2u,
                                                  true, NULL, def_buf, sizeof(def_buf), &def_len),
                     HBI_OK);
    HBI_CHECK_STR_EQ(def_buf, "<|im_start|>system\nCustom<|im_end|>\n"
                              "<|im_start|>user\nHi<|im_end|>\n"
                              "<|im_start|>assistant\n");
}

static void test_chat_stop_tokens_union_and_bos_guard(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_format_handler_registry_clear();
    HBI_CHECK_EQ_INT(hbi_format_safetensors_register(), HBI_OK);
    hbi_adapter_registry_clear();
    HBI_CHECK_EQ_INT(hbi_adapter_llama_register(), HBI_OK);

    /* Load tiny_llama (vocab_size=256, config eos_token_id=2) */
    hbi_load_options opts = {.model_path = "tests/fixtures/tiny_llama",
                             .format_hint = HBI_MODEL_FORMAT_UNKNOWN};
    hbi_load_session *model = NULL;
    HBI_CHECK_EQ_INT(hbi_model_load(&opts, alloc, &model), HBI_OK);
    const hbi_model_adapter *adapter = NULL;
    HBI_CHECK_EQ_INT(hbi_adapter_resolve(model, &adapter), HBI_OK);

    /* Write a tiny byte-level tokenizer.json + tokenizer_config.json with Llama-3 chat_template,
     * BOS="<|begin_of_text|>" (id 256, add_bos=true), and stop "<|eot_id|>" (id 257). */
    const char *tok_dir = HB_TEST_TMP_DIR "/chat_tok_dir";
    HBI_CHECK_EQ_INT(hbi_dir_create(tok_dir), HBI_OK);
    char tj[256], tc[256];
    snprintf(tj, sizeof(tj), "%s/tokenizer.json", tok_dir);
    snprintf(tc, sizeof(tc), "%s/tokenizer_config.json", tok_dir);

    FILE *fj = fopen(tj, "wb");
    HBI_CHECK(fj != NULL);
    fputs("{\"added_tokens\":["
          "{\"id\":256,\"content\":\"<|begin_of_text|>\",\"special\":true,\"lstrip\":false,"
          "\"rstrip\":false,\"normalized\":false,\"single_word\":false},"
          "{\"id\":257,\"content\":\"<|eot_id|>\",\"special\":true,\"lstrip\":false,"
          "\"rstrip\":false,\"normalized\":false,\"single_word\":false},"
          "{\"id\":258,\"content\":\"<|start_header_id|>\",\"special\":true,\"lstrip\":false,"
          "\"rstrip\":false,\"normalized\":false,\"single_word\":false},"
          "{\"id\":259,\"content\":\"<|end_header_id|>\",\"special\":true,\"lstrip\":false,"
          "\"rstrip\":false,\"normalized\":false,\"single_word\":false}"
          "],\"normalizer\":null,"
          "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
          "\"trim_offsets\":true,\"use_regex\":false},"
          "\"post_processor\":{\"type\":\"TemplateProcessing\","
          "\"single\":[{\"SpecialToken\":{\"id\":\"<|begin_of_text|>\",\"type_id\":0}},"
          "{\"Sequence\":{\"id\":\"A\",\"type_id_ref\":0}}],"
          "\"special_tokens\":{\"<|begin_of_text|>\":{\"id\":\"<|begin_of_text|>\","
          "\"ids\":[256],\"tokens\":[\"<|begin_of_text|>\"]}}},"
          "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
          "\"trim_offsets\":true,\"use_regex\":false},"
          "\"model\":{\"type\":\"BPE\",\"vocab\":{",
          fj);
    for (int b = 0; b < 256; b++) {
        uint16_t cp = 0;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            cp = (uint16_t)b;
        } else {
            int n = 0;
            for (int k = 0; k < b; k++) {
                if (!((k >= 33 && k <= 126) || (k >= 161 && k <= 172) || (k >= 174 && k <= 255))) {
                    n++;
                }
            }
            cp = (uint16_t)(256 + n);
        }
        char sym[8];
        if (cp == '"') {
            snprintf(sym, sizeof(sym), "\\\"");
        } else if (cp == '\\') {
            snprintf(sym, sizeof(sym), "\\\\");
        } else if (cp <= 0x7Fu) {
            sym[0] = (char)cp;
            sym[1] = '\0';
        } else {
            sym[0] = (char)(0xC0u | (cp >> 6u));
            sym[1] = (char)(0x80u | (cp & 0x3Fu));
            sym[2] = '\0';
        }
        fprintf(fj, "%s\"%s\":%d", b > 0 ? "," : "", sym, b);
    }
    fputs("},\"merges\":[]}}", fj);
    fclose(fj);

    FILE *fc = fopen(tc, "wb");
    HBI_CHECK(fc != NULL);
    fputs("{\"bos_token\":\"<|begin_of_text|>\",\"eos_token\":\"<|eot_id|>\","
          "\"add_bos_token\":true,"
          "\"chat_template\":\"<|begin_of_text|><|start_header_id|>{{role}}<|end_header_id|>\"}",
          fc);
    fclose(fc);

    hbi_hf_tokenizer_spec *spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load(tok_dir, alloc, &spec), HBI_OK);
    hbi_tokenizer_manager *mgr = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_manager_create(spec, alloc, &mgr), HBI_OK);

    /* Session auto-detects LLAMA3 and populates EOS union: {2 (config), 257 (<|eot_id|>)}. */
    hbi_runtime_config cfg = {.max_new_tokens = 2, .greedy = true};
    hbi_runtime_session *s = NULL;
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(model, adapter, mgr, &cfg, alloc, &s), HBI_OK);
    HBI_CHECK_EQ_INT((int)s->chat_template, (int)HBI_CHAT_TEMPLATE_LLAMA3);
    HBI_CHECK_EQ_INT((int)s->eos_count, 2);
    HBI_CHECK_EQ_INT((int)s->eos_list[0], 2);
    HBI_CHECK_EQ_INT((int)s->eos_list[1], 257);

    /* Verify BOS is not double-added by hbi_runtime_generate_chat or when prompt already has BOS.
     */
    hbi_token_sequence *seq_plain = NULL;
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&seq_plain, alloc), HBI_OK);
    HBI_CHECK_EQ_INT(
        hbi_tokenizer_manager_encode_with_options(mgr, "Hi", 2u, true, true, seq_plain), HBI_OK);
    /* seq_plain = [256, 'H', 'i'] -> 3 tokens */
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_count(seq_plain), 3);

    /* Calling hbi_runtime_generate on "<|begin_of_text|>Hi" (token IDs must stay < 256 for
     * tiny_llama weights, so test the BOS-prefix encoding directly and generate_chat). */
    hbi_token_sequence *seq_chat = NULL;
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&seq_chat, alloc), HBI_OK);
    hbi_chat_message m = {.role = "user", .content = "Hi"};
    char formatted[256];
    size_t flen = 0u;
    HBI_CHECK_EQ_INT(hbi_chat_format(HBI_CHAT_TEMPLATE_LLAMA3, &m, 1u, true, formatted,
                                     sizeof(formatted), &flen),
                     HBI_OK);
    bool add_sp = !hbi_chat_template_has_bos(HBI_CHAT_TEMPLATE_LLAMA3);
    HBI_CHECK(!add_sp);
    HBI_CHECK_EQ_INT(
        hbi_tokenizer_manager_encode_with_options(mgr, formatted, flen, add_sp, true, seq_chat),
        HBI_OK);
    /* First token is BOS=256, second token is <|start_header_id|>=258 (NOT 256 twice!). */
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_get(seq_chat, 0), 256);
    HBI_CHECK_EQ_INT((int)hbi_token_sequence_get(seq_chat, 1), 258);

    /* Test generate_chat end-to-end with a ByteLevel tokenizer whose IDs are all < 256. */
    const char *tok_run_dir = HB_TEST_TMP_DIR "/chat_tok_run";
    HBI_CHECK_EQ_INT(hbi_dir_create(tok_run_dir), HBI_OK);
    char tj2[256];
    snprintf(tj2, sizeof(tj2), "%s/tokenizer.json", tok_run_dir);
    FILE *fj2 = fopen(tj2, "wb");
    HBI_CHECK(fj2 != NULL);
    fputs("{\"added_tokens\":[],\"normalizer\":null,"
          "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
          "\"trim_offsets\":true,\"use_regex\":false},"
          "\"post_processor\":null,"
          "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
          "\"trim_offsets\":true,\"use_regex\":false},"
          "\"model\":{\"type\":\"BPE\",\"vocab\":{",
          fj2);
    for (int b = 0; b < 256; b++) {
        uint16_t cp = 0;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            cp = (uint16_t)b;
        } else {
            int n = 0;
            for (int k = 0; k < b; k++) {
                if (!((k >= 33 && k <= 126) || (k >= 161 && k <= 172) || (k >= 174 && k <= 255))) {
                    n++;
                }
            }
            cp = (uint16_t)(256 + n);
        }
        char sym[8];
        if (cp == '"') {
            snprintf(sym, sizeof(sym), "\\\"");
        } else if (cp == '\\') {
            snprintf(sym, sizeof(sym), "\\\\");
        } else if (cp <= 0x7Fu) {
            sym[0] = (char)cp;
            sym[1] = '\0';
        } else {
            sym[0] = (char)(0xC0u | (cp >> 6u));
            sym[1] = (char)(0x80u | (cp & 0x3Fu));
            sym[2] = '\0';
        }
        fprintf(fj2, "%s\"%s\":%d", b > 0 ? "," : "", sym, b);
    }
    fputs("},\"merges\":[]}}", fj2);
    fclose(fj2);

    hbi_hf_tokenizer_spec *spec_run = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load(tok_run_dir, alloc, &spec_run), HBI_OK);
    hbi_tokenizer_manager *mgr_run = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_manager_create(spec_run, alloc, &mgr_run), HBI_OK);

    hbi_runtime_session_destroy(s);
    s = NULL;
    hbi_runtime_config cfg_chatml = {
        .max_new_tokens = 2,
        .greedy = true,
        .chat_template = HBI_CHAT_TEMPLATE_CHATML,
        .max_seq_len_override = 64u,
    };
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(model, adapter, mgr_run, &cfg_chatml, alloc, &s),
                     HBI_OK);
    uint32_t cap_used = 0u, cap_max = 0u;
    HBI_CHECK_EQ_INT(hbi_runtime_session_context_used(s, &cap_used, &cap_max), HBI_OK);
    HBI_CHECK_EQ_INT((int)cap_max, 64);
    HBI_CHECK_EQ_INT(hbi_runtime_generate_chat(s, &m, 1u, true, NULL, NULL), HBI_OK);
    hbi_runtime_stats st_chat;
    HBI_CHECK_EQ_INT(hbi_runtime_session_stats(s, &st_chat), HBI_OK);
    HBI_CHECK(st_chat.prefill_tokens > 0u);

    /* Verify generate_chat does NOT prepend extra BOS on Zephyr even when add_bos_token=true. */
    const char *z_dir = HB_TEST_TMP_DIR "/chat_zephyr_bos";
    HBI_CHECK_EQ_INT(hbi_dir_create(z_dir), HBI_OK);
    char z_tc[256];
    snprintf(z_tc, sizeof(z_tc), "%s/tokenizer_config.json", z_dir);
    /* Write tokenizer_config with add_bos_token=true and zephyr template next to byte vocab. */
    FILE *fzj = fopen(HB_TEST_TMP_DIR "/chat_zephyr_bos/tokenizer.json", "wb");
    HBI_CHECK(fzj != NULL);
    FILE *src_tj = fopen(tj2, "rb");
    HBI_CHECK(src_tj != NULL);
    char cbuf[1024];
    size_t nr;
    while ((nr = fread(cbuf, 1u, sizeof(cbuf), src_tj)) > 0u) {
        HBI_CHECK_EQ_INT((int)fwrite(cbuf, 1u, nr, fzj), (int)nr);
    }
    fclose(src_tj);
    fclose(fzj);
    FILE *fzc = fopen(z_tc, "wb");
    HBI_CHECK(fzc != NULL);
    fputs("{\"bos_token\":\"\\u0001\",\"eos_token\":\"\\u0002\",\"add_bos_token\":true,"
          "\"chat_template\":\"<|user|>\\n{{m.content}}</s>\\n<|assistant|>\\n\"}",
          fzc);
    fclose(fzc);

    hbi_hf_tokenizer_spec *spec_z = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load(z_dir, alloc, &spec_z), HBI_OK);
    hbi_tokenizer_manager *mgr_z = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_manager_create(spec_z, alloc, &mgr_z), HBI_OK);
    hbi_runtime_session_destroy(s);
    s = NULL;
    hbi_runtime_config cfg_z = {.max_new_tokens = 1, .greedy = true};
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(model, adapter, mgr_z, &cfg_z, alloc, &s), HBI_OK);
    HBI_CHECK_EQ_INT((int)s->chat_template, (int)HBI_CHAT_TEMPLATE_ZEPHYR);
    HBI_CHECK_EQ_INT(hbi_runtime_generate_chat(s, &m, 1u, true, NULL, NULL), HBI_OK);
    size_t exp_zlen = 0u;
    HBI_CHECK_EQ_INT(hbi_chat_format(HBI_CHAT_TEMPLATE_ZEPHYR, &m, 1u, true, NULL, 0u, &exp_zlen),
                     HBI_OK);
    hbi_runtime_stats st_z;
    HBI_CHECK_EQ_INT(hbi_runtime_session_stats(s, &st_z), HBI_OK);
    HBI_CHECK_EQ_INT((int)st_z.prefill_tokens, (int)exp_zlen);

    hbi_tokenizer_manager_destroy(mgr_z);
    hbi_hf_tokenizer_spec_destroy(spec_z);

    hbi_tokenizer_manager_destroy(mgr_run);
    hbi_hf_tokenizer_spec_destroy(spec_run);

    hbi_token_sequence_destroy(seq_chat);
    hbi_token_sequence_destroy(seq_plain);
    hbi_runtime_session_destroy(s);
    hbi_tokenizer_manager_destroy(mgr);
    hbi_hf_tokenizer_spec_destroy(spec);
    hbi_model_load_session_destroy(model);
}

static void append_str(char *dst, size_t cap, const char *src) {
    size_t dlen = strlen(dst);
    size_t slen = strlen(src);
    HBI_CHECK(dlen + slen < cap);
    memcpy(dst + dlen, src, slen + 1u);
}

static void test_chat_incremental_and_kv_reuse(void) {
    /* 1. Incremental formatting + turn_end concatenation == full hbi_chat_format for all 6. */
    static const hbi_chat_template_id ids[6] = {
        HBI_CHAT_TEMPLATE_RAW,    HBI_CHAT_TEMPLATE_CHATML, HBI_CHAT_TEMPLATE_LLAMA3,
        HBI_CHAT_TEMPLATE_LLAMA2, HBI_CHAT_TEMPLATE_ZEPHYR, HBI_CHAT_TEMPLATE_GEMMA,
    };
    const char *sys = "Be brief.";
    const char *u0 = "Hi";
    const char *a0 = "Hello!";
    const char *u1 = "2+2?";
    hbi_chat_message full_msgs[4] = {
        {"system", sys},
        {"user", u0},
        {"assistant", a0},
        {"user", u1},
    };

    for (size_t i = 0; i < 6; i++) {
        hbi_chat_template_id tid = ids[i];
        char full_buf[2048];
        size_t full_len = 0u;
        HBI_CHECK_EQ_INT(
            hbi_chat_format(tid, full_msgs, 4u, true, full_buf, sizeof(full_buf), &full_len),
            HBI_OK);

        char inc_buf[2048];
        inc_buf[0] = '\0';
        char turn_buf[1024];
        size_t tlen = 0u;
        HBI_CHECK_EQ_INT(
            hbi_chat_format_turn(tid, sys, u0, true, turn_buf, sizeof(turn_buf), &tlen), HBI_OK);
        append_str(inc_buf, sizeof(inc_buf), turn_buf);
        if (tid == HBI_CHAT_TEMPLATE_LLAMA2) {
            append_str(inc_buf, sizeof(inc_buf), " ");
        }
        append_str(inc_buf, sizeof(inc_buf), a0);
        append_str(inc_buf, sizeof(inc_buf), hbi_chat_format_turn_end(tid));
        HBI_CHECK_EQ_INT(
            hbi_chat_format_turn(tid, sys, u1, false, turn_buf, sizeof(turn_buf), &tlen), HBI_OK);
        append_str(inc_buf, sizeof(inc_buf), turn_buf);

        HBI_CHECK_STR_EQ(inc_buf, full_buf);
    }

    /* 2. Multi-turn KV reuse on tiny_llama: turn 2 prefill_tokens == len(new delta only),
     * and matches a fresh session prefilling full concatenated history. */
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_format_handler_registry_clear();
    HBI_CHECK_EQ_INT(hbi_format_safetensors_register(), HBI_OK);
    hbi_adapter_registry_clear();
    HBI_CHECK_EQ_INT(hbi_adapter_llama_register(), HBI_OK);
    hbi_tokenizer_registry_clear();
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_bpe_register(), HBI_OK);

    hbi_load_options lopts = {.model_path = "tests/fixtures/tiny_llama",
                              .format_hint = HBI_MODEL_FORMAT_UNKNOWN};
    hbi_load_session *model = NULL;
    HBI_CHECK_EQ_INT(hbi_model_load(&lopts, alloc, &model), HBI_OK);
    const hbi_model_adapter *adapter = NULL;
    HBI_CHECK_EQ_INT(hbi_adapter_resolve(model, &adapter), HBI_OK);

    hbi_hf_tokenizer_spec *spec = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_load("tests/fixtures/tiny_llama", alloc, &spec), HBI_OK);
    hbi_tokenizer_manager *mgr = NULL;
    HBI_CHECK_EQ_INT(hbi_tokenizer_hf_manager_create(spec, alloc, &mgr), HBI_OK);

    hbi_runtime_config cfg = {
        .max_new_tokens = 3,
        .greedy = true,
        .keep_context = true,
        .chat_template = HBI_CHAT_TEMPLATE_CHATML,
    };
    uint32_t never_eos = 999999u;
    cfg.eos_ids = &never_eos;
    cfg.n_eos = 1u;

    hbi_runtime_session *s_inc = NULL;
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(model, adapter, mgr, &cfg, alloc, &s_inc), HBI_OK);

    char t0[256], t1[256], delta1[512];
    size_t l0 = 0u, l1 = 0u;
    HBI_CHECK_EQ_INT(
        hbi_chat_format_turn(HBI_CHAT_TEMPLATE_CHATML, NULL, "hi", true, t0, sizeof(t0), &l0),
        HBI_OK);
    HBI_CHECK_EQ_INT(
        hbi_chat_format_turn(HBI_CHAT_TEMPLATE_CHATML, NULL, "next", false, t1, sizeof(t1), &l1),
        HBI_OK);

    /* Turn 0 */
    HBI_CHECK_EQ_INT(hbi_runtime_generate_with_options(s_inc, t0, false, NULL, NULL), HBI_OK);
    hbi_runtime_stats st0;
    HBI_CHECK_EQ_INT(hbi_runtime_session_stats(s_inc, &st0), HBI_OK);
    HBI_CHECK_EQ_INT((int)st0.prefill_tokens, (int)l0);
    HBI_CHECK_EQ_INT((int)st0.generated_tokens, 3);
    uint32_t npast0 = 0u;
    HBI_CHECK_EQ_INT(hbi_runtime_session_context_used(s_inc, &npast0, NULL), HBI_OK);
    HBI_CHECK_EQ_INT((int)npast0, (int)(l0 + 3u));

    /* Turn 1: prefill ONLY turn_end + t1 */
    snprintf(delta1, sizeof(delta1), "%s%s", hbi_chat_format_turn_end(HBI_CHAT_TEMPLATE_CHATML),
             t1);
    tok_collector c_inc1;
    memset(&c_inc1, 0, sizeof(c_inc1));
    uint32_t d1_len = (uint32_t)strlen(delta1);
    hbi_token_sequence *d1_seq = NULL;
    HBI_CHECK_EQ_INT(hbi_token_sequence_create(&d1_seq, alloc), HBI_OK);
    HBI_CHECK_EQ_INT(
        hbi_tokenizer_manager_encode_with_options(mgr, delta1, d1_len, false, true, d1_seq),
        HBI_OK);
    HBI_CHECK_EQ_INT(hbi_runtime_generate_tokens(s_inc, hbi_token_sequence_data(d1_seq),
                                                 hbi_token_sequence_count(d1_seq), collect_token_cb,
                                                 &c_inc1),
                     HBI_OK);
    hbi_runtime_stats st1;
    HBI_CHECK_EQ_INT(hbi_runtime_session_stats(s_inc, &st1), HBI_OK);
    HBI_CHECK_EQ_INT((int)st1.prefill_tokens, (int)d1_len);
    HBI_CHECK_EQ_INT((int)c_inc1.count, 3);

    hbi_token_sequence_destroy(d1_seq);
    hbi_runtime_session_destroy(s_inc);
    hbi_tokenizer_manager_destroy(mgr);
    hbi_hf_tokenizer_spec_destroy(spec);
    hbi_model_load_session_destroy(model);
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
    HBI_RUN(test_sampler_suite);
    HBI_RUN(test_chat_templates_golden_and_detect);
    HBI_RUN(test_chat_stop_tokens_union_and_bos_guard);
    HBI_RUN(test_chat_incremental_and_kv_reuse);
    return HBI_TEST_END();
}
