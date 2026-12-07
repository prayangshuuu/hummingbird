#include "adapter/adapter.h"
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
#include "runtime/session.h"

#include <stdatomic.h>
#include <stdlib.h>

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

static hbi_status stub_backend_init(void) {
    return HBI_OK;
}

static void stub_backend_shutdown(void) {
}

static hbi_status stub_backend_caps(hbi_backend_capabilities *out) {
    if (!out) {
        return HBI_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    return HBI_OK;
}

static hbi_status stub_backend_create_ctx(hbi_allocator *alloc, hbi_backend_context **out) {
    (void)alloc;
    *out = (hbi_backend_context *)0x1;
    return HBI_OK;
}

static void stub_backend_destroy_ctx(hbi_backend_context *ctx) {
    (void)ctx;
}

static hbi_status stub_backend_execute(hbi_backend_context *ctx, const hbi_backend_command *cmd) {
    (void)ctx;
    (void)cmd;
    return HBI_OK;
}

static hbi_status stub_backend_sync(hbi_backend_context *ctx) {
    (void)ctx;
    return HBI_OK;
}

static const hbi_backend g_stub_backend = {
    .abi_version = HBI_BACKEND_ABI_VERSION,
    .name = "runtime_test_stub_cpu",
    .init = stub_backend_init,
    .shutdown = stub_backend_shutdown,
    .get_capabilities = stub_backend_caps,
    .create_context = stub_backend_create_ctx,
    .destroy_context = stub_backend_destroy_ctx,
    .execute = stub_backend_execute,
    .sync = stub_backend_sync,
};

static hbi_status stub_copy_ws(const hbi_kernel_args *args, size_t *out_bytes) {
    (void)args;
    *out_bytes = 0;
    return HBI_OK;
}

static hbi_status stub_copy_run(const hbi_kernel_args *args, hbi_kernel_workspace *ws) {
    (void)args;
    (void)ws;
    return HBI_OK;
}

static const hbi_dtype g_fp16_dtype[] = {HBI_DTYPE_FP16};
static const hbi_kernel g_stub_copy_fp16 = {
    .op = HBI_KERNEL_OP_COPY,
    .name = "runtime_test_stub.copy.fp16",
    .device = HBI_TENSOR_DEVICE_CPU,
    .supported_dtypes = g_fp16_dtype,
    .num_dtypes = 1,
    .layout_flags = HBI_KERNEL_LAYOUT_ANY,
    .workspace_size = stub_copy_ws,
    .run = stub_copy_run,
};

static void noop_on_text(const char *text, void *ud) {
    (void)text;
    int *calls = (int *)ud;
    if (calls) {
        (*calls)++;
    }
}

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

static void test_generate_gqa_head_dim_and_sampler_error(void) {
    hbi_kernel_registry_clear();
    HBI_CHECK_EQ_INT(hbi_kernel_register(&g_stub_copy_fp16), HBI_OK);
    if (hbi_backend_count() == 0) {
        HBI_CHECK_EQ_INT(hbi_backend_register(&g_stub_backend), HBI_OK);
    }

    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, alloc, &session), HBI_OK);

    /* Non-NULL model/adapter pointers satisfy generate()'s guard; stream_engine stays NULL. */
    session->model = (const hbi_load_session *)0x1;
    session->adapter = &g_stub_adapter;
    session->descriptor.num_layers = 2;
    session->descriptor.hidden_size = 64;
    session->descriptor.num_attention_heads = 4;
    session->descriptor.num_kv_heads = 2;

    /* Prepare an exec_ctx whose output tensor is FP16 so hbi_sampler_greedy fails
     * with HBI_ERR_UNSUPPORTED and generate() must propagate that error. */
    struct hbi_exec_context exec_ctx;
    memset(&exec_ctx, 0, sizeof(exec_ctx));
    hbi_value_state vals[2] = {0};
    hbi_tensor t0 = {0}, t1 = {0};
    uint16_t buf0[4] = {0}, buf1[4] = {0};
    hbi_shape s14;
    HBI_CHECK_EQ_INT(hbi_shape_init(&s14, (int64_t[]){1, 4}, 2), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_tensor_wrap(&t0, HBI_DTYPE_FP16, &s14, buf0, sizeof(buf0)), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_tensor_wrap(&t1, HBI_DTYPE_FP16, &s14, buf1, sizeof(buf1)), HBI_OK);
    vals[0].tensor = &t0;
    vals[1].tensor = &t1;
    exec_ctx.values = vals;
    exec_ctx.num_values = 2;
    session->exec_ctx = &exec_ctx;

    int text_calls = 0;
    hbi_status st = hbi_runtime_generate(session, "hi", noop_on_text, &text_calls);
    HBI_CHECK_EQ_INT(st, HBI_ERR_UNSUPPORTED);
    HBI_CHECK_EQ_INT(text_calls, 0);
    HBI_CHECK(session->kv_ctx != NULL);
    HBI_CHECK_EQ_INT(session->kv_ctx->k_shape.dims[1], 2);
    HBI_CHECK_EQ_INT(session->kv_ctx->k_shape.dims[3], 16);

    session->model = NULL;
    session->adapter = NULL;
    session->exec_ctx = NULL;
    hbi_runtime_session_destroy(session);
    hbi_kernel_registry_clear();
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
    HBI_RUN(test_generate_gqa_head_dim_and_sampler_error);
    return HBI_TEST_END();
}
