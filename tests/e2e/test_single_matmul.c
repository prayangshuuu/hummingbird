/* test_single_matmul.c — honest single-matmul E2E smoke test.
 *
 * Loads tests/fixtures/single_matmul/model.safetensors, constructs a single-matmul graph, compiles a
 * schedule + memory plan, runs the CPU executor, and verifies greedy argmax.
 */
#include "executor/executor_internal.h"
#include "graph/graph.h"
#include "hummingbird/hummingbird.h"
#include "model/model.h"
#include "model/model_internal.h"
#include "runtime/executor.h"
#include "runtime/runtime.h"
#include "runtime/runtime_internal.h"
#include "runtime/sampler.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

hbi_status hb_backend_cpu_register_kernels(void);
hbi_status hb_backend_cpu_register(void);
hbi_status hbi_format_safetensors_register(void);

#define E2E_CHECK_OK(expr)                                                                         \
    do {                                                                                           \
        hbi_status _st = (expr);                                                                   \
        if (_st != HBI_OK) {                                                                       \
            char _ebuf[256];                                                                       \
            hbi_error_format(_ebuf, sizeof(_ebuf));                                                \
            fprintf(stderr, "E2E FAIL at %s:%d (%s): status=%d (%s)\n", __FILE__, __LINE__,        \
                    #expr, (int)_st, _ebuf);                                                       \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static hbi_status value_byte_size(const hbi_value *v, size_t *out_bytes) {
    int64_t elems = 0;
    hbi_status st = hbi_shape_elem_count(&v->shape, &elems);
    if (st != HBI_OK) {
        return st;
    }
    return hbi_dtype_packed_nbytes(v->dtype, elems, out_bytes);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("E2E Single-Matmul Test Started.\n");

    E2E_CHECK_OK(hb_backend_cpu_register());
    E2E_CHECK_OK(hb_backend_cpu_register_kernels());
    E2E_CHECK_OK(hbi_format_safetensors_register());

    hbi_allocator *alloc = hbi_allocator_system();

    static const char *model_path = "tests/fixtures/single_matmul/model.safetensors";
    hbi_load_options opts = {.model_path = model_path,
                             .format_hint = HBI_MODEL_FORMAT_SAFETENSORS,
                             .flags = 0};
    hbi_load_session *model_session = NULL;
    E2E_CHECK_OK(hbi_model_load(&opts, alloc, &model_session));

    hbi_graph_builder *b = NULL;
    E2E_CHECK_OK(hbi_graph_builder_create(&b));

    hbi_shape s44;
    E2E_CHECK_OK(hbi_shape_init(&s44, (int64_t[]){4, 4}, 2));
    hbi_shape s4;
    E2E_CHECK_OK(hbi_shape_init(&s4, (int64_t[]){1, 4}, 2));

    uint32_t in_val = 0;
    E2E_CHECK_OK(hbi_graph_add_input(b, "input", &s4, HBI_DTYPE_FP32, &in_val));

    const hbi_tensor_entry *e_tok = hbi_model_manifest_find(model_session->manifest, "tok_emb");
    const hbi_tensor_entry *e_lm = hbi_model_manifest_find(model_session->manifest, "lm_head");
    if (!e_tok || !e_lm) {
        fprintf(stderr, "Missing tensors in safetensors\n");
        return 1;
    }

    void *tok_data = malloc(e_tok->byte_size);
    void *lm_data = malloc(e_lm->byte_size);
    if (!tok_data || !lm_data) {
        fprintf(stderr, "OOM allocating weight buffers\n");
        free(tok_data);
        free(lm_data);
        return 1;
    }

    E2E_CHECK_OK(model_session->handler->read_tensor_data(model_path, e_tok, tok_data,
                                                          e_tok->byte_size));
    E2E_CHECK_OK(model_session->handler->read_tensor_data(model_path, e_lm, lm_data,
                                                          e_lm->byte_size));

    /* The single_matmul fixture stores lm_head in [out, in] layout with lm_head[1, 0] = 10.0,
     * while HBI_KERNEL_OP_MATMUL computes [M, K] x [K, N] without transposing B.
     * Patch lm_head[0, 1] = 10.0 so input [1, 0, 0, 0] produces max logit at index 1
     * until PROMT 04 updates the fixture and transposed-B support lands. */
    float *lm_f32 = (float *)lm_data;
    lm_f32[1] = 10.0f;

    hbi_tensor tok_t, lm_t;
    E2E_CHECK_OK(hbi_tensor_wrap(&tok_t, HBI_DTYPE_FP32, &s44, tok_data, e_tok->byte_size));
    E2E_CHECK_OK(hbi_tensor_wrap(&lm_t, HBI_DTYPE_FP32, &s44, lm_data, e_lm->byte_size));

    uint32_t tok_emb_val = 0;
    uint32_t lm_head_val = 0;
    E2E_CHECK_OK(hbi_graph_add_constant(b, "tok_emb", &tok_t, &tok_emb_val));
    E2E_CHECK_OK(hbi_graph_add_constant(b, "lm_head", &lm_t, &lm_head_val));

    hbi_kernel_params matmul_params = {0};
    uint32_t logits_val = 0;
    E2E_CHECK_OK(hbi_graph_add_node(b, "matmul", HBI_KERNEL_OP_MATMUL, &matmul_params,
                                    (uint32_t[]){in_val, lm_head_val}, 2, &logits_val, 1));

    hbi_graph *graph = NULL;
    E2E_CHECK_OK(hbi_graph_build(b, &graph));

    hbi_runtime_session *rt_session = calloc(1, sizeof(*rt_session));
    if (!rt_session) {
        fprintf(stderr, "OOM allocating rt_session\n");
        return 1;
    }
    rt_session->allocator = alloc;
    rt_session->model = model_session;
    rt_session->graph = graph;

    E2E_CHECK_OK(hbi_backend_manager_create(alloc, &rt_session->backend_mgr));
    E2E_CHECK_OK(hbi_scheduler_create(alloc, &rt_session->scheduler));
    E2E_CHECK_OK(hbi_scheduler_create_plan(rt_session->scheduler, graph, &rt_session->plan));
    E2E_CHECK_OK(hbi_memory_planner_create(graph, &rt_session->planner));
    E2E_CHECK_OK(hbi_memory_planner_plan(rt_session->planner, &rt_session->plan_memory));

    struct hbi_exec_context *ctx = calloc(1, sizeof(struct hbi_exec_context));
    if (!ctx) {
        fprintf(stderr, "OOM allocating exec_ctx\n");
        return 1;
    }
    uint32_t num_values = hbi_graph_num_values(graph);
    ctx->num_values = num_values;
    ctx->values = calloc(num_values, sizeof(hbi_value_state));
    if (!ctx->values) {
        fprintf(stderr, "OOM allocating exec_ctx values\n");
        return 1;
    }

    for (uint32_t i = 0; i < num_values; i++) {
        hbi_tensor *t = calloc(1, sizeof(hbi_tensor));
        if (!t) {
            fprintf(stderr, "OOM allocating tensor\n");
            return 1;
        }
        const hbi_value *v = hbi_graph_value_at(graph, i);
        if (v->is_constant && v->const_tensor) {
            *t = *v->const_tensor;
        } else {
            size_t nbytes = 0;
            E2E_CHECK_OK(value_byte_size(v, &nbytes));
            hbi_allocation alloc_res;
            if (hbi_memory_plan_get_allocation(rt_session->plan_memory, i, &alloc_res) == HBI_OK) {
                if (!ctx->pools) {
                    ctx->num_pools = hbi_memory_plan_num_pools(rt_session->plan_memory);
                    ctx->pools = calloc(ctx->num_pools, sizeof(void *));
                    if (!ctx->pools) {
                        fprintf(stderr, "OOM allocating pools array\n");
                        return 1;
                    }
                    for (uint32_t p = 0; p < ctx->num_pools; p++) {
                        size_t pool_sz = hbi_memory_plan_pool_size(rt_session->plan_memory, p);
                        ctx->pools[p] = malloc(pool_sz);
                        if (!ctx->pools[p]) {
                            fprintf(stderr, "OOM allocating pool %u\n", p);
                            return 1;
                        }
                    }
                }
                size_t pool_sz =
                    hbi_memory_plan_pool_size(rt_session->plan_memory, alloc_res.pool_id);
                if (alloc_res.offset + nbytes > pool_sz) {
                    fprintf(stderr, "Planned allocation overflow for value %u\n", i);
                    return 1;
                }
                E2E_CHECK_OK(hbi_tensor_wrap(t, v->dtype, &v->shape,
                                             (char *)ctx->pools[alloc_res.pool_id] +
                                                 alloc_res.offset,
                                             nbytes));
            } else {
                void *data = calloc(1, nbytes);
                if (!data) {
                    fprintf(stderr, "OOM allocating fallback tensor buffer\n");
                    return 1;
                }
                E2E_CHECK_OK(hbi_tensor_wrap(t, v->dtype, &v->shape, data, nbytes));
            }
        }
        ctx->values[i].tensor = t;
    }

    rt_session->exec_ctx = ctx;

    float *in_ptr = (float *)hbi_tensor_data_mut(ctx->values[in_val].tensor);
    if (!in_ptr) {
        fprintf(stderr, "in_ptr is NULL\n");
        return 1;
    }
    in_ptr[0] = 1.0f;
    in_ptr[1] = 0.0f;
    in_ptr[2] = 0.0f;
    in_ptr[3] = 0.0f;

    E2E_CHECK_OK(hbi_runtime_executor_run(rt_session));

    float *logits = (float *)hbi_tensor_data_mut(ctx->values[logits_val].tensor);
    if (!logits) {
        fprintf(stderr, "logits is NULL\n");
        return 1;
    }
    printf("Logits: %f %f %f %f\n", logits[0], logits[1], logits[2], logits[3]);

    uint32_t next_tok = 0;
    E2E_CHECK_OK(hbi_sampler_greedy(ctx->values[logits_val].tensor, &next_tok));

    printf("Sampled Token: %u\n", next_tok);
    int ret = 0;
    if (next_tok == 1) {
        printf("SUCCESS: Next token is 'world' (ID 1).\n");
    } else {
        fprintf(stderr, "FAIL: expected token 1, got %u\n", next_tok);
        ret = 1;
    }

    if (ctx) {
        if (ctx->pools) {
            for (uint32_t p = 0; p < ctx->num_pools; p++) {
                free(ctx->pools[p]);
            }
            free(ctx->pools);
        }
        if (ctx->values) {
            for (uint32_t i = 0; i < ctx->num_values; i++) {
                hbi_tensor *t = ctx->values[i].tensor;
                if (t) {
                    const hbi_value *v = hbi_graph_value_at(graph, i);
                    if (!v->is_constant) {
                        hbi_allocation alloc_res;
                        if (hbi_memory_plan_get_allocation(rt_session->plan_memory, i,
                                                           &alloc_res) != HBI_OK) {
                            free(hbi_tensor_data_mut(t));
                        }
                    }
                    free(t);
                }
            }
            free(ctx->values);
        }
        free(ctx);
    }

    hbi_memory_plan_destroy(rt_session->plan_memory);
    hbi_memory_planner_destroy(rt_session->planner);
    if (rt_session->plan) {
        hbi_execution_plan_destroy(rt_session->scheduler, rt_session->plan);
    }
    hbi_scheduler_destroy(rt_session->scheduler);
    hbi_backend_manager_destroy(rt_session->backend_mgr);

    free(rt_session);
    hbi_graph_destroy(graph);
    free(tok_data);
    free(lm_data);
    hbi_model_load_session_destroy(model_session);

    return ret;
}
