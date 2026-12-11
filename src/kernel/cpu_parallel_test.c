/* cpu_parallel_test.c — Unit tests for persistent thread-pool parallel_for. */
#include "kernel/cpu_parallel.h"

#include "hbi_test.h"

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct vec_scale_ctx {
    const float *x;
    float *out;
    atomic_int *seen_threads;
} vec_scale_ctx;

static void vec_scale_worker(void *user, size_t start, size_t end, int worker_id) {
    vec_scale_ctx *c = (vec_scale_ctx *)user;
    if (worker_id >= 0 && worker_id < 64) {
        atomic_fetch_add_explicit(&c->seen_threads[worker_id], 1, memory_order_relaxed);
    }
    for (size_t i = start; i < end; i++) {
        float acc = 0.0f;
        for (int k = 1; k <= 8; k++) {
            acc += c->x[i] * (float)k;
        }
        c->out[i] = acc;
    }
}

static void test_parallel_create_and_defaults(void) {
    HBI_CHECK(hbi_cpu_parallel_create(NULL, 1) == HBI_ERR_INVALID_ARG);
    HBI_CHECK(hbi_cpu_parallel_default_threads() >= 1);

    hbi_cpu_parallel *p = NULL;
    HBI_CHECK_EQ_INT(hbi_cpu_parallel_create(&p, 0), HBI_OK);
    HBI_CHECK(hbi_cpu_parallel_threads(p) == hbi_cpu_parallel_default_threads());
    HBI_CHECK(hbi_cpu_parallel_cacheline_bytes(p) >= 64u);
    hbi_cpu_parallel_destroy(p);
    hbi_cpu_parallel_destroy(NULL);
}

static void test_parallel_for_determinism_and_alignment(void) {
    const size_t N = 2049u;
    float *in = (float *)malloc(N * sizeof(float));
    float *ref = (float *)malloc(N * sizeof(float));
    float *out = (float *)malloc(N * sizeof(float));
    HBI_CHECK(in && ref && out);

    for (size_t i = 0; i < N; i++) {
        in[i] = (float)((int)(i % 37u) - 18) * 0.125f;
    }

    atomic_int seen[64];
    for (int i = 0; i < 64; i++) {
        atomic_init(&seen[i], 0);
    }
    vec_scale_ctx ref_ctx = {.x = in, .out = ref, .seen_threads = seen};
    hbi_cpu_parallel *p1 = NULL;
    HBI_CHECK_EQ_INT(hbi_cpu_parallel_create(&p1, 1), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_cpu_parallel_threads(p1), 1);
    hbi_cpu_parallel_for(p1, N, 32u, vec_scale_worker, &ref_ctx);
    hbi_cpu_parallel_destroy(p1);

    const int counts[] = {2, 4, 8};
    for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++) {
        int nt = counts[c];
        hbi_cpu_parallel *p = NULL;
        HBI_CHECK_EQ_INT(hbi_cpu_parallel_create(&p, nt), HBI_OK);
        HBI_CHECK_EQ_INT(hbi_cpu_parallel_threads(p), nt);

        for (int iter = 0; iter < 50; iter++) {
            memset(out, 0, N * sizeof(float));
            vec_scale_ctx ctx = {.x = in, .out = out, .seen_threads = seen};
            size_t align = hbi_cpu_parallel_cacheline_bytes(p) / sizeof(float);
            hbi_cpu_parallel_for(p, N, align, vec_scale_worker, &ctx);
            HBI_CHECK(memcmp(ref, out, N * sizeof(float)) == 0);
        }

        /* Also exercise small range and unaligned granularity (e.g. attention heads). */
        float small_ref[17];
        float small_out[17];
        vec_scale_ctx sref = {.x = in, .out = small_ref, .seen_threads = seen};
        vec_scale_ctx sout = {.x = in, .out = small_out, .seen_threads = seen};
        hbi_cpu_parallel_for(NULL, 17u, 1u, vec_scale_worker, &sref);
        hbi_cpu_parallel_for(p, 17u, 1u, vec_scale_worker, &sout);
        HBI_CHECK(memcmp(small_ref, small_out, sizeof(small_ref)) == 0);

        hbi_cpu_parallel_destroy(p);
    }

    free(in);
    free(ref);
    free(out);
}

int main(void) {
    HBI_TEST_BEGIN("cpu_parallel");
    HBI_RUN(test_parallel_create_and_defaults);
    HBI_RUN(test_parallel_for_determinism_and_alignment);
    return HBI_TEST_END();
}
