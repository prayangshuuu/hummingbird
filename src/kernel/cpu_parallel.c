/* cpu_parallel.c — Persistent thread-pool parallel-for execution.
 *
 * Design:
 *   - `n_threads == 1` executes directly on the calling thread with zero sync.
 *   - `n_threads > 1` creates an `hbi_threadpool` of `n_threads - 1` persistent
 *     workers once at setup time. Workers pull chunks atomically from `[0, n)`
 *     rounded up to `align_elems` (cache-line granularity) to avoid false sharing
 *     while dynamically balancing across heterogeneous cores (e.g. P/E cores).
 *   - Workers spin briefly between consecutive calls (typical matvec-to-matvec
 *     gap) and sleep on `work_cv` when idle. Completion uses an atomic counter
 *     with alternating `hbi_event` latches so the caller waits without races.
 */
#include "kernel/cpu_parallel.h"

#include "platform/platform.h"
#include "threadpool/threadpool.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define HBI_PARALLEL_SPIN_ITERS 1024
#define HBI_PARALLEL_MAX_THREADS 256

typedef struct worker_slot {
    struct hbi_cpu_parallel *parent;
    int worker_id;
} worker_slot;

struct hbi_cpu_parallel {
    int n_threads;
    int n_workers;
    size_t cacheline_bytes;

    hbi_threadpool *pool;
    worker_slot *slots;

    hbi_mutex *mtx;
    hbi_cond *work_cv;
    hbi_event *done_events[2];

    uint64_t caller_epoch;

    /* Shared dispatch state, padded onto separate cache lines to avoid
     * false sharing between job metadata and hot atomic counters. */
    _Alignas(128) atomic_uint_least64_t epoch;
    atomic_bool stop;
    atomic_int n_sleeping;

    _Alignas(128) atomic_size_t next_chunk;
    _Alignas(128) atomic_int remaining;

    _Alignas(128) hbi_parallel_fn fn;
    void *user;
    size_t total;
    size_t chunk_size;
    size_t num_chunks;
};

static void run_chunks(struct hbi_cpu_parallel *p, int worker_id) {
    hbi_parallel_fn fn = p->fn;
    void *user = p->user;
    size_t total = p->total;
    size_t chunk_size = p->chunk_size;
    size_t num_chunks = p->num_chunks;

    for (;;) {
        size_t c = atomic_fetch_add_explicit(&p->next_chunk, 1u, memory_order_relaxed);
        if (c >= num_chunks) {
            break;
        }
        size_t start = c * chunk_size;
        size_t end = start + chunk_size;
        if (end > total) {
            end = total;
        }
        if (start < end) {
            fn(user, start, end, worker_id);
        }
    }
}

static void worker_loop(void *arg) {
    worker_slot *slot = (worker_slot *)arg;
    struct hbi_cpu_parallel *p = slot->parent;
    int worker_id = slot->worker_id;
    uint64_t next_epoch = 1u;

    for (;;) {
        uint64_t cur = atomic_load_explicit(&p->epoch, memory_order_acquire);
        if (cur < next_epoch && !atomic_load_explicit(&p->stop, memory_order_acquire)) {
            for (int spin = 0; spin < HBI_PARALLEL_SPIN_ITERS; spin++) {
                if (atomic_load_explicit(&p->stop, memory_order_acquire)) {
                    return;
                }
                cur = atomic_load_explicit(&p->epoch, memory_order_acquire);
                if (cur >= next_epoch) {
                    break;
                }
                hbi_cpu_relax();
            }
            if (cur < next_epoch && !atomic_load_explicit(&p->stop, memory_order_acquire)) {
                hbi_mutex_lock(p->mtx);
                atomic_fetch_add_explicit(&p->n_sleeping, 1, memory_order_seq_cst);
                while (atomic_load_explicit(&p->epoch, memory_order_seq_cst) < next_epoch &&
                       !atomic_load_explicit(&p->stop, memory_order_seq_cst)) {
                    hbi_cond_wait(p->work_cv, p->mtx);
                }
                atomic_fetch_sub_explicit(&p->n_sleeping, 1, memory_order_seq_cst);
                hbi_mutex_unlock(p->mtx);
            }
        }

        if (atomic_load_explicit(&p->stop, memory_order_acquire)) {
            return;
        }

        run_chunks(p, worker_id);

        if (atomic_fetch_sub_explicit(&p->remaining, 1, memory_order_acq_rel) == 1) {
            hbi_event_set(p->done_events[next_epoch & 1u]);
        }
        next_epoch++;
    }
}

int hbi_cpu_parallel_default_threads(void) {
    hbi_cpu_info info;
    if (hbi_cpu_query(&info) == HBI_OK && info.physical_cores >= 1) {
        return info.physical_cores;
    }
    return 1;
}

hbi_status hbi_cpu_parallel_create(hbi_cpu_parallel **out, int n_threads) {
    if (!out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "cpu_parallel_create: NULL out");
    }
    *out = NULL;

    if (n_threads <= 0) {
        n_threads = hbi_cpu_parallel_default_threads();
    }
    if (n_threads < 1) {
        n_threads = 1;
    }
    if (n_threads > HBI_PARALLEL_MAX_THREADS) {
        n_threads = HBI_PARALLEL_MAX_THREADS;
    }

    hbi_cpu_info info;
    size_t cacheline = 64u;
    if (hbi_cpu_query(&info) == HBI_OK && info.cacheline_size >= 64u) {
        cacheline = info.cacheline_size;
    }

    hbi_cpu_parallel *p = (hbi_cpu_parallel *)hbi_aligned_alloc(128u, sizeof(*p));
    if (!p) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "cpu_parallel_create: alloc failed");
    }
    memset(p, 0, sizeof(*p));
    p->n_threads = n_threads;
    p->n_workers = n_threads - 1;
    p->cacheline_bytes = cacheline;

    atomic_init(&p->epoch, 0u);
    atomic_init(&p->stop, false);
    atomic_init(&p->n_sleeping, 0);
    atomic_init(&p->next_chunk, 0u);
    atomic_init(&p->remaining, 0);

    if (p->n_workers == 0) {
        *out = p;
        return HBI_OK;
    }

    p->slots = (worker_slot *)calloc((size_t)p->n_workers, sizeof(worker_slot));
    if (!p->slots) {
        hbi_aligned_free(p);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "cpu_parallel_create: slots alloc failed");
    }

    if (hbi_mutex_init(&p->mtx) != HBI_OK || hbi_cond_init(&p->work_cv) != HBI_OK ||
        hbi_event_init(&p->done_events[0], false) != HBI_OK ||
        hbi_event_init(&p->done_events[1], false) != HBI_OK) {
        hbi_cpu_parallel_destroy(p);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "cpu_parallel_create: sync init failed");
    }

    hbi_status st = hbi_threadpool_create(&p->pool, p->n_workers, (size_t)p->n_workers);
    if (st != HBI_OK) {
        hbi_cpu_parallel_destroy(p);
        return st;
    }

    for (int i = 0; i < p->n_workers; i++) {
        p->slots[i].parent = p;
        p->slots[i].worker_id = i + 1;
        st = hbi_threadpool_submit(p->pool, worker_loop, &p->slots[i]);
        if (st != HBI_OK) {
            hbi_cpu_parallel_destroy(p);
            return st;
        }
    }

    *out = p;
    return HBI_OK;
}

void hbi_cpu_parallel_destroy(hbi_cpu_parallel *p) {
    if (!p) {
        return;
    }
    if (p->pool) {
        if (p->mtx && p->work_cv) {
            hbi_mutex_lock(p->mtx);
            atomic_store_explicit(&p->stop, true, memory_order_seq_cst);
            hbi_cond_broadcast(p->work_cv);
            hbi_mutex_unlock(p->mtx);
        } else {
            atomic_store_explicit(&p->stop, true, memory_order_seq_cst);
        }
        hbi_threadpool_destroy(p->pool);
        p->pool = NULL;
    }
    hbi_event_destroy(p->done_events[1]);
    hbi_event_destroy(p->done_events[0]);
    hbi_cond_destroy(p->work_cv);
    hbi_mutex_destroy(p->mtx);
    free(p->slots);
    hbi_aligned_free(p);
}

int hbi_cpu_parallel_threads(const hbi_cpu_parallel *p) {
    return p ? p->n_threads : 1;
}

size_t hbi_cpu_parallel_cacheline_bytes(const hbi_cpu_parallel *p) {
    return p ? p->cacheline_bytes : 64u;
}

void hbi_cpu_parallel_for(hbi_cpu_parallel *p, size_t n, size_t align_elems, hbi_parallel_fn fn,
                          void *user) {
    if (!fn || n == 0u) {
        return;
    }
    if (align_elems == 0u) {
        align_elems = 1u;
    }
    if (!p || p->n_workers <= 0 || n <= align_elems) {
        fn(user, 0u, n, 0);
        return;
    }

    size_t target_chunks = (size_t)p->n_threads * 4u;
    if (target_chunks > n) {
        target_chunks = n;
    }
    size_t raw_chunk = (n + target_chunks - 1u) / target_chunks;
    size_t chunk_size = ((raw_chunk + align_elems - 1u) / align_elems) * align_elems;
    if (chunk_size == 0u) {
        chunk_size = align_elems;
    }
    size_t num_chunks = (n + chunk_size - 1u) / chunk_size;
    if (num_chunks <= 1u) {
        fn(user, 0u, n, 0);
        return;
    }

    uint64_t next_epoch = p->caller_epoch + 1u;
    p->caller_epoch = next_epoch;

    hbi_event_reset(p->done_events[next_epoch & 1u]);

    p->fn = fn;
    p->user = user;
    p->total = n;
    p->chunk_size = chunk_size;
    p->num_chunks = num_chunks;
    atomic_store_explicit(&p->next_chunk, 0u, memory_order_relaxed);
    atomic_store_explicit(&p->remaining, p->n_workers, memory_order_relaxed);

    atomic_store_explicit(&p->epoch, next_epoch, memory_order_seq_cst);
    if (atomic_load_explicit(&p->n_sleeping, memory_order_seq_cst) > 0) {
        hbi_mutex_lock(p->mtx);
        hbi_cond_broadcast(p->work_cv);
        hbi_mutex_unlock(p->mtx);
    }

    run_chunks(p, 0);

    bool done = false;
    for (int spin = 0; spin < HBI_PARALLEL_SPIN_ITERS * 2; spin++) {
        if (atomic_load_explicit(&p->remaining, memory_order_acquire) == 0) {
            done = true;
            break;
        }
        hbi_cpu_relax();
    }
    if (!done) {
        hbi_event_wait(p->done_events[next_epoch & 1u]);
        (void)atomic_load_explicit(&p->remaining, memory_order_acquire);
    }
}
