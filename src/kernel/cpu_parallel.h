/* cpu_parallel.h — Persistent thread-pool parallel-for helper for CPU kernels.
 *
 * Core-public header for the `kernel` module (layer 4). Builds on
 * `hbi_threadpool` and `hbi_platform` synchronization primitives so per-matvec
 * dispatch has minimal overhead without spawning threads per call.
 */
#ifndef HB_KERNEL_CPU_PARALLEL_H
#define HB_KERNEL_CPU_PARALLEL_H

#include "common/common.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hbi_cpu_parallel hbi_cpu_parallel;

/* Parallel range callback: execute indices [start, end) on `worker_id`
 * (0 = calling thread, 1..n_threads-1 = worker threads). */
typedef void (*hbi_parallel_fn)(void *user, size_t start, size_t end, int worker_id);

/* Return the default thread count (physical cores from hbi_cpu_query, >= 1). */
int hbi_cpu_parallel_default_threads(void);

/* Create a persistent parallel execution context with `n_threads` total threads
 * (<= 0 uses hbi_cpu_parallel_default_threads(); 1 runs everything inline). */
hbi_status hbi_cpu_parallel_create(hbi_cpu_parallel **out, int n_threads);

/* Stop persistent workers, destroy the underlying pool, and free `p`. NULL-safe. */
void hbi_cpu_parallel_destroy(hbi_cpu_parallel *p);

/* Effective thread count (>= 1). Returns 1 if `p` is NULL. */
int hbi_cpu_parallel_threads(const hbi_cpu_parallel *p);

/* Detected CPU cacheline size in bytes (at least 64). */
size_t hbi_cpu_parallel_cacheline_bytes(const hbi_cpu_parallel *p);

/* Execute `fn(user, start, end, worker_id)` over [0, n) using cache-line-aligned
 * chunks (`align_elems` elements per chunk boundary; 0/1 = no extra alignment).
 * The calling thread participates as worker_id 0 and blocks until all chunks
 * complete. If `p == NULL`, `n_threads <= 1`, or `n <= align_elems`, runs
 * synchronously on the calling thread. */
void hbi_cpu_parallel_for(hbi_cpu_parallel *p, size_t n, size_t align_elems, hbi_parallel_fn fn,
                          void *user);

#ifdef __cplusplus
}
#endif

#endif /* HB_KERNEL_CPU_PARALLEL_H */
