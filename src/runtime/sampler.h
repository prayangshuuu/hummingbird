#ifndef HBI_SAMPLER_H
#define HBI_SAMPLER_H

#include "memory/memory.h"
#include "runtime/runtime.h"
#include "tensor/tensor.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hbi_sampler hbi_sampler;

/* Create a reusable sampler preallocated for `vocab_size` (zero per-token allocations).
 *
 * Sampling pipeline order executed inside hbi_sampler_sample():
 *   1. Penalties over accepted token history (HF repetition_penalty, OpenAI presence/frequency).
 *   2. Fast greedy argmax if temperature == 0.0f or top_k == 1 (lowest ID wins ties).
 *   3. Temperature scaling (logit /= temperature).
 *   4. Top-k partial selection (min-heap, O(V + k log k) when top_k > 0 and < V).
 *   5. Softmax with max-subtraction for numerical stability.
 *   6. Top-p (nucleus) cutoff (descending probability sort + cumulative threshold).
 *   7. Min-p cutoff (relative to max candidate probability).
 *   8. Renormalization of remaining candidates.
 *   9. Inverse-CDF categorical draw via deterministic PCG32 RNG seeded from `cfg->seed`.
 */
hbi_status hbi_sampler_create(const hbi_sampler_config *cfg, uint32_t vocab_size,
                              hbi_allocator *allocator, hbi_sampler **out_sampler);

void hbi_sampler_destroy(hbi_sampler *sampler); /* NULL-safe */

/* Clear penalty history and restore deterministic RNG state from original seed. */
void hbi_sampler_reset(hbi_sampler *sampler);

/* Record an accepted token ID into the penalty tracking window. */
hbi_status hbi_sampler_accept(hbi_sampler *sampler, uint32_t token_id);

/* Sample next token ID from 1D/2D FP32 logits without allocating. */
hbi_status hbi_sampler_sample(hbi_sampler *sampler, const hbi_tensor *logits, uint32_t *out_token);

/* Stateless greedy argmax helper (lowest ID breaks ties). */
hbi_status hbi_sampler_greedy(const hbi_tensor *logits, uint32_t *out_token);

#ifdef __cplusplus
}
#endif

#endif /* HBI_SAMPLER_H */
