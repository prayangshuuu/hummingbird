/* adapter_llama.h — Dense Transformer Adapter (Llama / Mistral / Qwen2 / Qwen3).
 *
 * Registers one dense transformer adapter vtable for architectures:
 *   "llama", "mistral", "qwen2", "qwen3".
 */
#ifndef HB_ADAPTER_LLAMA_H
#define HB_ADAPTER_LLAMA_H

#include "adapter/adapter.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HBI_LLAMA_MAX_LAYERS 256u

/* Register the dense transformer adapter for llama, mistral, qwen2, and qwen3. */
hbi_status hbi_adapter_llama_register(void);

/* Direct access to the primary "llama" adapter vtable. */
const hbi_model_adapter *hbi_adapter_llama_get(void);

/* Bind a single pre-loaded fp32 tensor buffer by HF tensor name (test helper).
 * Caller retains ownership of `data`, which must outlive `fctx`.
 * Similarly, any `hbi_load_session` passed to `adapter->bind_weights(fctx, s)`
 * must outlive `fctx` because F32 tensors borrow zero-copy mapped pointers. */
hbi_status hbi_adapter_llama_bind_weight_raw(hbi_model_context *fctx, const char *name,
                                             const void *data, const hbi_shape *shape);

/* Inspect a bound weight tensor by HF tensor name (NULL if unbound/not found). */
const hbi_tensor *hbi_adapter_llama_get_weight(const hbi_model_context *fctx, const char *name);

/* Inspect per-layer KV cache K/V buffers (layout [max_seq, kv_heads, head_dim]) for tests. */
const float *hbi_adapter_llama_layer_kv_k(const hbi_model_context *fctx, uint32_t layer);
const float *hbi_adapter_llama_layer_kv_v(const hbi_model_context *fctx, uint32_t layer);

/* Derived model feature flags recorded during weight binding. */
typedef struct hbi_llama_feature_flags {
    bool has_qkv_bias;
    bool has_qk_norm;
    bool tied_embeddings;
} hbi_llama_feature_flags;

hbi_status hbi_adapter_llama_get_flags(const hbi_model_context *fctx, hbi_llama_feature_flags *out);

/* Configure worker thread count on a Llama context (<= 0 = auto physical cores,
 * 1 = exact single-threaded path). */
hbi_status hbi_adapter_llama_set_threads(hbi_model_context *fctx, int n_threads);

/* Override effective prefill chunk size (1..preallocated cap, default 256).
 * Primarily for testing chunk boundaries without reallocating scratch. */
hbi_status hbi_adapter_llama_set_batch_size(hbi_model_context *fctx, uint32_t n_batch);

#ifdef __cplusplus
}
#endif

#endif /* HB_ADAPTER_LLAMA_H */
