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

/* Bind a single pre-loaded fp32 tensor buffer by HF tensor name (test helper). */
hbi_status hbi_adapter_llama_bind_weight_raw(hbi_model_context *fctx, const char *name,
                                             const void *data, const hbi_shape *shape);

#ifdef __cplusplus
}
#endif

#endif /* HB_ADAPTER_LLAMA_H */
