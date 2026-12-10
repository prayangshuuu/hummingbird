/* chat_template.h — Built-in chat templates, auto-detection, and stop tokens (PROMT 20).
 *
 * Formats multi-turn conversations into model-expected prompt strings without
 * requiring a Jinja2 interpreter.
 */
#ifndef HB_RUNTIME_CHAT_TEMPLATE_H
#define HB_RUNTIME_CHAT_TEMPLATE_H

#include "common/common.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hbi_allocator hbi_allocator;
typedef struct hbi_vocabulary hbi_vocabulary;

typedef enum hbi_chat_template_id {
    HBI_CHAT_TEMPLATE_AUTO = 0, /* resolve from tokenizer chat_template / architecture */
    HBI_CHAT_TEMPLATE_RAW,
    HBI_CHAT_TEMPLATE_CHATML,
    HBI_CHAT_TEMPLATE_LLAMA3,
    HBI_CHAT_TEMPLATE_LLAMA2,
    HBI_CHAT_TEMPLATE_ZEPHYR,
    HBI_CHAT_TEMPLATE_GEMMA,
    HBI_CHAT_TEMPLATE_COUNT
} hbi_chat_template_id;

typedef struct hbi_chat_message {
    const char *role;
    const char *content;
} hbi_chat_message;

/* Format `msgs[0..n-1]` using template `id` into `out[0..cap-1]`.
 * Supports size-query mode when out == NULL && cap == 0 (writes required byte
 * length excluding NUL into *out_len and returns HBI_OK). */
hbi_status hbi_chat_format(hbi_chat_template_id id, const hbi_chat_message *msgs, size_t n,
                           bool add_generation_prompt, char *out, size_t cap, size_t *out_len);

/* Format `msgs[0..n-1]`, prepending `default_system` as a leading system message when
 * non-empty and `msgs[0].role` is not already "system". */
hbi_status hbi_chat_format_with_default(hbi_chat_template_id id, const char *default_system,
                                        const hbi_chat_message *msgs, size_t n,
                                        bool add_generation_prompt, hbi_allocator *alloc, char *out,
                                        size_t cap, size_t *out_len);

/* Format a single incremental chat turn for KV-reusing multi-turn chat:
 *   - is_first_turn=true: formats optional system_prompt + user_prompt + gen prompt.
 *   - is_first_turn=false: formats ONLY user_prompt + gen prompt (no BOS, no system). */
hbi_status hbi_chat_format_turn(hbi_chat_template_id id, const char *system_prompt,
                                const char *user_prompt, bool is_first_turn, char *out, size_t cap,
                                size_t *out_len);

/* Assistant end-of-turn suffix required after generated assistant text before the
 * next user turn (e.g. "<|im_end|>\n", "<|eot_id|>", " </s>", "</s>\n", "<end_of_turn>\n"). */
const char *hbi_chat_format_turn_end(hbi_chat_template_id id);

/* Stable lowercase name ("raw", "chatml", "llama3", "llama2", "zephyr", "gemma"). */
const char *hbi_chat_template_name(hbi_chat_template_id id);

/* Parse a CLI/API template name ("auto", "chatml", "llama3", "llama2", "mistral",
 * "zephyr", "tinyllama", "gemma", "raw"). Case-insensitive. */
hbi_status hbi_chat_template_parse(const char *name, hbi_chat_template_id *out_id);

/* Auto-detect template from tokenizer_config.json `chat_template` string with
 * model `architecture` fallback. Logs selection; warns and returns RAW if unknown. */
hbi_chat_template_id hbi_chat_template_detect(const char *chat_template_str,
                                              const char *architecture);

/* Return the model's hardcoded default system prompt from `chat_template_str`
 * (e.g. Qwen2.5 / SmolLM2), or NULL if none is specified. */
const char *hbi_chat_template_default_system(const char *chat_template_str);

/* True when the formatted output already begins with the model family's BOS token
 * (e.g. "<|begin_of_text|>" for Llama-3, "<s>" for Llama-2) so encode must not double-add BOS. */
bool hbi_chat_template_has_bos(hbi_chat_template_id id);

/* Resolve template-specific stop token IDs through `vocab` into `out_ids[0..max_ids-1]`.
 * Returns the number of resolved IDs written. */
size_t hbi_chat_template_stop_tokens(hbi_chat_template_id id, const hbi_vocabulary *vocab,
                                     uint32_t *out_ids, size_t max_ids);

#ifdef __cplusplus
}
#endif

#endif /* HB_RUNTIME_CHAT_TEMPLATE_H */
