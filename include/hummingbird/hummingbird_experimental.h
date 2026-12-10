/* hummingbird_experimental.h — opt-in, UNSTABLE public API.
 *
 * Symbols here are prefixed `hb_x_` and may change or be removed in any release
 * without a major-version bump (see ADR DD-014). Include only if you accept
 * that. Promotion to the stable surface (<hummingbird/hummingbird.h>) happens
 * via an ADR once a feature has proven itself.
 */
#ifndef HUMMINGBIRD_EXPERIMENTAL_H
#define HUMMINGBIRD_EXPERIMENTAL_H

#include <hummingbird/hummingbird.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 1 if this build includes any experimental features, else 0. */
int hb_x_available(void);

/* Tokenize `text` using `m`'s loaded tokenizer (or raw bytes if none). */
hb_status hb_x_tokenize(const hb_model *m, const char *text, int add_special_tokens,
                        uint32_t *out_ids, uint32_t max_ids, uint32_t *out_count);

/* Format `msgs[0..n-1]` using `m`'s auto-detected chat template. */
hb_status hb_x_chat_format(const hb_model *m, const hb_chat_message *msgs, size_t n,
                           int add_generation_prompt, char *out, size_t cap, size_t *out_len);

/* Run greedy/configured generation from `in_ids[0..n_in-1]`, capturing generated
 * token IDs in `out_ids[0..max_new-1]` and optionally the post-prompt logits
 * snapshot in `out_first_logits[0..logits_cap-1]`. */
hb_status hb_x_generate_ids(hb_session *s, const uint32_t *in_ids, uint32_t n_in,
                            const hb_generate_params *p, uint32_t *out_ids, uint32_t *out_n,
                            float *out_first_logits, uint32_t logits_cap, uint32_t *out_vocab);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* HUMMINGBIRD_EXPERIMENTAL_H */
