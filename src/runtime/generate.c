/* generate.c — Prefill + autoregressive decode loop driven via adapter forward.
 *
 * Pipeline executed per generate call:
 *  1. Guard: validate session, cancellation flag, model, adapter->forward/reset,
 *     bound model_ctx, and logits buffer.
 *  2. Context mode: reset adapter KV/state when keep_context is false, or
 *     continue appending from s->n_past when keep_context is true.
 *  3. Encode: use hbi_tokenizer_manager_encode when tok_mgr is present; without
 *     a tokenizer, reject empty prompts with HBI_ERR_INVALID_ARG and otherwise
 *     map raw prompt bytes directly to token IDs.
 *  4. Prefill: run adapter->forward(prompt_ids, n, start_pos=s->n_past) and
 *     advance s->n_past += n.
 *  5. Decode loop (up to max_new_tokens):
 *     a. Check cancellation flag and max_new_tokens limit.
 *     b. Sample next_token from the wrapped [vocab] logits tensor via
 *        hbi_sampler_greedy (status checked).
 *     c. Stop cleanly if next_token matches any ID in the resolved EOS set.
 *     d. Decode token via hbi_tokenizer_manager_decode_incremental (or "<id>"
 *        fallback when no tokenizer is attached) and invoke callback.
 *     e. Re-check cancellation; stop cleanly with HBI_STOP_CONTEXT_FULL when
 *        s->n_past reaches max_seq; otherwise call adapter->forward(&next_token,
 *        1, s->n_past) and advance s->n_past.
 *  6. Record prefill/decode counts, monotonic nanosecond timings, and stop reason.
 */
#include "runtime/generate.h"

#include "platform/platform.h"
#include "runtime/chat_template.h"
#include "runtime/runtime_internal.h"
#include "runtime/sampler.h"
#include "tokenizer/tokenizer_hf.h"

#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

typedef struct text_cb_bridge {
    void (*on_text)(const char *text, void *ud);
    void *ud;
} text_cb_bridge;

static void forward_text_cb(uint32_t token_id, const char *text, void *ud) {
    HB_UNUSED(token_id);
    text_cb_bridge *bridge = (text_cb_bridge *)ud;
    if (bridge && bridge->on_text && text && text[0] != '\0') {
        bridge->on_text(text, bridge->ud);
    }
}

static bool is_eos_token(const hbi_runtime_session *s, uint32_t tok) {
    for (uint32_t i = 0; i < s->eos_count; i++) {
        if (s->eos_list[i] == tok) {
            return true;
        }
    }
    return false;
}

static hbi_status validate_generate_session(hbi_runtime_session *s) {
    if (!s) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "generate: NULL session");
    }
    if (atomic_load_explicit(&s->cancel_flag, memory_order_acquire)) {
        s->stats.stop_reason = HBI_STOP_CANCELLED;
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "generate: session is cancelled");
    }
    if (!s->model || !s->adapter || !s->model_ctx) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "generate: session has no model or adapter");
    }
    if (!s->adapter->forward || !s->adapter->reset) {
        return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0,
                           "generate: adapter does not support direct forward");
    }
    if (!s->logits || s->logits_vocab == 0) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "generate: logits buffer unavailable");
    }
    return HBI_OK;
}

hbi_status hbi_runtime_generate_tokens(
    hbi_runtime_session *s, const uint32_t *prompt_tokens, uint32_t n_prompt,
    void (*on_token)(uint32_t token_id, const char *text, void *ud), void *user_data) {
    hbi_status st = validate_generate_session(s);
    if (st != HBI_OK) {
        return st;
    }
    if (!prompt_tokens || n_prompt == 0) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "generate: empty prompt");
    }

    memset(&s->stats, 0, sizeof(s->stats));

    if (!s->config.keep_context) {
        st = s->adapter->reset(s->model_ctx);
        if (st != HBI_OK) {
            return st;
        }
        s->n_past = 0;
        hbi_sampler_reset(s->sampler);
    }

    uint32_t max_seq = s->descriptor.max_seq_length;
    if (max_seq == 0 || s->n_past >= max_seq || n_prompt > max_seq - s->n_past) {
        s->stats.stop_reason = HBI_STOP_CONTEXT_FULL;
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                            "generate: prompt (%u tokens at n_past=%u) exceeds max_seq=%u",
                            n_prompt, s->n_past, max_seq);
    }

    uint64_t t_pre0 = hbi_time_monotonic_ns();
    st = s->adapter->forward(s->model_ctx, prompt_tokens, n_prompt, s->n_past, s->logits);
    s->stats.prefill_time_ns = hbi_time_monotonic_ns() - t_pre0;
    if (st != HBI_OK) {
        return st;
    }
    s->n_past += n_prompt;
    s->prefill_tokens = n_prompt;
    s->stats.prefill_tokens = n_prompt;

    if (s->sampler) {
        for (uint32_t i = 0; i < n_prompt; i++) {
            st = hbi_sampler_accept(s->sampler, prompt_tokens[i]);
            if (st != HBI_OK) {
                return st;
            }
        }
    }

    hbi_decode_state *dec_state = NULL;
    if (s->tok_mgr) {
        st = hbi_decode_state_create(&dec_state, s->allocator);
        if (st != HBI_OK) {
            return st;
        }
    }

    hbi_shape logits_shape = {.rank = 1, .dims = {(int64_t)s->logits_vocab}};
    hbi_tensor logits_view;
    st = hbi_tensor_wrap(&logits_view, HBI_DTYPE_FP32, &logits_shape, s->logits,
                         (size_t)s->logits_vocab * sizeof(float));
    if (st != HBI_OK) {
        hbi_decode_state_destroy(dec_state);
        return st;
    }

    uint32_t max_new = s->config.max_new_tokens;
    uint32_t generated = 0u;
    char text_buf[512];
    uint64_t t_dec0 = hbi_time_monotonic_ns();

    for (;;) {
        if (atomic_load_explicit(&s->cancel_flag, memory_order_acquire)) {
            s->stats.stop_reason = HBI_STOP_CANCELLED;
            break;
        }
        if (max_new > 0 && generated >= max_new) {
            s->stats.stop_reason = HBI_STOP_LENGTH;
            break;
        }

        uint32_t next_token = 0;
        if (s->sampler) {
            st = hbi_sampler_sample(s->sampler, &logits_view, &next_token);
        } else {
            st = hbi_sampler_greedy(&logits_view, &next_token);
        }
        if (st != HBI_OK) {
            s->stats.decode_time_ns = hbi_time_monotonic_ns() - t_dec0;
            hbi_decode_state_destroy(dec_state);
            return st;
        }

        if (is_eos_token(s, next_token)) {
            s->stats.stop_reason = HBI_STOP_EOS;
            break;
        }

        if (s->sampler) {
            st = hbi_sampler_accept(s->sampler, next_token);
            if (st != HBI_OK) {
                s->stats.decode_time_ns = hbi_time_monotonic_ns() - t_dec0;
                hbi_decode_state_destroy(dec_state);
                return st;
            }
        }

        text_buf[0] = '\0';
        size_t text_len = 0u;
        if (s->tok_mgr && dec_state) {
            st = hbi_tokenizer_manager_decode_incremental(s->tok_mgr, dec_state, next_token,
                                                          text_buf, sizeof(text_buf), &text_len);
            if (st != HBI_OK) {
                s->stats.decode_time_ns = hbi_time_monotonic_ns() - t_dec0;
                hbi_decode_state_destroy(dec_state);
                return st;
            }
        } else {
            text_len = (size_t)snprintf(text_buf, sizeof(text_buf), "<%u>", next_token);
        }

        if (on_token) {
            on_token(next_token, text_buf, user_data);
        }

        ++generated;
        s->stats.generated_tokens = generated;
        ++s->total_tokens_generated;

        if (atomic_load_explicit(&s->cancel_flag, memory_order_acquire)) {
            s->stats.stop_reason = HBI_STOP_CANCELLED;
            break;
        }
        if (s->n_past >= max_seq) {
            s->stats.stop_reason = HBI_STOP_CONTEXT_FULL;
            break;
        }

        st = s->adapter->forward(s->model_ctx, &next_token, 1u, s->n_past, s->logits);
        if (st != HBI_OK) {
            s->stats.decode_time_ns = hbi_time_monotonic_ns() - t_dec0;
            hbi_decode_state_destroy(dec_state);
            return st;
        }
        ++s->n_past;
    }

    if (s->tok_mgr && dec_state) {
        size_t flush_len = 0u;
        if (hbi_tokenizer_manager_decode_flush(s->tok_mgr, dec_state, text_buf, sizeof(text_buf),
                                               &flush_len) == HBI_OK &&
            flush_len > 0u && on_token) {
            on_token(HBI_TOKEN_INVALID_ID, text_buf, user_data);
        }
    }

    s->stats.decode_time_ns = hbi_time_monotonic_ns() - t_dec0;
    hbi_decode_state_destroy(dec_state);
    return HBI_OK;
}

static bool prompt_already_has_bos(const hbi_runtime_session *s, const char *prompt) {
    if (!prompt || prompt[0] == '\0') {
        return false;
    }
    const hbi_hf_tokenizer_spec *spec = hbi_tokenizer_hf_from_manager(s->tok_mgr);
    if (spec) {
        const char *bos = NULL;
        if (spec->post_has_bos && spec->post_bos_token) {
            bos = spec->post_bos_token;
        } else if (spec->cfg_add_bos_token && spec->cfg_bos_token) {
            bos = spec->cfg_bos_token;
        }
        if (bos && bos[0] != '\0' && strncmp(prompt, bos, strlen(bos)) == 0) {
            return true;
        }
    }
    if (strncmp(prompt, "<|begin_of_text|>", 17u) == 0 || strncmp(prompt, "<s>", 3u) == 0) {
        return true;
    }
    return false;
}

hbi_status hbi_runtime_generate_with_options(hbi_runtime_session *s, const char *prompt,
                                             bool add_special_tokens,
                                             void (*on_text)(const char *text, void *ud),
                                             void *user_data) {
    hbi_status st = validate_generate_session(s);
    if (st != HBI_OK) {
        return st;
    }

    if (!prompt || (!s->tok_mgr && prompt[0] == '\0')) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "generate: empty prompt without tokenizer");
    }

    hbi_token_sequence *prompt_seq = NULL;
    st = hbi_token_sequence_create(&prompt_seq, s->allocator);
    if (st != HBI_OK) {
        return st;
    }

    if (s->tok_mgr) {
        st = hbi_tokenizer_manager_encode_with_options(s->tok_mgr, prompt, strlen(prompt),
                                                       add_special_tokens, true, prompt_seq);
        if (st != HBI_OK) {
            hbi_token_sequence_destroy(prompt_seq);
            return st;
        }
    } else {
        size_t len = strlen(prompt);
        for (size_t i = 0; i < len; i++) {
            uint32_t tok = (uint32_t)(uint8_t)prompt[i];
            if (tok >= s->descriptor.vocab_size) {
                hbi_token_sequence_destroy(prompt_seq);
                return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                                    "generate: byte token %u >= vocab_size %u", tok,
                                    s->descriptor.vocab_size);
            }
            st = hbi_token_sequence_append(prompt_seq, tok);
            if (st != HBI_OK) {
                hbi_token_sequence_destroy(prompt_seq);
                return st;
            }
        }
    }

    uint32_t n_prompt = hbi_token_sequence_count(prompt_seq);
    const uint32_t *ids = hbi_token_sequence_data(prompt_seq);
    text_cb_bridge bridge = {.on_text = on_text, .ud = user_data};
    st = hbi_runtime_generate_tokens(s, ids, n_prompt, forward_text_cb, &bridge);
    hbi_token_sequence_destroy(prompt_seq);
    return st;
}

hbi_status hbi_runtime_generate(hbi_runtime_session *s, const char *prompt,
                                void (*on_text)(const char *text, void *ud), void *user_data) {
    hbi_status st = validate_generate_session(s);
    if (st != HBI_OK) {
        return st;
    }
    bool add_special = !prompt_already_has_bos(s, prompt);
    return hbi_runtime_generate_with_options(s, prompt, add_special, on_text, user_data);
}

hbi_status hbi_runtime_generate_chat(hbi_runtime_session *s, const hbi_chat_message *msgs,
                                     size_t n_msgs, bool add_generation_prompt,
                                     void (*on_text)(const char *text, void *ud), void *user_data) {
    hbi_status st = validate_generate_session(s);
    if (st != HBI_OK) {
        return st;
    }
    size_t need = 0u;
    st = hbi_chat_format_with_default(s->chat_template, s->default_system_prompt, msgs, n_msgs,
                                      add_generation_prompt, s->allocator, NULL, 0u, &need);
    if (st != HBI_OK) {
        return st;
    }
    char *formatted = (char *)hbi_alloc(s->allocator, need + 1u, 0, HBI_MEM_SCRATCH);
    if (!formatted) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "generate_chat: format OOM");
    }
    st = hbi_chat_format_with_default(s->chat_template, s->default_system_prompt, msgs, n_msgs,
                                      add_generation_prompt, s->allocator, formatted, need + 1u,
                                      &need);
    if (st != HBI_OK) {
        hbi_free(s->allocator, formatted);
        return st;
    }
    /* Match HF apply_chat_template(tokenize=True): chat templates embed BOS explicitly if needed.
     */
    st = hbi_runtime_generate_with_options(s, formatted, false, on_text, user_data);
    hbi_free(s->allocator, formatted);
    return st;
}
