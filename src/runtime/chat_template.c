/* chat_template.c — Built-in chat templates, auto-detection, and stop tokens (PROMT 20). */
#include "runtime/chat_template.h"

#include "logging/logging.h"
#include "memory/memory.h"
#include "tokenizer/tokenizer.h"

#include <ctype.h>
#include <string.h>

typedef struct ct_writer {
    char *out;
    size_t cap;
    size_t pos;
    bool overflow;
} ct_writer;

static void ct_write_n(ct_writer *w, const char *s, size_t n) {
    if (!s || n == 0u) {
        return;
    }
    if (w->out && w->cap > 0u) {
        size_t avail = (w->pos < w->cap - 1u) ? (w->cap - 1u - w->pos) : 0u;
        size_t copy_n = n < avail ? n : avail;
        if (copy_n > 0u) {
            memcpy(w->out + w->pos, s, copy_n);
        }
        if (copy_n < n) {
            w->overflow = true;
        }
    }
    w->pos += n;
}

static void ct_write_str(ct_writer *w, const char *s) {
    if (s) {
        ct_write_n(w, s, strlen(s));
    }
}

static bool ascii_ieq(const char *a, const char *b) {
    if (!a || !b) {
        return false;
    }
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
            return false;
        }
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static const char *trim_view(const char *s, size_t *out_len) {
    if (!s) {
        *out_len = 0u;
        return "";
    }
    size_t len = strlen(s);
    size_t start = 0u;
    while (start < len && isspace((unsigned char)s[start])) {
        start++;
    }
    while (len > start && isspace((unsigned char)s[len - 1u])) {
        len--;
    }
    *out_len = len - start;
    return s + start;
}

const char *hbi_chat_template_name(hbi_chat_template_id id) {
    switch (id) {
    case HBI_CHAT_TEMPLATE_AUTO:
        return "auto";
    case HBI_CHAT_TEMPLATE_RAW:
        return "raw";
    case HBI_CHAT_TEMPLATE_CHATML:
        return "chatml";
    case HBI_CHAT_TEMPLATE_LLAMA3:
        return "llama3";
    case HBI_CHAT_TEMPLATE_LLAMA2:
        return "llama2";
    case HBI_CHAT_TEMPLATE_ZEPHYR:
        return "zephyr";
    case HBI_CHAT_TEMPLATE_GEMMA:
        return "gemma";
    default:
        return "unknown";
    }
}

hbi_status hbi_chat_template_parse(const char *name, hbi_chat_template_id *out_id) {
    if (!name || !out_id) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "chat_template_parse: NULL arg");
    }
    if (ascii_ieq(name, "auto")) {
        *out_id = HBI_CHAT_TEMPLATE_AUTO;
    } else if (ascii_ieq(name, "raw") || ascii_ieq(name, "none")) {
        *out_id = HBI_CHAT_TEMPLATE_RAW;
    } else if (ascii_ieq(name, "chatml") || ascii_ieq(name, "qwen") || ascii_ieq(name, "qwen2") ||
               ascii_ieq(name, "qwen2.5") || ascii_ieq(name, "qwen3") ||
               ascii_ieq(name, "smollm2")) {
        *out_id = HBI_CHAT_TEMPLATE_CHATML;
    } else if (ascii_ieq(name, "llama3") || ascii_ieq(name, "llama-3")) {
        *out_id = HBI_CHAT_TEMPLATE_LLAMA3;
    } else if (ascii_ieq(name, "llama2") || ascii_ieq(name, "llama-2") ||
               ascii_ieq(name, "mistral") || ascii_ieq(name, "inst")) {
        *out_id = HBI_CHAT_TEMPLATE_LLAMA2;
    } else if (ascii_ieq(name, "zephyr") || ascii_ieq(name, "tinyllama")) {
        *out_id = HBI_CHAT_TEMPLATE_ZEPHYR;
    } else if (ascii_ieq(name, "gemma") || ascii_ieq(name, "gemma2") || ascii_ieq(name, "gemma3")) {
        *out_id = HBI_CHAT_TEMPLATE_GEMMA;
    } else {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "unknown chat template '%s'", name);
    }
    return HBI_OK;
}

hbi_chat_template_id hbi_chat_template_detect(const char *chat_template_str,
                                              const char *architecture) {
    hbi_chat_template_id detected = HBI_CHAT_TEMPLATE_RAW;
    const char *source = "none";

    if (chat_template_str && chat_template_str[0] != '\0') {
        if (strstr(chat_template_str, "<|im_start|>") != NULL) {
            detected = HBI_CHAT_TEMPLATE_CHATML;
            source = "chat_template";
        } else if (strstr(chat_template_str, "<|start_header_id|>") != NULL) {
            detected = HBI_CHAT_TEMPLATE_LLAMA3;
            source = "chat_template";
        } else if (strstr(chat_template_str, "<start_of_turn>") != NULL) {
            detected = HBI_CHAT_TEMPLATE_GEMMA;
            source = "chat_template";
        } else if (strstr(chat_template_str, "<|user|>") != NULL) {
            detected = HBI_CHAT_TEMPLATE_ZEPHYR;
            source = "chat_template";
        } else if (strstr(chat_template_str, "[INST]") != NULL) {
            detected = HBI_CHAT_TEMPLATE_LLAMA2;
            source = "chat_template";
        }
    }

    if (detected == HBI_CHAT_TEMPLATE_RAW && architecture && architecture[0] != '\0') {
        if (ascii_ieq(architecture, "qwen") || ascii_ieq(architecture, "qwen2") ||
            ascii_ieq(architecture, "qwen3") || ascii_ieq(architecture, "smollm2")) {
            detected = HBI_CHAT_TEMPLATE_CHATML;
            source = "architecture";
        } else if (ascii_ieq(architecture, "gemma") || ascii_ieq(architecture, "gemma2") ||
                   ascii_ieq(architecture, "gemma3")) {
            detected = HBI_CHAT_TEMPLATE_GEMMA;
            source = "architecture";
        } else if (ascii_ieq(architecture, "mistral")) {
            detected = HBI_CHAT_TEMPLATE_LLAMA2;
            source = "architecture";
        }
    }

    if (detected == HBI_CHAT_TEMPLATE_RAW) {
        HB_LOG_WARN("chat_template: unknown template (arch='%s'); using raw",
                    architecture ? architecture : "");
    } else {
        HB_LOG_INFO("chat_template: detected '%s' via %s (arch='%s')",
                    hbi_chat_template_name(detected), source, architecture ? architecture : "");
    }
    return detected;
}

const char *hbi_chat_template_default_system(const char *chat_template_str) {
    if (!chat_template_str || chat_template_str[0] == '\0') {
        return NULL;
    }
    static const char *const k_defaults[] = {
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
    };
    for (size_t i = 0u; i < HB_ARRAY_LEN(k_defaults); i++) {
        if (strstr(chat_template_str, k_defaults[i]) != NULL) {
            return k_defaults[i];
        }
    }
    return NULL;
}

bool hbi_chat_template_has_bos(hbi_chat_template_id id) {
    return id == HBI_CHAT_TEMPLATE_LLAMA3 || id == HBI_CHAT_TEMPLATE_LLAMA2;
}

size_t hbi_chat_template_stop_tokens(hbi_chat_template_id id, const hbi_vocabulary *vocab,
                                     uint32_t *out_ids, size_t max_ids) {
    if (!vocab || !out_ids || max_ids == 0u) {
        return 0u;
    }
    const char *candidates[4] = {NULL, NULL, NULL, NULL};
    switch (id) {
    case HBI_CHAT_TEMPLATE_CHATML:
        candidates[0] = "<|im_end|>";
        candidates[1] = "<|endoftext|>";
        break;
    case HBI_CHAT_TEMPLATE_LLAMA3:
        candidates[0] = "<|eot_id|>";
        candidates[1] = "<|end_of_text|>";
        candidates[2] = "<|eom_id|>";
        break;
    case HBI_CHAT_TEMPLATE_LLAMA2:
        candidates[0] = "</s>";
        break;
    case HBI_CHAT_TEMPLATE_ZEPHYR:
        candidates[0] = "</s>";
        candidates[1] = "<|endoftext|>";
        break;
    case HBI_CHAT_TEMPLATE_GEMMA:
        candidates[0] = "<end_of_turn>";
        candidates[1] = "<eos>";
        candidates[2] = "</s>";
        break;
    case HBI_CHAT_TEMPLATE_RAW:
    case HBI_CHAT_TEMPLATE_AUTO:
    default:
        break;
    }

    size_t count = 0u;
    for (size_t i = 0u; i < 4u && candidates[i] != NULL && count < max_ids; i++) {
        hbi_token_id tid = hbi_vocabulary_lookup(vocab, candidates[i]);
        if (tid == HBI_TOKEN_INVALID_ID) {
            continue;
        }
        bool dup = false;
        for (size_t j = 0u; j < count; j++) {
            if (out_ids[j] == tid) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            out_ids[count++] = tid;
        }
    }
    return count;
}

static hbi_status format_chatml(ct_writer *w, const hbi_chat_message *msgs, size_t n,
                                bool add_generation_prompt) {
    for (size_t i = 0u; i < n; i++) {
        const char *role = msgs[i].role ? msgs[i].role : "user";
        const char *content = msgs[i].content ? msgs[i].content : "";
        ct_write_str(w, "<|im_start|>");
        ct_write_str(w, role);
        ct_write_str(w, "\n");
        ct_write_str(w, content);
        ct_write_str(w, "<|im_end|>\n");
    }
    if (add_generation_prompt) {
        ct_write_str(w, "<|im_start|>assistant\n");
    }
    return HBI_OK;
}

static hbi_status format_llama3(ct_writer *w, const hbi_chat_message *msgs, size_t n,
                                bool add_generation_prompt) {
    ct_write_str(w, "<|begin_of_text|>");
    for (size_t i = 0u; i < n; i++) {
        const char *role = msgs[i].role ? msgs[i].role : "user";
        size_t clen = 0u;
        const char *c = trim_view(msgs[i].content, &clen);
        ct_write_str(w, "<|start_header_id|>");
        ct_write_str(w, role);
        ct_write_str(w, "<|end_header_id|>\n\n");
        ct_write_n(w, c, clen);
        ct_write_str(w, "<|eot_id|>");
    }
    if (add_generation_prompt) {
        ct_write_str(w, "<|start_header_id|>assistant<|end_header_id|>\n\n");
    }
    return HBI_OK;
}

static hbi_status format_llama2(ct_writer *w, const hbi_chat_message *msgs, size_t n,
                                bool add_generation_prompt) {
    HB_UNUSED(add_generation_prompt);
    const char *sys_content = NULL;
    size_t start = 0u;
    if (n > 0u && msgs[0].role && strcmp(msgs[0].role, "system") == 0) {
        sys_content = msgs[0].content ? msgs[0].content : "";
        start = 1u;
    }

    if (start == n && sys_content != NULL) {
        ct_write_str(w, "<s>[INST] <<SYS>>\n");
        ct_write_str(w, sys_content);
        ct_write_str(w, "\n<</SYS>>\n\n [/INST]");
        return HBI_OK;
    }

    for (size_t i = start; i < n; i++) {
        const char *role = msgs[i].role ? msgs[i].role : "user";
        size_t clen = 0u;
        const char *c = trim_view(msgs[i].content, &clen);
        if (strcmp(role, "assistant") == 0) {
            ct_write_str(w, " ");
            ct_write_n(w, c, clen);
            ct_write_str(w, " </s>");
        } else {
            ct_write_str(w, "<s>[INST] ");
            if (i == start && sys_content != NULL) {
                ct_write_str(w, "<<SYS>>\n");
                ct_write_str(w, sys_content);
                ct_write_str(w, "\n<</SYS>>\n\n");
            }
            ct_write_n(w, c, clen);
            ct_write_str(w, " [/INST]");
        }
    }
    return HBI_OK;
}

static hbi_status format_zephyr(ct_writer *w, const hbi_chat_message *msgs, size_t n,
                                bool add_generation_prompt) {
    for (size_t i = 0u; i < n; i++) {
        const char *role = msgs[i].role ? msgs[i].role : "user";
        const char *content = msgs[i].content ? msgs[i].content : "";
        ct_write_str(w, "<|");
        ct_write_str(w, role);
        ct_write_str(w, "|>\n");
        ct_write_str(w, content);
        ct_write_str(w, "</s>\n");
    }
    if (add_generation_prompt) {
        ct_write_str(w, "<|assistant|>\n");
    }
    return HBI_OK;
}

static hbi_status format_gemma(ct_writer *w, const hbi_chat_message *msgs, size_t n,
                               bool add_generation_prompt) {
    const char *sys_content = NULL;
    size_t start = 0u;
    if (n > 0u && msgs[0].role && strcmp(msgs[0].role, "system") == 0) {
        sys_content = msgs[0].content ? msgs[0].content : "";
        start = 1u;
    }

    if (start == n && sys_content != NULL) {
        ct_write_str(w, "<start_of_turn>user\n");
        ct_write_str(w, sys_content);
        ct_write_str(w, "<end_of_turn>\n");
    }

    for (size_t i = start; i < n; i++) {
        const char *role = msgs[i].role ? msgs[i].role : "user";
        const char *mapped_role = (strcmp(role, "assistant") == 0) ? "model" : role;
        const char *content = msgs[i].content ? msgs[i].content : "";
        ct_write_str(w, "<start_of_turn>");
        ct_write_str(w, mapped_role);
        ct_write_str(w, "\n");
        if (i == start && sys_content != NULL && strcmp(mapped_role, "user") == 0) {
            ct_write_str(w, sys_content);
            ct_write_str(w, "\n\n");
        }
        ct_write_str(w, content);
        ct_write_str(w, "<end_of_turn>\n");
    }

    if (add_generation_prompt) {
        ct_write_str(w, "<start_of_turn>model\n");
    }
    return HBI_OK;
}

static hbi_status format_raw(ct_writer *w, const hbi_chat_message *msgs, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        if (msgs[i].content) {
            ct_write_str(w, msgs[i].content);
        }
    }
    return HBI_OK;
}

hbi_status hbi_chat_format(hbi_chat_template_id id, const hbi_chat_message *msgs, size_t n,
                           bool add_generation_prompt, char *out, size_t cap, size_t *out_len) {
    if (n > 0u && !msgs) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "chat_format: NULL msgs with n > 0");
    }
    if (!out && cap > 0u) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "chat_format: NULL out with cap > 0");
    }
    if (!out && cap == 0u && !out_len) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "chat_format: NULL out and out_len");
    }

    ct_writer w = {
        .out = out,
        .cap = cap,
        .pos = 0u,
        .overflow = false,
    };

    hbi_status st = HBI_OK;
    switch (id) {
    case HBI_CHAT_TEMPLATE_RAW:
        st = format_raw(&w, msgs, n);
        break;
    case HBI_CHAT_TEMPLATE_CHATML:
        st = format_chatml(&w, msgs, n, add_generation_prompt);
        break;
    case HBI_CHAT_TEMPLATE_LLAMA3:
        st = format_llama3(&w, msgs, n, add_generation_prompt);
        break;
    case HBI_CHAT_TEMPLATE_LLAMA2:
        st = format_llama2(&w, msgs, n, add_generation_prompt);
        break;
    case HBI_CHAT_TEMPLATE_ZEPHYR:
        st = format_zephyr(&w, msgs, n, add_generation_prompt);
        break;
    case HBI_CHAT_TEMPLATE_GEMMA:
        st = format_gemma(&w, msgs, n, add_generation_prompt);
        break;
    case HBI_CHAT_TEMPLATE_AUTO:
    default:
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                            "chat_format: invalid/unresolved template id %d", (int)id);
    }
    if (st != HBI_OK) {
        return st;
    }

    if (out && cap > 0u) {
        size_t nul_pos = (w.pos < cap) ? w.pos : (cap - 1u);
        out[nul_pos] = '\0';
        if (w.pos >= cap) {
            w.overflow = true;
        }
    }
    if (out_len) {
        *out_len = w.pos;
    }
    if (out && w.overflow) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                            "chat_format: buffer capacity %zu too small (need %zu)", cap,
                            w.pos + 1u);
    }
    return HBI_OK;
}

hbi_status hbi_chat_format_with_default(hbi_chat_template_id id, const char *default_system,
                                        const hbi_chat_message *msgs, size_t n,
                                        bool add_generation_prompt, hbi_allocator *alloc, char *out,
                                        size_t cap, size_t *out_len) {
    if (n > 0u && !msgs) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "chat_format_with_default: NULL msgs");
    }
    bool prepend = default_system && default_system[0] != '\0' &&
                   (n == 0u || !msgs[0].role || strcmp(msgs[0].role, "system") != 0);
    if (!prepend) {
        return hbi_chat_format(id, msgs, n, add_generation_prompt, out, cap, out_len);
    }
    size_t eff_n = n + 1u;
    hbi_chat_message stack_msgs[32] = {0};
    hbi_chat_message *heap_msgs = NULL;
    hbi_chat_message *dst = stack_msgs;
    if (eff_n > 32u) {
        hbi_allocator *a = alloc ? alloc : hbi_allocator_system();
        heap_msgs =
            (hbi_chat_message *)hbi_alloc(a, eff_n * sizeof(hbi_chat_message), 8, HBI_MEM_SCRATCH);
        if (!heap_msgs) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "chat_format_with_default: OOM");
        }
        dst = heap_msgs;
    }
    dst[0].role = "system";
    dst[0].content = default_system;
    for (size_t i = 0u; i < n; i++) {
        dst[i + 1u] = msgs[i];
    }
    hbi_status st = hbi_chat_format(id, dst, eff_n, add_generation_prompt, out, cap, out_len);
    if (heap_msgs) {
        hbi_allocator *a = alloc ? alloc : hbi_allocator_system();
        hbi_free(a, heap_msgs);
    }
    return st;
}

const char *hbi_chat_format_turn_end(hbi_chat_template_id id) {
    switch (id) {
    case HBI_CHAT_TEMPLATE_CHATML:
        return "<|im_end|>\n";
    case HBI_CHAT_TEMPLATE_LLAMA3:
        return "<|eot_id|>";
    case HBI_CHAT_TEMPLATE_LLAMA2:
        return " </s>";
    case HBI_CHAT_TEMPLATE_ZEPHYR:
        return "</s>\n";
    case HBI_CHAT_TEMPLATE_GEMMA:
        return "<end_of_turn>\n";
    case HBI_CHAT_TEMPLATE_RAW:
    case HBI_CHAT_TEMPLATE_AUTO:
    default:
        return "";
    }
}

hbi_status hbi_chat_format_turn(hbi_chat_template_id id, const char *system_prompt,
                                const char *user_prompt, bool is_first_turn, char *out, size_t cap,
                                size_t *out_len) {
    if (is_first_turn) {
        hbi_chat_message msgs[2];
        size_t n = 0u;
        if (system_prompt && system_prompt[0] != '\0') {
            msgs[n].role = "system";
            msgs[n].content = system_prompt;
            n++;
        }
        msgs[n].role = "user";
        msgs[n].content = user_prompt ? user_prompt : "";
        n++;
        return hbi_chat_format(id, msgs, n, true, out, cap, out_len);
    }

    if (!out && cap > 0u) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "chat_format_turn: NULL out with cap > 0");
    }
    if (!out && cap == 0u && !out_len) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "chat_format_turn: NULL out and out_len");
    }

    ct_writer w = {.out = out, .cap = cap, .pos = 0u, .overflow = false};
    const char *u = user_prompt ? user_prompt : "";

    switch (id) {
    case HBI_CHAT_TEMPLATE_RAW:
        ct_write_str(&w, u);
        break;
    case HBI_CHAT_TEMPLATE_CHATML:
        ct_write_str(&w, "<|im_start|>user\n");
        ct_write_str(&w, u);
        ct_write_str(&w, "<|im_end|>\n<|im_start|>assistant\n");
        break;
    case HBI_CHAT_TEMPLATE_LLAMA3: {
        size_t ulen = 0u;
        const char *tu = trim_view(u, &ulen);
        ct_write_str(&w, "<|start_header_id|>user<|end_header_id|>\n\n");
        ct_write_n(&w, tu, ulen);
        ct_write_str(&w, "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
        break;
    }
    case HBI_CHAT_TEMPLATE_LLAMA2: {
        size_t ulen = 0u;
        const char *tu = trim_view(u, &ulen);
        ct_write_str(&w, "<s>[INST] ");
        ct_write_n(&w, tu, ulen);
        ct_write_str(&w, " [/INST]");
        break;
    }
    case HBI_CHAT_TEMPLATE_ZEPHYR:
        ct_write_str(&w, "<|user|>\n");
        ct_write_str(&w, u);
        ct_write_str(&w, "</s>\n<|assistant|>\n");
        break;
    case HBI_CHAT_TEMPLATE_GEMMA:
        ct_write_str(&w, "<start_of_turn>user\n");
        ct_write_str(&w, u);
        ct_write_str(&w, "<end_of_turn>\n<start_of_turn>model\n");
        break;
    case HBI_CHAT_TEMPLATE_AUTO:
    default:
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                            "chat_format_turn: invalid/unresolved template id %d", (int)id);
    }

    if (out && cap > 0u) {
        size_t nul_pos = (w.pos < cap) ? w.pos : (cap - 1u);
        out[nul_pos] = '\0';
        if (w.pos >= cap) {
            w.overflow = true;
        }
    }
    if (out_len) {
        *out_len = w.pos;
    }
    if (out && w.overflow) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                            "chat_format_turn: buffer capacity %zu too small (need %zu)", cap,
                            w.pos + 1u);
    }
    return HBI_OK;
}
