/* sampler.c — Stateful deterministic LLM token sampler (PROMT 14).
 *
 * Pipeline order inside hbi_sampler_sample():
 *   1. Penalties (HF repetition_penalty, presence_penalty, frequency_penalty)
 *   2. Greedy fast path (temperature == 0.0f or top_k == 1)
 *   3. Temperature scaling
 *   4. Top-k partial selection (min-heap, O(V + k log k) without sorting full vocab)
 *   5. Max-subtracted softmax
 *   6. Top-p (nucleus) cutoff
 *   7. Min-p cutoff
 *   8. Renormalize
 *   9. Inverse-CDF draw with PCG32 RNG
 *
 * All scratch buffers are allocated once in hbi_sampler_create(); hbi_sampler_sample()
 * and hbi_sampler_accept() perform zero heap allocations.
 */
#include "runtime/sampler.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

typedef struct pcg32_rng {
    uint64_t state;
    uint64_t inc;
} pcg32_rng;

static uint32_t pcg32_next_u32(pcg32_rng *rng) {
    uint64_t oldstate = rng->state;
    rng->state = oldstate * 6364136223846793005ULL + rng->inc;
    uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = (uint32_t)(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
}

static float pcg32_next_f32(pcg32_rng *rng) {
    return (float)(pcg32_next_u32(rng) >> 8u) * (1.0f / 16777216.0f);
}

static void pcg32_seed(pcg32_rng *rng, uint64_t seed) {
    rng->state = 0ULL;
    rng->inc = ((seed ^ 0x9E3779B97F4A7C15ULL) << 1u) | 1ULL;
    (void)pcg32_next_u32(rng);
    rng->state += seed + 0xA02BD1A65D821E3BULL;
    (void)pcg32_next_u32(rng);
}

struct hbi_sampler {
    hbi_allocator *allocator;
    hbi_sampler_config config;
    uint32_t vocab_size;
    pcg32_rng rng;

    /* Preallocated vocab-sized scratch (owned). */
    float *work_logits;
    float *cand_vals;
    uint32_t *cand_ids;

    /* Penalty tracking (counts over sliding window or full session). */
    uint32_t *token_counts;
    uint32_t *history;
    uint32_t history_cap;
    uint32_t history_len;
    uint32_t history_head;
};

static hbi_sampler_config normalize_config(const hbi_sampler_config *in) {
    hbi_sampler_config cfg;
    if (in) {
        cfg = *in;
    } else {
        memset(&cfg, 0, sizeof(cfg));
    }
    if (cfg.temperature < 0.0f) {
        cfg.temperature = 0.0f;
    }
    if (cfg.top_p <= 0.0f || cfg.top_p > 1.0f) {
        cfg.top_p = 1.0f;
    }
    if (cfg.min_p < 0.0f) {
        cfg.min_p = 0.0f;
    }
    if (cfg.repetition_penalty <= 0.0f) {
        cfg.repetition_penalty = 1.0f;
    }
    return cfg;
}

/* Extract the last row vector of FP32 logits from a 1D/2D+ tensor. */
static hbi_status extract_last_row(const hbi_tensor *logits, const float **out_row,
                                   uint32_t *out_vocab) {
    if (!logits || !out_row || !out_vocab) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "sampler: NULL arg");
    }
    if (hbi_tensor_dtype(logits) != HBI_DTYPE_FP32) {
        return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "sampler: only FP32 logits supported");
    }
    int64_t num_elements = 0;
    hbi_status st = hbi_shape_elem_count(hbi_tensor_shape(logits), &num_elements);
    if (st != HBI_OK || num_elements <= 0) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "sampler: empty logits tensor");
    }
    const float *data = (const float *)hbi_tensor_cdata(logits);
    if (!data) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "sampler: logits tensor has NULL data");
    }
    const hbi_shape *shape = hbi_tensor_shape(logits);
    int64_t vocab = num_elements;
    if (shape->rank >= 2) {
        vocab = shape->dims[shape->rank - 1];
    }
    if (vocab <= 0 || vocab > UINT32_MAX) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "sampler: invalid vocab shape");
    }
    *out_row = data + (num_elements - vocab);
    *out_vocab = (uint32_t)vocab;
    return HBI_OK;
}

/* ── Top-k min-heap helpers ──────────────────────────────────────────────── */

static inline bool heap_less(float va, uint32_t ia, float vb, uint32_t ib) {
    /* Min-heap ordered by value ascending; break exact ties so smaller id beats larger id
     * (meaning larger id is considered "less" and evicted first). */
    if (va != vb) {
        return va < vb;
    }
    return ia > ib;
}

static void heap_sift_down(float *vals, uint32_t *ids, size_t n, size_t idx) {
    for (;;) {
        size_t left = 2u * idx + 1u;
        size_t right = left + 1u;
        size_t smallest = idx;
        if (left < n && heap_less(vals[left], ids[left], vals[smallest], ids[smallest])) {
            smallest = left;
        }
        if (right < n && heap_less(vals[right], ids[right], vals[smallest], ids[smallest])) {
            smallest = right;
        }
        if (smallest == idx) {
            break;
        }
        float tv = vals[idx];
        vals[idx] = vals[smallest];
        vals[smallest] = tv;
        uint32_t ti = ids[idx];
        ids[idx] = ids[smallest];
        ids[smallest] = ti;
        idx = smallest;
    }
}

/* Descending heapsort over (vals[0..n-1], ids[0..n-1]) — worst-case O(n log n), zero alloc. */
static void sort_candidates_desc(float *vals, uint32_t *ids, uint32_t n) {
    if (n <= 1u) {
        return;
    }
    /* Min-heap puts smallest element at root; popping to end yields descending order. */
    for (size_t i = n / 2u; i > 0u; i--) {
        heap_sift_down(vals, ids, n, i - 1u);
    }
    for (size_t end = n - 1u; end > 0u; end--) {
        float tv = vals[0];
        vals[0] = vals[end];
        vals[end] = tv;
        uint32_t ti = ids[0];
        ids[0] = ids[end];
        ids[end] = ti;
        heap_sift_down(vals, ids, end, 0u);
    }
}

/* ── Lifecycle ───────────────────────────────────────────────────────────── */

hbi_status hbi_sampler_create(const hbi_sampler_config *cfg, uint32_t vocab_size,
                              hbi_allocator *allocator, hbi_sampler **out_sampler) {
    if (!allocator || !out_sampler || vocab_size == 0) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "sampler_create: invalid arg");
    }
    *out_sampler = NULL;

    hbi_sampler *s = (hbi_sampler *)hbi_alloc(allocator, sizeof(hbi_sampler), 16, HBI_MEM_GENERAL);
    if (!s) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "sampler_create: struct alloc");
    }
    memset(s, 0, sizeof(*s));
    s->allocator = allocator;
    s->config = normalize_config(cfg);
    s->vocab_size = vocab_size;
    pcg32_seed(&s->rng, s->config.seed);

    s->work_logits =
        (float *)hbi_alloc(allocator, (size_t)vocab_size * sizeof(float), 64, HBI_MEM_SCRATCH);
    s->cand_vals =
        (float *)hbi_alloc(allocator, (size_t)vocab_size * sizeof(float), 64, HBI_MEM_SCRATCH);
    s->cand_ids = (uint32_t *)hbi_alloc(allocator, (size_t)vocab_size * sizeof(uint32_t), 64,
                                        HBI_MEM_SCRATCH);
    s->token_counts = (uint32_t *)hbi_alloc(allocator, (size_t)vocab_size * sizeof(uint32_t), 64,
                                            HBI_MEM_GENERAL);
    if (!s->work_logits || !s->cand_vals || !s->cand_ids || !s->token_counts) {
        hbi_sampler_destroy(s);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "sampler_create: scratch alloc");
    }
    memset(s->token_counts, 0, (size_t)vocab_size * sizeof(uint32_t));

    if (s->config.penalty_last_n > 0u) {
        s->history_cap = s->config.penalty_last_n;
        s->history = (uint32_t *)hbi_alloc(allocator, (size_t)s->history_cap * sizeof(uint32_t), 8,
                                           HBI_MEM_GENERAL);
        if (!s->history) {
            hbi_sampler_destroy(s);
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "sampler_create: history alloc");
        }
        memset(s->history, 0, (size_t)s->history_cap * sizeof(uint32_t));
    }

    *out_sampler = s;
    return HBI_OK;
}

void hbi_sampler_destroy(hbi_sampler *s) {
    if (!s) {
        return;
    }
    hbi_allocator *a = s->allocator;
    hbi_free(a, s->work_logits);
    hbi_free(a, s->cand_vals);
    hbi_free(a, s->cand_ids);
    hbi_free(a, s->token_counts);
    hbi_free(a, s->history);
    hbi_free(a, s);
}

void hbi_sampler_reset(hbi_sampler *s) {
    if (!s) {
        return;
    }
    pcg32_seed(&s->rng, s->config.seed);
    if (s->token_counts) {
        memset(s->token_counts, 0, (size_t)s->vocab_size * sizeof(uint32_t));
    }
    s->history_len = 0;
    s->history_head = 0;
}

hbi_status hbi_sampler_accept(hbi_sampler *s, uint32_t token_id) {
    if (!s) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "sampler_accept: NULL sampler");
    }
    if (token_id >= s->vocab_size) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "sampler_accept: token %u >= vocab %u",
                            token_id, s->vocab_size);
    }
    if (s->history_cap > 0u) {
        if (s->history_len == s->history_cap) {
            uint32_t evicted = s->history[s->history_head];
            if (evicted < s->vocab_size && s->token_counts[evicted] > 0u) {
                s->token_counts[evicted]--;
            }
        } else {
            s->history_len++;
        }
        s->history[s->history_head] = token_id;
        s->history_head = (s->history_head + 1u) % s->history_cap;
    }
    s->token_counts[token_id]++;
    return HBI_OK;
}

/* ── Sampling ────────────────────────────────────────────────────────────── */

hbi_status hbi_sampler_sample(hbi_sampler *s, const hbi_tensor *logits, uint32_t *out_token) {
    if (!s || !out_token) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "sampler_sample: NULL arg");
    }
    const float *row = NULL;
    uint32_t row_vocab = 0;
    hbi_status st = extract_last_row(logits, &row, &row_vocab);
    if (st != HBI_OK) {
        return st;
    }
    if (row_vocab != s->vocab_size) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                            "sampler_sample: logits vocab %u != sampler vocab %u", row_vocab,
                            s->vocab_size);
    }

    uint32_t V = s->vocab_size;
    memcpy(s->work_logits, row, (size_t)V * sizeof(float));

    /* 1. Penalties over accepted token history. */
    float rep = s->config.repetition_penalty;
    float pres = s->config.presence_penalty;
    float freq = s->config.frequency_penalty;
    bool has_penalties = (rep != 1.0f || pres != 0.0f || freq != 0.0f);
    if (has_penalties) {
        for (uint32_t i = 0; i < V; i++) {
            uint32_t cnt = s->token_counts[i];
            if (cnt == 0u) {
                continue;
            }
            float l = s->work_logits[i];
            if (rep != 1.0f) {
                l = (l > 0.0f) ? (l / rep) : (l * rep);
            }
            l -= pres + freq * (float)cnt;
            s->work_logits[i] = l;
        }
    }

    /* 2. Greedy fast path (temperature == 0 or top_k == 1; lowest id wins ties). */
    if (s->config.temperature == 0.0f || s->config.top_k == 1u) {
        float best_val = s->work_logits[0];
        uint32_t best_idx = 0u;
        for (uint32_t i = 1u; i < V; i++) {
            if (s->work_logits[i] > best_val) {
                best_val = s->work_logits[i];
                best_idx = i;
            }
        }
        *out_token = best_idx;
        return HBI_OK;
    }

    /* 3. Temperature scaling. */
    float inv_temp = 1.0f / s->config.temperature;
    if (s->config.temperature != 1.0f) {
        for (uint32_t i = 0; i < V; i++) {
            s->work_logits[i] *= inv_temp;
        }
    }

    /* 4. Top-k partial selection (min-heap of size k, O(V + k log k)). */
    uint32_t k = s->config.top_k;
    uint32_t n_cand = V;
    if (k > 0u && k < V) {
        for (uint32_t i = 0; i < k; i++) {
            s->cand_vals[i] = s->work_logits[i];
            s->cand_ids[i] = i;
        }
        for (size_t i = k / 2u; i > 0u; i--) {
            heap_sift_down(s->cand_vals, s->cand_ids, k, i - 1u);
        }
        for (uint32_t i = k; i < V; i++) {
            float v = s->work_logits[i];
            if (heap_less(s->cand_vals[0], s->cand_ids[0], v, i)) {
                s->cand_vals[0] = v;
                s->cand_ids[0] = i;
                heap_sift_down(s->cand_vals, s->cand_ids, k, 0u);
            }
        }
        n_cand = k;
        sort_candidates_desc(s->cand_vals, s->cand_ids, n_cand);
    } else {
        for (uint32_t i = 0; i < V; i++) {
            s->cand_vals[i] = s->work_logits[i];
            s->cand_ids[i] = i;
        }
    }

    /* 5. Softmax over candidates using max-subtraction. */
    float max_l = s->cand_vals[0];
    for (uint32_t i = 1u; i < n_cand; i++) {
        if (s->cand_vals[i] > max_l) {
            max_l = s->cand_vals[i];
        }
    }
    double sum_exp = 0.0;
    for (uint32_t i = 0; i < n_cand; i++) {
        float p = expf(s->cand_vals[i] - max_l);
        s->cand_vals[i] = p;
        sum_exp += (double)p;
    }
    float inv_sum = (sum_exp > 0.0) ? (float)(1.0 / sum_exp) : (1.0f / (float)n_cand);
    for (uint32_t i = 0; i < n_cand; i++) {
        s->cand_vals[i] *= inv_sum;
    }

    /* 6. Top-p (nucleus) cutoff. */
    bool sorted = (k > 0u && k < V);
    if (s->config.top_p < 1.0f && n_cand > 1u) {
        if (!sorted) {
            sort_candidates_desc(s->cand_vals, s->cand_ids, n_cand);
            sorted = true;
        }
        float cum = 0.0f;
        uint32_t keep = n_cand;
        for (uint32_t i = 0; i < n_cand; i++) {
            cum += s->cand_vals[i];
            if (cum >= s->config.top_p) {
                keep = i + 1u;
                break;
            }
        }
        n_cand = keep > 0u ? keep : 1u;
    }

    /* 7. Min-p cutoff. */
    if (s->config.min_p > 0.0f && n_cand > 1u) {
        float max_p = s->cand_vals[0];
        if (!sorted) {
            for (uint32_t i = 1u; i < n_cand; i++) {
                if (s->cand_vals[i] > max_p) {
                    max_p = s->cand_vals[i];
                }
            }
        }
        float thresh = s->config.min_p * max_p;
        uint32_t keep = 0u;
        uint32_t best_idx_pos = 0u;
        for (uint32_t i = 0; i < n_cand; i++) {
            if (s->cand_vals[i] == max_p) {
                best_idx_pos = i;
            }
            if (s->cand_vals[i] >= thresh) {
                s->cand_vals[keep] = s->cand_vals[i];
                s->cand_ids[keep] = s->cand_ids[i];
                keep++;
            }
        }
        if (keep == 0u) {
            s->cand_vals[0] = s->cand_vals[best_idx_pos];
            s->cand_ids[0] = s->cand_ids[best_idx_pos];
            keep = 1u;
        }
        n_cand = keep;
    }

    /* 8. Renormalize remaining probabilities. */
    double renorm = 0.0;
    for (uint32_t i = 0; i < n_cand; i++) {
        renorm += (double)s->cand_vals[i];
    }
    if (renorm > 0.0) {
        float inv_r = (float)(1.0 / renorm);
        for (uint32_t i = 0; i < n_cand; i++) {
            s->cand_vals[i] *= inv_r;
        }
    }

    /* 9. Sample by inverse CDF. */
    float u = pcg32_next_f32(&s->rng);
    float cdf = 0.0f;
    uint32_t chosen = s->cand_ids[n_cand - 1u];
    for (uint32_t i = 0; i < n_cand; i++) {
        cdf += s->cand_vals[i];
        if (u < cdf) {
            chosen = s->cand_ids[i];
            break;
        }
    }

    *out_token = chosen;
    return HBI_OK;
}

hbi_status hbi_sampler_greedy(const hbi_tensor *logits, uint32_t *out_token) {
    if (!out_token) {
        return HBI_ERR_INVALID_ARG;
    }
    const float *last_row = NULL;
    uint32_t vocab_size = 0;
    hbi_status st = extract_last_row(logits, &last_row, &vocab_size);
    if (st != HBI_OK) {
        return st;
    }
    float max_val = last_row[0];
    uint32_t max_idx = 0;
    for (uint32_t i = 1u; i < vocab_size; i++) {
        if (last_row[i] > max_val) {
            max_val = last_row[i];
            max_idx = i;
        }
    }
    *out_token = max_idx;
    return HBI_OK;
}
