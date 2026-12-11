/* model_internal.h — private to the `model` module.
 *
 * Concrete definitions for opaque handles declared in model.h.
 * Nothing here is visible to other modules.
 */
#ifndef HB_MODEL_INTERNAL_H
#define HB_MODEL_INTERNAL_H

#include "model/model.h"
#include "platform/platform.h"

/* ── Manifest ────────────────────────────────────────────────────────────── */

#define HBI_MANIFEST_INITIAL_CAP 64u

struct hbi_model_manifest {
    hbi_allocator *allocator;
    hbi_tensor_entry *entries;
    uint32_t count;
    uint32_t capacity;
};

/* ── Metadata ────────────────────────────────────────────────────────────── */

#define HBI_METADATA_INITIAL_CAP 32u

typedef struct hbi_metadata_pair {
    char key[HBI_METADATA_KEY_MAX];
    char value[HBI_METADATA_VALUE_MAX];
} hbi_metadata_pair;

typedef struct hbi_metadata_long_pair {
    char key[HBI_METADATA_KEY_MAX];
    char *value;
} hbi_metadata_long_pair;

typedef struct hbi_gguf_array_entry {
    char key[HBI_METADATA_KEY_MAX];
    hbi_gguf_type elem_type;
    uint64_t count;
    uint64_t payload_offset;  /* byte offset of element 0 in shard 0 mmap */
    uint64_t payload_bytes;   /* total byte span of array payload */
    uint64_t *string_offsets; /* count offsets from mmap base (STRING arrays only) */
} hbi_gguf_array_entry;

struct hbi_model_metadata {
    hbi_allocator *allocator;
    hbi_metadata_pair *pairs;
    uint32_t count;
    uint32_t capacity;
    hbi_metadata_long_pair *long_pairs;
    uint32_t long_count;
    uint32_t long_capacity;
    hbi_gguf_array_entry *gguf_arrays;
    uint32_t gguf_array_count;
    uint32_t gguf_array_capacity;
};

/* Store an oversized string scalar (> HBI_METADATA_VALUE_MAX - 1, e.g. chat_template). */
hbi_status hbi_model_metadata_set_long(hbi_model_metadata *metadata, const char *key,
                                       const char *value, size_t len);

/* Register a GGUF metadata array view entry. Takes ownership of `string_offsets_take`
 * (freed on metadata destroy or error). */
hbi_status hbi_model_metadata_add_gguf_array(hbi_model_metadata *metadata, const char *key,
                                             hbi_gguf_type elem_type, uint64_t count,
                                             uint64_t payload_offset, uint64_t payload_bytes,
                                             uint64_t *string_offsets_take);

/* ── Load session ────────────────────────────────────────────────────────── */

typedef enum hbi_load_state {
    HBI_LOAD_STATE_INIT = 0,
    HBI_LOAD_STATE_PARSED,
    HBI_LOAD_STATE_VALIDATED,
    HBI_LOAD_STATE_COMPLETE,
    HBI_LOAD_STATE_FAILED
} hbi_load_state;

typedef struct hbi_model_shard {
    char *path;
    hbi_file_map *map;
} hbi_model_shard;

struct hbi_load_session {
    hbi_allocator *allocator;
    hbi_model_manifest *manifest;
    hbi_model_metadata *metadata;
    hbi_load_statistics stats;
    hbi_load_options options;
    hbi_model_format detected_format;
    const hbi_format_handler *handler;
    char *model_dir;
    hbi_model_shard *shards;
    uint32_t num_shards;
    hbi_load_state state;
};

/* ── Format handler registry ─────────────────────────────────────────────── */

#define HBI_FORMAT_HANDLER_MAX 8

/* Init functions called by model.c to register built-in handlers. */
hbi_status hbi_format_gguf_register(void);
hbi_status hbi_format_safetensors_register(void);

#endif /* HB_MODEL_INTERNAL_H */
