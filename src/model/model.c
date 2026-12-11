/* model.c — Model Loader Framework implementation (RFC-011).
 *
 * Format-independent loading pipeline, tensor manifest, metadata management,
 * and format-handler registry. See model.h for the full API contract.
 */
#include "model/model_internal.h"

#include "platform/platform.h"
#include "json/json.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ── Format string helpers ───────────────────────────────────────────────── */

static const char *const k_format_names[] = {
    "unknown",
    "gguf",
    "safetensors",
};

const char *hbi_model_format_str(hbi_model_format fmt) {
    if (fmt >= 0 && fmt < HBI_MODEL_FORMAT_COUNT) {
        return k_format_names[fmt];
    }
    return "unknown";
}

/* ── Format handler registry ─────────────────────────────────────────────── */

static const hbi_format_handler *g_handlers[HBI_FORMAT_HANDLER_MAX];
static int g_handler_count = 0;

static hbi_mutex *g_handler_mutex = NULL;
static atomic_bool g_handler_mutex_ready = false;

static hbi_mutex *handler_mutex(void) {
    if (atomic_load_explicit(&g_handler_mutex_ready, memory_order_acquire)) {
        return g_handler_mutex;
    }
    if (g_handler_mutex == NULL) {
        hbi_mutex *m = NULL;
        if (hbi_mutex_init(&m) == HBI_OK) {
            g_handler_mutex = m;
        }
    }
    atomic_store_explicit(&g_handler_mutex_ready, true, memory_order_release);
    return g_handler_mutex;
}

hbi_status hbi_format_handler_register(const hbi_format_handler *handler) {
    if (!handler || !handler->name || !handler->detect || !handler->parse_metadata) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0,
                           "format handler: NULL handler or missing required fields");
    }
    hbi_mutex *m = handler_mutex();
    if (m)
        hbi_mutex_lock(m);
    if (g_handler_count >= HBI_FORMAT_HANDLER_MAX) {
        if (m)
            hbi_mutex_unlock(m);
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "format handler registry is full");
    }
    /* Check for duplicate format. */
    for (int i = 0; i < g_handler_count; ++i) {
        if (g_handlers[i]->format == handler->format) {
            if (m)
                hbi_mutex_unlock(m);
            return HBI_ERR_SETF(HBI_ERR_STATE, 0, "format handler already registered for %s",
                                hbi_model_format_str(handler->format));
        }
    }
    g_handlers[g_handler_count++] = handler;
    if (m)
        hbi_mutex_unlock(m);
    return HBI_OK;
}

hbi_model_format hbi_format_handler_detect(const char *path) {
    if (!path) {
        return HBI_MODEL_FORMAT_UNKNOWN;
    }
    hbi_mutex *m = handler_mutex();
    if (m)
        hbi_mutex_lock(m);
    hbi_model_format found = HBI_MODEL_FORMAT_UNKNOWN;
    for (int i = 0; i < g_handler_count; ++i) {
        if (g_handlers[i]->detect(path)) {
            found = g_handlers[i]->format;
            break;
        }
    }
    if (m)
        hbi_mutex_unlock(m);
    return found;
}

const hbi_format_handler *hbi_format_handler_find(hbi_model_format format) {
    hbi_mutex *m = handler_mutex();
    if (m)
        hbi_mutex_lock(m);
    const hbi_format_handler *found = NULL;
    for (int i = 0; i < g_handler_count; ++i) {
        if (g_handlers[i]->format == format) {
            found = g_handlers[i];
            break;
        }
    }
    if (m)
        hbi_mutex_unlock(m);
    return found;
}

int hbi_format_handler_count(void) {
    hbi_mutex *m = handler_mutex();
    if (m)
        hbi_mutex_lock(m);
    int count = g_handler_count;
    if (m)
        hbi_mutex_unlock(m);
    return count;
}

void hbi_format_handler_registry_clear(void) {
    hbi_mutex *m = handler_mutex();
    if (m)
        hbi_mutex_lock(m);
    g_handler_count = 0;
    memset((void *)g_handlers, 0, sizeof(g_handlers));
    if (m)
        hbi_mutex_unlock(m);
}

/* ── Manifest ────────────────────────────────────────────────────────────── */

hbi_status hbi_model_manifest_create(hbi_allocator *allocator, hbi_model_manifest **out) {
    if (!allocator || !out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "manifest create: NULL arg");
    }
    hbi_model_manifest *m =
        (hbi_model_manifest *)hbi_alloc(allocator, sizeof(hbi_model_manifest), 8, HBI_MEM_GENERAL);
    if (!m) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "manifest create: alloc failed");
    }
    m->allocator = allocator;
    m->count = 0;
    m->capacity = HBI_MANIFEST_INITIAL_CAP;
    m->entries = (hbi_tensor_entry *)hbi_alloc(allocator, sizeof(hbi_tensor_entry) * m->capacity, 8,
                                               HBI_MEM_GENERAL);
    if (!m->entries) {
        hbi_free(allocator, m);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "manifest create: entries alloc failed");
    }
    *out = m;
    return HBI_OK;
}

void hbi_model_manifest_destroy(hbi_model_manifest *manifest) {
    if (!manifest) {
        return;
    }
    if (manifest->entries) {
        hbi_free(manifest->allocator, manifest->entries);
    }
    hbi_allocator *a = manifest->allocator;
    hbi_free(a, manifest);
}

static hbi_status manifest_grow(hbi_model_manifest *m) {
    uint32_t new_cap = m->capacity * 2;
    hbi_tensor_entry *new_entries = (hbi_tensor_entry *)hbi_realloc(
        m->allocator, m->entries, sizeof(hbi_tensor_entry) * new_cap, 8, HBI_MEM_GENERAL);
    if (!new_entries) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "manifest grow: realloc failed");
    }
    m->entries = new_entries;
    m->capacity = new_cap;
    return HBI_OK;
}

hbi_status hbi_model_manifest_add(hbi_model_manifest *manifest, const hbi_tensor_entry *entry) {
    if (!manifest || !entry) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "manifest add: NULL arg");
    }
    if (entry->name[0] == '\0') {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "manifest add: empty tensor name");
    }
    if (entry->byte_size == 0) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "manifest add: zero byte_size for '%s'",
                            entry->name);
    }
    if (entry->byte_size >= SIZE_MAX) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "manifest add: byte_size too large for '%s'",
                            entry->name);
    }
    if (!hbi_dtype_is_valid(entry->dtype)) {
        return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "manifest add: invalid dtype for '%s'",
                            entry->name);
    }
    /* Duplicate check. */
    for (uint32_t i = 0; i < manifest->count; ++i) {
        if (strcmp(manifest->entries[i].name, entry->name) == 0) {
            return HBI_ERR_SETF(HBI_ERR_STATE, 0, "manifest add: duplicate tensor '%s'",
                                entry->name);
        }
    }
    /* Grow if needed. */
    if (manifest->count >= manifest->capacity) {
        hbi_status st = manifest_grow(manifest);
        if (st != HBI_OK) {
            return st;
        }
    }
    manifest->entries[manifest->count] = *entry;
    manifest->count++;
    return HBI_OK;
}

uint32_t hbi_model_manifest_count(const hbi_model_manifest *manifest) {
    return manifest ? manifest->count : 0;
}

const hbi_tensor_entry *hbi_model_manifest_entry(const hbi_model_manifest *manifest,
                                                 uint32_t index) {
    if (!manifest || index >= manifest->count) {
        return NULL;
    }
    return &manifest->entries[index];
}

const hbi_tensor_entry *hbi_model_manifest_find(const hbi_model_manifest *manifest,
                                                const char *name) {
    if (!manifest || !name) {
        return NULL;
    }
    for (uint32_t i = 0; i < manifest->count; ++i) {
        if (strcmp(manifest->entries[i].name, name) == 0) {
            return &manifest->entries[i];
        }
    }
    return NULL;
}

hbi_status hbi_model_manifest_validate(const hbi_model_manifest *manifest) {
    if (!manifest) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "manifest validate: NULL");
    }
    for (uint32_t i = 0; i < manifest->count; ++i) {
        const hbi_tensor_entry *e = &manifest->entries[i];
        if (e->name[0] == '\0') {
            return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                                "manifest validate: entry %u has empty name", i);
        }
        if (!hbi_dtype_is_valid(e->dtype)) {
            return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "manifest validate: '%s' has invalid dtype",
                                e->name);
        }
        if (e->byte_size == 0) {
            return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                                "manifest validate: '%s' has zero byte_size", e->name);
        }
        /* Validate shape. */
        hbi_status st = hbi_shape_validate(&e->shape);
        if (st != HBI_OK) {
            return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "manifest validate: '%s' has invalid shape",
                                e->name);
        }

        int64_t count = 0;
        st = hbi_shape_elem_count(&e->shape, &count);
        if (st != HBI_OK) {
            return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                                "manifest validate: '%s' shape elements overflow", e->name);
        }

        size_t expected_bytes = 0;
        st = hbi_dtype_packed_nbytes(e->dtype, count, &expected_bytes);
        if (st != HBI_OK) {
            return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                                "manifest validate: '%s' shape size overflow", e->name);
        }
        if ((uint64_t)expected_bytes > e->byte_size) {
            return HBI_ERR_SETF(
                HBI_ERR_INVALID_ARG, 0,
                "manifest validate: '%s' shape requires %zu bytes but only %llu available", e->name,
                expected_bytes, (unsigned long long)e->byte_size);
        }
    }
    return HBI_OK;
}

/* ── Metadata ────────────────────────────────────────────────────────────── */

hbi_status hbi_model_metadata_create(hbi_allocator *allocator, hbi_model_metadata **out) {
    if (!allocator || !out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata create: NULL arg");
    }
    hbi_model_metadata *md =
        (hbi_model_metadata *)hbi_alloc(allocator, sizeof(hbi_model_metadata), 8, HBI_MEM_GENERAL);
    if (!md) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "metadata create: alloc failed");
    }
    memset(md, 0, sizeof(*md));
    md->allocator = allocator;
    md->count = 0;
    md->capacity = HBI_METADATA_INITIAL_CAP;
    md->pairs = (hbi_metadata_pair *)hbi_alloc(allocator, sizeof(hbi_metadata_pair) * md->capacity,
                                               8, HBI_MEM_GENERAL);
    if (!md->pairs) {
        hbi_free(allocator, md);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "metadata create: pairs alloc failed");
    }
    *out = md;
    return HBI_OK;
}

void hbi_model_metadata_destroy(hbi_model_metadata *metadata) {
    if (!metadata) {
        return;
    }
    hbi_allocator *a = metadata->allocator;
    if (metadata->pairs) {
        hbi_free(a, metadata->pairs);
    }
    if (metadata->long_pairs) {
        for (uint32_t i = 0; i < metadata->long_count; ++i) {
            if (metadata->long_pairs[i].value) {
                hbi_free(a, metadata->long_pairs[i].value);
            }
        }
        hbi_free(a, metadata->long_pairs);
    }
    if (metadata->gguf_arrays) {
        for (uint32_t i = 0; i < metadata->gguf_array_count; ++i) {
            if (metadata->gguf_arrays[i].string_offsets) {
                hbi_free(a, metadata->gguf_arrays[i].string_offsets);
            }
        }
        hbi_free(a, metadata->gguf_arrays);
    }
    hbi_free(a, metadata);
}

static void metadata_remove_long_key(hbi_model_metadata *metadata, const char *key) {
    for (uint32_t i = 0; i < metadata->long_count; ++i) {
        if (strcmp(metadata->long_pairs[i].key, key) == 0) {
            hbi_free(metadata->allocator, metadata->long_pairs[i].value);
            if (i + 1u < metadata->long_count) {
                metadata->long_pairs[i] = metadata->long_pairs[metadata->long_count - 1u];
            }
            metadata->long_count--;
            return;
        }
    }
}

static void metadata_remove_short_key(hbi_model_metadata *metadata, const char *key) {
    for (uint32_t i = 0; i < metadata->count; ++i) {
        if (strcmp(metadata->pairs[i].key, key) == 0) {
            if (i + 1u < metadata->count) {
                metadata->pairs[i] = metadata->pairs[metadata->count - 1u];
            }
            metadata->count--;
            return;
        }
    }
}

hbi_status hbi_model_metadata_set(hbi_model_metadata *metadata, const char *key,
                                  const char *value) {
    if (!metadata || !key || !value) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata set: NULL arg");
    }
    if (strlen(key) >= HBI_METADATA_KEY_MAX) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata set: key too long");
    }
    if (strlen(value) >= HBI_METADATA_VALUE_MAX) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata set: value too long");
    }
    metadata_remove_long_key(metadata, key);
    /* Overwrite if key exists. */
    for (uint32_t i = 0; i < metadata->count; ++i) {
        if (strcmp(metadata->pairs[i].key, key) == 0) {
            strncpy(metadata->pairs[i].value, value, HBI_METADATA_VALUE_MAX - 1);
            metadata->pairs[i].value[HBI_METADATA_VALUE_MAX - 1] = '\0';
            return HBI_OK;
        }
    }
    /* Add new pair. */
    if (metadata->count >= metadata->capacity) {
        uint32_t new_cap = metadata->capacity * 2;
        hbi_metadata_pair *new_pairs = (hbi_metadata_pair *)hbi_realloc(
            metadata->allocator, metadata->pairs, sizeof(hbi_metadata_pair) * new_cap, 8,
            HBI_MEM_GENERAL);
        if (!new_pairs) {
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "metadata set: realloc failed");
        }
        metadata->pairs = new_pairs;
        metadata->capacity = new_cap;
    }
    strncpy(metadata->pairs[metadata->count].key, key, HBI_METADATA_KEY_MAX - 1);
    metadata->pairs[metadata->count].key[HBI_METADATA_KEY_MAX - 1] = '\0';
    strncpy(metadata->pairs[metadata->count].value, value, HBI_METADATA_VALUE_MAX - 1);
    metadata->pairs[metadata->count].value[HBI_METADATA_VALUE_MAX - 1] = '\0';
    metadata->count++;
    return HBI_OK;
}

hbi_status hbi_model_metadata_set_long(hbi_model_metadata *metadata, const char *key,
                                       const char *value, size_t len) {
    if (!metadata || !key || (!value && len > 0)) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata set_long: NULL arg");
    }
    if (strlen(key) >= HBI_METADATA_KEY_MAX) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata set_long: key too long");
    }
    if (len < HBI_METADATA_VALUE_MAX) {
        char tmp[HBI_METADATA_VALUE_MAX];
        if (len > 0) {
            memcpy(tmp, value, len);
        }
        tmp[len] = '\0';
        return hbi_model_metadata_set(metadata, key, tmp);
    }
    char *copy = (char *)hbi_alloc(metadata->allocator, len + 1u, 0, HBI_MEM_GENERAL);
    if (!copy) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "metadata set_long: OOM");
    }
    memcpy(copy, value, len);
    copy[len] = '\0';
    metadata_remove_short_key(metadata, key);

    for (uint32_t i = 0; i < metadata->long_count; ++i) {
        if (strcmp(metadata->long_pairs[i].key, key) == 0) {
            hbi_free(metadata->allocator, metadata->long_pairs[i].value);
            metadata->long_pairs[i].value = copy;
            return HBI_OK;
        }
    }
    if (metadata->long_count >= metadata->long_capacity) {
        uint32_t new_cap = metadata->long_capacity ? metadata->long_capacity * 2u : 8u;
        hbi_metadata_long_pair *new_arr = (hbi_metadata_long_pair *)hbi_realloc(
            metadata->allocator, metadata->long_pairs, sizeof(hbi_metadata_long_pair) * new_cap, 8,
            HBI_MEM_GENERAL);
        if (!new_arr) {
            hbi_free(metadata->allocator, copy);
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "metadata set_long: realloc failed");
        }
        metadata->long_pairs = new_arr;
        metadata->long_capacity = new_cap;
    }
    size_t klen = strlen(key);
    memcpy(metadata->long_pairs[metadata->long_count].key, key, klen + 1u);
    metadata->long_pairs[metadata->long_count].value = copy;
    metadata->long_count++;
    return HBI_OK;
}

hbi_status hbi_model_metadata_add_gguf_array(hbi_model_metadata *metadata, const char *key,
                                             hbi_gguf_type elem_type, uint64_t count,
                                             uint64_t payload_offset, uint64_t payload_bytes,
                                             uint64_t *string_offsets_take) {
    if (!metadata || !key || strlen(key) >= HBI_METADATA_KEY_MAX) {
        if (metadata && string_offsets_take) {
            hbi_free(metadata->allocator, string_offsets_take);
        }
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata add_gguf_array: bad arg");
    }
    /* Overwrite if key exists. */
    for (uint32_t i = 0; i < metadata->gguf_array_count; ++i) {
        if (strcmp(metadata->gguf_arrays[i].key, key) == 0) {
            if (metadata->gguf_arrays[i].string_offsets) {
                hbi_free(metadata->allocator, metadata->gguf_arrays[i].string_offsets);
            }
            metadata->gguf_arrays[i].elem_type = elem_type;
            metadata->gguf_arrays[i].count = count;
            metadata->gguf_arrays[i].payload_offset = payload_offset;
            metadata->gguf_arrays[i].payload_bytes = payload_bytes;
            metadata->gguf_arrays[i].string_offsets = string_offsets_take;
            return HBI_OK;
        }
    }
    if (metadata->gguf_array_count >= metadata->gguf_array_capacity) {
        uint32_t new_cap = metadata->gguf_array_capacity ? metadata->gguf_array_capacity * 2u : 16u;
        hbi_gguf_array_entry *new_arr = (hbi_gguf_array_entry *)hbi_realloc(
            metadata->allocator, metadata->gguf_arrays, sizeof(hbi_gguf_array_entry) * new_cap, 8,
            HBI_MEM_GENERAL);
        if (!new_arr) {
            if (string_offsets_take) {
                hbi_free(metadata->allocator, string_offsets_take);
            }
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "metadata add_gguf_array: realloc failed");
        }
        metadata->gguf_arrays = new_arr;
        metadata->gguf_array_capacity = new_cap;
    }
    hbi_gguf_array_entry *dst = &metadata->gguf_arrays[metadata->gguf_array_count];
    memset(dst, 0, sizeof(*dst));
    size_t klen = strlen(key);
    memcpy(dst->key, key, klen + 1u);
    dst->elem_type = elem_type;
    dst->count = count;
    dst->payload_offset = payload_offset;
    dst->payload_bytes = payload_bytes;
    dst->string_offsets = string_offsets_take;
    metadata->gguf_array_count++;
    return HBI_OK;
}

const char *hbi_model_metadata_get(const hbi_model_metadata *metadata, const char *key) {
    if (!metadata || !key) {
        return NULL;
    }
    for (uint32_t i = 0; i < metadata->count; ++i) {
        if (strcmp(metadata->pairs[i].key, key) == 0) {
            return metadata->pairs[i].value;
        }
    }
    for (uint32_t i = 0; i < metadata->long_count; ++i) {
        if (strcmp(metadata->long_pairs[i].key, key) == 0) {
            return metadata->long_pairs[i].value;
        }
    }
    return NULL;
}

uint32_t hbi_model_metadata_count(const hbi_model_metadata *metadata) {
    return metadata ? (metadata->count + metadata->long_count) : 0;
}

hbi_status hbi_model_metadata_get_u32(const hbi_model_metadata *metadata, const char *key,
                                      uint32_t *out) {
    if (!key || !out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata_get_u32: NULL key or out");
    }
    const char *raw = hbi_model_metadata_get(metadata, key);
    if (!raw) {
        return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "metadata_get_u32: missing '%s'", key);
    }
    if (raw[0] == '\0' || raw[0] == '-' || isspace((unsigned char)raw[0])) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "metadata_get_u32: malformed '%s' = '%s'", key,
                            raw);
    }
    errno = 0;
    char *end = NULL;
    unsigned long val = strtoul(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0' || val > (unsigned long)UINT32_MAX) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "metadata_get_u32: invalid uint32 '%s' = '%s'", key,
                            raw);
    }
    *out = (uint32_t)val;
    return HBI_OK;
}

static inline bool f64_is_finite(double x) {
    uint64_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & UINT64_C(0x7FF0000000000000)) != UINT64_C(0x7FF0000000000000);
}

static inline bool f32_is_finite(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & UINT32_C(0x7F800000)) != UINT32_C(0x7F800000);
}

hbi_status hbi_model_metadata_get_f32(const hbi_model_metadata *metadata, const char *key,
                                      float *out) {
    if (!key || !out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata_get_f32: NULL key or out");
    }
    const char *raw = hbi_model_metadata_get(metadata, key);
    if (!raw) {
        return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "metadata_get_f32: missing '%s'", key);
    }
    if (raw[0] == '\0' || isspace((unsigned char)raw[0])) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "metadata_get_f32: malformed '%s' = '%s'", key,
                            raw);
    }
    errno = 0;
    char *end = NULL;
    double val = strtod(raw, &end);
    if (errno == ERANGE || end == raw || *end != '\0' || !f64_is_finite(val)) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "metadata_get_f32: invalid float '%s' = '%s'", key,
                            raw);
    }
    float f = (float)val;
    if (!f32_is_finite(f)) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "metadata_get_f32: float overflow '%s' = '%s'", key,
                            raw);
    }
    *out = f;
    return HBI_OK;
}

hbi_status hbi_model_metadata_get_bool(const hbi_model_metadata *metadata, const char *key,
                                       bool *out) {
    if (!key || !out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata_get_bool: NULL key or out");
    }
    const char *raw = hbi_model_metadata_get(metadata, key);
    if (!raw) {
        return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "metadata_get_bool: missing '%s'", key);
    }
    if (strcmp(raw, "true") == 0 || strcmp(raw, "1") == 0) {
        *out = true;
        return HBI_OK;
    }
    if (strcmp(raw, "false") == 0 || strcmp(raw, "0") == 0) {
        *out = false;
        return HBI_OK;
    }
    return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "metadata_get_bool: invalid bool '%s' = '%s'", key,
                        raw);
}

/* ── Load session ────────────────────────────────────────────────────────── */

static hbi_status load_session_create(hbi_allocator *allocator, hbi_load_session **out) {
    hbi_load_session *s =
        (hbi_load_session *)hbi_alloc(allocator, sizeof(hbi_load_session), 8, HBI_MEM_GENERAL);
    if (!s) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "load session: alloc failed");
    }
    memset(s, 0, sizeof(*s));
    s->allocator = allocator;
    s->state = HBI_LOAD_STATE_INIT;

    hbi_status st = hbi_model_manifest_create(allocator, &s->manifest);
    if (st != HBI_OK) {
        hbi_free(allocator, s);
        return st;
    }
    st = hbi_model_metadata_create(allocator, &s->metadata);
    if (st != HBI_OK) {
        hbi_model_manifest_destroy(s->manifest);
        hbi_free(allocator, s);
        return st;
    }
    *out = s;
    return HBI_OK;
}

static char *alloc_strdup(hbi_allocator *a, const char *s) {
    size_t len = strlen(s);
    char *copy = (char *)hbi_alloc(a, len + 1, 0, HBI_MEM_GENERAL);
    if (!copy) {
        return NULL;
    }
    memcpy(copy, s, len + 1);
    return copy;
}

static char *alloc_join_path(hbi_allocator *a, const char *dir, const char *name) {
    size_t dlen = strlen(dir);
    while (dlen > 1 && (dir[dlen - 1] == '/' || dir[dlen - 1] == '\\')) {
        dlen--;
    }
    size_t nlen = strlen(name);
    bool need_sep = (dlen > 0 && dir[dlen - 1] != '/' && dir[dlen - 1] != '\\');
    size_t total = dlen + (need_sep ? 1u : 0u) + nlen + 1u;
    char *out = (char *)hbi_alloc(a, total, 0, HBI_MEM_GENERAL);
    if (!out) {
        return NULL;
    }
    memcpy(out, dir, dlen);
    size_t pos = dlen;
    if (need_sep) {
        out[pos++] = '/';
    }
    memcpy(out + pos, name, nlen);
    out[pos + nlen] = '\0';
    return out;
}

static char *alloc_norm_dir(hbi_allocator *a, const char *dir) {
    size_t len = strlen(dir);
    while (len > 1 && (dir[len - 1] == '/' || dir[len - 1] == '\\')) {
        len--;
    }
    char *out = (char *)hbi_alloc(a, len + 1, 0, HBI_MEM_GENERAL);
    if (!out) {
        return NULL;
    }
    memcpy(out, dir, len);
    out[len] = '\0';
    return out;
}

static char *alloc_parent_dir(hbi_allocator *a, const char *path) {
    const char *slash = strrchr(path, '/');
    const char *bslash = strrchr(path, '\\');
    const char *sep = slash;
    if (bslash && (!sep || bslash > sep)) {
        sep = bslash;
    }
    if (!sep) {
        return alloc_strdup(a, ".");
    }
    if (sep == path) {
        return alloc_strdup(a, "/");
    }
    size_t len = (size_t)(sep - path);
    char *out = (char *)hbi_alloc(a, len + 1, 0, HBI_MEM_GENERAL);
    if (!out) {
        return NULL;
    }
    memcpy(out, path, len);
    out[len] = '\0';
    return out;
}

static bool has_suffix(const char *s, const char *suffix) {
    size_t sl = strlen(s);
    size_t xl = strlen(suffix);
    return sl >= xl && strcmp(s + (sl - xl), suffix) == 0;
}

static hbi_status session_add_shard(hbi_load_session *session, const char *path,
                                    uint32_t *out_idx) {
    uint32_t new_count = session->num_shards + 1u;
    hbi_model_shard *new_arr =
        (hbi_model_shard *)hbi_realloc(session->allocator, session->shards,
                                       sizeof(hbi_model_shard) * new_count, 8, HBI_MEM_GENERAL);
    if (!new_arr) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "load session: shards realloc failed");
    }
    session->shards = new_arr;
    char *path_copy = alloc_strdup(session->allocator, path);
    if (!path_copy) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "load session: shard path alloc failed");
    }
    session->shards[session->num_shards].path = path_copy;
    session->shards[session->num_shards].map = NULL;
    if (out_idx) {
        *out_idx = session->num_shards;
    }
    session->num_shards = new_count;
    return HBI_OK;
}

static hbi_status read_entire_file(hbi_allocator *a, const char *path, char **out_buf,
                                   size_t *out_len) {
    hbi_file *f = NULL;
    hbi_status st = hbi_file_open(&f, path, HBI_FILE_READ);
    if (st != HBI_OK) {
        return st;
    }
    uint64_t fsz = 0;
    st = hbi_file_size(f, &fsz);
    if (st != HBI_OK) {
        hbi_file_close(f);
        return st;
    }
    if (fsz > (uint64_t)(64u * 1024u * 1024u) || fsz > (uint64_t)SIZE_MAX - 1u) {
        hbi_file_close(f);
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "file '%s' too large (%" PRIu64 " bytes)", path,
                            fsz);
    }
    size_t len = (size_t)fsz;
    char *buf = (char *)hbi_alloc(a, len + 1u, 0, HBI_MEM_GENERAL);
    if (!buf) {
        hbi_file_close(f);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "read_entire_file: OOM");
    }
    size_t got = 0;
    if (len > 0) {
        st = hbi_file_read(f, buf, len, &got);
        if (st != HBI_OK || got != len) {
            hbi_file_close(f);
            hbi_free(a, buf);
            return st != HBI_OK ? st : HBI_ERR_SET(HBI_ERR_IO, 0, "read_entire_file: short read");
        }
    }
    hbi_file_close(f);
    buf[len] = '\0';
    *out_buf = buf;
    *out_len = len;
    return HBI_OK;
}

static hbi_status format_json_scalar(const hbi_json_value *v, char *buf, size_t cap,
                                     size_t *out_len) {
    if (hbi_json_is_bool(v)) {
        const char *s = hbi_json_as_bool(v) ? "true" : "false";
        size_t l = strlen(s);
        if (l >= cap) {
            return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata: bool scalar too long");
        }
        memcpy(buf, s, l + 1);
        if (out_len) {
            *out_len = l;
        }
        return HBI_OK;
    }
    if (hbi_json_is_number(v)) {
        double d = hbi_json_as_number(v);
        int w = 0;
        /* Format exact integers without scientific notation; avoid UB by bounding
         * to [-9007199254740992.0, 9007199254740992.0] (2^53) before casting. */
        if (d >= -9007199254740992.0 && d <= 9007199254740992.0 && d == (double)(int64_t)d) {
            w = snprintf(buf, cap, "%lld", (long long)(int64_t)d);
        } else {
            w = snprintf(buf, cap, "%.9g", d);
        }
        if (w < 0 || (size_t)w >= cap) {
            return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata: number format overflow");
        }
        if (out_len) {
            *out_len = (size_t)w;
        }
        return HBI_OK;
    }
    if (hbi_json_is_string(v)) {
        const char *s = hbi_json_as_string(v);
        size_t l = strlen(s);
        if (l >= cap) {
            return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "metadata: string value exceeds limit");
        }
        memcpy(buf, s, l + 1);
        if (out_len) {
            *out_len = l;
        }
        return HBI_OK;
    }
    return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "metadata: non-scalar JSON value");
}

static bool is_json_scalar(const hbi_json_value *v) {
    return hbi_json_is_bool(v) || hbi_json_is_number(v) || hbi_json_is_string(v);
}

static hbi_status format_json_scalar_or_array(const hbi_json_value *v, char *buf, size_t cap) {
    if (is_json_scalar(v)) {
        return format_json_scalar(v, buf, cap, NULL);
    }
    if (!hbi_json_is_array(v)) {
        return HBI_ERR_UNSUPPORTED;
    }
    size_t count = hbi_json_array_count(v);
    size_t pos = 0;
    buf[0] = '\0';
    for (size_t i = 0; i < count; ++i) {
        const hbi_json_value *elem = hbi_json_array_at(v, i);
        if (!is_json_scalar(elem)) {
            return HBI_ERR_UNSUPPORTED;
        }
        if (i > 0) {
            if (pos + 1 >= cap) {
                return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0,
                                   "metadata: array exceeds HBI_METADATA_VALUE_MAX");
            }
            buf[pos++] = ',';
        }
        size_t elem_len = 0;
        hbi_status st = format_json_scalar(elem, buf + pos, cap - pos, &elem_len);
        if (st != HBI_OK) {
            return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0,
                               "metadata: array exceeds HBI_METADATA_VALUE_MAX");
        }
        pos += elem_len;
    }
    buf[pos] = '\0';
    return HBI_OK;
}

static hbi_status flatten_json_object(hbi_model_metadata *md, const hbi_json_value *obj,
                                      const char *prefix) {
    size_t n = hbi_json_object_count(obj);
    char key_buf[HBI_METADATA_KEY_MAX];
    char val_buf[HBI_METADATA_VALUE_MAX];

    for (size_t i = 0; i < n; ++i) {
        const char *k = NULL;
        const hbi_json_value *v = NULL;
        if (!hbi_json_object_member_at(obj, i, &k, &v) || !k || !v) {
            continue;
        }
        if (hbi_json_kind_of(v) == HBI_JSON_NULL) {
            continue;
        }

        int kw = (prefix && prefix[0] != '\0')
                     ? snprintf(key_buf, sizeof(key_buf), "%s.%s", prefix, k)
                     : snprintf(key_buf, sizeof(key_buf), "%s", k);
        if (kw < 0 || (size_t)kw >= sizeof(key_buf)) {
            return HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0, "config: key '%s' exceeds limit", k);
        }

        if (hbi_json_is_object(v)) {
            hbi_status st = flatten_json_object(md, v, key_buf);
            if (st != HBI_OK) {
                return st;
            }
        } else if (is_json_scalar(v) || hbi_json_is_array(v)) {
            hbi_status st = format_json_scalar_or_array(v, val_buf, sizeof(val_buf));
            if (st == HBI_ERR_UNSUPPORTED) {
                continue; /* skip arrays of objects/nested arrays */
            }
            if (st != HBI_OK) {
                return st;
            }
            st = hbi_model_metadata_set(md, key_buf, val_buf);
            if (st != HBI_OK) {
                return st;
            }
        }
    }
    return HBI_OK;
}

static hbi_status apply_arch_aliases(hbi_model_metadata *md, const hbi_json_value *obj) {
    const hbi_json_value *mt = hbi_json_object_get(obj, "model_type");
    if (hbi_json_is_string(mt)) {
        const char *s = hbi_json_as_string(mt);
        if (s && s[0] != '\0') {
            char lower[HBI_METADATA_VALUE_MAX];
            size_t len = strlen(s);
            if (len >= sizeof(lower)) {
                return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "config: model_type too long");
            }
            for (size_t i = 0; i < len; ++i) {
                lower[i] = (char)tolower((unsigned char)s[i]);
            }
            lower[len] = '\0';
            hbi_status st = hbi_model_metadata_set(md, "architecture", lower);
            if (st != HBI_OK) {
                return st;
            }
        }
    }
    const hbi_json_value *archs = hbi_json_object_get(obj, "architectures");
    if (hbi_json_is_array(archs) && hbi_json_array_count(archs) > 0) {
        const hbi_json_value *a0 = hbi_json_array_at(archs, 0);
        if (hbi_json_is_string(a0)) {
            hbi_status st = hbi_model_metadata_set(md, "hf_architecture", hbi_json_as_string(a0));
            if (st != HBI_OK) {
                return st;
            }
        }
    }
    return HBI_OK;
}

static hbi_status load_hf_config_json(hbi_load_session *session) {
    hbi_allocator *a = session->allocator;
    char *cfg_path = alloc_join_path(a, session->model_dir, "config.json");
    if (!cfg_path) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "config.json: OOM");
    }
    if (!hbi_path_exists(cfg_path) || hbi_path_is_dir(cfg_path)) {
        hbi_free(a, cfg_path);
        return HBI_OK;
    }

    char *json_buf = NULL;
    size_t json_len = 0;
    hbi_status st = read_entire_file(a, cfg_path, &json_buf, &json_len);
    hbi_free(a, cfg_path);
    if (st != HBI_OK) {
        return st;
    }

    hbi_json_value *root = NULL;
    st = hbi_json_parse(json_buf, json_len, a, &root);
    hbi_free(a, json_buf);
    if (st != HBI_OK) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "config.json: invalid JSON");
    }
    if (!hbi_json_is_object(root)) {
        hbi_json_free(root, a);
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "config.json: root is not an object");
    }

    st = flatten_json_object(session->metadata, root, "");
    if (st == HBI_OK) {
        st = apply_arch_aliases(session->metadata, root);
    }

    if (st == HBI_OK && hbi_json_object_get(root, "hidden_size") == NULL) {
        const hbi_json_value *tc = hbi_json_object_get(root, "text_config");
        if (hbi_json_is_object(tc)) {
            st = flatten_json_object(session->metadata, tc, "");
            if (st == HBI_OK && !hbi_model_metadata_get(session->metadata, "architecture")) {
                st = apply_arch_aliases(session->metadata, tc);
            }
        }
    }

    hbi_json_free(root, a);
    return st;
}

static hbi_status load_hf_generation_config_json(hbi_load_session *session) {
    hbi_allocator *a = session->allocator;
    char *gpath = alloc_join_path(a, session->model_dir, "generation_config.json");
    if (!gpath) {
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "generation_config.json: OOM");
    }
    if (!hbi_path_exists(gpath) || hbi_path_is_dir(gpath)) {
        hbi_free(a, gpath);
        return HBI_OK;
    }

    char *json_buf = NULL;
    size_t json_len = 0;
    hbi_status st = read_entire_file(a, gpath, &json_buf, &json_len);
    hbi_free(a, gpath);
    if (st != HBI_OK) {
        return st;
    }

    hbi_json_value *root = NULL;
    st = hbi_json_parse(json_buf, json_len, a, &root);
    hbi_free(a, json_buf);
    if (st != HBI_OK) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "generation_config.json: invalid JSON");
    }
    if (!hbi_json_is_object(root)) {
        hbi_json_free(root, a);
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "generation_config.json: root is not an object");
    }

    static const char *const k_gen_keys[] = {"eos_token_id", "bos_token_id", "temperature", "top_p",
                                             "top_k"};
    char val_buf[HBI_METADATA_VALUE_MAX];
    char meta_key[HBI_METADATA_KEY_MAX];

    for (size_t i = 0; i < HB_ARRAY_LEN(k_gen_keys); ++i) {
        const hbi_json_value *v = hbi_json_object_get(root, k_gen_keys[i]);
        if (!v || hbi_json_kind_of(v) == HBI_JSON_NULL) {
            continue;
        }
        st = format_json_scalar_or_array(v, val_buf, sizeof(val_buf));
        if (st != HBI_OK) {
            hbi_json_free(root, a);
            return st;
        }
        snprintf(meta_key, sizeof(meta_key), "generation.%s", k_gen_keys[i]);
        st = hbi_model_metadata_set(session->metadata, meta_key, val_buf);
        if (st != HBI_OK) {
            hbi_json_free(root, a);
            return st;
        }
    }

    hbi_json_free(root, a);
    return HBI_OK;
}

static hbi_status load_sharded_safetensors(hbi_load_session *session,
                                           const hbi_format_handler *handler,
                                           const char *index_path) {
    hbi_allocator *a = session->allocator;
    char *json_buf = NULL;
    size_t json_len = 0;
    hbi_status st = read_entire_file(a, index_path, &json_buf, &json_len);
    if (st != HBI_OK) {
        return st;
    }

    hbi_json_value *root = NULL;
    st = hbi_json_parse(json_buf, json_len, a, &root);
    hbi_free(a, json_buf);
    if (st != HBI_OK) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "safetensors index '%s': invalid JSON", index_path);
    }
    if (!hbi_json_is_object(root)) {
        hbi_json_free(root, a);
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "safetensors index: root is not an object");
    }

    const hbi_json_value *weight_map = hbi_json_object_get(root, "weight_map");
    if (!hbi_json_is_object(weight_map) || hbi_json_object_count(weight_map) == 0) {
        hbi_json_free(root, a);
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "safetensors index: missing or empty weight_map");
    }

    size_t wm_count = hbi_json_object_count(weight_map);
    const char **wm_tensors =
        (const char **)hbi_alloc(a, sizeof(char *) * wm_count, 8, HBI_MEM_GENERAL);
    const char **wm_shards =
        (const char **)hbi_alloc(a, sizeof(char *) * wm_count, 8, HBI_MEM_GENERAL);
    const char **distinct_shards =
        (const char **)hbi_alloc(a, sizeof(char *) * wm_count, 8, HBI_MEM_GENERAL);
    bool *wm_seen = (bool *)hbi_alloc(a, sizeof(bool) * wm_count, 0, HBI_MEM_GENERAL);
    if (!wm_tensors || !wm_shards || !distinct_shards || !wm_seen) {
        hbi_free(a, wm_tensors);
        hbi_free(a, wm_shards);
        hbi_free(a, distinct_shards);
        hbi_free(a, wm_seen);
        hbi_json_free(root, a);
        return HBI_ERR_SET(HBI_ERR_OOM, 0, "safetensors index: OOM");
    }
    memset(wm_seen, 0, sizeof(bool) * wm_count);

    uint32_t num_distinct = 0;
    for (size_t i = 0; i < wm_count; ++i) {
        const char *tname = NULL;
        const hbi_json_value *sval = NULL;
        if (!hbi_json_object_member_at(weight_map, i, &tname, &sval) || !tname || !tname[0] ||
            !hbi_json_is_string(sval)) {
            st = HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "safetensors index: malformed weight_map entry");
            goto cleanup_index;
        }
        const char *sname = hbi_json_as_string(sval);
        if (!sname || !sname[0] || strstr(sname, "..") != NULL) {
            st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0, "safetensors index: invalid shard name for '%s'",
                              tname);
            goto cleanup_index;
        }
        for (size_t p = 0; p < i; ++p) {
            if (strcmp(wm_tensors[p], tname) == 0) {
                st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                  "safetensors index: duplicate tensor '%s' in weight_map", tname);
                goto cleanup_index;
            }
        }
        wm_tensors[i] = tname;
        wm_shards[i] = sname;

        bool found = false;
        for (uint32_t s = 0; s < num_distinct; ++s) {
            if (strcmp(distinct_shards[s], sname) == 0) {
                found = true;
                break;
            }
        }
        if (!found) {
            distinct_shards[num_distinct++] = sname;
        }
    }

    for (uint32_t s = 0; s < num_distinct; ++s) {
        char *spath = alloc_join_path(a, session->model_dir, distinct_shards[s]);
        if (!spath) {
            st = HBI_ERR_SET(HBI_ERR_OOM, 0, "safetensors index: OOM");
            goto cleanup_index;
        }
        if (!hbi_path_exists(spath) || hbi_path_is_dir(spath)) {
            st = HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "safetensors index: missing shard '%s'",
                              distinct_shards[s]);
            hbi_free(a, spath);
            goto cleanup_index;
        }
        st = session_add_shard(session, spath, NULL);
        hbi_free(a, spath);
        if (st != HBI_OK) {
            goto cleanup_index;
        }
    }

    for (uint32_t s = 0; s < session->num_shards; ++s) {
        hbi_model_manifest *shard_manifest = NULL;
        st = hbi_model_manifest_create(a, &shard_manifest);
        if (st != HBI_OK) {
            goto cleanup_index;
        }
        st = handler->parse_metadata(session->shards[s].path, a, shard_manifest, session->metadata);
        if (st != HBI_OK) {
            hbi_model_manifest_destroy(shard_manifest);
            goto cleanup_index;
        }
        uint32_t scount = hbi_model_manifest_count(shard_manifest);
        for (uint32_t j = 0; j < scount; ++j) {
            hbi_tensor_entry entry = *hbi_model_manifest_entry(shard_manifest, j);
            if (hbi_model_manifest_find(session->manifest, entry.name) != NULL) {
                hbi_model_manifest_destroy(shard_manifest);
                st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                  "safetensors: duplicate tensor '%s' across shards", entry.name);
                goto cleanup_index;
            }

            size_t wm_idx = wm_count;
            for (size_t k = 0; k < wm_count; ++k) {
                if (strcmp(wm_tensors[k], entry.name) == 0) {
                    wm_idx = k;
                    break;
                }
            }
            if (wm_idx == wm_count || strcmp(wm_shards[wm_idx], distinct_shards[s]) != 0) {
                hbi_model_manifest_destroy(shard_manifest);
                st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                                  "safetensors index: tensor '%s' disagrees with shard '%s'",
                                  entry.name, distinct_shards[s]);
                goto cleanup_index;
            }
            wm_seen[wm_idx] = true;
            entry.shard_index = s;
            st = hbi_model_manifest_add(session->manifest, &entry);
            if (st != HBI_OK) {
                hbi_model_manifest_destroy(shard_manifest);
                goto cleanup_index;
            }
        }
        hbi_model_manifest_destroy(shard_manifest);
    }

    for (size_t i = 0; i < wm_count; ++i) {
        if (!wm_seen[i]) {
            st = HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                              "safetensors index: tensor '%s' listed for '%s' missing from shard",
                              wm_tensors[i], wm_shards[i]);
            goto cleanup_index;
        }
    }

    st = HBI_OK;

cleanup_index:
    hbi_free(a, wm_tensors);
    hbi_free(a, wm_shards);
    hbi_free(a, distinct_shards);
    hbi_free(a, wm_seen);
    hbi_json_free(root, a);
    return st;
}

void hbi_model_load_session_destroy(hbi_load_session *session) {
    if (!session) {
        return;
    }
    hbi_allocator *a = session->allocator;
    if (session->shards) {
        for (uint32_t i = 0; i < session->num_shards; ++i) {
            if (session->shards[i].map) {
                hbi_file_map_close(session->shards[i].map);
            }
            if (session->shards[i].path) {
                hbi_free(a, session->shards[i].path);
            }
        }
        hbi_free(a, session->shards);
    }
    if (session->model_dir) {
        hbi_free(a, session->model_dir);
    }
    hbi_model_manifest_destroy(session->manifest);
    hbi_model_metadata_destroy(session->metadata);
    hbi_free(a, session);
}

const hbi_model_manifest *hbi_load_session_manifest(const hbi_load_session *session) {
    return session ? session->manifest : NULL;
}

const hbi_model_metadata *hbi_load_session_metadata(const hbi_load_session *session) {
    return session ? session->metadata : NULL;
}

const hbi_load_statistics *hbi_load_session_statistics(const hbi_load_session *session) {
    return session ? &session->stats : NULL;
}

hbi_model_format hbi_load_session_format(const hbi_load_session *session) {
    return session ? session->detected_format : HBI_MODEL_FORMAT_UNKNOWN;
}

const char *hbi_load_session_model_dir(const hbi_load_session *session) {
    return session ? session->model_dir : NULL;
}

const char *hbi_load_session_shard_path(const hbi_load_session *session, uint32_t shard_index) {
    if (!session || shard_index >= session->num_shards) {
        return NULL;
    }
    return session->shards[shard_index].path;
}

hbi_status hbi_load_session_tensor_data(const hbi_load_session *s, const hbi_tensor_entry *e,
                                        const void **out_ptr) {
    if (!s || !e || !out_ptr) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "load_session_tensor_data: NULL arg");
    }
    *out_ptr = NULL;
    if (!s->handler || !s->handler->map_tensor || e->shard_index >= s->num_shards ||
        !s->shards[e->shard_index].map) {
        return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0,
                           "load_session_tensor_data: format has no zero-copy mapping");
    }
    return s->handler->map_tensor(s, e, out_ptr);
}

hbi_status hbi_load_session_read_tensor(const hbi_load_session *s, const hbi_tensor_entry *e,
                                        void *buf, size_t buf_size) {
    if (!s || !e || !buf) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "load_session_read_tensor: NULL arg");
    }
    if (!s->handler || !s->handler->read_tensor_data || e->shard_index >= s->num_shards ||
        !s->shards[e->shard_index].path) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "load_session_read_tensor: missing shard or handler");
    }
    return s->handler->read_tensor_data(s->shards[e->shard_index].path, e, buf, buf_size);
}

static inline uint32_t model_read_le_u32(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline uint64_t model_read_le_u64(const uint8_t *p) {
    return ((uint64_t)p[0]) | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16) |
           ((uint64_t)p[3] << 24) | ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
}

hbi_status hbi_load_session_gguf_array(const hbi_load_session *session, const char *key,
                                       hbi_gguf_array_view *out_view) {
    if (!session || !key || !out_view) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "load_session_gguf_array: NULL arg");
    }
    memset(out_view, 0, sizeof(*out_view));
    if (session->num_shards == 0 || !session->shards || !session->shards[0].map) {
        return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "load_session_gguf_array: session not mapped");
    }
    const hbi_model_metadata *md = session->metadata;
    if (!md) {
        return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "load_session_gguf_array: missing '%s'", key);
    }
    const hbi_gguf_array_entry *found = NULL;
    for (uint32_t i = 0; i < md->gguf_array_count; ++i) {
        if (strcmp(md->gguf_arrays[i].key, key) == 0) {
            found = &md->gguf_arrays[i];
            break;
        }
    }
    if (!found) {
        return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "load_session_gguf_array: key '%s' not found",
                            key);
    }
    hbi_file_map *map = session->shards[0].map;
    uint64_t map_size = hbi_file_map_size(map);
    const uint8_t *base = (const uint8_t *)hbi_file_map_data(map);
    if (!base || found->payload_offset > map_size ||
        found->payload_bytes > map_size - found->payload_offset) {
        return HBI_ERR_SETF(HBI_ERR_CORRUPT, 0,
                            "load_session_gguf_array: '%s' exceeds mapped file bounds", key);
    }
    out_view->elem_type = found->elem_type;
    out_view->count = found->count;
    out_view->data = found->count > 0 ? (const void *)(base + found->payload_offset) : NULL;
    out_view->data_bytes = found->payload_bytes;
    out_view->string_offsets = found->string_offsets;
    out_view->mmap_base = base;
    out_view->mmap_size = map_size;
    return HBI_OK;
}

hbi_status hbi_gguf_array_get_string(const hbi_gguf_array_view *view, uint64_t index,
                                     const char **out_ptr, size_t *out_len) {
    if (!view || !out_ptr || !out_len) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "gguf_array_get_string: NULL arg");
    }
    if (view->elem_type != HBI_GGUF_TYPE_STRING) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "gguf_array_get_string: not a string array");
    }
    if (index >= view->count) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "gguf_array_get_string: index out of range");
    }
    if (!view->string_offsets || !view->mmap_base) {
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "gguf_array_get_string: missing string index");
    }
    uint64_t off = view->string_offsets[index];
    if (off > view->mmap_size || view->mmap_size - off < 8u) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "gguf_array_get_string: header out of bounds");
    }
    uint64_t slen = model_read_le_u64(view->mmap_base + off);
    if (slen > view->mmap_size - off - 8u || slen > (uint64_t)SIZE_MAX) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "gguf_array_get_string: string out of bounds");
    }
    *out_ptr = (const char *)(view->mmap_base + off + 8u);
    *out_len = (size_t)slen;
    return HBI_OK;
}

hbi_status hbi_gguf_array_get_f32(const hbi_gguf_array_view *view, uint64_t index, float *out) {
    if (!view || !out || view->elem_type != HBI_GGUF_TYPE_FLOAT32 || index >= view->count ||
        !view->data) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "gguf_array_get_f32: invalid arg/index/type");
    }
    uint64_t off = index * 4u;
    if (off + 4u > view->data_bytes) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "gguf_array_get_f32: out of bounds");
    }
    uint32_t bits = model_read_le_u32((const uint8_t *)view->data + off);
    memcpy(out, &bits, sizeof(*out));
    return HBI_OK;
}

hbi_status hbi_gguf_array_get_i32(const hbi_gguf_array_view *view, uint64_t index, int32_t *out) {
    if (!view || !out || view->elem_type != HBI_GGUF_TYPE_INT32 || index >= view->count ||
        !view->data) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "gguf_array_get_i32: invalid arg/index/type");
    }
    uint64_t off = index * 4u;
    if (off + 4u > view->data_bytes) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "gguf_array_get_i32: out of bounds");
    }
    uint32_t bits = model_read_le_u32((const uint8_t *)view->data + off);
    memcpy(out, &bits, sizeof(*out));
    return HBI_OK;
}

hbi_status hbi_gguf_array_get_u32(const hbi_gguf_array_view *view, uint64_t index, uint32_t *out) {
    if (!view || !out || view->elem_type != HBI_GGUF_TYPE_UINT32 || index >= view->count ||
        !view->data) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "gguf_array_get_u32: invalid arg/index/type");
    }
    uint64_t off = index * 4u;
    if (off + 4u > view->data_bytes) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "gguf_array_get_u32: out of bounds");
    }
    *out = model_read_le_u32((const uint8_t *)view->data + off);
    return HBI_OK;
}

hbi_status hbi_gguf_array_get_bool(const hbi_gguf_array_view *view, uint64_t index, bool *out) {
    if (!view || !out || view->elem_type != HBI_GGUF_TYPE_BOOL || index >= view->count ||
        !view->data) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "gguf_array_get_bool: invalid arg/index/type");
    }
    if (index >= view->data_bytes) {
        return HBI_ERR_SET(HBI_ERR_CORRUPT, 0, "gguf_array_get_bool: out of bounds");
    }
    *out = ((const uint8_t *)view->data)[index] != 0u;
    return HBI_OK;
}

/* ── Load pipeline ───────────────────────────────────────────────────────── */

hbi_status hbi_model_load(const hbi_load_options *options, hbi_allocator *allocator,
                          hbi_load_session **out_session) {
    if (!options || !allocator || !out_session) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "model load: NULL arg");
    }
    *out_session = NULL;

    if (!options->model_path || options->model_path[0] == '\0') {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "model load: empty model_path");
    }

    uint64_t t_start = hbi_time_monotonic_ns();

    /* 1. Create session. */
    hbi_load_session *session = NULL;
    hbi_status st = load_session_create(allocator, &session);
    if (st != HBI_OK) {
        return st;
    }
    session->options = *options;

    /* 2. Resolve directory vs file layout, detect format, and parse metadata. */
    uint64_t t_parse_start = hbi_time_monotonic_ns();
    if (hbi_path_is_dir(options->model_path)) {
        session->model_dir = alloc_norm_dir(allocator, options->model_path);
        if (!session->model_dir) {
            session->state = HBI_LOAD_STATE_FAILED;
            hbi_model_load_session_destroy(session);
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "model load: OOM");
        }

        char *index_path =
            alloc_join_path(allocator, session->model_dir, "model.safetensors.index.json");
        char *single_st_path = alloc_join_path(allocator, session->model_dir, "model.safetensors");
        if (!index_path || !single_st_path) {
            hbi_free(allocator, index_path);
            hbi_free(allocator, single_st_path);
            session->state = HBI_LOAD_STATE_FAILED;
            hbi_model_load_session_destroy(session);
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "model load: OOM");
        }

        if (hbi_path_exists(index_path) && !hbi_path_is_dir(index_path)) {
            hbi_free(allocator, single_st_path);
            if (options->format_hint != HBI_MODEL_FORMAT_UNKNOWN &&
                options->format_hint != HBI_MODEL_FORMAT_SAFETENSORS) {
                hbi_free(allocator, index_path);
                session->state = HBI_LOAD_STATE_FAILED;
                hbi_model_load_session_destroy(session);
                return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0,
                                   "model load: format_hint conflicts with safetensors index");
            }
            session->detected_format = HBI_MODEL_FORMAT_SAFETENSORS;
            session->handler = hbi_format_handler_find(HBI_MODEL_FORMAT_SAFETENSORS);
            if (!session->handler) {
                hbi_free(allocator, index_path);
                session->state = HBI_LOAD_STATE_FAILED;
                hbi_model_load_session_destroy(session);
                return HBI_ERR_SET(HBI_ERR_NOT_FOUND, 0,
                                   "model load: no handler for format 'safetensors'");
            }
            st = load_sharded_safetensors(session, session->handler, index_path);
            hbi_free(allocator, index_path);
        } else if (hbi_path_exists(single_st_path) && !hbi_path_is_dir(single_st_path)) {
            hbi_free(allocator, index_path);
            if (options->format_hint != HBI_MODEL_FORMAT_UNKNOWN &&
                options->format_hint != HBI_MODEL_FORMAT_SAFETENSORS) {
                hbi_free(allocator, single_st_path);
                session->state = HBI_LOAD_STATE_FAILED;
                hbi_model_load_session_destroy(session);
                return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0,
                                   "model load: format_hint conflicts with model.safetensors");
            }
            session->detected_format = HBI_MODEL_FORMAT_SAFETENSORS;
            session->handler = hbi_format_handler_find(HBI_MODEL_FORMAT_SAFETENSORS);
            if (!session->handler) {
                hbi_free(allocator, single_st_path);
                session->state = HBI_LOAD_STATE_FAILED;
                hbi_model_load_session_destroy(session);
                return HBI_ERR_SET(HBI_ERR_NOT_FOUND, 0,
                                   "model load: no handler for format 'safetensors'");
            }
            st = session_add_shard(session, single_st_path, NULL);
            if (st == HBI_OK) {
                st = session->handler->parse_metadata(single_st_path, allocator, session->manifest,
                                                      session->metadata);
            }
            hbi_free(allocator, single_st_path);
        } else {
            hbi_free(allocator, index_path);
            hbi_free(allocator, single_st_path);
            char **entries = NULL;
            size_t entry_count = 0;
            st = hbi_dir_list(session->model_dir, &entries, &entry_count);
            if (st != HBI_OK) {
                session->state = HBI_LOAD_STATE_FAILED;
                hbi_model_load_session_destroy(session);
                return st;
            }
            const char *gguf_match = NULL;
            size_t gguf_count = 0;
            char multi_list[512];
            size_t multi_pos = 0;
            multi_list[0] = '\0';
            for (size_t i = 0; i < entry_count; ++i) {
                if (!has_suffix(entries[i], ".gguf")) {
                    continue;
                }
                char *cand = alloc_join_path(allocator, session->model_dir, entries[i]);
                if (!cand) {
                    hbi_dir_list_free(entries, entry_count);
                    session->state = HBI_LOAD_STATE_FAILED;
                    hbi_model_load_session_destroy(session);
                    return HBI_ERR_SET(HBI_ERR_OOM, 0, "model load: OOM");
                }
                bool is_dir = hbi_path_is_dir(cand);
                hbi_free(allocator, cand);
                if (is_dir) {
                    continue;
                }
                gguf_match = entries[i];
                gguf_count++;
                if (multi_pos + strlen(entries[i]) + 3 < sizeof(multi_list)) {
                    if (multi_pos > 0) {
                        multi_list[multi_pos++] = ',';
                        multi_list[multi_pos++] = ' ';
                    }
                    size_t elen = strlen(entries[i]);
                    memcpy(multi_list + multi_pos, entries[i], elen);
                    multi_pos += elen;
                    multi_list[multi_pos] = '\0';
                }
            }
            if (gguf_count > 1) {
                char *dir_copy = alloc_strdup(allocator, session->model_dir);
                hbi_dir_list_free(entries, entry_count);
                session->state = HBI_LOAD_STATE_FAILED;
                hbi_model_load_session_destroy(session);
                hbi_status err = HBI_ERR_SETF(HBI_ERR_INVALID_ARG, 0,
                                              "model load: multiple GGUF files in '%s': %s",
                                              dir_copy ? dir_copy : "", multi_list);
                if (dir_copy) {
                    hbi_free(allocator, dir_copy);
                }
                return err;
            }
            if (gguf_count == 0) {
                char *dir_copy = alloc_strdup(allocator, session->model_dir);
                hbi_dir_list_free(entries, entry_count);
                session->state = HBI_LOAD_STATE_FAILED;
                hbi_model_load_session_destroy(session);
                hbi_status err =
                    HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "model load: no model weights found in '%s'",
                                 dir_copy ? dir_copy : "");
                if (dir_copy) {
                    hbi_free(allocator, dir_copy);
                }
                return err;
            }
            char *gguf_path = alloc_join_path(allocator, session->model_dir, gguf_match);
            hbi_dir_list_free(entries, entry_count);
            if (!gguf_path) {
                session->state = HBI_LOAD_STATE_FAILED;
                hbi_model_load_session_destroy(session);
                return HBI_ERR_SET(HBI_ERR_OOM, 0, "model load: OOM");
            }
            if (options->format_hint != HBI_MODEL_FORMAT_UNKNOWN &&
                options->format_hint != HBI_MODEL_FORMAT_GGUF) {
                hbi_free(allocator, gguf_path);
                session->state = HBI_LOAD_STATE_FAILED;
                hbi_model_load_session_destroy(session);
                return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0,
                                   "model load: format_hint conflicts with .gguf file");
            }
            session->detected_format = HBI_MODEL_FORMAT_GGUF;
            session->handler = hbi_format_handler_find(HBI_MODEL_FORMAT_GGUF);
            if (!session->handler) {
                hbi_free(allocator, gguf_path);
                session->state = HBI_LOAD_STATE_FAILED;
                hbi_model_load_session_destroy(session);
                return HBI_ERR_SET(HBI_ERR_NOT_FOUND, 0,
                                   "model load: no handler for format 'gguf'");
            }
            st = session_add_shard(session, gguf_path, NULL);
            if (st == HBI_OK) {
                st = session->handler->parse_metadata(gguf_path, allocator, session->manifest,
                                                      session->metadata);
            }
            hbi_free(allocator, gguf_path);
        }
    } else {
        session->model_dir = alloc_parent_dir(allocator, options->model_path);
        if (!session->model_dir) {
            session->state = HBI_LOAD_STATE_FAILED;
            hbi_model_load_session_destroy(session);
            return HBI_ERR_SET(HBI_ERR_OOM, 0, "model load: OOM");
        }

        hbi_model_format fmt = options->format_hint;
        if (fmt == HBI_MODEL_FORMAT_UNKNOWN) {
            fmt = hbi_format_handler_detect(options->model_path);
        }
        if (fmt == HBI_MODEL_FORMAT_UNKNOWN) {
            session->state = HBI_LOAD_STATE_FAILED;
            hbi_model_load_session_destroy(session);
            return HBI_ERR_SETF(HBI_ERR_UNSUPPORTED, 0,
                                "model load: could not detect format for '%s'",
                                options->model_path);
        }
        session->detected_format = fmt;

        const hbi_format_handler *handler = hbi_format_handler_find(fmt);
        if (!handler) {
            session->state = HBI_LOAD_STATE_FAILED;
            hbi_model_load_session_destroy(session);
            return HBI_ERR_SETF(HBI_ERR_NOT_FOUND, 0, "model load: no handler for format '%s'",
                                hbi_model_format_str(fmt));
        }
        session->handler = handler;

        st = session_add_shard(session, options->model_path, NULL);
        if (st == HBI_OK) {
            st = handler->parse_metadata(options->model_path, allocator, session->manifest,
                                         session->metadata);
        }
    }
    /* 4b. For directory loads, flatten config.json and generation_config.json
     *     after format metadata parsing so config.json wins on collisions. */
    if (st == HBI_OK && hbi_path_is_dir(options->model_path)) {
        st = load_hf_config_json(session);
        if (st == HBI_OK) {
            st = load_hf_generation_config_json(session);
        }
    }
    session->stats.metadata_parse_time_ns = hbi_time_monotonic_ns() - t_parse_start;

    if (st != HBI_OK) {
        session->state = HBI_LOAD_STATE_FAILED;
        hbi_model_load_session_destroy(session);
        return st;
    }
    session->state = HBI_LOAD_STATE_PARSED;

    /* 5. Validate manifest. */
    uint64_t t_val_start = hbi_time_monotonic_ns();
    st = hbi_model_manifest_validate(session->manifest);
    session->stats.validation_time_ns = hbi_time_monotonic_ns() - t_val_start;

    if (st != HBI_OK) {
        session->stats.validation_errors++;
        if (options->flags & HBI_LOAD_STRICT) {
            session->state = HBI_LOAD_STATE_FAILED;
            hbi_model_load_session_destroy(session);
            return st;
        }
        /* Non-strict: log as warning, continue. */
        session->stats.validation_warnings++;
    }
    session->state = HBI_LOAD_STATE_VALIDATED;

    /* 6. Map data file(s) when the format supports zero-copy access. */
    if (session->handler->map_tensor) {
        for (uint32_t i = 0; i < session->num_shards; ++i) {
            st = hbi_file_map_open(&session->shards[i].map, session->shards[i].path);
            if (st != HBI_OK) {
                session->state = HBI_LOAD_STATE_FAILED;
                hbi_model_load_session_destroy(session);
                return st;
            }
        }
    }

    /* 7. Compute statistics. */
    session->stats.tensors_registered = hbi_model_manifest_count(session->manifest);
    uint64_t total_bytes = 0;
    for (uint32_t i = 0; i < session->stats.tensors_registered; ++i) {
        const hbi_tensor_entry *e = hbi_model_manifest_entry(session->manifest, i);
        total_bytes += e->byte_size;
    }
    session->stats.bytes_indexed = total_bytes;

    /* 7. Finalize. */
    session->state = HBI_LOAD_STATE_COMPLETE;
    session->stats.total_load_time_ns = hbi_time_monotonic_ns() - t_start;

    *out_session = session;
    return HBI_OK;
}

/* ── Module identity / self-test ─────────────────────────────────────────── */

const char *hbi_model_name(void) {
    return "model";
}

hbi_status hbi_model_selftest(void) {
    /* Verify format string table. */
    if (strcmp(hbi_model_format_str(HBI_MODEL_FORMAT_GGUF), "gguf") != 0) {
        return HBI_ERR_SET(HBI_ERR_INTERNAL, 0, "model selftest: format string mismatch");
    }
    return HBI_OK;
}
