/* model_test.c — comprehensive tests for the Model Loader Framework (RFC-011). */
#include "memory/memory.h"
#include "model/model.h"
#include "model/model_internal.h"
#include "platform/platform.h"
#include <stdatomic.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ASSERT(cond, msg)                                                                          \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);                                \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

/* ── Mock format handler for testing the pipeline ────────────────────────── */

static bool mock_detect(const char *path) {
    /* Match any path ending in ".mock" */
    const char *ext = strrchr(path, '.');
    return ext && strcmp(ext, ".mock") == 0;
}

static hbi_status mock_parse_metadata(const char *path, hbi_allocator *allocator,
                                      hbi_model_manifest *manifest, hbi_model_metadata *metadata) {
    HB_UNUSED(path);
    HB_UNUSED(allocator);

    /* Add two fake tensor entries. */
    hbi_tensor_entry e1;
    memset(&e1, 0, sizeof(e1));
    strncpy(e1.name, "model.embed_tokens.weight", HBI_TENSOR_NAME_MAX - 1);
    e1.shape.rank = 2;
    e1.shape.dims[0] = 128256;
    e1.shape.dims[1] = 4096;
    e1.dtype = HBI_DTYPE_FP32;
    e1.file_offset = 1024;
    e1.byte_size = 128256u * 4096u * 4u;
    e1.required_alignment = 64;
    e1.shard_index = 0;
    e1.residency = HBI_RESIDENCY_RESIDENT;

    hbi_status st = hbi_model_manifest_add(manifest, &e1);
    if (st != HBI_OK) {
        return st;
    }

    hbi_tensor_entry e2;
    memset(&e2, 0, sizeof(e2));
    strncpy(e2.name, "model.layers.0.self_attn.q_proj.weight", HBI_TENSOR_NAME_MAX - 1);
    e2.shape.rank = 2;
    e2.shape.dims[0] = 4096;
    e2.shape.dims[1] = 4096;
    e2.dtype = HBI_DTYPE_FP16;
    e2.file_offset = 2101248;
    e2.byte_size = 4096u * 4096u * 2u;
    e2.required_alignment = 64;
    e2.shard_index = 0;
    e2.residency = HBI_RESIDENCY_STREAMABLE;

    st = hbi_model_manifest_add(manifest, &e2);
    if (st != HBI_OK) {
        return st;
    }

    /* Add metadata. */
    st = hbi_model_metadata_set(metadata, "architecture", "llama");
    if (st != HBI_OK) {
        return st;
    }
    st = hbi_model_metadata_set(metadata, "hidden_size", "4096");
    if (st != HBI_OK) {
        return st;
    }

    return HBI_OK;
}

static hbi_status mock_read_tensor_data(const char *path, const hbi_tensor_entry *entry, void *buf,
                                        size_t buf_size) {
    HB_UNUSED(path);
    HB_UNUSED(entry);
    HB_UNUSED(buf);
    HB_UNUSED(buf_size);
    return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "mock: read not implemented");
}

static const hbi_format_handler g_mock_handler = {
    .name = "mock",
    .format = HBI_MODEL_FORMAT_GGUF, /* reuse an enum value for the mock */
    .detect = mock_detect,
    .parse_metadata = mock_parse_metadata,
    .read_tensor_data = mock_read_tensor_data,
};

/* ── Tests ───────────────────────────────────────────────────────────────── */

static int test_manifest_lifecycle(void) {
    hbi_model_manifest *m = NULL;
    hbi_status st = hbi_model_manifest_create(hbi_allocator_system(), &m);
    ASSERT(st == HBI_OK, "manifest create");
    ASSERT(hbi_model_manifest_count(m) == 0, "manifest starts empty");

    /* Add an entry. */
    hbi_tensor_entry e;
    memset(&e, 0, sizeof(e));
    strncpy(e.name, "test.weight", HBI_TENSOR_NAME_MAX - 1);
    e.shape.rank = 1;
    e.shape.dims[0] = 100;
    e.dtype = HBI_DTYPE_FP32;
    e.byte_size = 400;
    e.required_alignment = 4;

    st = hbi_model_manifest_add(m, &e);
    ASSERT(st == HBI_OK, "manifest add");
    ASSERT(hbi_model_manifest_count(m) == 1, "manifest count == 1");

    /* Find by name. */
    const hbi_tensor_entry *found = hbi_model_manifest_find(m, "test.weight");
    ASSERT(found != NULL, "manifest find");
    ASSERT(strcmp(found->name, "test.weight") == 0, "manifest find name match");
    ASSERT(found->byte_size == 400, "manifest find byte_size");

    /* Find by index. */
    const hbi_tensor_entry *by_idx = hbi_model_manifest_entry(m, 0);
    ASSERT(by_idx != NULL, "manifest entry by index");
    ASSERT(by_idx == found, "manifest entry ptrs match");

    /* Not found. */
    ASSERT(hbi_model_manifest_find(m, "nonexistent") == NULL, "find nonexistent");
    ASSERT(hbi_model_manifest_entry(m, 999) == NULL, "entry out of range");

    hbi_model_manifest_destroy(m);
    return 0;
}

static int test_manifest_duplicate_rejected(void) {
    hbi_model_manifest *m = NULL;
    hbi_model_manifest_create(hbi_allocator_system(), &m);

    hbi_tensor_entry e;
    memset(&e, 0, sizeof(e));
    strncpy(e.name, "dup.weight", HBI_TENSOR_NAME_MAX - 1);
    e.shape.rank = 1;
    e.shape.dims[0] = 10;
    e.dtype = HBI_DTYPE_FP32;
    e.byte_size = 40;

    ASSERT(hbi_model_manifest_add(m, &e) == HBI_OK, "first add ok");
    ASSERT(hbi_model_manifest_add(m, &e) == HBI_ERR_STATE, "duplicate rejected");
    ASSERT(hbi_model_manifest_count(m) == 1, "count stays 1");

    hbi_model_manifest_destroy(m);
    return 0;
}

static int test_manifest_validation(void) {
    hbi_model_manifest *m = NULL;
    hbi_model_manifest_create(hbi_allocator_system(), &m);

    /* Empty manifest is valid. */
    ASSERT(hbi_model_manifest_validate(m) == HBI_OK, "empty manifest valid");

    /* Add a valid entry. */
    hbi_tensor_entry e;
    memset(&e, 0, sizeof(e));
    strncpy(e.name, "valid", HBI_TENSOR_NAME_MAX - 1);
    e.shape.rank = 1;
    e.shape.dims[0] = 10;
    e.dtype = HBI_DTYPE_FP32;
    e.byte_size = 40;
    hbi_model_manifest_add(m, &e);
    ASSERT(hbi_model_manifest_validate(m) == HBI_OK, "valid manifest passes");

    hbi_model_manifest_destroy(m);

    /* Invalid entry: empty name. */
    hbi_model_manifest_create(hbi_allocator_system(), &m);
    hbi_tensor_entry bad;
    memset(&bad, 0, sizeof(bad));
    bad.dtype = HBI_DTYPE_FP32;
    bad.byte_size = 10;
    bad.shape.rank = 1;
    bad.shape.dims[0] = 1;
    ASSERT(hbi_model_manifest_add(m, &bad) == HBI_ERR_INVALID_ARG, "empty name rejected on add");
    hbi_model_manifest_destroy(m);

    /* Invalid entry: zero byte_size. */
    hbi_model_manifest_create(hbi_allocator_system(), &m);
    memset(&bad, 0, sizeof(bad));
    strncpy(bad.name, "zero_size", HBI_TENSOR_NAME_MAX - 1);
    bad.dtype = HBI_DTYPE_FP32;
    bad.byte_size = 0;
    bad.shape.rank = 1;
    bad.shape.dims[0] = 1;
    ASSERT(hbi_model_manifest_add(m, &bad) == HBI_ERR_INVALID_ARG,
           "zero byte_size rejected on add");
    hbi_model_manifest_destroy(m);

    return 0;
}

static int test_metadata_lifecycle(void) {
    hbi_model_metadata *md = NULL;
    hbi_status st = hbi_model_metadata_create(hbi_allocator_system(), &md);
    ASSERT(st == HBI_OK, "metadata create");
    ASSERT(hbi_model_metadata_count(md) == 0, "metadata starts empty");

    st = hbi_model_metadata_set(md, "arch", "llama");
    ASSERT(st == HBI_OK, "metadata set");
    ASSERT(hbi_model_metadata_count(md) == 1, "metadata count == 1");

    const char *val = hbi_model_metadata_get(md, "arch");
    ASSERT(val != NULL, "metadata get");
    ASSERT(strcmp(val, "llama") == 0, "metadata value match");

    /* Overwrite. */
    st = hbi_model_metadata_set(md, "arch", "gpt2");
    ASSERT(st == HBI_OK, "metadata overwrite");
    ASSERT(hbi_model_metadata_count(md) == 1, "count stays 1 after overwrite");
    val = hbi_model_metadata_get(md, "arch");
    ASSERT(strcmp(val, "gpt2") == 0, "overwritten value match");

    /* Not found. */
    ASSERT(hbi_model_metadata_get(md, "nonexistent") == NULL, "get nonexistent");

    hbi_model_metadata_destroy(md);
    return 0;
}

static int test_format_handler_registry(void) {
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_handler_count() == 0, "registry starts empty");

    hbi_status st = hbi_format_handler_register(&g_mock_handler);
    ASSERT(st == HBI_OK, "register mock handler");
    ASSERT(hbi_format_handler_count() == 1, "count == 1");

    /* Duplicate format rejected. */
    st = hbi_format_handler_register(&g_mock_handler);
    ASSERT(st == HBI_ERR_STATE, "duplicate format rejected");

    /* Detect. */
    hbi_model_format fmt = hbi_format_handler_detect("model.mock");
    ASSERT(fmt == HBI_MODEL_FORMAT_GGUF, "detect mock format");

    fmt = hbi_format_handler_detect("model.unknown");
    ASSERT(fmt == HBI_MODEL_FORMAT_UNKNOWN, "detect unknown format");

    /* Find. */
    const hbi_format_handler *h = hbi_format_handler_find(HBI_MODEL_FORMAT_GGUF);
    ASSERT(h != NULL, "find handler");
    ASSERT(h == &g_mock_handler, "find returns mock handler");

    ASSERT(hbi_format_handler_find(HBI_MODEL_FORMAT_SAFETENSORS) == NULL,
           "find unregistered returns NULL");

    hbi_format_handler_registry_clear();
    return 0;
}

static int test_load_pipeline_with_mock(void) {
    hbi_format_handler_registry_clear();
    hbi_format_handler_register(&g_mock_handler);

    hbi_load_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.model_path = "test_model.mock";
    opts.format_hint = HBI_MODEL_FORMAT_UNKNOWN; /* auto-detect */

    hbi_load_session *session = NULL;
    hbi_status st = hbi_model_load(&opts, hbi_allocator_system(), &session);
    ASSERT(st == HBI_OK, "model load succeeds");
    ASSERT(session != NULL, "session not NULL");

    /* Check format. */
    ASSERT(hbi_load_session_format(session) == HBI_MODEL_FORMAT_GGUF,
           "session format is GGUF (mock)");

    /* Check manifest. */
    const hbi_model_manifest *m = hbi_load_session_manifest(session);
    ASSERT(m != NULL, "session manifest not NULL");
    ASSERT(hbi_model_manifest_count(m) == 2, "manifest has 2 tensors");

    const hbi_tensor_entry *emb = hbi_model_manifest_find(m, "model.embed_tokens.weight");
    ASSERT(emb != NULL, "find embed_tokens");
    ASSERT(emb->dtype == HBI_DTYPE_FP32, "embed dtype is FP32");
    ASSERT(emb->residency == HBI_RESIDENCY_RESIDENT, "embed is resident");

    const hbi_tensor_entry *qp =
        hbi_model_manifest_find(m, "model.layers.0.self_attn.q_proj.weight");
    ASSERT(qp != NULL, "find q_proj");
    ASSERT(qp->dtype == HBI_DTYPE_FP16, "q_proj dtype is FP16");
    ASSERT(qp->residency == HBI_RESIDENCY_STREAMABLE, "q_proj is streamable");

    /* Check metadata. */
    const hbi_model_metadata *md = hbi_load_session_metadata(session);
    ASSERT(md != NULL, "session metadata not NULL");
    ASSERT(hbi_model_metadata_count(md) == 2, "metadata has 2 entries");
    const char *arch = hbi_model_metadata_get(md, "architecture");
    ASSERT(arch != NULL && strcmp(arch, "llama") == 0, "architecture = llama");

    /* Check statistics. */
    const hbi_load_statistics *stats = hbi_load_session_statistics(session);
    ASSERT(stats != NULL, "statistics not NULL");
    ASSERT(stats->tensors_registered == 2, "2 tensors registered");
    ASSERT(stats->bytes_indexed > 0, "bytes indexed > 0");
    ASSERT(stats->total_load_time_ns > 0, "total load time > 0");

    hbi_model_load_session_destroy(session);
    hbi_format_handler_registry_clear();
    return 0;
}

static int test_load_pipeline_errors(void) {
    hbi_format_handler_registry_clear();

    /* NULL options. */
    hbi_load_session *session = NULL;
    hbi_status st = hbi_model_load(NULL, hbi_allocator_system(), &session);
    ASSERT(st == HBI_ERR_INVALID_ARG, "NULL options rejected");

    /* Empty path. */
    hbi_load_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.model_path = "";
    st = hbi_model_load(&opts, hbi_allocator_system(), &session);
    ASSERT(st == HBI_ERR_INVALID_ARG, "empty path rejected");

    /* No handler registered, auto-detect fails. */
    opts.model_path = "model.mock";
    st = hbi_model_load(&opts, hbi_allocator_system(), &session);
    ASSERT(st == HBI_ERR_UNSUPPORTED, "no handler = unsupported");

    hbi_format_handler_registry_clear();
    return 0;
}

static int test_selftest(void) {
    ASSERT(hbi_model_selftest() == HBI_OK, "selftest passes");
    ASSERT(strcmp(hbi_model_name(), "model") == 0, "module name");
    return 0;
}

/* ── Safetensors round-trip (RFC-015) ────────────────────────────────────── */

/* Write a minimal safetensors file: 8-byte LE header length, JSON header, then
 * a data region sized to cover the declared tensors. Returns 0 on success. */
static int write_safetensors(const char *path, const char *json, size_t data_bytes) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        return 1;
    }
    uint64_t hlen = (uint64_t)strlen(json);
    uint8_t lenbuf[8];
    for (int i = 0; i < 8; i++) {
        lenbuf[i] = (uint8_t)((hlen >> (8 * i)) & 0xFFu);
    }
    int ok = 1;
    if (fwrite(lenbuf, 1, 8, f) == 8 && fwrite(json, 1, (size_t)hlen, f) == (size_t)hlen) {
        /* Zero-fill the data region. */
        ok = 0;
        for (size_t i = 0; i < data_bytes; i++) {
            if (fputc(0, f) == EOF) {
                ok = 1;
                break;
            }
        }
    }
    fclose(f);
    return ok;
}

static int test_safetensors_roundtrip(void) {
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_safetensors_register() == HBI_OK, "register safetensors");

    /* Two f32 tensors: w [2,3]=24B at [0,24), b [3]=12B at [24,36). */
    const char *json = "{\"__metadata__\":{\"architecture\":\"gpt_oss\"},"
                       "\"w\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]},"
                       "\"b\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[24,36]}}";
    const char *path = "test_tmp_model.safetensors";
    ASSERT(write_safetensors(path, json, 36) == 0, "write fixture");

    hbi_load_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.model_path = path;
    opts.format_hint = HBI_MODEL_FORMAT_UNKNOWN;

    hbi_load_session *session = NULL;
    hbi_status st = hbi_model_load(&opts, hbi_allocator_system(), &session);
    ASSERT(st == HBI_OK, "load safetensors");
    ASSERT(session != NULL, "session non-null");

    const hbi_model_manifest *man = hbi_load_session_manifest(session);
    ASSERT(hbi_model_manifest_count(man) == 2, "two tensors");

    const hbi_tensor_entry *w = hbi_model_manifest_find(man, "w");
    ASSERT(w != NULL, "find w");
    ASSERT(w->dtype == HBI_DTYPE_FP32, "w dtype");
    ASSERT(w->shape.rank == 2 && w->shape.dims[0] == 2 && w->shape.dims[1] == 3, "w shape");
    ASSERT(w->byte_size == 24, "w byte_size");

    const hbi_tensor_entry *b = hbi_model_manifest_find(man, "b");
    ASSERT(b != NULL, "find b");
    ASSERT(b->file_offset == w->file_offset + 24, "b offset follows w");

    const hbi_model_metadata *md = hbi_load_session_metadata(session);
    const char *arch = hbi_model_metadata_get(md, "architecture");
    ASSERT(arch != NULL && strcmp(arch, "gpt_oss") == 0, "metadata architecture");

    /* Read tensor data back. */
    const hbi_format_handler *h = hbi_format_handler_find(HBI_MODEL_FORMAT_SAFETENSORS);
    ASSERT(h != NULL, "handler present");
    float buf[6] = {1, 2, 3, 4, 5, 6};
    st = h->read_tensor_data(path, w, buf, sizeof(buf));
    ASSERT(st == HBI_OK, "read w data");
    ASSERT(buf[0] == 0.0f && buf[5] == 0.0f, "w data zero-filled");

    hbi_model_load_session_destroy(session);
    remove(path);
    return 0;
}

static int test_safetensors_corrupt(void) {
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_safetensors_register() == HBI_OK, "register safetensors");

    /* data_offsets past EOF: declares 100 bytes but file has only 4. */
    const char *json = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,100]}}";
    const char *path = "test_tmp_bad.safetensors";
    ASSERT(write_safetensors(path, json, 4) == 0, "write bad fixture");

    hbi_load_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.model_path = path;

    hbi_load_session *session = NULL;
    hbi_status st = hbi_model_load(&opts, hbi_allocator_system(), &session);
    ASSERT(st != HBI_OK, "reject out-of-bounds tensor");
    ASSERT(session == NULL, "no session on failure");
    remove(path);

    /* Unknown dtype. */
    const char *json2 = "{\"w\":{\"dtype\":\"C64\",\"shape\":[1],\"data_offsets\":[0,8]}}";
    ASSERT(write_safetensors(path, json2, 8) == 0, "write bad dtype");
    session = NULL;
    st = hbi_model_load(&opts, hbi_allocator_system(), &session);
    ASSERT(st != HBI_OK, "reject unknown dtype");
    remove(path);
    return 0;
}

static int test_manifest_overflow(void) {
    hbi_model_manifest *m = NULL;
    hbi_model_manifest_create(hbi_allocator_system(), &m);

    /* a. byte_size = UINT64_MAX — should be rejected. */
    hbi_tensor_entry bad;
    memset(&bad, 0, sizeof(bad));
    strncpy(bad.name, "giant_tensor", HBI_TENSOR_NAME_MAX - 1);
    bad.dtype = HBI_DTYPE_FP32;
    bad.byte_size = UINT64_MAX;
    bad.shape.rank = 1;
    bad.shape.dims[0] = 100;

    ASSERT(hbi_model_manifest_add(m, &bad) != HBI_OK, "UINT64_MAX byte_size rejected on add");

    /* b. shape.dims[0] that would cause overflow when byte_size is computed */
    /* wait, we can just test if the loader validates shape vs byte_size. Let's do it */
    memset(&bad, 0, sizeof(bad));
    strncpy(bad.name, "shape_mismatch", HBI_TENSOR_NAME_MAX - 1);
    bad.dtype = HBI_DTYPE_FP32;
    bad.byte_size = 40; /* 10 floats */
    bad.shape.rank = 1;
    bad.shape.dims[0] =
        (int64_t)(UINT64_MAX / 4) + 1; /* Giant shape that overflows if we multiply by 4 */

    ASSERT(hbi_model_manifest_add(m, &bad) == HBI_OK, "manifest add shape_mismatch");
    ASSERT(hbi_model_manifest_validate(m) != HBI_OK,
           "shape mismatch with byte_size rejected on validate");
    hbi_model_manifest_destroy(m);

    return 0;
}

static int test_safetensors_overflow(void) {
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_safetensors_register() == HBI_OK, "register safetensors");

    /* c. data_offsets in a safetensors file where end_offset - start_offset overflows a size_t */
    /* Let's try 0 and UINT64_MAX, but as JSON numbers. Let's make end_offset just larger than
     * SIZE_MAX (or close to UINT64_MAX) */
    char json[256];
    snprintf(json, sizeof(json),
             "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,%llu]}}",
             (unsigned long long)UINT64_MAX);
    const char *path = "test_tmp_overflow.safetensors";

    FILE *f = fopen(path, "wb");
    uint64_t hlen = (uint64_t)strlen(json);
    uint8_t lenbuf[8];
    for (int i = 0; i < 8; i++) {
        lenbuf[i] = (uint8_t)((hlen >> (8 * i)) & 0xFFu);
    }
    fwrite(lenbuf, 1, 8, f);
    fwrite(json, 1, (size_t)hlen, f);
    fclose(f);

    hbi_load_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.model_path = path;

    hbi_load_session *session = NULL;
    hbi_status st = hbi_model_load(&opts, hbi_allocator_system(), &session);
    ASSERT(st != HBI_OK, "reject overflow data_offsets");
    if (session)
        hbi_model_load_session_destroy(session);
    remove(path);

    return 0;
}

/* ── Concurrent load sessions test ── */
struct model_loader_args {
    const char *path;
    atomic_int *failures;
};

static void loader_thread_fn(void *arg) {
    struct model_loader_args *args = (struct model_loader_args *)arg;
    hbi_load_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.model_path = args->path;
    opts.format_hint = HBI_MODEL_FORMAT_GGUF;

    hbi_load_session *session = NULL;
    hbi_status st = hbi_model_load(&opts, hbi_allocator_system(), &session);
    if (st != HBI_OK || session == NULL) {
        atomic_fetch_add(args->failures, 1);
        return;
    }

    const hbi_model_manifest *m = hbi_load_session_manifest(session);
    if (hbi_model_manifest_count(m) != 2) {
        atomic_fetch_add(args->failures, 1);
    }

    hbi_model_load_session_destroy(session);
}

static int test_concurrent_load_sessions(void) {
    hbi_format_handler_registry_clear();
    hbi_format_handler_register(&g_mock_handler);

    atomic_int failures = 0;
    struct model_loader_args args[4];
    const char *paths[4] = {"model1.mock", "model2.mock", "model3.mock", "model4.mock"};

    hbi_thread *threads[4];
    for (int i = 0; i < 4; i++) {
        args[i].path = paths[i];
        args[i].failures = &failures;
        ASSERT(hbi_thread_create(&threads[i], loader_thread_fn, &args[i]) == HBI_OK,
               "thread create");
    }

    for (int i = 0; i < 4; i++) {
        ASSERT(hbi_thread_join(threads[i]) == HBI_OK, "thread join");
    }

    ASSERT(atomic_load(&failures) == 0, "no corruption in concurrent model load");
    hbi_format_handler_registry_clear();
    return 0;
}

static int test_tiny_llama_fixture_load(void) {
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_safetensors_register() == HBI_OK, "register safetensors");

    const char *f32_path = "tests/fixtures/tiny_llama/model.safetensors";
    hbi_load_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.model_path = f32_path;
    opts.format_hint = HBI_MODEL_FORMAT_SAFETENSORS;

    hbi_load_session *session = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &session) == HBI_OK,
           "load tiny_llama f32");
    ASSERT(session != NULL, "tiny_llama session non-NULL");

    const hbi_model_manifest *m = hbi_load_session_manifest(session);
    ASSERT(m != NULL, "tiny_llama manifest non-NULL");
    ASSERT(hbi_model_manifest_count(m) == 21u, "tiny_llama has 21 tensors");

    const hbi_tensor_entry *emb = hbi_model_manifest_find(m, "model.embed_tokens.weight");
    ASSERT(emb != NULL, "find embed_tokens.weight");
    ASSERT(emb->dtype == HBI_DTYPE_FP32, "embed_tokens dtype FP32");
    ASSERT(emb->shape.rank == 2 && emb->shape.dims[0] == 256 && emb->shape.dims[1] == 64,
           "embed_tokens shape [256, 64]");

    const hbi_tensor_entry *q0 =
        hbi_model_manifest_find(m, "model.layers.0.self_attn.q_proj.weight");
    ASSERT(q0 != NULL, "find layer 0 q_proj");
    ASSERT(q0->dtype == HBI_DTYPE_FP32, "q_proj dtype FP32");
    ASSERT(q0->shape.rank == 2 && q0->shape.dims[0] == 64 && q0->shape.dims[1] == 64,
           "q_proj shape [64, 64]");

    const hbi_tensor_entry *k0 =
        hbi_model_manifest_find(m, "model.layers.0.self_attn.k_proj.weight");
    ASSERT(k0 != NULL, "find layer 0 k_proj");
    ASSERT(k0->dtype == HBI_DTYPE_FP32, "k_proj dtype FP32");
    ASSERT(k0->shape.rank == 2 && k0->shape.dims[0] == 32 && k0->shape.dims[1] == 64,
           "k_proj shape [32, 64]");

    const hbi_tensor_entry *d1 = hbi_model_manifest_find(m, "model.layers.1.mlp.down_proj.weight");
    ASSERT(d1 != NULL, "find layer 1 down_proj");
    ASSERT(d1->dtype == HBI_DTYPE_FP32, "down_proj dtype FP32");
    ASSERT(d1->shape.rank == 2 && d1->shape.dims[0] == 64 && d1->shape.dims[1] == 128,
           "down_proj shape [64, 128]");

    const hbi_tensor_entry *norm = hbi_model_manifest_find(m, "model.norm.weight");
    ASSERT(norm != NULL, "find model.norm.weight");
    ASSERT(norm->dtype == HBI_DTYPE_FP32, "norm dtype FP32");
    ASSERT(norm->shape.rank == 1 && norm->shape.dims[0] == 64, "norm shape [64]");

    const hbi_tensor_entry *lm = hbi_model_manifest_find(m, "lm_head.weight");
    ASSERT(lm != NULL, "find lm_head.weight");
    ASSERT(lm->dtype == HBI_DTYPE_FP32, "lm_head dtype FP32");
    ASSERT(lm->shape.rank == 2 && lm->shape.dims[0] == 256 && lm->shape.dims[1] == 64,
           "lm_head shape [256, 64]");

    float norm_buf[64];
    ASSERT(session->handler->read_tensor_data(f32_path, norm, norm_buf, sizeof(norm_buf)) == HBI_OK,
           "read model.norm.weight");
    ASSERT(norm_buf[0] >= -0.081f && norm_buf[0] <= 0.081f, "norm_buf[0] in [-0.08, 0.08]");

    hbi_model_load_session_destroy(session);

    /* Also verify the BF16 fixture loads cleanly with BF16 dtypes. */
    const char *bf16_path = "tests/fixtures/tiny_llama_bf16/model.safetensors";
    opts.model_path = bf16_path;
    session = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &session) == HBI_OK,
           "load tiny_llama bf16");
    m = hbi_load_session_manifest(session);
    ASSERT(hbi_model_manifest_count(m) == 21u, "tiny_llama_bf16 has 21 tensors");
    const hbi_tensor_entry *emb_bf16 = hbi_model_manifest_find(m, "model.embed_tokens.weight");
    ASSERT(emb_bf16 != NULL && emb_bf16->dtype == HBI_DTYPE_BF16, "bf16 embed dtype");
    ASSERT(emb_bf16->byte_size == 256u * 64u * 2u, "bf16 embed byte_size");
    hbi_model_load_session_destroy(session);

    hbi_format_handler_registry_clear();
    return 0;
}

static int test_safetensors_zero_copy_mmap(void) {
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_safetensors_register() == HBI_OK, "register safetensors");

    const char *f32_path = "tests/fixtures/tiny_llama/model.safetensors";
    hbi_load_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.model_path = f32_path;
    opts.format_hint = HBI_MODEL_FORMAT_SAFETENSORS;

    hbi_load_session *session = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &session) == HBI_OK,
           "load tiny_llama for zero-copy");

    const hbi_model_manifest *m = hbi_load_session_manifest(session);
    uint32_t count = hbi_model_manifest_count(m);
    ASSERT(count == 21u, "21 tensors in tiny_llama");

    size_t align_counts[4] = {0, 0, 0, 0}; /* 64, 16, 4, 1 */
    for (uint32_t i = 0; i < count; ++i) {
        const hbi_tensor_entry *e = hbi_model_manifest_entry(m, i);
        const void *mapped_ptr = NULL;
        ASSERT(hbi_load_session_tensor_data(session, e, &mapped_ptr) == HBI_OK,
               "hbi_load_session_tensor_data succeeds");
        ASSERT(mapped_ptr != NULL, "mapped pointer non-NULL");

        void *read_buf = malloc(e->byte_size);
        ASSERT(read_buf != NULL, "alloc read_buf");
        ASSERT(session->handler->read_tensor_data(f32_path, e, read_buf, e->byte_size) == HBI_OK,
               "read_tensor_data succeeds");
        ASSERT(memcmp(mapped_ptr, read_buf, e->byte_size) == 0,
               "mapped bytes equal read_tensor_data bytes");
        free(read_buf);

        size_t ptr_align = (((uintptr_t)mapped_ptr % 64u) == 0u)   ? 64u
                           : (((uintptr_t)mapped_ptr % 16u) == 0u) ? 16u
                           : (((uintptr_t)mapped_ptr % 4u) == 0u)  ? 4u
                                                                   : 1u;
        ASSERT(e->data_alignment == ptr_align || ptr_align >= e->data_alignment,
               "recorded alignment tier matches mapped pointer");
        if (e->data_alignment == 64u)
            align_counts[0]++;
        else if (e->data_alignment == 16u)
            align_counts[1]++;
        else if (e->data_alignment == 4u)
            align_counts[2]++;
        else
            align_counts[3]++;
    }
    printf("  tiny_llama tensor alignment counts: 64B=%zu 16B=%zu 4B=%zu 1B=%zu\n", align_counts[0],
           align_counts[1], align_counts[2], align_counts[3]);

    /* Verify non-mapped format (mock) returns HBI_ERR_UNSUPPORTED. */
    hbi_model_load_session_destroy(session);
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_handler_register(&g_mock_handler) == HBI_OK, "register mock");
    memset(&opts, 0, sizeof(opts));
    opts.model_path = "mock.gguf";
    opts.format_hint = HBI_MODEL_FORMAT_GGUF;
    session = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &session) == HBI_OK, "load mock");
    const hbi_tensor_entry *mock_e = hbi_model_manifest_entry(hbi_load_session_manifest(session), 0);
    const void *dummy_ptr = NULL;
    ASSERT(hbi_load_session_tensor_data(session, mock_e, &dummy_ptr) == HBI_ERR_UNSUPPORTED,
           "mock format returns HBI_ERR_UNSUPPORTED");
    ASSERT(dummy_ptr == NULL, "out_ptr NULL on unsupported");
    hbi_model_load_session_destroy(session);

    hbi_format_handler_registry_clear();
    return 0;
}

static int test_safetensors_corrupt_validation(void) {
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_safetensors_register() == HBI_OK, "register safetensors");

    const char *path = "test_tmp_corrupt_val.safetensors";
    hbi_load_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.model_path = path;
    opts.format_hint = HBI_MODEL_FORMAT_SAFETENSORS;

    /* 1. Offsets past end of data region. */
    const char *j_past = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    ASSERT(write_safetensors(path, j_past, 4) == 0, "write past-EOF");
    hbi_load_session *session = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &session) == HBI_ERR_CORRUPT,
           "reject offsets past EOF with HBI_ERR_CORRUPT");
    ASSERT(session == NULL, "session NULL");
    remove(path);

    /* 2. Size mismatch: shape [2,2] F32 needs 16B, offsets give 8B. */
    const char *j_mismatch = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,8]}}";
    ASSERT(write_safetensors(path, j_mismatch, 16) == 0, "write size mismatch");
    session = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &session) == HBI_ERR_CORRUPT,
           "reject size mismatch with HBI_ERR_CORRUPT");
    ASSERT(session == NULL, "session NULL");
    remove(path);

    /* 3. Huge header_len exceeding file size / 100 MB cap. */
    FILE *f = fopen(path, "wb");
    ASSERT(f != NULL, "open huge header file");
    uint64_t huge = 200ull * 1024ull * 1024ull;
    uint8_t lenbuf[8];
    for (int i = 0; i < 8; ++i) {
        lenbuf[i] = (uint8_t)((huge >> (8 * i)) & 0xFFu);
    }
    fwrite(lenbuf, 1, 8, f);
    fwrite("{}", 1, 2, f);
    fclose(f);
    session = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &session) == HBI_ERR_CORRUPT,
           "reject huge header_len with HBI_ERR_CORRUPT");
    ASSERT(session == NULL, "session NULL");
    remove(path);

    hbi_format_handler_registry_clear();
    return 0;
}

static int test_directory_and_sharded_load(void) {
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_safetensors_register() == HBI_OK, "register safetensors");

    hbi_load_options o_single = {.model_path = "tests/fixtures/tiny_llama",
                                 .format_hint = HBI_MODEL_FORMAT_UNKNOWN,
                                 .flags = 0};
    hbi_load_options o_sharded = {.model_path = "tests/fixtures/tiny_llama_sharded",
                                  .format_hint = HBI_MODEL_FORMAT_UNKNOWN,
                                  .flags = 0};

    hbi_load_session *s_single = NULL;
    hbi_load_session *s_sharded = NULL;
    ASSERT(hbi_model_load(&o_single, hbi_allocator_system(), &s_single) == HBI_OK,
           "load single directory");
    ASSERT(hbi_model_load(&o_sharded, hbi_allocator_system(), &s_sharded) == HBI_OK,
           "load sharded directory");

    ASSERT(strcmp(hbi_load_session_model_dir(s_single), "tests/fixtures/tiny_llama") == 0,
           "single model_dir");
    ASSERT(strcmp(hbi_load_session_model_dir(s_sharded), "tests/fixtures/tiny_llama_sharded") == 0,
           "sharded model_dir");

    const hbi_model_manifest *m1 = hbi_load_session_manifest(s_single);
    const hbi_model_manifest *m2 = hbi_load_session_manifest(s_sharded);
    uint32_t count = hbi_model_manifest_count(m1);
    ASSERT(count == 21u && hbi_model_manifest_count(m2) == count, "manifest counts equal");

    bool saw_shard_0 = false;
    bool saw_shard_1 = false;
    for (uint32_t i = 0; i < count; ++i) {
        const hbi_tensor_entry *e1 = hbi_model_manifest_entry(m1, i);
        const hbi_tensor_entry *e2 = hbi_model_manifest_find(m2, e1->name);
        ASSERT(e2 != NULL, "sharded has tensor");
        ASSERT(e1->dtype == e2->dtype, "dtype matches");
        ASSERT(hbi_shape_equal(&e1->shape, &e2->shape), "shape matches");
        ASSERT(e1->byte_size == e2->byte_size, "byte_size matches");

        if (e2->shard_index == 0)
            saw_shard_0 = true;
        if (e2->shard_index == 1)
            saw_shard_1 = true;

        const void *p1 = NULL;
        const void *p2 = NULL;
        ASSERT(hbi_load_session_tensor_data(s_single, e1, &p1) == HBI_OK, "map single");
        ASSERT(hbi_load_session_tensor_data(s_sharded, e2, &p2) == HBI_OK, "map sharded");
        ASSERT(memcmp(p1, p2, e1->byte_size) == 0, "mapped bytes identical across sharding");

        void *rbuf = malloc(e2->byte_size);
        ASSERT(rbuf != NULL, "alloc rbuf");
        ASSERT(hbi_load_session_read_tensor(s_sharded, e2, rbuf, e2->byte_size) == HBI_OK,
               "read sharded tensor");
        ASSERT(memcmp(p2, rbuf, e2->byte_size) == 0, "read matches mapped in sharded");
        free(rbuf);
    }
    ASSERT(saw_shard_0 && saw_shard_1, "tensors spread across both shards");

    hbi_model_load_session_destroy(s_single);
    hbi_model_load_session_destroy(s_sharded);

    /* GGUF directory: single .gguf succeeds, multiple .gguf fails listing names. */
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_handler_register(&g_mock_handler) == HBI_OK, "register mock gguf");
    const char *gdir = "test_tmp_gguf_dir";
    const char *g1 = "test_tmp_gguf_dir/one.gguf";
    const char *g2 = "test_tmp_gguf_dir/two.gguf";
    hbi_path_remove(g1);
    hbi_path_remove(g2);
    hbi_path_remove(gdir);
    ASSERT(hbi_dir_create(gdir) == HBI_OK, "mkdir gguf dir");
    FILE *fg1 = fopen(g1, "wb");
    ASSERT(fg1 != NULL, "create one.gguf");
    fclose(fg1);

    hbi_load_options o_gguf = {.model_path = gdir, .format_hint = HBI_MODEL_FORMAT_UNKNOWN};
    hbi_load_session *s_gguf = NULL;
    ASSERT(hbi_model_load(&o_gguf, hbi_allocator_system(), &s_gguf) == HBI_OK,
           "single gguf dir loads");
    hbi_model_load_session_destroy(s_gguf);

    FILE *fg2 = fopen(g2, "wb");
    ASSERT(fg2 != NULL, "create two.gguf");
    fclose(fg2);
    s_gguf = NULL;
    ASSERT(hbi_model_load(&o_gguf, hbi_allocator_system(), &s_gguf) != HBI_OK,
           "multiple gguf files rejected");
    char errbuf[256];
    hbi_error_format(errbuf, sizeof(errbuf));
    ASSERT(strstr(errbuf, "one.gguf") != NULL && strstr(errbuf, "two.gguf") != NULL,
           "error lists both gguf filenames");

    hbi_path_remove(g1);
    hbi_path_remove(g2);
    hbi_path_remove(gdir);
    hbi_format_handler_registry_clear();
    return 0;
}

static int test_sharded_errors(void) {
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_safetensors_register() == HBI_OK, "register safetensors");

    const char *dir = "test_tmp_sharded_err";
    const char *idx_path = "test_tmp_sharded_err/model.safetensors.index.json";
    const char *s1_path = "test_tmp_sharded_err/s1.safetensors";
    const char *s2_path = "test_tmp_sharded_err/s2.safetensors";
    hbi_path_remove(idx_path);
    hbi_path_remove(s1_path);
    hbi_path_remove(s2_path);
    hbi_path_remove(dir);
    ASSERT(hbi_dir_create(dir) == HBI_OK, "mkdir err dir");

    /* 1. Missing shard on disk -> HBI_ERR_NOT_FOUND naming the shard. */
    FILE *fi = fopen(idx_path, "wb");
    ASSERT(fi != NULL, "write index missing shard");
    fputs("{\"weight_map\":{\"a\":\"missing_shard.safetensors\"}}", fi);
    fclose(fi);

    hbi_load_options opts = {.model_path = dir, .format_hint = HBI_MODEL_FORMAT_UNKNOWN};
    hbi_load_session *s = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &s) == HBI_ERR_NOT_FOUND,
           "missing shard returns HBI_ERR_NOT_FOUND");
    char errbuf[256];
    hbi_error_format(errbuf, sizeof(errbuf));
    ASSERT(strstr(errbuf, "missing_shard.safetensors") != NULL, "error names missing shard");

    /* 2. Duplicate tensor appearing in two shards -> HBI_ERR_CORRUPT. */
    const char *st_dup = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    ASSERT(write_safetensors(s1_path, st_dup, 4) == 0, "write s1");
    ASSERT(write_safetensors(s2_path, st_dup, 4) == 0, "write s2");
    fi = fopen(idx_path, "wb");
    ASSERT(fi != NULL, "write index for dup");
    fputs("{\"weight_map\":{\"a\":\"s1.safetensors\",\"b\":\"s2.safetensors\"}}", fi);
    fclose(fi);
    s = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &s) == HBI_ERR_CORRUPT,
           "duplicate tensor across shards rejected with HBI_ERR_CORRUPT");

    /* 3. Index disagrees with shard header -> HBI_ERR_CORRUPT. */
    const char *st_b = "{\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    ASSERT(write_safetensors(s2_path, st_b, 4) == 0, "write s2 with b");
    fi = fopen(idx_path, "wb");
    ASSERT(fi != NULL, "write index with mismatch");
    fputs("{\"weight_map\":{\"a\":\"s2.safetensors\",\"b\":\"s1.safetensors\"}}", fi);
    fclose(fi);
    s = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &s) == HBI_ERR_CORRUPT,
           "index/shard mismatch rejected with HBI_ERR_CORRUPT");

    hbi_path_remove(idx_path);
    hbi_path_remove(s1_path);
    hbi_path_remove(s2_path);
    hbi_path_remove(dir);
    hbi_format_handler_registry_clear();
    return 0;
}

static int test_hf_config_tiny_llama(void) {
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_safetensors_register() == HBI_OK, "register safetensors");

    hbi_load_options opts = {.model_path = "tests/fixtures/tiny_llama",
                             .format_hint = HBI_MODEL_FORMAT_UNKNOWN};
    hbi_load_session *s = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &s) == HBI_OK, "load tiny_llama dir");

    const hbi_model_metadata *md = hbi_load_session_metadata(s);
    ASSERT(md != NULL, "metadata non-NULL");
    ASSERT(strcmp(hbi_model_metadata_get(md, "architecture"), "llama") == 0,
           "architecture == llama");
    ASSERT(strcmp(hbi_model_metadata_get(md, "hf_architecture"), "LlamaForCausalLM") == 0,
           "hf_architecture == LlamaForCausalLM");
    ASSERT(strcmp(hbi_model_metadata_get(md, "rope_theta"), "10000") == 0,
           "rope_theta == 10000");

    uint32_t u = 0;
    ASSERT(hbi_model_metadata_get_u32(md, "hidden_size", &u) == HBI_OK && u == 64u,
           "hidden_size == 64");
    ASSERT(hbi_model_metadata_get_u32(md, "num_key_value_heads", &u) == HBI_OK && u == 2u,
           "num_key_value_heads == 2");
    ASSERT(hbi_model_metadata_get_u32(md, "num_attention_heads", &u) == HBI_OK && u == 4u,
           "num_attention_heads == 4");
    ASSERT(hbi_model_metadata_get_u32(md, "num_hidden_layers", &u) == HBI_OK && u == 2u,
           "num_hidden_layers == 2");
    ASSERT(hbi_model_metadata_get_u32(md, "head_dim", &u) == HBI_OK && u == 16u,
           "head_dim == 16");
    ASSERT(hbi_model_metadata_get_u32(md, "vocab_size", &u) == HBI_OK && u == 256u,
           "vocab_size == 256");

    float f = 0.0f;
    ASSERT(hbi_model_metadata_get_f32(md, "rope_theta", &f) == HBI_OK && f == 10000.0f,
           "rope_theta f32 == 10000");
    ASSERT(hbi_model_metadata_get_f32(md, "rms_norm_eps", &f) == HBI_OK && f > 0.9e-5f &&
               f < 1.1e-5f,
           "rms_norm_eps f32 == 1e-5");

    bool b = true;
    ASSERT(hbi_model_metadata_get_bool(md, "tie_word_embeddings", &b) == HBI_OK && !b,
           "tie_word_embeddings == false");

    /* Typed getter missing vs malformed checks. */
    ASSERT(hbi_model_metadata_get_u32(md, "nonexistent_key", &u) == HBI_ERR_NOT_FOUND,
           "missing u32 -> HBI_ERR_NOT_FOUND");
    ASSERT(hbi_model_metadata_get_f32(md, "nonexistent_key", &f) == HBI_ERR_NOT_FOUND,
           "missing f32 -> HBI_ERR_NOT_FOUND");
    ASSERT(hbi_model_metadata_get_bool(md, "nonexistent_key", &b) == HBI_ERR_NOT_FOUND,
           "missing bool -> HBI_ERR_NOT_FOUND");
    ASSERT(hbi_model_metadata_get_u32(md, "architecture", &u) == HBI_ERR_CORRUPT,
           "malformed u32 -> HBI_ERR_CORRUPT");
    ASSERT(hbi_model_metadata_get_f32(md, "architecture", &f) == HBI_ERR_CORRUPT,
           "malformed f32 -> HBI_ERR_CORRUPT");
    ASSERT(hbi_model_metadata_get_bool(md, "hidden_size", &b) == HBI_ERR_CORRUPT,
           "malformed bool -> HBI_ERR_CORRUPT");

    hbi_model_load_session_destroy(s);
    hbi_format_handler_registry_clear();
    return 0;
}

static int test_hf_config_variants(void) {
    hbi_format_handler_registry_clear();
    ASSERT(hbi_format_safetensors_register() == HBI_OK, "register safetensors");

    const char *dir = "test_tmp_cfg_dir";
    const char *st_path = "test_tmp_cfg_dir/model.safetensors";
    const char *cfg_path = "test_tmp_cfg_dir/config.json";
    const char *gen_path = "test_tmp_cfg_dir/generation_config.json";
    hbi_path_remove(st_path);
    hbi_path_remove(cfg_path);
    hbi_path_remove(gen_path);
    hbi_path_remove(dir);
    ASSERT(hbi_dir_create(dir) == HBI_OK, "mkdir cfg dir");

    /* Safetensors has __metadata__.format="pt" and custom="from_st". */
    const char *st_json = "{\"__metadata__\":{\"format\":\"pt\",\"custom\":\"from_st\"},"
                          "\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    ASSERT(write_safetensors(st_path, st_json, 4) == 0, "write model.safetensors");

    /* 1. Nested rope_scaling + array eos_token_id + collision override + generation_config.json. */
    FILE *fc = fopen(cfg_path, "wb");
    ASSERT(fc != NULL, "open config.json");
    fputs("{\"model_type\":\"Llama\",\"architectures\":[\"LlamaForCausalLM\"],"
          "\"hidden_size\":128,\"custom\":\"from_config\","
          "\"eos_token_id\":[128001,128008,128009],"
          "\"rope_scaling\":{\"type\":\"yarn\",\"factor\":4.5}}",
          fc);
    fclose(fc);

    FILE *fg = fopen(gen_path, "wb");
    ASSERT(fg != NULL, "open generation_config.json");
    fputs("{\"eos_token_id\":[128001,128008],\"bos_token_id\":128000,"
          "\"temperature\":0.7,\"top_p\":0.9,\"top_k\":50}",
          fg);
    fclose(fg);

    hbi_load_options opts = {.model_path = dir, .format_hint = HBI_MODEL_FORMAT_UNKNOWN};
    hbi_load_session *s = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &s) == HBI_OK, "load dir with configs");
    const hbi_model_metadata *md = hbi_load_session_metadata(s);
    ASSERT(strcmp(hbi_model_metadata_get(md, "architecture"), "llama") == 0, "lowercase arch");
    ASSERT(strcmp(hbi_model_metadata_get(md, "custom"), "from_config") == 0,
           "config.json wins over safetensors __metadata__");
    ASSERT(strcmp(hbi_model_metadata_get(md, "eos_token_id"), "128001,128008,128009") == 0,
           "array eos_token_id comma-joined");
    ASSERT(strcmp(hbi_model_metadata_get(md, "rope_scaling.type"), "yarn") == 0,
           "nested rope_scaling.type");
    float rf = 0.0f;
    ASSERT(hbi_model_metadata_get_f32(md, "rope_scaling.factor", &rf) == HBI_OK && rf == 4.5f,
           "nested rope_scaling.factor");
    ASSERT(strcmp(hbi_model_metadata_get(md, "generation.eos_token_id"), "128001,128008") == 0,
           "generation.eos_token_id");
    ASSERT(strcmp(hbi_model_metadata_get(md, "generation.bos_token_id"), "128000") == 0,
           "generation.bos_token_id");
    float temp = 0.0f, topp = 0.0f;
    uint32_t topk = 0;
    ASSERT(hbi_model_metadata_get_f32(md, "generation.temperature", &temp) == HBI_OK &&
               temp > 0.69f && temp < 0.71f,
           "generation.temperature");
    ASSERT(hbi_model_metadata_get_f32(md, "generation.top_p", &topp) == HBI_OK && topp > 0.89f &&
               topp < 0.91f,
           "generation.top_p");
    ASSERT(hbi_model_metadata_get_u32(md, "generation.top_k", &topk) == HBI_OK && topk == 50u,
           "generation.top_k");
    hbi_model_load_session_destroy(s);

    /* 2. text_config nesting when top-level lacks hidden_size. */
    hbi_path_remove(gen_path);
    fc = fopen(cfg_path, "wb");
    ASSERT(fc != NULL, "open text_config config.json");
    fputs("{\"model_type\":\"gemma3\",\"text_config\":{\"hidden_size\":256,\"num_hidden_layers\":4}}",
          fc);
    fclose(fc);
    s = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &s) == HBI_OK, "load text_config dir");
    md = hbi_load_session_metadata(s);
    uint32_t hs = 0;
    ASSERT(hbi_model_metadata_get_u32(md, "hidden_size", &hs) == HBI_OK && hs == 256u,
           "text_config.hidden_size promoted to top level");
    ASSERT(strcmp(hbi_model_metadata_get(md, "text_config.hidden_size"), "256") == 0,
           "dotted text_config.hidden_size also present");
    hbi_model_load_session_destroy(s);

    /* 3. Overlong array returns error rather than silently truncating. */
    fc = fopen(cfg_path, "wb");
    ASSERT(fc != NULL, "open long-array config.json");
    fputs("{\"hidden_size\":64,\"huge_list\":[", fc);
    for (int i = 0; i < 1000; ++i) {
        fprintf(fc, "%s%d", i ? "," : "", 10000 + i);
    }
    fputs("]}", fc);
    fclose(fc);
    s = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &s) != HBI_OK,
           "overlong metadata array fails instead of truncating");

    /* 4. Malformed config.json returns HBI_ERR_CORRUPT. */
    fc = fopen(cfg_path, "wb");
    ASSERT(fc != NULL, "open malformed config.json");
    fputs("{bad json", fc);
    fclose(fc);
    s = NULL;
    ASSERT(hbi_model_load(&opts, hbi_allocator_system(), &s) == HBI_ERR_CORRUPT,
           "malformed config.json returns HBI_ERR_CORRUPT");

    hbi_path_remove(st_path);
    hbi_path_remove(cfg_path);
    hbi_path_remove(dir);
    hbi_format_handler_registry_clear();
    return 0;
}

int main(void) {
    hbi_error_clear();

    int failures = 0;

    failures += test_manifest_lifecycle();
    failures += test_manifest_duplicate_rejected();
    failures += test_manifest_validation();
    failures += test_metadata_lifecycle();
    failures += test_format_handler_registry();
    failures += test_load_pipeline_with_mock();
    failures += test_load_pipeline_errors();
    failures += test_safetensors_roundtrip();
    failures += test_safetensors_corrupt();
    failures += test_manifest_overflow();
    failures += test_safetensors_overflow();
    failures += test_concurrent_load_sessions();
    failures += test_tiny_llama_fixture_load();
    failures += test_safetensors_zero_copy_mmap();
    failures += test_safetensors_corrupt_validation();
    failures += test_directory_and_sharded_load();
    failures += test_sharded_errors();
    failures += test_hf_config_tiny_llama();
    failures += test_hf_config_variants();
    failures += test_selftest();

    if (failures == 0) {
        printf("[ok] %s\n", hbi_model_name());
    } else {
        fprintf(stderr, "%d test(s) failed\n", failures);
    }
    return failures;
}
