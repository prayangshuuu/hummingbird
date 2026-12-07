#include "hbi_test.h"
#include "model/model_internal.h"
#include "stream/stream.h"
#include "stream/stream_internal.h"

#include <stdint.h>
#include <string.h>

static hbi_status mock_read_tensor_data(const char *path, const hbi_tensor_entry *entry,
                                        void *dst_buf, size_t dst_cap) {
    (void)path;
    if (!entry || !dst_buf || dst_cap < entry->byte_size) {
        return HBI_ERR_INVALID_ARG;
    }
    uint8_t *bytes = (uint8_t *)dst_buf;
    for (size_t i = 0; i < entry->byte_size; ++i) {
        bytes[i] = (uint8_t)((i + 0x5Au) & 0xFFu);
    }
    return HBI_OK;
}

static hbi_status failing_read_tensor_data(const char *path, const hbi_tensor_entry *entry,
                                           void *dst_buf, size_t dst_cap) {
    (void)path;
    (void)entry;
    (void)dst_buf;
    (void)dst_cap;
    return HBI_ERR_IO;
}

static void test_engine_lifecycle(void) {
    hbi_stream_engine *engine = NULL;
    HBI_CHECK_EQ_INT(
        hbi_stream_engine_create(4096, 0, HB_CACHE_POLICY_LRU, NULL, NULL),
        HBI_ERR_INVALID_ARG);

    HBI_CHECK_EQ_INT(
        hbi_stream_engine_create(4096, 1024, HB_CACHE_POLICY_LRU, NULL, &engine),
        HBI_OK);
    HBI_CHECK(engine != NULL);

    hbi_stream_stats_t stats = hbi_stream_get_stats(engine);
    HBI_CHECK_EQ_INT(stats.disk_bytes_read, 0);
    HBI_CHECK_EQ_INT(stats.cache_hits, 0);
    HBI_CHECK_EQ_INT(stats.evictions, 0);

    hbi_stream_engine_destroy(engine);
    hbi_stream_engine_destroy(NULL);
}

static void test_register_and_lookup(void) {
    hbi_stream_engine *engine = NULL;
    HBI_CHECK_EQ_INT(
        hbi_stream_engine_create(4096, 0, HB_CACHE_POLICY_LRU, NULL, &engine),
        HBI_OK);

    hbi_shape shape;
    HBI_CHECK_EQ_INT(hbi_shape_init(&shape, (int64_t[]){4}, 1), HBI_OK);

    hbi_stream_block_desc desc1 = {
        .tensor_id = 10,
        .file_path = "mock.safetensors",
        .dtype = HBI_DTYPE_FP32,
        .shape = shape,
        .initial_status = HB_RESIDENCY_RESIDENT,
        .initial_tier = HB_TIER_RAM,
    };
    hbi_stream_block_desc desc2 = desc1;
    desc2.tensor_id = 20;

    hbi_stream_block *b1 = NULL;
    hbi_stream_block *b2 = NULL;
    HBI_CHECK_EQ_INT(hbi_stream_register_block(engine, &desc1, &b1), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_stream_register_block(engine, &desc2, &b2), HBI_OK);
    HBI_CHECK(hbi_stream_get_block(engine, 10) == b1);
    HBI_CHECK(hbi_stream_get_block(engine, 20) == b2);
    HBI_CHECK(hbi_stream_get_block(engine, 999) == NULL);

    hbi_stream_engine_destroy(engine);
}

static void test_pin_unpin(void) {
    hbi_stream_engine *engine = NULL;
    HBI_CHECK_EQ_INT(
        hbi_stream_engine_create(4096, 0, HB_CACHE_POLICY_LRU, NULL, &engine),
        HBI_OK);

    hbi_shape shape;
    HBI_CHECK_EQ_INT(hbi_shape_init(&shape, (int64_t[]){4}, 1), HBI_OK);

    hbi_stream_block_desc desc = {
        .tensor_id = 1,
        .dtype = HBI_DTYPE_FP32,
        .shape = shape,
        .initial_status = HB_RESIDENCY_RESIDENT,
        .initial_tier = HB_TIER_RAM,
    };
    hbi_stream_block *b = NULL;
    HBI_CHECK_EQ_INT(hbi_stream_register_block(engine, &desc, &b), HBI_OK);

    HBI_CHECK_EQ_INT(hbi_stream_pin(engine, b), HBI_OK);
    HBI_CHECK_EQ_INT(b->status, HB_RESIDENCY_PINNED);
    HBI_CHECK_EQ_INT(b->pin_count, 1);

    HBI_CHECK_EQ_INT(hbi_stream_pin(engine, b), HBI_OK);
    HBI_CHECK_EQ_INT(b->pin_count, 2);

    HBI_CHECK_EQ_INT(hbi_stream_unpin(engine, b), HBI_OK);
    HBI_CHECK_EQ_INT(b->status, HB_RESIDENCY_PINNED);
    HBI_CHECK_EQ_INT(b->pin_count, 1);

    HBI_CHECK_EQ_INT(hbi_stream_unpin(engine, b), HBI_OK);
    HBI_CHECK_EQ_INT(b->status, HB_RESIDENCY_RESIDENT);
    HBI_CHECK_EQ_INT(b->pin_count, 0);

    hbi_stream_engine_destroy(engine);
}

static void test_evict_lru(void) {
    hbi_stream_engine *engine = NULL;
    HBI_CHECK_EQ_INT(
        hbi_stream_engine_create(4096, 0, HB_CACHE_POLICY_LRU, NULL, &engine),
        HBI_OK);

    hbi_shape shape;
    HBI_CHECK_EQ_INT(hbi_shape_init(&shape, (int64_t[]){4}, 1), HBI_OK);

    hbi_stream_block_desc desc = {
        .tensor_id = 1,
        .dtype = HBI_DTYPE_FP32,
        .shape = shape,
        .initial_status = HB_RESIDENCY_RESIDENT,
        .initial_tier = HB_TIER_RAM,
    };
    hbi_stream_block *b1 = NULL;
    hbi_stream_block *b2 = NULL;
    HBI_CHECK_EQ_INT(hbi_stream_register_block(engine, &desc, &b1), HBI_OK);
    desc.tensor_id = 2;
    HBI_CHECK_EQ_INT(hbi_stream_register_block(engine, &desc, &b2), HBI_OK);

    HBI_CHECK_EQ_INT(hbi_stream_cache_record_access(engine, b1), HBI_OK);
    hbi_sleep_ns(10000);
    HBI_CHECK_EQ_INT(hbi_stream_cache_record_access(engine, b2), HBI_OK);

    /* Requires fixed hbi_mutex_trylock(b->mutex) check in cache.c:82. */
    HBI_CHECK_EQ_INT(hbi_stream_evict_lru(engine, 16, HB_TIER_RAM), HBI_OK);
    HBI_CHECK_EQ_INT(b1->status, HB_RESIDENCY_EVICTED);
    HBI_CHECK_EQ_INT(b2->status, HB_RESIDENCY_RESIDENT);
    HBI_CHECK_EQ_INT(hbi_stream_get_stats(engine).evictions, 1);

    /* Pinning remaining block prevents further eviction. */
    HBI_CHECK_EQ_INT(hbi_stream_pin(engine, b2), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_stream_evict_lru(engine, 16, HB_TIER_RAM), HBI_ERR_OOM);
    HBI_CHECK_EQ_INT(hbi_stream_unpin(engine, b2), HBI_OK);

    hbi_stream_engine_destroy(engine);
}

static void test_prefetch_and_await(void) {
    hbi_threadpool *pool = NULL;
    HBI_CHECK_EQ_INT(hbi_threadpool_create(&pool, 1, 8), HBI_OK);

    hbi_stream_engine *engine = NULL;
    HBI_CHECK_EQ_INT(
        hbi_stream_engine_create(4096, 0, HB_CACHE_POLICY_LRU, pool, &engine),
        HBI_OK);

    hbi_shape shape;
    HBI_CHECK_EQ_INT(hbi_shape_init(&shape, (int64_t[]){16}, 1), HBI_OK);

    hbi_format_handler handler = {0};
    handler.read_tensor_data = mock_read_tensor_data;

    hbi_tensor_entry entry = {0};
    entry.dtype = HBI_DTYPE_FP32;
    entry.shape = shape;
    entry.byte_size = 64;
    entry.required_alignment = 16;

    hbi_stream_block_desc desc = {
        .tensor_id = 42,
        .file_path = "mock.safetensors",
        .handler = &handler,
        .entry = &entry,
        .dtype = HBI_DTYPE_FP32,
        .shape = shape,
        .initial_status = HB_RESIDENCY_EVICTED,
        .initial_tier = HB_TIER_DISK,
    };
    hbi_stream_block *block = NULL;
    HBI_CHECK_EQ_INT(hbi_stream_register_block(engine, &desc, &block), HBI_OK);

    HBI_CHECK_EQ_INT(hbi_stream_prefetch(engine, block, HB_TIER_RAM), HBI_OK);

    hbi_tensor out_tensor = {0};
    HBI_CHECK_EQ_INT(hbi_stream_await(engine, block, HB_TIER_RAM, &out_tensor), HBI_OK);

    const uint8_t *data = (const uint8_t *)hbi_tensor_cdata(&out_tensor);
    HBI_CHECK(data != NULL);
    for (size_t i = 0; i < 64; ++i) {
        HBI_CHECK_EQ_INT(data[i], (uint8_t)((i + 0x5Au) & 0xFFu));
    }

    hbi_stream_stats_t stats = hbi_stream_get_stats(engine);
    HBI_CHECK_EQ_INT(stats.disk_bytes_read, 64);
    HBI_CHECK_EQ_INT(stats.cache_hits, 1);

    /* Explicit evict uses hbi_free(hbi_allocator_system(), ...). */
    HBI_CHECK_EQ_INT(hbi_stream_evict(engine, block), HBI_OK);
    HBI_CHECK_EQ_INT(block->status, HB_RESIDENCY_EVICTED);

    hbi_stream_engine_destroy(engine);
    hbi_threadpool_destroy(pool);
}

static void test_prefetch_null_io_pool_fails_cleanly(void) {
    hbi_stream_engine *engine = NULL;
    HBI_CHECK_EQ_INT(hbi_stream_engine_create(4096, 0, HB_CACHE_POLICY_LRU, NULL, &engine),
                     HBI_OK);

    hbi_shape shape;
    HBI_CHECK_EQ_INT(hbi_shape_init(&shape, (int64_t[]){16}, 1), HBI_OK);

    hbi_format_handler handler = {0};
    handler.read_tensor_data = mock_read_tensor_data;

    hbi_tensor_entry entry = {0};
    entry.dtype = HBI_DTYPE_FP32;
    entry.shape = shape;
    entry.byte_size = 64;
    entry.required_alignment = 16;

    hbi_stream_block_desc desc = {
        .tensor_id = 7,
        .file_path = "mock.safetensors",
        .handler = &handler,
        .entry = &entry,
        .dtype = HBI_DTYPE_FP32,
        .shape = shape,
        .initial_status = HB_RESIDENCY_EVICTED,
        .initial_tier = HB_TIER_DISK,
    };
    hbi_stream_block *block = NULL;
    HBI_CHECK_EQ_INT(hbi_stream_register_block(engine, &desc, &block), HBI_OK);

    HBI_CHECK(hbi_stream_prefetch(engine, block, HB_TIER_RAM) != HBI_OK);
    HBI_CHECK_EQ_INT(block->status, HB_RESIDENCY_EVICTED);

    hbi_tensor out_tensor = {0};
    HBI_CHECK(hbi_stream_await(engine, block, HB_TIER_RAM, &out_tensor) != HBI_OK);

    hbi_stream_engine_destroy(engine);
}

static void test_read_failure_marks_error_and_await_fails(void) {
    hbi_threadpool *pool = NULL;
    HBI_CHECK_EQ_INT(hbi_threadpool_create(&pool, 1, 8), HBI_OK);

    hbi_stream_engine *engine = NULL;
    HBI_CHECK_EQ_INT(hbi_stream_engine_create(4096, 0, HB_CACHE_POLICY_LRU, pool, &engine),
                     HBI_OK);

    hbi_shape shape;
    HBI_CHECK_EQ_INT(hbi_shape_init(&shape, (int64_t[]){16}, 1), HBI_OK);

    hbi_format_handler handler = {0};
    handler.read_tensor_data = failing_read_tensor_data;

    hbi_tensor_entry entry = {0};
    entry.dtype = HBI_DTYPE_FP32;
    entry.shape = shape;
    entry.byte_size = 64;
    entry.required_alignment = 16;

    hbi_stream_block_desc desc = {
        .tensor_id = 8,
        .file_path = "mock.safetensors",
        .handler = &handler,
        .entry = &entry,
        .dtype = HBI_DTYPE_FP32,
        .shape = shape,
        .initial_status = HB_RESIDENCY_EVICTED,
        .initial_tier = HB_TIER_DISK,
    };
    hbi_stream_block *block = NULL;
    HBI_CHECK_EQ_INT(hbi_stream_register_block(engine, &desc, &block), HBI_OK);

    HBI_CHECK_EQ_INT(hbi_stream_prefetch(engine, block, HB_TIER_RAM), HBI_OK);

    hbi_tensor out_tensor = {0};
    HBI_CHECK_EQ_INT(hbi_stream_await(engine, block, HB_TIER_RAM, &out_tensor), HBI_ERR_IO);
    HBI_CHECK_EQ_INT(block->status, HB_RESIDENCY_ERROR);
    HBI_CHECK(block->ram_ptr == NULL);
    HBI_CHECK_EQ_INT(engine->ram_usage, 0);
    HBI_CHECK_EQ_INT(hbi_stream_get_stats(engine).disk_bytes_read, 0);

    hbi_stream_engine_destroy(engine);
    hbi_threadpool_destroy(pool);
}

static void test_destroy_resident_block_frees_ram_ptr(void) {
    hbi_threadpool *pool = NULL;
    HBI_CHECK_EQ_INT(hbi_threadpool_create(&pool, 1, 8), HBI_OK);

    hbi_stream_engine *engine = NULL;
    HBI_CHECK_EQ_INT(hbi_stream_engine_create(4096, 0, HB_CACHE_POLICY_LRU, pool, &engine),
                     HBI_OK);

    hbi_shape shape;
    HBI_CHECK_EQ_INT(hbi_shape_init(&shape, (int64_t[]){16}, 1), HBI_OK);

    hbi_format_handler handler = {0};
    handler.read_tensor_data = mock_read_tensor_data;

    hbi_tensor_entry entry = {0};
    entry.dtype = HBI_DTYPE_FP32;
    entry.shape = shape;
    entry.byte_size = 64;
    entry.required_alignment = 16;

    hbi_stream_block_desc desc = {
        .tensor_id = 9,
        .file_path = "mock.safetensors",
        .handler = &handler,
        .entry = &entry,
        .dtype = HBI_DTYPE_FP32,
        .shape = shape,
        .initial_status = HB_RESIDENCY_EVICTED,
        .initial_tier = HB_TIER_DISK,
    };
    hbi_stream_block *block = NULL;
    HBI_CHECK_EQ_INT(hbi_stream_register_block(engine, &desc, &block), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_stream_prefetch(engine, block, HB_TIER_RAM), HBI_OK);

    hbi_tensor out_tensor = {0};
    HBI_CHECK_EQ_INT(hbi_stream_await(engine, block, HB_TIER_RAM, &out_tensor), HBI_OK);
    HBI_CHECK_EQ_INT(block->status, HB_RESIDENCY_RESIDENT);

    /* Destroy while block is still resident (no prior evict) — must not crash or leak. */
    hbi_stream_engine_destroy(engine);
    hbi_threadpool_destroy(pool);
}

int main(void) {
    HBI_TEST_BEGIN("stream");
    HBI_CHECK_EQ_INT(hbi_stream_selftest(), HBI_OK);
    HBI_CHECK_STR_EQ(hbi_stream_name(), "stream");
    HBI_RUN(test_engine_lifecycle);
    HBI_RUN(test_register_and_lookup);
    HBI_RUN(test_pin_unpin);
    HBI_RUN(test_evict_lru);
    HBI_RUN(test_prefetch_and_await);
    HBI_RUN(test_prefetch_null_io_pool_fails_cleanly);
    HBI_RUN(test_read_failure_marks_error_and_await_fails);
    HBI_RUN(test_destroy_resident_block_frees_ram_ptr);
    return HBI_TEST_END();
}
