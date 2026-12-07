#include "memory/memory.h"
#include "model/model.h"
#include "platform/platform.h"
#include "stream/stream.h"
#include "stream/stream_internal.h"
#include "tensor/tensor.h"
#include "threadpool/threadpool.h"
#include <stdlib.h>

static void block_fail_io(hbi_stream_block *block, hbi_status err) {
    hbi_mutex_lock(block->mutex);
    block->status = HB_RESIDENCY_ERROR;
    block->last_error = err;
    hbi_cond_broadcast(block->cond);
    hbi_mutex_unlock(block->mutex);
}

void hbi_stream_io_worker_read(void *arg) {
    hbi_stream_block *block = (hbi_stream_block *)arg;
    if (!block || !block->engine)
        return;

    hbi_stream_engine *engine = block->engine;
    if (!block->entry) {
        block_fail_io(block, HBI_ERR_INVALID_ARG);
        return;
    }

    size_t needed_size = block->entry->byte_size;
    void *buf = block->ram_ptr;
    bool allocated_here = false;

    if (!buf) {
        hbi_mutex_lock(engine->global_mutex);

        while (engine->ram_usage + needed_size > engine->ram_capacity) {
            if (hbi_stream_evict_lru(engine, needed_size, HB_TIER_RAM) != HBI_OK) {
                break; // Not enough memory, eviction failed
            }
        }

        buf = hbi_alloc(hbi_allocator_system(), needed_size, block->entry->required_alignment,
                        HBI_MEM_WEIGHTS);
        if (buf) {
            engine->ram_usage += needed_size;
            allocated_here = true;
        }

        hbi_mutex_unlock(engine->global_mutex);

        if (!buf) {
            block_fail_io(block, HBI_ERR_OOM);
            return;
        }
    }

    hbi_status io_st = HBI_OK;
    if (!block->handler || !block->handler->read_tensor_data) {
        io_st = HBI_ERR_INVALID_ARG;
    } else {
        io_st = block->handler->read_tensor_data(block->file_path, block->entry, buf, needed_size);
    }

    if (io_st != HBI_OK) {
        if (allocated_here) {
            hbi_mutex_lock(engine->global_mutex);
            if (engine->ram_usage >= needed_size) {
                engine->ram_usage -= needed_size;
            }
            hbi_mutex_unlock(engine->global_mutex);
            hbi_free(hbi_allocator_system(), buf);
            buf = NULL;
        }
        hbi_mutex_lock(block->mutex);
        if (allocated_here) {
            block->ram_ptr = NULL;
        }
        block->status = HB_RESIDENCY_ERROR;
        block->last_error = io_st;
        hbi_cond_broadcast(block->cond);
        hbi_mutex_unlock(block->mutex);
        return;
    }

    hbi_mutex_lock(engine->global_mutex);
    engine->stats.disk_bytes_read += needed_size;
    hbi_mutex_unlock(engine->global_mutex);

    hbi_mutex_lock(block->mutex);
    block->ram_ptr = buf;
    block->status = HB_RESIDENCY_RESIDENT;
    block->last_error = HBI_OK;
    hbi_cond_broadcast(block->cond);
    hbi_mutex_unlock(block->mutex);
}

hbi_status hbi_stream_cache_record_access(hbi_stream_engine *engine, hbi_stream_block *block) {
    if (!engine || !block)
        return HBI_ERR_INVALID_ARG;

    hbi_mutex_lock(block->mutex);
    block->access_count++;
    block->last_access_tick = hbi_time_monotonic_ns();
    hbi_mutex_unlock(block->mutex);

    return HBI_OK;
}

hbi_status hbi_stream_evict_lru(hbi_stream_engine *engine, size_t needed_size,
                                hbi_memory_tier_t tier) {
    if (!engine)
        return HBI_ERR_INVALID_ARG;
    (void)needed_size;

    hbi_stream_block *lru_block = NULL;
    uint64_t oldest_tick = UINT64_MAX;

    for (size_t i = 0; i < engine->num_blocks; ++i) {
        hbi_stream_block *b = engine->blocks[i];

        if (hbi_mutex_trylock(b->mutex)) {
            if (b->status == HB_RESIDENCY_RESIDENT && b->pin_count == 0 &&
                b->current_tier == tier) {
                if (b->last_access_tick < oldest_tick) {
                    oldest_tick = b->last_access_tick;
                    lru_block = b;
                }
            }
            hbi_mutex_unlock(b->mutex);
        }
    }

    if (!lru_block) {
        return HBI_ERR_OOM; // No evictable blocks found
    }

    // Perform eviction
    hbi_mutex_lock(lru_block->mutex);
    if (lru_block->status == HB_RESIDENCY_RESIDENT && lru_block->pin_count == 0) {
        if (lru_block->ram_ptr) {
            hbi_free(hbi_allocator_system(), lru_block->ram_ptr);
            lru_block->ram_ptr = NULL;
            engine->ram_usage -= lru_block->entry->byte_size;
        }
        lru_block->status = HB_RESIDENCY_EVICTED;
        engine->stats.evictions++;
    }
    hbi_mutex_unlock(lru_block->mutex);

    return HBI_OK;
}

hbi_status hbi_stream_prefetch(hbi_stream_engine *engine, hbi_stream_block *block,
                               hbi_memory_tier_t target_tier) {
    if (!engine || !block)
        return HBI_ERR_INVALID_ARG;

    hbi_status submit_st = HBI_OK;
    hbi_mutex_lock(block->mutex);
    if (block->status == HB_RESIDENCY_EVICTED || block->status == HB_RESIDENCY_ERROR) {
        hbi_memory_tier_t prev_tier = block->current_tier;
        block->status = HB_RESIDENCY_IN_TRANSIT;
        block->current_tier = target_tier;
        block->last_error = HBI_OK;
        submit_st = hbi_threadpool_submit(engine->io_pool, hbi_stream_io_worker_read, block);
        if (submit_st != HBI_OK) {
            block->status = HB_RESIDENCY_EVICTED;
            block->current_tier = prev_tier;
            block->last_error = submit_st;
            hbi_cond_broadcast(block->cond);
        }
    }
    hbi_mutex_unlock(block->mutex);

    return submit_st;
}

hbi_status hbi_stream_await(hbi_stream_engine *engine, hbi_stream_block *block,
                            hbi_memory_tier_t target_tier, hbi_tensor *out_tensor) {
    if (!engine || !block || !out_tensor)
        return HBI_ERR_INVALID_ARG;
    (void)target_tier;

    hbi_mutex_lock(block->mutex);
    while (block->status == HB_RESIDENCY_IN_TRANSIT) {
        hbi_cond_wait(block->cond, block->mutex);
    }

    switch (block->status) {
    case HB_RESIDENCY_RESIDENT:
    case HB_RESIDENCY_PINNED:
        break;
    case HB_RESIDENCY_EVICTED:
        hbi_mutex_unlock(block->mutex);
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "stream_await: block is evicted");
    case HB_RESIDENCY_ERROR: {
        hbi_status err = block->last_error != HBI_OK ? block->last_error : HBI_ERR_IO;
        hbi_mutex_unlock(block->mutex);
        return err;
    }
    case HB_RESIDENCY_IN_TRANSIT:
    default:
        hbi_mutex_unlock(block->mutex);
        return HBI_ERR_SET(HBI_ERR_INTERNAL, 0, "stream_await: unexpected residency status");
    }

    if (!block->ram_ptr || !block->entry) {
        hbi_mutex_unlock(block->mutex);
        return HBI_ERR_SET(HBI_ERR_STATE, 0, "stream_await: resident block has no buffer");
    }

    block->access_count++;
    block->last_access_tick = hbi_time_monotonic_ns();
    hbi_status status = hbi_tensor_wrap(out_tensor, block->dtype, &block->shape, block->ram_ptr,
                                        block->entry->byte_size);

    hbi_mutex_unlock(block->mutex);

    if (status == HBI_OK) {
        hbi_mutex_lock(engine->global_mutex);
        engine->stats.cache_hits++;
        hbi_mutex_unlock(engine->global_mutex);
    }

    return status;
}

hbi_status hbi_stream_pin(hbi_stream_engine *engine, hbi_stream_block *block) {
    if (!engine || !block)
        return HBI_ERR_INVALID_ARG;

    hbi_mutex_lock(block->mutex);
    if (block->status == HB_RESIDENCY_RESIDENT) {
        block->status = HB_RESIDENCY_PINNED;
    }
    block->pin_count++;
    hbi_mutex_unlock(block->mutex);

    return HBI_OK;
}

hbi_status hbi_stream_unpin(hbi_stream_engine *engine, hbi_stream_block *block) {
    if (!engine || !block)
        return HBI_ERR_INVALID_ARG;

    hbi_mutex_lock(block->mutex);
    if (block->pin_count > 0) {
        block->pin_count--;
        if (block->pin_count == 0 && block->status == HB_RESIDENCY_PINNED) {
            block->status = HB_RESIDENCY_RESIDENT;
        }
    }
    hbi_mutex_unlock(block->mutex);

    return HBI_OK;
}

hbi_status hbi_stream_evict(hbi_stream_engine *engine, hbi_stream_block *block) {
    if (!engine || !block)
        return HBI_ERR_INVALID_ARG;

    hbi_mutex_lock(block->mutex);
    if (block->status == HB_RESIDENCY_RESIDENT && block->pin_count == 0) {
        if (block->ram_ptr) {
            hbi_free(hbi_allocator_system(), block->ram_ptr);
            block->ram_ptr = NULL;
        }
        block->status = HB_RESIDENCY_EVICTED;
    }
    hbi_mutex_unlock(block->mutex);

    return HBI_OK;
}
