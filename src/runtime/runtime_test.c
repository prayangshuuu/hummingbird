#include "hbi_test.h"
#include "memory/memory.h"
#include "runtime/generate.h"
#include "runtime/runtime.h"
#include "runtime/runtime_internal.h"

#include <stdatomic.h>

static void test_session_create_invalid_args(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, NULL, &session),
                     HBI_ERR_INVALID_ARG);
    HBI_CHECK(session == NULL);

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, alloc, NULL),
                     HBI_ERR_INVALID_ARG);
}

static void test_session_create_destroy_empty(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, alloc, &session), HBI_OK);
    HBI_CHECK(session != NULL);
    HBI_CHECK(session->kv_manager != NULL);

    hbi_runtime_session_destroy(session);
    hbi_runtime_session_destroy(NULL);
}

static void test_generate_without_model_returns_state_err(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, alloc, &session), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_runtime_generate(session, "hello", NULL, NULL), HBI_ERR_STATE);
    HBI_CHECK_EQ_INT(hbi_runtime_generate(NULL, "hello", NULL, NULL), HBI_ERR_INVALID_ARG);

    hbi_runtime_session_destroy(session);
}

static void test_cancel_and_reset(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, NULL, alloc, &session), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_session_cancel(NULL), HBI_ERR_INVALID_ARG);
    HBI_CHECK_EQ_INT(hbi_session_reset(NULL), HBI_ERR_INVALID_ARG);

    HBI_CHECK(!atomic_load(&session->cancel_flag));
    HBI_CHECK_EQ_INT(hbi_session_cancel(session), HBI_OK);
    HBI_CHECK(atomic_load(&session->cancel_flag));
    HBI_CHECK_EQ_INT(hbi_runtime_generate(session, "hello", NULL, NULL), HBI_ERR_STATE);

    HBI_CHECK_EQ_INT(hbi_session_reset(session), HBI_OK);
    HBI_CHECK(!atomic_load(&session->cancel_flag));

    hbi_runtime_session_destroy(session);
}

static void test_config_defaults(void) {
    hbi_allocator *alloc = hbi_allocator_system();
    hbi_runtime_session *session = NULL;

    hbi_runtime_config cfg = {
        .max_new_tokens = 0,
        .greedy = true,
        .eos_token_id = 2,
        .sampler = HBI_SAMPLER_TOP_P,
    };

    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, &cfg, alloc, &session), HBI_OK);
    HBI_CHECK_EQ_INT(session->config.max_new_tokens, 128);
    HBI_CHECK_EQ_INT(session->config.sampler, HBI_SAMPLER_GREEDY);
    HBI_CHECK_EQ_INT(session->config.eos_token_id, 2);
    hbi_runtime_session_destroy(session);

    /* Non-NULL config with explicit max_new_tokens and greedy=false keeps sampler. */
    session = NULL;
    hbi_runtime_config custom = {
        .max_new_tokens = 32,
        .greedy = false,
        .eos_token_id = 9,
        .sampler = HBI_SAMPLER_TOP_K,
    };
    HBI_CHECK_EQ_INT(hbi_runtime_session_create(NULL, NULL, NULL, &custom, alloc, &session),
                     HBI_OK);
    HBI_CHECK_EQ_INT(session->config.max_new_tokens, 32);
    HBI_CHECK_EQ_INT(session->config.sampler, HBI_SAMPLER_TOP_K);
    hbi_runtime_session_destroy(session);
}

int main(void) {
    HBI_TEST_BEGIN("runtime");
    HBI_CHECK_EQ_INT(hbi_runtime_selftest(), HBI_OK);
    HBI_CHECK_STR_EQ(hbi_runtime_name(), "runtime");
    HBI_RUN(test_session_create_invalid_args);
    HBI_RUN(test_session_create_destroy_empty);
    HBI_RUN(test_generate_without_model_returns_state_err);
    HBI_RUN(test_cancel_and_reset);
    HBI_RUN(test_config_defaults);
    return HBI_TEST_END();
}
