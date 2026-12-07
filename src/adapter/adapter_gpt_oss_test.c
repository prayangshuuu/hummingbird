/* adapter_gpt_oss_test.c — Verify GPT-OSS adapter honestly reports unsupported until MoE. */
#include "adapter/adapter_gpt_oss.h"
#include "hbi_test.h"
#include "memory/memory.h"
#include "model/model.h"

#include <string.h>

static void test_gpt_oss_unsupported(void) {
    hbi_adapter_registry_clear();
    HBI_CHECK_EQ_INT(hbi_adapter_gpt_oss_register(), HBI_OK);

    const hbi_model_adapter *adapter = hbi_adapter_find("gpt_oss");
    HBI_CHECK(adapter != NULL);
    HBI_CHECK(adapter == hbi_adapter_gpt_oss_get());

    hbi_model_metadata *md = NULL;
    HBI_CHECK_EQ_INT(hbi_model_metadata_create(hbi_allocator_system(), &md), HBI_OK);
    HBI_CHECK_EQ_INT(hbi_model_metadata_set(md, "architecture", "gpt_oss"), HBI_OK);

    HBI_CHECK_EQ_INT(adapter->validate_metadata(adapter, md), HBI_ERR_UNSUPPORTED);
    char ebuf[256];
    hbi_error_format(ebuf, sizeof(ebuf));
    HBI_CHECK(strstr(ebuf, "GPT-OSS MoE not implemented yet") != NULL);

    hbi_model_metadata_destroy(md);
    hbi_adapter_registry_clear();
}

int main(void) {
    HBI_TEST_BEGIN("adapter_gpt_oss");
    HBI_RUN(test_gpt_oss_unsupported);
    return HBI_TEST_END();
}
