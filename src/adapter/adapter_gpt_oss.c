/* adapter_gpt_oss.c — GPT-OSS Model Adapter stub (MoE pending PROMT 43-44). */
#include "adapter/adapter_gpt_oss.h"

#include "adapter/adapter_internal.h"

#include <string.h>

static hbi_status gpt_oss_init(const hbi_model_adapter *self, const hbi_load_session *session,
                               hbi_allocator *allocator) {
    HB_UNUSED(self);
    HB_UNUSED(allocator);
    if (!session) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "gpt_oss init: NULL session");
    }
    return HBI_OK;
}

static hbi_status gpt_oss_validate_metadata(const hbi_model_adapter *self,
                                            const hbi_model_metadata *md) {
    HB_UNUSED(self);
    HB_UNUSED(md);
    return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "GPT-OSS MoE not implemented yet (PROMT 43-44)");
}

static hbi_status gpt_oss_build_descriptor(const hbi_model_adapter *self,
                                           const hbi_model_metadata *md,
                                           hbi_model_descriptor *out) {
    HB_UNUSED(self);
    HB_UNUSED(md);
    HB_UNUSED(out);
    return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "GPT-OSS MoE not implemented yet (PROMT 43-44)");
}

static hbi_status gpt_oss_build_graph(const hbi_model_adapter *self, hbi_graph_builder *b,
                                      const hbi_model_descriptor *desc) {
    HB_UNUSED(self);
    HB_UNUSED(b);
    HB_UNUSED(desc);
    return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "GPT-OSS MoE not implemented yet (PROMT 43-44)");
}

static hbi_status gpt_oss_register_tensors(const hbi_model_adapter *self,
                                           const hbi_model_manifest *m,
                                           const hbi_model_descriptor *desc) {
    HB_UNUSED(self);
    HB_UNUSED(m);
    HB_UNUSED(desc);
    return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "GPT-OSS MoE not implemented yet (PROMT 43-44)");
}

static hbi_status gpt_oss_create_context(const hbi_model_adapter *self,
                                         const hbi_model_descriptor *desc, hbi_allocator *allocator,
                                         hbi_model_context **out_ctx) {
    HB_UNUSED(self);
    HB_UNUSED(desc);
    HB_UNUSED(allocator);
    HB_UNUSED(out_ctx);
    return HBI_ERR_SET(HBI_ERR_UNSUPPORTED, 0, "GPT-OSS MoE not implemented yet (PROMT 43-44)");
}

static void gpt_oss_destroy_context(const hbi_model_adapter *self, hbi_model_context *fctx) {
    HB_UNUSED(self);
    HB_UNUSED(fctx);
}

static uint32_t gpt_oss_get_capabilities(const hbi_model_adapter *self) {
    HB_UNUSED(self);
    return HBI_CAP_NONE;
}

static hbi_status gpt_oss_get_statistics(const hbi_model_adapter *self, hbi_model_statistics *out) {
    HB_UNUSED(self);
    if (!out) {
        return HBI_ERR_SET(HBI_ERR_INVALID_ARG, 0, "gpt_oss get_statistics: NULL out");
    }
    memset(out, 0, sizeof(*out));
    return HBI_OK;
}

static void gpt_oss_shutdown(const hbi_model_adapter *self) {
    HB_UNUSED(self);
}

static const hbi_model_adapter g_gpt_oss_adapter = {
    .name = HBI_GPT_OSS_ARCH_NAME,
    .architecture = HBI_ADAPTER_ARCH_TRANSFORMER_MOE,
    .init = gpt_oss_init,
    .validate_metadata = gpt_oss_validate_metadata,
    .build_descriptor = gpt_oss_build_descriptor,
    .build_graph = gpt_oss_build_graph,
    .register_tensors = gpt_oss_register_tensors,
    .create_context = gpt_oss_create_context,
    .destroy_context = gpt_oss_destroy_context,
    .get_capabilities = gpt_oss_get_capabilities,
    .get_statistics = gpt_oss_get_statistics,
    .shutdown = gpt_oss_shutdown,
};

hbi_status hbi_adapter_gpt_oss_register(void) {
    return hbi_adapter_register(&g_gpt_oss_adapter);
}

const hbi_model_adapter *hbi_adapter_gpt_oss_get(void) {
    return &g_gpt_oss_adapter;
}
