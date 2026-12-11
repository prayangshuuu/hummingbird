# hb_adapter — Model Adapter Framework: architecture-independent adapter interface,
# dynamic registry, model descriptor, capabilities, and statistics (RFC-014).
add_library(hb_adapter STATIC
    adapter.c
    adapter_gpt_oss.c
    adapter_llama.c
    adapter_mock.c
)
add_library(hummingbird::adapter ALIAS hb_adapter)

target_include_directories(hb_adapter
    PUBLIC "${HB_SRC_DIR}" "${HB_INCLUDE_DIR}")

target_link_libraries(hb_adapter PUBLIC hb_common hb_logging hb_memory hb_tensor hb_platform hb_quant hb_kv hb_graph hb_model hb_kernel)
if(UNIX)
    target_link_libraries(hb_adapter PUBLIC m)
endif()

hb_apply_common(hb_adapter)

if(HB_BUILD_TESTS)
    add_executable(test_adapter adapter_test.c)
    target_link_libraries(test_adapter PRIVATE hb_adapter)
    hb_apply_common(test_adapter)
    add_test(NAME adapter COMMAND test_adapter)
    set_tests_properties(adapter PROPERTIES LABELS unit)

    add_executable(test_adapter_gpt_oss adapter_gpt_oss_test.c)
    target_link_libraries(test_adapter_gpt_oss PRIVATE hb_adapter hb_test_support)
    hb_apply_common(test_adapter_gpt_oss)
    add_test(NAME adapter_gpt_oss COMMAND test_adapter_gpt_oss)
    set_tests_properties(adapter_gpt_oss PROPERTIES LABELS unit)

    add_executable(test_adapter_llama adapter_llama_test.c)
    target_include_directories(test_adapter_llama PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../backends")
    target_compile_definitions(test_adapter_llama PRIVATE
        HB_TEST_TMP_DIR="${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(test_adapter_llama PRIVATE hb_adapter hb_backend_cpu hb_kv hb_test_support)
    hb_apply_common(test_adapter_llama)
    add_test(NAME adapter_llama
             COMMAND test_adapter_llama
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(adapter_llama PROPERTIES LABELS unit)
endif()
