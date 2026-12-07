# tests/e2e/ — end-to-end tiny-model self-tests.
#
# This is where the correctness gate lives once a forward pass exists: a tiny
# model run token-exact against a teacher-forcing oracle (ADR DD-004, §3.15 of
# PROJECT_CONTEXT). No forward pass exists yet, so the bootstrap registers a
# single placeholder that proves the e2e harness links the public library.

add_executable(test_e2e_single_matmul test_single_matmul.c)
target_link_libraries(test_e2e_single_matmul PRIVATE hb_runtime hb_backend_cpu)
hb_apply_common(test_e2e_single_matmul)

add_test(NAME e2e_single_matmul
         COMMAND test_e2e_single_matmul
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(e2e_single_matmul PROPERTIES LABELS e2e)

add_executable(test_tiny_llama_forward test_tiny_llama_forward.c)
target_link_libraries(test_tiny_llama_forward PRIVATE hb_adapter)
hb_apply_common(test_tiny_llama_forward)

add_test(NAME e2e_tiny_llama_forward
         COMMAND test_tiny_llama_forward
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(e2e_tiny_llama_forward PROPERTIES LABELS e2e)

add_executable(test_runtime_generate test_runtime_generate.c)
target_link_libraries(test_runtime_generate PRIVATE hb_runtime)
hb_apply_common(test_runtime_generate)

add_test(NAME e2e_runtime_generate
         COMMAND test_runtime_generate
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(e2e_runtime_generate PROPERTIES LABELS e2e)
