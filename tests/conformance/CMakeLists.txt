# tests/conformance/ — opt-in HuggingFace tokenizer conformance runner (PROMT 19).

add_executable(test_tokenizer_conformance test_tokenizer_conformance.c)
target_link_libraries(test_tokenizer_conformance PRIVATE hb_tokenizer)
hb_apply_common(test_tokenizer_conformance)

add_test(NAME conformance_tokenizer
         COMMAND test_tokenizer_conformance --auto
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(conformance_tokenizer PROPERTIES
                     LABELS conformance
                     SKIP_RETURN_CODE 77)

add_executable(test_model_greedy test_model_greedy.c)
target_include_directories(test_model_greedy PRIVATE "${HB_SRC_DIR}")
target_link_libraries(test_model_greedy PRIVATE hummingbird)
hb_apply_common(test_model_greedy)

add_test(NAME models_greedy
         COMMAND test_model_greedy --auto
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(models_greedy PROPERTIES
                     LABELS models
                     SKIP_RETURN_CODE 77
                     TIMEOUT 7200)

add_executable(test_gguf_dequant test_gguf_dequant.c)
target_include_directories(test_gguf_dequant PRIVATE "${HB_SRC_DIR}")
target_link_libraries(test_gguf_dequant PRIVATE hb_model)
hb_apply_common(test_gguf_dequant)

add_test(NAME models_quant_gguf
         COMMAND test_gguf_dequant --auto
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(models_quant_gguf PROPERTIES
                     LABELS models
                     SKIP_RETURN_CODE 77)
