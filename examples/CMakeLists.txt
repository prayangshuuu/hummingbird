# examples/ — small, self-contained programs that embed libhummingbird.
#
# Examples link ONLY the public library (hummingbird::hummingbird) through the
# installed public header. They must never reach into src/ internals — they are
# the first consumers of the stable ABI and double as compile-time proof that the
# public surface is usable on its own (see docs/architecture/04-public-api.md).

add_executable(example_version version.c)
target_link_libraries(example_version PRIVATE hummingbird::hummingbird)
hb_apply_common(example_version)

add_executable(example_embed embed_generate.c)
target_link_libraries(example_embed PRIVATE hummingbird::hummingbird)
hb_apply_common(example_embed)

if(HB_BUILD_TESTS)
    add_test(NAME example_version COMMAND example_version)
    set_tests_properties(example_version PROPERTIES LABELS integration)
    add_test(NAME example_embed COMMAND example_embed tests/fixtures/tiny_llama
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(example_embed PROPERTIES LABELS integration)
endif()
