# hb — the command-line frontend. Flags map to typed config (ADR DD-006);
# subcommands mirror Colibrì's proven set (run/chat/serve/convert/bench/...).
add_executable(hb main.c cli_args.c cmd_run.c cmd_chat.c cmd_bench.c)
target_link_libraries(hb PRIVATE hummingbird::hummingbird)
hb_apply_common(hb)
set_target_properties(hb PROPERTIES OUTPUT_NAME "hb")

if(HB_BUILD_TESTS)
    add_test(NAME cli_version COMMAND hb --version)
    set_tests_properties(cli_version PROPERTIES LABELS "integration;cli")

    add_test(NAME cli_run
             COMMAND ${CMAKE_COMMAND} -DHB_BIN=$<TARGET_FILE:hb> -P ${CMAKE_CURRENT_SOURCE_DIR}/check_cli.cmake
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(cli_run PROPERTIES LABELS cli)

    add_test(NAME cli_chat
             COMMAND ${CMAKE_COMMAND} -DHB_BIN=$<TARGET_FILE:hb> -P ${CMAKE_CURRENT_SOURCE_DIR}/check_chat.cmake
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(cli_chat PROPERTIES LABELS cli)

    add_test(NAME cli_bench
             COMMAND ${CMAKE_COMMAND} -DHB_BIN=$<TARGET_FILE:hb> -P ${CMAKE_CURRENT_SOURCE_DIR}/check_bench.cmake
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(cli_bench PROPERTIES LABELS cli)
endif()
