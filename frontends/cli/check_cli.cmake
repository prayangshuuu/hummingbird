# check_cli.cmake — CTest verifier for `hb run` exit codes, stdout, and stats on stderr.
if(NOT DEFINED HB_BIN)
    message(FATAL_ERROR "HB_BIN not set")
endif()

# 1. Missing --model -> exit code 1
execute_process(
    COMMAND "${HB_BIN}" run -p "hello"
    RESULT_VARIABLE rc_missing
    OUTPUT_VARIABLE out_missing
    ERROR_VARIABLE err_missing
)
if(NOT rc_missing EQUAL 1)
    message(FATAL_ERROR "expected exit 1 for missing --model, got ${rc_missing}: ${err_missing}")
endif()

# 2. Bad model path -> exit code 2
execute_process(
    COMMAND "${HB_BIN}" run -m "nonexistent/model/path" -p "hello"
    RESULT_VARIABLE rc_bad
    OUTPUT_VARIABLE out_bad
    ERROR_VARIABLE err_bad
)
if(NOT rc_bad EQUAL 2)
    message(FATAL_ERROR "expected exit 2 for bad model path, got ${rc_bad}: ${err_bad}")
endif()

# 3. End-to-end tiny_llama run -> exit code 0, non-empty output, stats on stderr
execute_process(
    COMMAND "${HB_BIN}" run -m tests/fixtures/tiny_llama -p "hello" --temp 0 -n 16
    RESULT_VARIABLE rc_run
    OUTPUT_VARIABLE out_run
    ERROR_VARIABLE err_run
)
if(NOT rc_run EQUAL 0)
    message(FATAL_ERROR "expected exit 0 for tiny_llama run, got ${rc_run}: ${err_run}")
endif()
if("${out_run}" STREQUAL "")
    message(FATAL_ERROR "expected non-empty stdout from tiny_llama run")
endif()
if(NOT err_run MATCHES "stats: prompt=5.*generated=16")
    message(FATAL_ERROR "expected stats line on stderr, got: ${err_run}")
endif()

# 4. --no-stats suppresses stats on stderr, --chat works
execute_process(
    COMMAND "${HB_BIN}" run --model=tests/fixtures/tiny_llama --prompt=hi --temp=0 -n 4 --chat --no-stats
    RESULT_VARIABLE rc_chat
    OUTPUT_VARIABLE out_chat
    ERROR_VARIABLE err_chat
)
if(NOT rc_chat EQUAL 0)
    message(FATAL_ERROR "expected exit 0 for --chat --no-stats, got ${rc_chat}: ${err_chat}")
endif()
if(err_chat MATCHES "stats:")
    message(FATAL_ERROR "expected no stats with --no-stats, got: ${err_chat}")
endif()

# 5. -p - (stdin) and -f (file) produce identical output to -p "hello"
set(_tmp_prompt "${CMAKE_CURRENT_BINARY_DIR}/cli_prompt_tmp.txt")
file(WRITE "${_tmp_prompt}" "hello")
execute_process(
    COMMAND "${HB_BIN}" run -m tests/fixtures/tiny_llama -f "${_tmp_prompt}" --temp 0 -n 16 --no-stats
    RESULT_VARIABLE rc_file
    OUTPUT_VARIABLE out_file
    ERROR_VARIABLE err_file
)
if(NOT rc_file EQUAL 0 OR NOT "${out_file}" STREQUAL "${out_run}")
    message(FATAL_ERROR "expected -f output to match -p 'hello' (rc=${rc_file})")
endif()
execute_process(
    COMMAND "${HB_BIN}" run -m tests/fixtures/tiny_llama -p - --temp 0 -n 16 --no-stats
    INPUT_FILE "${_tmp_prompt}"
    RESULT_VARIABLE rc_stdin
    OUTPUT_VARIABLE out_stdin
    ERROR_VARIABLE err_stdin
)
file(REMOVE "${_tmp_prompt}")
if(NOT rc_stdin EQUAL 0 OR NOT "${out_stdin}" STREQUAL "${out_run}")
    message(FATAL_ERROR "expected -p - stdin output to match -p 'hello' (rc=${rc_stdin})")
endif()

message(STATUS "[ok] cli_run checks passed")
