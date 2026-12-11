# check_bench.cmake — CTest verifier for `hb bench`.
if(NOT DEFINED HB_BIN)
    message(FATAL_ERROR "HB_BIN not set")
endif()

execute_process(
    COMMAND "${HB_BIN}" --help
    RESULT_VARIABLE rc_help
    OUTPUT_VARIABLE out_help
)
if(NOT rc_help EQUAL 0 OR NOT out_help MATCHES "bench     prompt-processing")
    message(FATAL_ERROR "hb --help missing bench documentation: ${out_help}")
endif()

execute_process(
    COMMAND "${HB_BIN}" bench
    RESULT_VARIABLE rc_nomodel
    ERROR_VARIABLE err_nomodel
)
if(NOT rc_nomodel EQUAL 1)
    message(FATAL_ERROR "expected exit 1 when --model missing, got ${rc_nomodel}")
endif()

execute_process(
    COMMAND "${HB_BIN}" bench -m tests/fixtures/tiny_llama_bf16 -p 16 -n 8 -t 2
    RESULT_VARIABLE rc_tbl
    OUTPUT_VARIABLE out_tbl
    ERROR_VARIABLE err_tbl
)
if(NOT rc_tbl EQUAL 0)
    message(FATAL_ERROR "hb bench table failed (rc=${rc_tbl}): ${err_tbl}")
endif()
if(NOT out_tbl MATCHES "pp16" OR NOT out_tbl MATCHES "tg8" OR NOT out_tbl MATCHES "bf16")
    message(FATAL_ERROR "unexpected hb bench table output:\n${out_tbl}")
endif()

execute_process(
    COMMAND "${HB_BIN}" bench -m tests/fixtures/tiny_llama_f16 -p 12 -n 6 --json
    RESULT_VARIABLE rc_json
    OUTPUT_VARIABLE out_json
    ERROR_VARIABLE err_json
)
if(NOT rc_json EQUAL 0)
    message(FATAL_ERROR "hb bench json failed (rc=${rc_json}): ${err_json}")
endif()
if(NOT out_json MATCHES "\"dtype\": \"fp16\"" OR NOT out_json MATCHES "\"test\": \"pp12\"")
    message(FATAL_ERROR "unexpected hb bench json output:\n${out_json}")
endif()

message(STATUS "[ok] cli_bench checks passed")
