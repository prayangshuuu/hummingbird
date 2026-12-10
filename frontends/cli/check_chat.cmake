# check_chat.cmake — CTest verifier for `hb chat` KV reuse, commands, multiline, and overflow.
if(NOT DEFINED HB_BIN)
    message(FATAL_ERROR "HB_BIN not set")
endif()

# 1. Two-turn scripted chat + /stats + /exit (verify turn 2 prefill == incremental delta only)
set(_in1 "${CMAKE_CURRENT_BINARY_DIR}/chat_in1.txt")
file(WRITE "${_in1}" "hi\nok\n/stats\n/exit\n")
execute_process(
    COMMAND "${HB_BIN}" chat -m tests/fixtures/tiny_llama --chat-template chatml --temp 0 -n 2
    INPUT_FILE "${_in1}"
    RESULT_VARIABLE rc1
    OUTPUT_VARIABLE out1
    ERROR_VARIABLE err1
)
file(REMOVE "${_in1}")
if(NOT rc1 EQUAL 0)
    message(FATAL_ERROR "expected exit 0 for 2-turn chat, got ${rc1}: ${err1}")
endif()
if(NOT out1 MATCHES "stats: turns=2 prompt=([0-9]+)")
    message(FATAL_ERROR "expected /stats line in chat stdout, got:\n${out1}")
endif()
string(REGEX MATCH "turns=2 prompt=([0-9]+)" _m "${out1}")
set(_turn2_prompt "${CMAKE_MATCH_1}")
# ChatML turn 2 delta is: "<|im_end|>\n<|im_start|>user\nok<|im_end|>\n<|im_start|>assistant\n" = 63 bytes
if(NOT _turn2_prompt EQUAL 63)
    message(FATAL_ERROR "expected turn 2 incremental prompt=63 tokens, got ${_turn2_prompt}\nout:\n${out1}")
endif()
if(NOT out1 MATCHES "ctx=119/128")
    message(FATAL_ERROR "expected ctx=119/128, got:\n${out1}")
endif()

# 2. Multi-line input (\ and """), /system, and /reset
set(_in2 "${CMAKE_CURRENT_BINARY_DIR}/chat_in2.txt")
file(WRITE "${_in2}" "/system Be brief\nline1\\\nline2\n/reset\n\"\"\"\nblock text\n\"\"\"\n/stats\n/exit\n")
execute_process(
    COMMAND "${HB_BIN}" chat -m tests/fixtures/tiny_llama --chat-template chatml --temp 0 -n 4
    INPUT_FILE "${_in2}"
    RESULT_VARIABLE rc2
    OUTPUT_VARIABLE out2
    ERROR_VARIABLE err2
)
file(REMOVE "${_in2}")
if(NOT rc2 EQUAL 0)
    message(FATAL_ERROR "expected exit 0 for multiline+/system+/reset, got ${rc2}: ${err2}")
endif()
if(NOT out2 MATCHES "system prompt updated" OR NOT out2 MATCHES "context reset" OR NOT out2 MATCHES "turns=1")
    message(FATAL_ERROR "expected /system, /reset, and turns=1 after reset; got:\n${out2}")
endif()

# 3. Context overflow with -c 120: drops oldest turn and re-prefills while keeping system prompt
set(_in3 "${CMAKE_CURRENT_BINARY_DIR}/chat_in3.txt")
file(WRITE "${_in3}" "a\nb\nc\n/stats\n/exit\n")
execute_process(
    COMMAND "${HB_BIN}" chat -m tests/fixtures/tiny_llama --system "SYS" --chat-template chatml --temp 0 -n 4 -c 120
    INPUT_FILE "${_in3}"
    RESULT_VARIABLE rc3
    OUTPUT_VARIABLE out3
    ERROR_VARIABLE err3
)
file(REMOVE "${_in3}")
if(NOT rc3 EQUAL 0)
    message(FATAL_ERROR "expected exit 0 on overflow handling, got ${rc3}: ${err3}")
endif()
if(NOT err3 MATCHES "context overflow")
    message(FATAL_ERROR "expected context overflow notice on stderr, got:\n${err3}")
endif()
if(NOT out3 MATCHES "turns=1")
    message(FATAL_ERROR "expected turns=1 after dropping older turns on overflow, got:\n${out3}")
endif()

message(STATUS "[ok] cli_chat checks passed")
