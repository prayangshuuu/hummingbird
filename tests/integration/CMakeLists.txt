# tests/integration — cross-module tests through the public ABI.
add_executable(test_public_abi test_public_abi.c)
target_link_libraries(test_public_abi PRIVATE hummingbird)
hb_apply_common(test_public_abi)
add_test(NAME public_abi COMMAND test_public_abi WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(public_abi PROPERTIES LABELS integration)

add_executable(test_abi_c89 test_abi_c89.c)
target_link_libraries(test_abi_c89 PRIVATE hummingbird)
hb_apply_common(test_abi_c89)
set_target_properties(test_abi_c89 PROPERTIES
    C_STANDARD 90
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF)
add_test(NAME public_abi_c89 COMMAND test_abi_c89)
set_tests_properties(public_abi_c89 PROPERTIES LABELS integration)

include(CheckLanguage)
check_language(CXX)
if(CMAKE_CXX_COMPILER)
    enable_language(CXX)
    add_executable(test_abi_cpp test_abi_cpp.cpp)
    target_link_libraries(test_abi_cpp PRIVATE hummingbird)
    set_target_properties(test_abi_cpp PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF)
    if(HB_C_IS_GNU_LIKE)
        target_compile_options(test_abi_cpp PRIVATE -Wall -Wextra)
        if(HB_WARNINGS_AS_ERRORS)
            target_compile_options(test_abi_cpp PRIVATE -Werror)
        endif()
    endif()
    if(HB_SANITIZE_COMPILE_FLAGS)
        target_compile_options(test_abi_cpp PRIVATE ${HB_SANITIZE_COMPILE_FLAGS})
    endif()
    if(HB_SANITIZE_LINK_FLAGS)
        target_link_options(test_abi_cpp PRIVATE ${HB_SANITIZE_LINK_FLAGS})
    endif()
    add_test(NAME public_abi_cpp COMMAND test_abi_cpp)
    set_tests_properties(public_abi_cpp PROPERTIES LABELS integration)
endif()
