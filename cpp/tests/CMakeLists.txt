include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

set(TENSOGRAM_TEST_SOURCES
    test_encode_decode.cpp
    test_metadata.cpp
    test_meta_value.cpp
    test_descriptor.cpp
    test_file.cpp
    test_iterators.cpp
    test_error.cpp
    test_edge_cases.cpp
    test_simple_packing.cpp
    test_float32_packing.cpp
    test_szip_simple_packing.cpp
    test_szip_defaults.cpp
    test_packing_missing_values.cpp
    test_streaming.cpp
    test_multi_dtype.cpp
    test_encode_pre_encoded.cpp
    test_validate.cpp
    test_validate_buffer.cpp
    test_allow_nan_inf.cpp
    test_decode_verify_hash.cpp
    test_decode_options.cpp
    test_decode_with_masks.cpp
    test_compute_common.cpp
    test_canonical_cbor.cpp
    test_scan_family.cpp
    test_doctor.cpp
    test_frame_walk.cpp
    test_typed_enums.cpp
    test_encode_options.cpp
    test_remote.cpp
)

if(TENSOGRAM_ASYNC)
    list(APPEND TENSOGRAM_TEST_SOURCES test_async_callback.cpp)
    list(APPEND TENSOGRAM_TEST_SOURCES test_async_stdfuture.cpp)
    list(APPEND TENSOGRAM_TEST_SOURCES test_async_producer_consumer.cpp)
    list(APPEND TENSOGRAM_TEST_SOURCES test_async_decode_object_range.cpp)
    list(APPEND TENSOGRAM_TEST_SOURCES test_async_task_control.cpp)
endif()

# Test executable
add_executable(tensogram_tests ${TENSOGRAM_TEST_SOURCES})

target_include_directories(tensogram_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}")

if(MSVC)
    target_compile_options(tensogram_tests PRIVATE /W4)
else()
    target_compile_options(tensogram_tests PRIVATE -Wall -Wextra -Wpedantic -Wno-unused-parameter)
endif()

target_link_libraries(tensogram_tests PRIVATE
    tensogram
    GTest::gtest
    GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(tensogram_tests)

# Async runtime-shutdown test.  Built as its own executable because
# tgm_runtime_shutdown_blocking permanently tears down the process-global
# async runtime — running it in the shared `tensogram_tests` binary would
# poison the other async tests when the suite is run as a single process.
if(TENSOGRAM_ASYNC)
    add_executable(tensogram_async_shutdown_tests
        test_async_shutdown_during_flight.cpp)
    target_include_directories(tensogram_async_shutdown_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}")
    if(MSVC)
        target_compile_options(tensogram_async_shutdown_tests PRIVATE /W4)
    else()
        target_compile_options(tensogram_async_shutdown_tests PRIVATE
            -Wall -Wextra -Wpedantic -Wno-unused-parameter)
    endif()
    target_link_libraries(tensogram_async_shutdown_tests PRIVATE
        tensogram GTest::gtest GTest::gtest_main)
    gtest_discover_tests(tensogram_async_shutdown_tests)
endif()

# Optional C++20 coroutine test executable.  Compiled separately because
# the rest of the suite is C++17.  Set TENSOGRAM_ASYNC_CORO_TESTS=OFF to
# skip if your compiler doesn't support C++20 coroutines.
option(TENSOGRAM_ASYNC_CORO_TESTS "Build the C++20 coroutine async tests" ON)
if(TENSOGRAM_ASYNC AND TENSOGRAM_ASYNC_CORO_TESTS)
    add_executable(tensogram_async_coro_tests test_async_coro.cpp)
    set_target_properties(tensogram_async_coro_tests PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF)
    target_compile_options(tensogram_async_coro_tests PRIVATE
        -Wall -Wextra -Wpedantic -Wno-unused-parameter)
    target_link_libraries(tensogram_async_coro_tests PRIVATE
        tensogram GTest::gtest GTest::gtest_main)
    gtest_discover_tests(tensogram_async_coro_tests)
endif()

# What throws at the FFI boundary of the async frontends.  Its own
# executable because it replaces the global operator new to fail chosen
# allocations; C++20 to reach the coroutine frontend.
if(TENSOGRAM_ASYNC AND TENSOGRAM_ASYNC_CORO_TESTS)
    add_executable(tensogram_async_boundary_tests test_async_boundary.cpp)
    set_target_properties(tensogram_async_boundary_tests PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF)
    target_compile_options(tensogram_async_boundary_tests PRIVATE
        -Wall -Wextra -Wpedantic -Wno-unused-parameter)
    target_link_libraries(tensogram_async_boundary_tests PRIVATE
        tensogram GTest::gtest GTest::gtest_main)
    # Count the releases of FFI buffers, where the linker can redirect them.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(tensogram_async_boundary_tests PRIVATE
            TENSOGRAM_COUNT_RELEASES)
        target_link_options(tensogram_async_boundary_tests PRIVATE
            "LINKER:--wrap=tgm_bytes_free,--wrap=tgm_multi_bytes_free")
    endif()
    gtest_discover_tests(tensogram_async_boundary_tests)
endif()
