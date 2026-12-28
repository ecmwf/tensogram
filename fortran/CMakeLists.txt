# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

# CMake build for the Tensogram Fortran binding (the system of record).
# Links the system `libtensogram` discovered through
# pkg-config (the cargo-c / release-tarball install that ships tensogram.pc).
#
#   cmake -S fortran -B build/fortran
#   cmake --build build/fortran
#   ctest --test-dir build/fortran --output-on-failure
#
# For a non-default FFI prefix, point pkg-config at it first, e.g.:
#   export PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig:$PKG_CONFIG_PATH"

cmake_minimum_required(VERSION 3.16)
project(tensogram_fortran VERSION 0.26.0 LANGUAGES Fortran)

option(TENSOGRAM_FORTRAN_EXAMPLES "Build the Fortran examples" ON)
option(TENSOGRAM_FORTRAN_TESTS    "Build the Fortran tests"    ON)

# Discover libtensogram (the C ABI) via pkg-config. `tensogram.pc` is shipped
# by `cargo cinstall -p tensogram-ffi` and by the release tarballs.
find_package(PkgConfig REQUIRED)
pkg_check_modules(TENSOGRAM REQUIRED IMPORTED_TARGET tensogram)

# Fortran standard to enforce via the GNU `-std=` flag. The binding LIBRARY is
# Fortran 2008: the rank-generic encode/decode/append/streaming surface uses
# explicit per-rank specifics (src/tgm_*.inc, expanded by cpp) rather than the
# F2018 assumed-rank + SELECT RANK, so `src/tensogram.F90` compiles clean under
# `-std=f2008 -Wall -Wextra -Werror`.
#
# The DEFAULT is f2018 because the examples and tests declare handle LOCALS,
# and gfortran's `-std=f2008` emits an unconditional f08/0011 advisory for any
# finalizable + default-initialized type used as a local (the handle RAII /
# null-safety design) — valid F2008, but `-Werror`
# rejects it. So the full tree builds under f2018; F2008 conformance is gated
# on the LIBRARY alone (the `fortran-f2008-check` make target / CI step), which
# configures with TESTS and EXAMPLES OFF. `-DTENSOGRAM_FORTRAN_STD=f2008`
# remains a repeatable audit knob.
set(TENSOGRAM_FORTRAN_STD "f2018" CACHE STRING
    "Fortran standard via GNU -std= (library is f2008-clean; f2018 default builds the full tree)")
set_property(CACHE TENSOGRAM_FORTRAN_STD PROPERTY STRINGS f2008 f2018 f2003 gnu)

# Standard-conformance + warnings-as-errors on GNU (the supported compiler).
# Scoped to Fortran so the optional C++ cross-language harness (below) is not
# given Fortran flags.
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:Fortran>:-std=${TENSOGRAM_FORTRAN_STD}>"
    "$<$<COMPILE_LANGUAGE:Fortran>:-Wall>"
    "$<$<COMPILE_LANGUAGE:Fortran>:-Wextra>"
    "$<$<COMPILE_LANGUAGE:Fortran>:-Werror>")
endif()

# Emit .mod files into a known directory and expose it to consumers.
set(CMAKE_Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mod)

add_library(tensogram_f STATIC src/tensogram.F90)
target_link_libraries(tensogram_f PUBLIC PkgConfig::TENSOGRAM)
target_include_directories(tensogram_f PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/mod>
  $<INSTALL_INTERFACE:include>)

install(TARGETS tensogram_f ARCHIVE DESTINATION lib)
install(DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mod/
        DESTINATION include FILES_MATCHING PATTERN "*.mod")

if(TENSOGRAM_FORTRAN_EXAMPLES)
  add_executable(fortran_encode_decode
    ${CMAKE_CURRENT_SOURCE_DIR}/../examples/fortran/encode_decode.f90)
  target_link_libraries(fortran_encode_decode PRIVATE tensogram_f)

  add_executable(fortran_simple_packing
    ${CMAKE_CURRENT_SOURCE_DIR}/../examples/fortran/simple_packing.f90)
  target_link_libraries(fortran_simple_packing PRIVATE tensogram_f)

  add_executable(fortran_file_api
    ${CMAKE_CURRENT_SOURCE_DIR}/../examples/fortran/file_api.f90)
  target_link_libraries(fortran_file_api PRIVATE tensogram_f)

  add_executable(fortran_streaming
    ${CMAKE_CURRENT_SOURCE_DIR}/../examples/fortran/streaming.f90)
  target_link_libraries(fortran_streaming PRIVATE tensogram_f)

  add_executable(fortran_validate
    ${CMAKE_CURRENT_SOURCE_DIR}/../examples/fortran/validate.f90)
  target_link_libraries(fortran_validate PRIVATE tensogram_f)

  add_executable(fortran_masks
    ${CMAKE_CURRENT_SOURCE_DIR}/../examples/fortran/masks.f90)
  target_link_libraries(fortran_masks PRIVATE tensogram_f)

  add_executable(fortran_frame_walker
    ${CMAKE_CURRENT_SOURCE_DIR}/../examples/fortran/frame_walker.f90)
  target_link_libraries(fortran_frame_walker PRIVATE tensogram_f)

  add_executable(fortran_footer_metadata
    ${CMAKE_CURRENT_SOURCE_DIR}/../examples/fortran/footer_metadata.f90)
  target_link_libraries(fortran_footer_metadata PRIVATE tensogram_f)
endif()

if(TENSOGRAM_FORTRAN_TESTS)
  enable_testing()

  # Positive tests: succeed (exit 0).
  foreach(t test_roundtrip test_dtype_rank test_ranks test_file_api test_metadata test_metadata_value test_streaming test_edge_cases test_errors test_symmetry test_reader_helpers test_frames test_remote test_typed_enums test_encode_options test_object_lengths test_c_strings test_float32_packing test_szip_simple_packing test_szip_defaults test_packing_missing_values)
    add_executable(${t} test/${t}.f90)
    target_link_libraries(${t} PRIVATE tensogram_f)
    add_test(NAME ${t} COMMAND ${t})
  endforeach()

  # Run the examples as smoke tests when they are built — otherwise they are
  # only compile-checked, never executed. Each must exit 0.
  if(TENSOGRAM_FORTRAN_EXAMPLES)
    foreach(ex fortran_encode_decode fortran_simple_packing fortran_file_api fortran_streaming fortran_validate fortran_masks fortran_frame_walker fortran_footer_metadata)
      add_test(NAME smoke_${ex} COMMAND ${ex})
    endforeach()
  endif()

  # Negative test: the non-copyable handle guard must abort via the defined
  # `assignment(=)` + `error stop`. Asserting the guard's message (rather than
  # WILL_FAIL on ANY non-zero exit) means a setup failure that aborts *before*
  # the guard — a different message — is reported as a failure, not a false
  # pass; and a clean exit 0 (guard silently gone) still fails. With
  # PASS_REGULAR_EXPRESSION set, CTest matches the regex against the captured
  # output and ignores the (non-zero) exit code.
  add_executable(test_copy_guard test/test_copy_guard.f90)
  target_link_libraries(test_copy_guard PRIVATE tensogram_f)
  add_test(NAME test_copy_guard COMMAND test_copy_guard)
  set_tests_properties(test_copy_guard PROPERTIES
    PASS_REGULAR_EXPRESSION "tensogram_message is non-copyable")

  # Every handle type's non-copyable guard (and tensogram_check's failure
  # path) must abort with its specific message. One program, one test per
  # mode, each asserting the intended abort fired.
  add_executable(test_guards test/test_guards.f90)
  target_link_libraries(test_guards PRIVATE tensogram_f)
  foreach(mode buffer message file metadata stream frames check_ctx check_noctx)
    add_test(NAME guard_${mode} COMMAND test_guards ${mode})
  endforeach()
  set_tests_properties(guard_buffer    PROPERTIES PASS_REGULAR_EXPRESSION "tensogram_buffer is non-copyable")
  set_tests_properties(guard_message   PROPERTIES PASS_REGULAR_EXPRESSION "tensogram_message is non-copyable")
  set_tests_properties(guard_file      PROPERTIES PASS_REGULAR_EXPRESSION "tensogram_file is non-copyable")
  set_tests_properties(guard_metadata  PROPERTIES PASS_REGULAR_EXPRESSION "tensogram_metadata is non-copyable")
  set_tests_properties(guard_stream    PROPERTIES PASS_REGULAR_EXPRESSION "tensogram_streaming_encoder is non-copyable")
  set_tests_properties(guard_frames    PROPERTIES PASS_REGULAR_EXPRESSION "tensogram_frame_iterator is non-copyable")
  set_tests_properties(guard_check_ctx   PROPERTIES PASS_REGULAR_EXPRESSION "tensogram: guard-context")
  set_tests_properties(guard_check_noctx PROPERTIES PASS_REGULAR_EXPRESSION "tensogram: ")

  # Canonical Fortran side of the cross-language parity harness
  # (`xlang_fortran fwrite` / `fread`). Pure Fortran, so it is built whether
  # or not a C++ compiler is present, and is reused by both the Python and
  # C/C++ parity directions below. The shared driver run_xlang.cmake runs a
  # writer then a reader; both agree on F(i,j)=i*1000+j and a lossless (zstd)
  # pipeline.
  add_executable(xlang_fortran test/xlang_fortran.f90)
  target_link_libraries(xlang_fortran PRIVATE tensogram_f)

  # Cross-language parity with Python (NumPy, row-major), BOTH directions.
  # Skipped unless a Python with `tensogram` + `numpy` is discoverable.
  find_program(TENSOGRAM_PYTHON NAMES python3 python)
  if(TENSOGRAM_PYTHON)
    execute_process(
      COMMAND ${TENSOGRAM_PYTHON} -c "import tensogram, numpy"
      RESULT_VARIABLE _tgm_py_ok OUTPUT_QUIET ERROR_QUIET)
    if(_tgm_py_ok EQUAL 0)
      add_test(NAME parity_fortran_to_python COMMAND ${CMAKE_COMMAND}
        -DWRITER=$<TARGET_FILE:xlang_fortran> -DWMODE=fwrite
        -DREADER=${TENSOGRAM_PYTHON} -DRMODE=${CMAKE_CURRENT_SOURCE_DIR}/test/parity_check.py
        -DTGM=${CMAKE_CURRENT_BINARY_DIR}/parity_f2p.tgm
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test/run_xlang.cmake)
      add_test(NAME parity_python_to_fortran COMMAND ${CMAKE_COMMAND}
        -DWRITER=${TENSOGRAM_PYTHON} -DWMODE=${CMAKE_CURRENT_SOURCE_DIR}/test/parity_py_write.py
        -DREADER=$<TARGET_FILE:xlang_fortran> -DRMODE=fread
        -DTGM=${CMAKE_CURRENT_BINARY_DIR}/parity_p2f.tgm
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test/run_xlang.cmake)
    else()
      message(STATUS "tensogram Python package not importable; skipping Fortran<->Python parity tests")
    endif()
  endif()

  # Cross-language parity with C/C++ (row-major), BOTH directions. Skipped if
  # no C++ compiler is available.
  include(CheckLanguage)
  check_language(CXX)
  if(CMAKE_CXX_COMPILER)
    enable_language(CXX)
    add_executable(xlang_c test/xlang_c.cpp)
    target_link_libraries(xlang_c PRIVATE PkgConfig::TENSOGRAM)

    add_test(NAME xlang_fortran_to_c COMMAND ${CMAKE_COMMAND}
      -DWRITER=$<TARGET_FILE:xlang_fortran> -DWMODE=fwrite
      -DREADER=$<TARGET_FILE:xlang_c>       -DRMODE=cread
      -DTGM=${CMAKE_CURRENT_BINARY_DIR}/xlang_f2c.tgm
      -P ${CMAKE_CURRENT_SOURCE_DIR}/test/run_xlang.cmake)

    add_test(NAME xlang_c_to_fortran COMMAND ${CMAKE_COMMAND}
      -DWRITER=$<TARGET_FILE:xlang_c>       -DWMODE=cwrite
      -DREADER=$<TARGET_FILE:xlang_fortran> -DRMODE=fread
      -DTGM=${CMAKE_CURRENT_BINARY_DIR}/xlang_c2f.tgm
      -P ${CMAKE_CURRENT_SOURCE_DIR}/test/run_xlang.cmake)
  else()
    message(STATUS "No C++ compiler; skipping Fortran<->C++ cross-language tests")
  endif()

  # Single-source-of-truth guard: the Fortran TGM_ERROR_* parameter mirror
  # must match the C `tgm_error` enum in the in-tree tensogram.h (AGENTS.md).
  # Skipped when the in-tree header is not reachable (standalone checkout) or
  # bash is unavailable.
  set(_tgm_header ${CMAKE_CURRENT_SOURCE_DIR}/../rust/tensogram-ffi/tensogram.h)
  find_program(BASH_PROGRAM bash)
  if(EXISTS ${_tgm_header} AND BASH_PROGRAM)
    add_test(NAME error_enum_consistency
      COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_error_enum.sh
              ${CMAKE_CURRENT_SOURCE_DIR}/src/tensogram.F90 ${_tgm_header})
    # Same single-source-of-truth guard for the TGM_VALUE_TYPE_* mirror vs the
    # C `tgm_value_type` enum (the metadata value cursor).
    add_test(NAME value_type_enum_consistency
      COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_value_type_enum.sh
              ${CMAKE_CURRENT_SOURCE_DIR}/src/tensogram.F90 ${_tgm_header})
    # The C `tgm_frame_type` enum carries the wire format's frame-type field,
    # so its source of truth is the Rust core `FrameType` rather than a
    # binding-side mirror; guard the generated header directly against it.
    set(_tgm_wire ${CMAKE_CURRENT_SOURCE_DIR}/../rust/tensogram/src/wire.rs)
    if(EXISTS ${_tgm_wire})
      add_test(NAME frame_type_enum_consistency
        COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_frame_type_enum.sh
                ${_tgm_wire} ${_tgm_header})
    endif()
    # The C `tgm_dtype` enum must cover exactly the core `Dtype` variants.
    # tensogram.h is a checked-in generated artefact the bindings mirror by
    # hand, so a stale or hand-edited copy is what this catches; the Rust
    # exhaustive-match unit tests already guard the crate-internal mapping.
    set(_tgm_dtype ${CMAKE_CURRENT_SOURCE_DIR}/../rust/tensogram/src/dtype.rs)
    if(EXISTS ${_tgm_dtype})
      add_test(NAME dtype_enum_consistency
        COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_dtype_enum.sh
                ${_tgm_dtype} ${_tgm_header})
    endif()
    # Same single-source-of-truth guard, one test per VALUED C enum the
    # binding mirrors by hand (the frame walker's frame types, the typed
    # dtype / byte-order codes, and the two encode-option policies). check_enum_mirror.sh is check_error_enum.sh generalised over
    # the enum prefix — the extraction is identical, only the name differs.
    foreach(_enum TGM_FRAME_TYPE TGM_DTYPE TGM_BYTE_ORDER
                  TGM_AGGREGATE_HASH_POLICY TGM_COMPRESSION_BACKEND)
      string(TOLOWER ${_enum} _enum_lc)
      string(REGEX REPLACE "^tgm_" "" _enum_lc ${_enum_lc})
      add_test(NAME ${_enum_lc}_mirror_consistency
        COMMAND ${BASH_PROGRAM} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_enum_mirror.sh
                ${CMAKE_CURRENT_SOURCE_DIR}/src/tensogram.F90 ${_tgm_header} ${_enum})
    endforeach()
  endif()
endif()
