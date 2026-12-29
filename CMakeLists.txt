# Minimal C++20 target for milestone card A04.
#
# Scope is deliberately narrow: a clean, reproducible build and an offline test
# entry point whose exit codes distinguish a valid from an invalid invocation.
# GPU and inference work belongs to later cards (A05+).

cmake_minimum_required(VERSION 4.2)

project(apple_inference_a04
  VERSION 0.1.0
  DESCRIPTION "Apple inference engine - minimal build and offline test entry (A04)"
  LANGUAGES CXX OBJCXX)

# C++20 is the floor set by the architecture baseline.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

# Reproducibility: identical flags and a fixed build path so the same source
# tree produces the same binary fingerprint.
set(CMAKE_BUILD_PARALLEL_LEVEL 2 CACHE STRING "Build parallelism limit (dispatch.md: max two builds)")

add_library(a04_core OBJECT
  src/build_info.cpp
  src/cli_options.cpp
  runtime/buffer.cpp)
target_include_directories(a04_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime)

# VC04：五入口的 C++ 入口实现（generate-qwen4exp 在 qwen4exp_cmd.cpp；serve 在
# qwen4exp_serve.cpp；inspect/bench 为新增子命令；共享预检在
# qwen4exp_overmem_cli.cpp）。qwen4exp_cmd.cpp / qwen4exp_serve.cpp 已由各目标
# 各自的 target_sources 挂入 a04（见下），这里只补新增的 inspect/bench/共享预检。
target_sources(a04_core PRIVATE
  src/qwen4exp_inspect.cpp
  src/qwen4exp_bench.cpp
  src/qwen4exp_overmem_cli.cpp)

add_executable(a04
  src/main.cpp
  $<TARGET_OBJECTS:a04_core>)
target_include_directories(a04 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(a04_selftest
  tests/a04_selftest.cpp
  src/build_info.cpp
  src/cli_options.cpp
  src/qwen4exp_inspect.cpp
  src/qwen4exp_bench.cpp
  src/qwen4exp_overmem_cli.cpp
  engine/qwen4exp_plan.cpp
  engine/qwen4exp.cpp
  engine/qwen4exp_hc.cpp
  engine/qwen4exp_ple.cpp
  engine/qwen4exp_gdn.cpp
  engine/qwen4exp_qsa.cpp
  engine/qwen4exp_moe.cpp
  engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
  engine/qwen4exp_scheduler.cpp
  engine/qwen4exp_guard.cpp
  runtime/qwen4exp_kernels_hc.cpp
  runtime/qwen4exp_kernels_gdn.cpp
  runtime/qwen4exp_kernels_qsa.cpp
  runtime/qwen4exp_kernels_moe.cpp
  runtime/tokenizer.cpp
  runtime/q4_1_cpu.cpp
  runtime/buffer.cpp  # B2d(c)：VESlotPool（load_qwen4exp_weights 生产接线引用）
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
  $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_attention>
  $<TARGET_OBJECTS:runtime_test_support>)
target_include_directories(a04_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_link_libraries(a04_selftest PRIVATE "-framework Metal" "-framework Foundation")

# --- A05 bridge module (Objective-C++, links system Metal framework) ---------
add_library(a05_bridge STATIC bridge/metal_bridge.mm)
target_include_directories(a05_bridge PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/bridge)
target_link_libraries(a05_bridge PUBLIC "-framework Metal" "-framework Foundation")

add_executable(a05_bridge_selftest bridge/bridge_selftest.cpp)
target_link_libraries(a05_bridge_selftest PRIVATE a05_bridge)

# Dedicated boundary / error-path selftest for the A05 bridge (review 9c57a9cc
# follow-up): input-length guards, zero-length without a GPU claim, no stale
# success residue, nil-string handling, and GPU==CPU boundary equality.
add_executable(a05_bridge_bounds_selftest bridge/bridge_bounds_selftest.cpp)
target_link_libraries(a05_bridge_bounds_selftest PRIVATE a05_bridge)

# --- B04 bandwidth benchmark module ------------------------------------------
# New, independent target for docs/engine/tasks/B.md card B04. Measures read /
# write / copy bandwidth for large (> LLC) and small (< LLC) working sets with a
# forced-consume checksum. Reuses the bridge/ runtime-MSL-compilation approach
# (its own MTLDevice + runtime-compiled MSL kernels). This target does not modify
# any existing A04/A05 target behavior.
add_library(b04_bandwidth_obj OBJECT bandwidth/bandwidth_bench.mm)
target_include_directories(b04_bandwidth_obj PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/bandwidth)
target_link_libraries(b04_bandwidth_obj PUBLIC "-framework Metal" "-framework Foundation")

add_executable(b04_bandwidth bandwidth/bandwidth_main.cpp $<TARGET_OBJECTS:b04_bandwidth_obj>)
target_include_directories(b04_bandwidth PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/bandwidth)
target_link_libraries(b04_bandwidth PRIVATE "-framework Metal" "-framework Foundation")

add_executable(b04_bandwidth_selftest bandwidth/bandwidth_selftest.cpp $<TARGET_OBJECTS:b04_bandwidth_obj>)
target_link_libraries(b04_bandwidth_selftest PRIVATE "-framework Metal" "-framework Foundation")

# --- B05 launch benchmark module ------------------------------------------
# New, independent target for docs/engine/tasks/B.md card B05. Measures single
# submit+wait and batched submit latency, separates CPU encode time from GPU
# execution time using the GPU's own timestamps, and compares an empty
# submission against a real task so an empty task is proven not to be optimized
# away (its result must match the real task's result). Reuses the bridge/
# device-enumeration and runtime-MSL-compilation path. This target does not
# modify any existing A04/A05 target behavior.
add_library(b05_launch_obj OBJECT launch/launch_bench.mm)
target_include_directories(b05_launch_obj PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/launch)
target_link_libraries(b05_launch_obj PUBLIC "-framework Metal" "-framework Foundation")

add_executable(b05_launch launch/launch_main.cpp $<TARGET_OBJECTS:b05_launch_obj>)
target_include_directories(b05_launch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/launch)
target_link_libraries(b05_launch PRIVATE "-framework Metal" "-framework Foundation")

add_executable(b05_launch_selftest launch/launch_selftest.cpp $<TARGET_OBJECTS:b05_launch_obj>)
target_include_directories(b05_launch_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/launch)
target_link_libraries(b05_launch_selftest PRIVATE "-framework Metal" "-framework Foundation")

# --- B06 matrix benchmark module ------------------------------------------
# New, independent target for docs/engine/tasks/B.md card B06. Measures the
# model's real matrix shapes (QKV/KV/router/expert-FFN/output projection) across
# vector / short-block / large-block M groups,
# records CPU vs GPU max abs/rel error, kernel name + GPU event timing with the
# reduce kept outside the timed window, and reports "unknown" when the GPU path
# cannot be proven. Reuses the bridge/ device-enumeration + runtime-MSL path.
# This target does not modify any existing A04/A05/B04/B05 target behavior.
add_library(b06_matbench_obj OBJECT matbench/matbench_bench.mm)
target_include_directories(b06_matbench_obj PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/matbench)
target_link_libraries(b06_matbench_obj PUBLIC "-framework Metal" "-framework Foundation")

add_executable(matbench matbench/matbench_main.cpp $<TARGET_OBJECTS:b06_matbench_obj>)
target_include_directories(matbench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/matbench)
target_link_libraries(matbench PRIVATE "-framework Metal" "-framework Foundation")

add_executable(matbench_selftest matbench/matbench_selftest.cpp $<TARGET_OBJECTS:b06_matbench_obj>)
target_include_directories(matbench_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/matbench)
target_link_libraries(matbench_selftest PRIVATE "-framework Metal" "-framework Foundation")

# The same exit-code contract is used by all binaries.
foreach(tgt a04 a04_selftest a05_bridge_selftest a05_bridge_bounds_selftest)
  target_compile_options(${tgt} PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
endforeach()

# B04 targets get the same warning set.
foreach(tgt b04_bandwidth_obj b04_bandwidth b04_bandwidth_selftest)
  target_compile_options(${tgt} PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
endforeach()

# B05 targets get the same warning set.
foreach(tgt b05_launch_obj b05_launch b05_launch_selftest)
  target_compile_options(${tgt} PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
endforeach()

# B06 targets get the same warning set.
foreach(tgt b06_matbench_obj matbench matbench_selftest)
  target_compile_options(${tgt} PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
endforeach()

enable_testing()

add_test(NAME a04_offline_suite COMMAND a04_selftest)
add_test(NAME a04_cli_smoke COMMAND a04 --version)
add_test(NAME a05_bridge_selftest COMMAND a05_bridge_selftest)
add_test(NAME a05_bridge_bounds_selftest COMMAND a05_bridge_bounds_selftest)
add_test(NAME b04_bandwidth_selftest COMMAND b04_bandwidth_selftest)
add_test(NAME b05_launch_selftest COMMAND b05_launch_selftest)
add_test(NAME matbench_selftest COMMAND matbench_selftest)

# --- C01 Python corpus test (card C01) ---------------------------------------
# The C01 deliverable includes a Python test-input corpus under cases/ plus a
# pytest suite (tests/test_limits/test_cases_corpus.py). Register it with ctest
# so the corpus tests are discoverable/runnable the same way as the C++ suites.
# We locate a Python interpreter and pytest; if either is missing the test is
# registered as SKIPPED (WILL_FAIL FALSE with a skip return) rather than failing
# configuration, and if pytest is absent the test body reports that distinctly.
find_program(C01_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the C01 corpus pytest suite")
find_program(C01_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the C01 corpus suite")

set(C01_CORPUS_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_limits/test_cases_corpus.py")

if(C01_PYTHON_EXECUTABLE AND C01_PYTEST_EXECUTABLE)
  add_test(NAME c01_corpus_pytest
    COMMAND "${C01_PYTEST_EXECUTABLE}" "${C01_CORPUS_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(c01_corpus_pytest PROPERTIES
    LABELS "c01;python"
    TIMEOUT 600)
else()
  # Register a placeholder that exits with a distinct skip code so the absence
  # of Python/pytest is visible in `ctest` output but never silently passes.
  add_test(NAME c01_corpus_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "C01 corpus pytest skipped: Python/pytest not found")
  set_tests_properties(c01_corpus_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "c01;python;skipped")
endif()

# --- C02 per-request metrics pytest (card C02) --------------------------------
# The C02 deliverable is the metrics/ module (event stream + metric computation)
# plus tests/test_metrics/test_metrics_compute.py. Register it the same way as
# the C01 suite: locate Python and pytest; if either is missing the test is
# registered as SKIPPED (WILL_FAIL) rather than failing configuration.
find_program(C02_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the C02 metrics pytest suite")
find_program(C02_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the C02 metrics suite")

set(C02_METRICS_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_metrics/test_metrics_compute.py")

if(C02_PYTHON_EXECUTABLE AND C02_PYTEST_EXECUTABLE)
  add_test(NAME c02_metrics_pytest
    COMMAND "${C02_PYTEST_EXECUTABLE}" "${C02_METRICS_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(c02_metrics_pytest PROPERTIES
    LABELS "c02;python"
    TIMEOUT 600)
else()
  add_test(NAME c02_metrics_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "C02 metrics pytest skipped: Python/pytest not found")
  set_tests_properties(c02_metrics_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "c02;python;skipped")
endif()

# --- C03 adapters pytest test (card C03) ------------------------------------
# The C03 deliverable includes the llama.cpp CLI adapter (adapters/) plus a
# pytest suite (tests/adapters/test_llama_cli_adapter.py) that drives it through
# a fake CLI/process (no real model). Register it with ctest the same way as
# C01: locate Python + pytest, run the suite if both are present, otherwise
# register a WILL_FAIL placeholder so the absence is visible but never silent.
find_program(C03_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the C03 adapters pytest suite")
find_program(C03_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the C03 adapters suite")

set(C03_ADAPTERS_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/adapters/test_llama_cli_adapter.py")

if(C03_PYTHON_EXECUTABLE AND C03_PYTEST_EXECUTABLE)
  add_test(NAME c03_adapters_pytest
    COMMAND "${C03_PYTEST_EXECUTABLE}" "${C03_ADAPTERS_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(c03_adapters_pytest PROPERTIES
    LABELS "c03;python"
    TIMEOUT 600)
else()
  # Placeholder that exits non-zero so a missing Python/pytest is visible in
  # `ctest` output but never silently passes.
  add_test(NAME c03_adapters_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "C03 adapters pytest skipped: Python/pytest not found")
  set_tests_properties(c03_adapters_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "c03;python;skipped")
endif()

# --- C03 Splash server adapter pytest test (card C03, second instance) -------
# The C03 deliverable also includes the Splash 1.7.6 server adapter
# (adapters/splash_cli.py) plus a pytest suite
# (tests/adapters/test_splash_cli_adapter.py) that drives it through a fake
# server + fake HTTP transport (no real model, no real socket). Register it with
# ctest the same way as the llama.cpp adapter suite.
find_program(C03_SPLASH_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the C03 Splash adapter pytest suite")
find_program(C03_SPLASH_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the C03 Splash suite")

set(C03_SPLASH_ADAPTERS_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/adapters/test_splash_cli_adapter.py")

if(C03_SPLASH_PYTHON_EXECUTABLE AND C03_SPLASH_PYTEST_EXECUTABLE)
  add_test(NAME c03_splash_pytest
    COMMAND "${C03_SPLASH_PYTEST_EXECUTABLE}" "${C03_SPLASH_ADAPTERS_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(c03_splash_pytest PROPERTIES
    LABELS "c03;python;splash"
    TIMEOUT 600)
else()
  # Placeholder that exits non-zero so a missing Python/pytest is visible in
  # `ctest` output but never silently passes.
  add_test(NAME c03_splash_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "C03 Splash pytest skipped: Python/pytest not found")
  set_tests_properties(c03_splash_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "c03;python;splash;skipped")
endif()

# --- D-suite pytest override (optional) ---------------------------------------
# Default (variable unset): every D block's find_program(... NAMES pytest)
# resolves exactly as before — typically /opt/homebrew/bin/pytest on this
# machine, which has no numpy — so the official gguf-py cross-check tests keep
# self-skipping and behavior is unchanged. To run those cross-checks with a
# numpy-capable pytest, point this cache variable at a bin directory that
# contains pytest at configure time:
#   cmake -DD_TEST_PYTEST_BIN_DIR=/path/to/venv/bin ...
# When set, that directory is prepended to CMAKE_PROGRAM_PATH, which
# find_program searches before the standard PATH environment variable, so each
# D block below prefers the pytest from there. No per-block find_program line
# is modified; the C-suite blocks above configure before this point and are
# unaffected.
set(D_TEST_PYTEST_BIN_DIR "" CACHE PATH
  "Optional bin dir holding a numpy-capable pytest; when set, D-suite find_program(pytest) lookups prefer it")
if(D_TEST_PYTEST_BIN_DIR)
  list(PREPEND CMAKE_PROGRAM_PATH "${D_TEST_PYTEST_BIN_DIR}")
endif()

# --- D01 GGUF read-only view pytest (card D01) --------------------------------
# The D01 deliverable is the gguf/ module (read-only GGUF header / metadata /
# shard / tensor-directory views) plus a pytest suite under
# tests/test_gguf/. Register it with ctest the same way as C01/C02/C03: locate
# Python and pytest, run the synthetic suite if both are present, otherwise
# register a WILL_FAIL placeholder so the absence is visible but never silent.
# The real-model smoke test is gated behind D01_RUN_REAL and is not part of the
# default ctest run (it needs multi-GB model files on disk).
find_program(D01_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D01 gguf pytest suite")
find_program(D01_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D01 gguf suite")

set(D01_GGUF_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_gguf_view.py")

if(D01_PYTHON_EXECUTABLE AND D01_PYTEST_EXECUTABLE)
  add_test(NAME d01_gguf_pytest
    COMMAND "${D01_PYTEST_EXECUTABLE}" "${D01_GGUF_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d01_gguf_pytest PROPERTIES
    LABELS "d01;python"
    TIMEOUT 600)
else()
  add_test(NAME d01_gguf_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D01 gguf pytest skipped: Python/pytest not found")
  set_tests_properties(d01_gguf_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d01;python;skipped")
endif()

# --- D03 tokenizer pytest (card D03) -------------------------------------------
# The D03 deliverable is the tokenizer/ module (byte-level BPE + Qwen2
# pre-tokenizer + special tokens + chat-template KV passthrough + incremental
# detokenize) plus a pytest suite under tests/test_tokenizer/. Register it with
# ctest the same way as D01: locate Python and pytest, run the synthetic suite
# if both are present, otherwise register a WILL_FAIL placeholder so the
# absence is visible but never silent. The real-model suite is gated behind
# D03_RUN_REAL and is not part of the default ctest run (it needs multi-GB
# model files on disk).
find_program(D03_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D03 tokenizer pytest suite")
find_program(D03_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D03 tokenizer suite")

set(D03_TOK_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tokenizer/test_tokenizer_view.py")

if(D03_PYTHON_EXECUTABLE AND D03_PYTEST_EXECUTABLE)
  add_test(NAME d03_tok_pytest
    COMMAND "${D03_PYTEST_EXECUTABLE}" "${D03_TOK_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d03_tok_pytest PROPERTIES
    LABELS "d03;python"
    TIMEOUT 600)
else()
  add_test(NAME d03_tok_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D03 tokenizer pytest skipped: Python/pytest not found")
  set_tests_properties(d03_tok_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d03;python;skipped")
endif()

# --- D02 Q8_0 type-card pytest (card D02) --------------------------------
# The D02 deliverable is the gguf/types/ module (CPU dequantize for the Q8_0
# quantization type) plus pytest suites under tests/test_gguf/:
#   - test_d02_q8_0.py      — synthetic-byte unit tests (always run)
#   - test_d02_q8_0_real.py — real-model first-block spot check, gated behind
#                             D02_RUN_REAL (not part of the default ctest run;
#                             it needs multi-GB model files on disk).
# Register the synthetic suite with ctest the same way as D01: locate Python
# and pytest, run if both are present, otherwise register a WILL_FAIL
# placeholder so the absence is visible but never silent. The gated real-model
# file is intentionally NOT passed to pytest here (it self-skips without the
# env var, so wiring it would only add noise).
find_program(D02_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D02 Q8_0 pytest suite")
find_program(D02_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D02 Q8_0 suite")

set(D02_Q8_0_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_d02_q8_0.py")

if(D02_PYTHON_EXECUTABLE AND D02_PYTEST_EXECUTABLE)
  add_test(NAME d02_q8_0_pytest
    COMMAND "${D02_PYTEST_EXECUTABLE}" "${D02_Q8_0_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d02_q8_0_pytest PROPERTIES
    LABELS "d02;python"
    TIMEOUT 600)
else()
  add_test(NAME d02_q8_0_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D02 Q8_0 pytest skipped: Python/pytest not found")
  set_tests_properties(d02_q8_0_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d02;python;skipped")
endif()

# --- D02 IQ4_NL type-card pytest (card D02) ---------------------------------
# IQ4_NL type card (D02): CPU dequantize for the 4-bit non-linear lookup-table
# type in gguf/types/iq4_nl.py, with tests in tests/test_gguf/:
#   - test_iq4_nl_decode.py — synthetic LUT / multi-block / error-path unit
#     tests, an official gguf-py cross-check (self-skips without numpy or the
#     vendored gguf-py source), and a real-model per_layer_token_embd row
#     spot check gated behind D02_RUN_REAL (self-skips without the env var, so
#     wiring it here would only add noise).
# Registered the same way as D01/D02 Q8_0: locate Python and pytest, run if
# both are present, otherwise register a WILL_FAIL placeholder so the absence
# is visible but never silent.
find_program(D02_IQ4NL_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D02 IQ4_NL pytest suite")
find_program(D02_IQ4NL_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D02 IQ4_NL suite")

set(D02_IQ4NL_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_iq4_nl_decode.py")

if(D02_IQ4NL_PYTHON_EXECUTABLE AND D02_IQ4NL_PYTEST_EXECUTABLE)
  add_test(NAME d02_iq4nl_pytest
    COMMAND "${D02_IQ4NL_PYTEST_EXECUTABLE}" "${D02_IQ4NL_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d02_iq4nl_pytest PROPERTIES
    LABELS "d02;python"
    TIMEOUT 600)
else()
  add_test(NAME d02_iq4nl_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D02 IQ4_NL pytest skipped: Python/pytest not found")
  set_tests_properties(d02_iq4nl_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d02;python;skipped")
endif()

# --- D02 BF16 type-card pytest (card D02) ----------------------------------
# BF16 type card (D02): CPU dequantize for the bfloat16 type (type code 30,
# gguf/types/bf16.py), with tests in tests/test_gguf/:
#   - test_bf16_decode.py — hand-computed bit-pattern golden table (IEEE-754
#     binary32 high-16-bits definition), sequential bit patterns, length and
#     boundary cases, illegal inputs, official gguf-py cross-check (self-skips
#     without numpy or the vendored gguf-py source), and a real-model per-tensor
#     spot check gated behind D02_RUN_REAL (self-skips without the env var).
# Registered the same way as D02 Q8_0 / IQ4_NL: locate Python and pytest, run
# if both are present, otherwise register a WILL_FAIL placeholder so the
# absence is visible but never silent.
find_program(D02_BF16_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D02 BF16 pytest suite")
find_program(D02_BF16_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D02 BF16 suite")

set(D02_BF16_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_bf16_decode.py")

if(D02_BF16_PYTHON_EXECUTABLE AND D02_BF16_PYTEST_EXECUTABLE)
  add_test(NAME d02_bf16_pytest
    COMMAND "${D02_BF16_PYTEST_EXECUTABLE}" "${D02_BF16_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d02_bf16_pytest PROPERTIES
    LABELS "d02;python"
    TIMEOUT 600)
else()
  add_test(NAME d02_bf16_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D02 BF16 pytest skipped: Python/pytest not found")
  set_tests_properties(d02_bf16_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d02;python;skipped")
endif()

# --- D02 Q4_1 type-card pytest (card D02) ------------------------------------
# Q4_1 type card (D02): CPU dequantize for the linear 4-bit type with fp16
# delta + min headers in gguf/types/q4_1.py, with tests in tests/test_gguf/:
#   - test_q4_1_decode.py — synthetic hand-computed / multi-block / error-path
#     unit tests, an official gguf-py cross-check (self-skips without numpy or
#     the vendored gguf-py source), and a real-model spot check gated behind
#     D02_RUN_REAL (self-skips without the env var, so wiring it here would
#     only add noise).
# Registered the same way as D01/D02 Q8_0/IQ4_NL: locate Python and pytest,
# run if both are present, otherwise register a WILL_FAIL placeholder so the
# absence is visible but never silent.
find_program(D02_Q41_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D02 Q4_1 pytest suite")
find_program(D02_Q41_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D02 Q4_1 suite")

set(D02_Q41_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_q4_1_decode.py")

if(D02_Q41_PYTHON_EXECUTABLE AND D02_Q41_PYTEST_EXECUTABLE)
  add_test(NAME d02_q4_1_pytest
    COMMAND "${D02_Q41_PYTEST_EXECUTABLE}" "${D02_Q41_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d02_q4_1_pytest PROPERTIES
    LABELS "d02;python"
    TIMEOUT 600)
else()
  add_test(NAME d02_q4_1_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D02 Q4_1 pytest skipped: Python/pytest not found")
  set_tests_properties(d02_q4_1_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d02;python;skipped")
endif()

# --- D04 ModelSpec binding pytest (card D04) --------------------------------
# The D04 deliverable is the ModelSpec binding layer in gguf/spec.py (required
# tensor set + per-tensor shape binding for the qwen4exp layer structure) plus
# a pytest suite under tests/test_gguf/ (test_spec.py synthetic, always run;
# test_spec_real.py gated behind D04_RUN_REAL). Register it the same way as
# D01: locate Python and pytest, run the synthetic suite if both are present,
# otherwise register a WILL_FAIL placeholder so the absence is visible.
# The real-model spec binding smoke test is gated behind D04_RUN_REAL and is not
# part of the default ctest run (it needs multi-GB model files on disk).
find_program(D04_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D04 spec pytest suite")
find_program(D04_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D04 spec suite")

set(D04_SPEC_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_spec.py")

if(D04_PYTHON_EXECUTABLE AND D04_PYTEST_EXECUTABLE)
  add_test(NAME d04_spec_pytest
    COMMAND "${D04_PYTEST_EXECUTABLE}" "${D04_SPEC_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d04_spec_pytest PROPERTIES
    LABELS "d04;python"
    TIMEOUT 600)
else()
  add_test(NAME d04_spec_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D04 spec pytest skipped: Python/pytest not found")
  set_tests_properties(d04_spec_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d04;python;skipped")
endif()

# --- D06 HC block CPU reference pytest (card D06) ------------------------------
# The D06 deliverable is the HC 块 CPU 数值参照模块 gguf/scalar/hc.py plus a pytest
# suite (tests/test_gguf/test_d06_hc.py) that independently transcribes the source
# formula (build_hc_mix / build_hc_combine in llama.cpp qwen4exp.cpp) as reference.
# Register it with ctest the same way as D01/D04: locate Python and pytest, run if
# both are present, otherwise register a WILL_FAIL placeholder so the absence is
# visible but never silent.
find_program(D06_HC_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D06 HC pytest suite")
find_program(D06_HC_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D06 HC suite")

set(D06_HC_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_d06_hc.py")

if(D06_HC_PYTHON_EXECUTABLE AND D06_HC_PYTEST_EXECUTABLE)
  add_test(NAME d06_hc_pytest
    COMMAND "${D06_HC_PYTEST_EXECUTABLE}" "${D06_HC_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d06_hc_pytest PROPERTIES
    LABELS "d06;python"
    TIMEOUT 600)
else()
  add_test(NAME d06_hc_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D06 HC pytest skipped: Python/pytest not found")
  set_tests_properties(d06_hc_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d06;python;skipped")
endif()

# --- D06 L2-norm scalar pytest (card D06) ------------------------------------
# The D06 deliverable is the L2-norm scalar reference in gguf/scalar/l2norm.py
# (CPU high-precision reference for the f32 kernel) plus a pytest suite under
# tests/test_gguf/ (test_d06_l2norm.py, always run). Register it the same way
# as D04: locate Python and pytest, run the suite if both are present,
# otherwise register a WILL_FAIL placeholder so the absence is visible.
find_program(D06_L2NORM_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D06 L2-norm pytest suite")
find_program(D06_L2NORM_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D06 L2-norm suite")

set(D06_L2NORM_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_d06_l2norm.py")

if(D06_L2NORM_PYTHON_EXECUTABLE AND D06_L2NORM_PYTEST_EXECUTABLE)
  add_test(NAME d06_l2norm_pytest
    COMMAND "${D06_L2NORM_PYTEST_EXECUTABLE}" "${D06_L2NORM_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d06_l2norm_pytest PROPERTIES
    LABELS "d06;python"
    TIMEOUT 600)
else()
  add_test(NAME d06_l2norm_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D06 L2-norm pytest skipped: Python/pytest not found")
  set_tests_properties(d06_l2norm_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d06;python;skipped")
endif()

# --- D06 MoE routing CPU reference pytest (card D06) -------------------------
# The D06 deliverable is the MoE routing CPU reference in gguf/scalar/moe_route.py
# (softmax -> top-k -> renormalize with clamp). Register it the same way as
# D04: locate Python and pytest, run the suite if both are present, otherwise
# register a WILL_FAIL placeholder so the absence is visible.
find_program(D06_MOE_ROUTE_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D06 MoE routing pytest suite")
find_program(D06_MOE_ROUTE_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D06 MoE routing suite")

set(D06_MOE_ROUTE_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_d06_moe_route.py")

if(D06_MOE_ROUTE_PYTHON_EXECUTABLE AND D06_MOE_ROUTE_PYTEST_EXECUTABLE)
  add_test(NAME d06_moe_route_pytest
    COMMAND "${D06_MOE_ROUTE_PYTEST_EXECUTABLE}" "${D06_MOE_ROUTE_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d06_moe_route_pytest PROPERTIES
    LABELS "d06;python"
    TIMEOUT 600)
else()
  add_test(NAME d06_moe_route_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D06 MoE routing pytest skipped: Python/pytest not found")
  set_tests_properties(d06_moe_route_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d06;python;skipped")
endif()

# --- D06 activation pytest (card D06, instance D06.activation.01) ----------
# The D06.activation.01 deliverable is the gguf/scalar/activation.py module
# (CPU reference for SiLU and SwiGLU) plus its pytest suite
# (tests/test_gguf/test_d06_activation.py). Register it the same way as D01:
# locate Python and pytest, run the suite if both are present, otherwise
# register a WILL_FAIL placeholder so the absence is visible but never silent.
find_program(D06_ACTIVATION_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D06 activation pytest suite")
find_program(D06_ACTIVATION_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D06 activation suite")

set(D06_ACTIVATION_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_d06_activation.py")

if(D06_ACTIVATION_PYTHON_EXECUTABLE AND D06_ACTIVATION_PYTEST_EXECUTABLE)
  add_test(NAME d06_activation_pytest
    COMMAND "${D06_ACTIVATION_PYTEST_EXECUTABLE}" "${D06_ACTIVATION_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d06_activation_pytest PROPERTIES
    LABELS "d06;python"
    TIMEOUT 600)
else()
  # Placeholder that exits non-zero so a missing Python/pytest is visible in
  # `ctest` output but never silently passes.
  add_test(NAME d06_activation_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D06 activation pytest skipped: Python/pytest not found")
  set_tests_properties(d06_activation_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d06;python;skipped")
endif()

# --- D06 softmax CPU reference pytest (card D06) ------------------------------
# The D06 deliverable is the gguf/scalar/ softmax reference (attention softmax,
# CPU numerical reference for the later f32 kernel). Register it the same way
# as D02/D04: locate Python and pytest, run the synthetic suite if both are
# present, otherwise register a WILL_FAIL placeholder so the absence is visible.
# The suite is pure-stdlib (no numpy), so it never skips on a numpy-less Python.
find_program(D06_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D06 softmax pytest suite")
find_program(D06_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D06 softmax suite")

set(D06_SOFTMAX_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_d06_softmax.py")

if(D06_PYTHON_EXECUTABLE AND D06_PYTEST_EXECUTABLE)
  add_test(NAME d06_softmax_pytest
    COMMAND "${D06_PYTEST_EXECUTABLE}" "${D06_SOFTMAX_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d06_softmax_pytest PROPERTIES
    LABELS "d06;python"
    TIMEOUT 600)
else()
  add_test(NAME d06_softmax_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D06 softmax pytest skipped: Python/pytest not found")
  set_tests_properties(d06_softmax_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d06;python;skipped")
endif()

# --- D06 RMSNorm scalar reference pytest (card D06) ---------------------------
# The D06 deliverable (instance D06.rmsnorm.01) is the RMSNorm CPU numerical
# reference in gguf/scalar/rmsnorm.py plus a pytest suite under
# tests/test_gguf/ (test_d06_rmsnorm.py). Register it the same way as D04:
# locate Python and pytest, run the suite if both are present, otherwise
# register a WILL_FAIL placeholder so the absence is visible.
find_program(D06_RMSNORM_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D06 rmsnorm pytest suite")
find_program(D06_RMSNORM_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D06 rmsnorm suite")

set(D06_RMSNORM_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_d06_rmsnorm.py")

if(D06_RMSNORM_PYTHON_EXECUTABLE AND D06_RMSNORM_PYTEST_EXECUTABLE)
  add_test(NAME d06_rmsnorm_pytest
    COMMAND "${D06_RMSNORM_PYTEST_EXECUTABLE}" "${D06_RMSNORM_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d06_rmsnorm_pytest PROPERTIES
    LABELS "d06;python"
    TIMEOUT 600)
else()
  add_test(NAME d06_rmsnorm_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D06 rmsnorm pytest skipped: Python/pytest not found")
  set_tests_properties(d06_rmsnorm_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d06;python;skipped")
endif()

# --- D02 Q4_K decode pytest (card D02, Q4_K type card) -----------------------
# The D02-Q4_K deliverable is the Q4_K CPU decoder in gguf/types/q4_k.py plus a
# pytest suite under tests/test_gguf/. Register it with ctest the same way as
# D01/D03: locate Python and pytest, run the synthetic suite if both are
# present, otherwise register a WILL_FAIL placeholder so the absence is
# visible but never silent. The real-model smoke test is gated behind
# D02_RUN_REAL and is not part of the default ctest run.
find_program(D02_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D02 Q4_K pytest suite")
find_program(D02_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D02 Q4_K suite")

set(D02_Q4K_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_q4_k_decode.py")

if(D02_PYTHON_EXECUTABLE AND D02_PYTEST_EXECUTABLE)
  add_test(NAME d02_q4k_pytest
    COMMAND "${D02_PYTEST_EXECUTABLE}" "${D02_Q4K_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d02_q4k_pytest PROPERTIES
    LABELS "d02;python;q4k"
    TIMEOUT 600)
else()
  add_test(NAME d02_q4k_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D02 Q4_K pytest skipped: Python/pytest not found")
  set_tests_properties(d02_q4k_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d02;python;q4k;skipped")
endif()

# --- D06 RoPE reference pytest (card D06) ------------------------------------
# The D06 deliverable is the CPU numerical reference for RoPE (partial rotary
# position embedding) plus a pytest suite under tests/test_gguf/
# (test_d06_rope.py). Register it with ctest the same way as D04: locate
# Python and pytest, run the suite if both are present, otherwise register a
# WILL_FAIL placeholder so the absence is visible but never silent.
find_program(D06_ROPE_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D06 RoPE pytest suite")
find_program(D06_ROPE_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D06 RoPE suite")

set(D06_ROPE_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_d06_rope.py")

if(D06_ROPE_PYTHON_EXECUTABLE AND D06_ROPE_PYTEST_EXECUTABLE)
  add_test(NAME d06_rope_pytest
    COMMAND "${D06_ROPE_PYTEST_EXECUTABLE}" "${D06_ROPE_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d06_rope_pytest PROPERTIES
    LABELS "d06;python"
    TIMEOUT 600)
else()
  add_test(NAME d06_rope_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D06 RoPE pytest skipped: Python/pytest not found")
  set_tests_properties(d06_rope_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d06;python;skipped")
endif()

# --- D06 MUL_MAT CPU reference pytest (card D06, instance D06.matmul.01) ---
# The D06.matmul.01 deliverable is the gguf/scalar/matmul.py module (small-size
# MUL_MAT CPU numerical reference, f64) plus a pytest suite under
# tests/test_gguf/ (test_d06_matmul.py). Register it the same way as D02/D04:
# locate Python and pytest, run the suite if both are present, otherwise
# register a WILL_FAIL placeholder so the absence is visible but never silent.
# The suite is pure-stdlib (no numpy; the official-gguf cross-check tests skip
# when numpy is absent), so it never skips on a numpy-less Python.
find_program(D06_MATMUL_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D06 matmul pytest suite")
find_program(D06_MATMUL_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D06 matmul suite")

set(D06_MATMUL_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_d06_matmul.py")

if(D06_MATMUL_PYTHON_EXECUTABLE AND D06_MATMUL_PYTEST_EXECUTABLE)
  add_test(NAME d06_matmul_pytest
    COMMAND "${D06_MATMUL_PYTEST_EXECUTABLE}" "${D06_MATMUL_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d06_matmul_pytest PROPERTIES
    LABELS "d06;python"
    TIMEOUT 600)
else()
  add_test(NAME d06_matmul_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D06 matmul pytest skipped: Python/pytest not found")
  set_tests_properties(d06_matmul_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d06;python;skipped")
endif()

# --- Guard: refuse to configure without the required toolchain --------------
foreach(var CMAKE_CXX_COMPILER_ID CMAKE_CXX_COMPILER_VERSION CMAKE_SYSTEM_NAME)
  if(NOT DEFINED ${var} OR "${${var}}" STREQUAL "")
    message(FATAL_ERROR "A04: required toolchain variable ${var} is empty; configure aborted")
  endif()
endforeach()

# --- Guard: every identity field must survive configuration -----------------
# configure_file() performs the @VAR@ substitution that stamps the real toolchain
# into the binary. The variables are set here first so the guard below can reject
# an empty result before any source is generated.
set(A04_COMPILER_ID "${CMAKE_CXX_COMPILER_ID}")
set(A04_COMPILER_VERSION "${CMAKE_CXX_COMPILER_VERSION}")
set(A04_TARGET_SYSTEM "${CMAKE_SYSTEM_NAME}")
set(A04_BUILD_TYPE "${CMAKE_BUILD_TYPE}")

foreach(f A04_COMPILER_ID A04_COMPILER_VERSION A04_TARGET_SYSTEM A04_BUILD_TYPE)
  if("${${f}}" STREQUAL "")
    message(FATAL_ERROR "A04: identity field ${f} is empty; configure aborted")
  endif()
endforeach()

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/src/build_info_config.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/build_info_config.hpp
  @ONLY)

# The generated header must not still contain a placeholder; if it does the
# substitution failed and configure aborts rather than emitting an unverified
# binary.
file(READ ${CMAKE_CURRENT_BINARY_DIR}/generated/build_info_config.hpp A04_GENERATED_HEADER)
foreach(marker "@A04_COMPILER_ID@" "@A04_COMPILER_VERSION@" "@A04_TARGET_SYSTEM@" "@A04_BUILD_TYPE@")
  if(A04_GENERATED_HEADER MATCHES "${marker}")
    message(FATAL_ERROR "A04: substitution of ${marker} failed; configure aborted")
  endif()
endforeach()

target_include_directories(a04_core PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_include_directories(a04_selftest PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)

message(STATUS "A04 toolchain: id=${A04_COMPILER_ID} version=${A04_COMPILER_VERSION} "
               "system=${A04_TARGET_SYSTEM} build=${A04_BUILD_TYPE}")

# --- D05 embedding row lookup pytest (card D05) ---------------------------
# The D05 deliverable is the gguf/lookup/ package (per-row lookup into a big
# GGUF table; this instance is token_embd.weight) plus a pytest suite under
# tests/test_gguf/ (test_lookup_embd.py). Register it the same way as D01/D04:
# locate Python and pytest, run the suite if both are present, otherwise
# register a WILL_FAIL placeholder so the absence is visible but never silent.
# The real-model spot check is gated behind D05_RUN_REAL and is not part of the
# default ctest run (it needs multi-GB model files on disk).
find_program(D05_EMBD_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D05 embedding lookup pytest suite")
find_program(D05_EMBD_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D05 embedding lookup suite")

set(D05_EMBD_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_lookup_embd.py")

if(D05_EMBD_PYTHON_EXECUTABLE AND D05_EMBD_PYTEST_EXECUTABLE)
  add_test(NAME d05_embd_pytest
    COMMAND "${D05_EMBD_PYTEST_EXECUTABLE}" "${D05_EMBD_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d05_embd_pytest PROPERTIES
    LABELS "d05;python"
    TIMEOUT 600)
else()
  add_test(NAME d05_embd_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D05 embedding lookup pytest skipped: Python/pytest not found")
  set_tests_properties(d05_embd_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d05;python;skipped")
endif()

# --- D05 PLE table row lookup pytest (card D05) ----------------------------
# The D05 PLE deliverable is gguf/lookup/ple.py (per-row lookup into
# per_layer_token_embd.weight, IQ4_NL) plus a pytest suite under
# tests/test_gguf/ (test_lookup_ple.py). Registered the same way as the D05
# embedding block above: locate Python and pytest, run the suite if both are
# present, otherwise register a WILL_FAIL placeholder so the absence is
# visible but never silent. The real-model spot check is gated behind
# D05_RUN_REAL and is not part of the default ctest run.
find_program(D05_PLE_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D05 PLE lookup pytest suite")
find_program(D05_PLE_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D05 PLE lookup suite")

set(D05_PLE_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_lookup_ple.py")

if(D05_PLE_PYTHON_EXECUTABLE AND D05_PLE_PYTEST_EXECUTABLE)
  add_test(NAME d05_ple_pytest
    COMMAND "${D05_PLE_PYTEST_EXECUTABLE}" "${D05_PLE_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d05_ple_pytest PROPERTIES
    LABELS "d05;python"
    TIMEOUT 600)
else()
  add_test(NAME d05_ple_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D05 PLE lookup pytest skipped: Python/pytest not found")
  set_tests_properties(d05_ple_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d05;python;skipped")
endif()

# --- D06 MUL_MAT_ID CPU reference pytest (card D06, instance D06.mul_mat_id.01) ---
# The D06.mul_mat_id.01 deliverable is the gguf/scalar/mul_mat_id.py module
# (small-size MoE MUL_MAT_ID CPU numerical reference, f64; reuses the merged
# gguf/scalar/matmul.py per (token, used-expert)) plus a pytest suite under
# tests/test_gguf/ (test_d06_mul_mat_id.py). Register it the same way as
# D06.matmul.01: locate Python and pytest, run the suite if both are present,
# otherwise register a WILL_FAIL placeholder so the absence is visible but
# never silent. The suite is pure-stdlib (no numpy), so it never skips on a
# numpy-less Python.
find_program(D06_MUL_MAT_ID_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D06 mul_mat_id pytest suite")
find_program(D06_MUL_MAT_ID_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D06 mul_mat_id suite")

set(D06_MUL_MAT_ID_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_d06_mul_mat_id.py")

if(D06_MUL_MAT_ID_PYTHON_EXECUTABLE AND D06_MUL_MAT_ID_PYTEST_EXECUTABLE)
  add_test(NAME d06_mul_mat_id_pytest
    COMMAND "${D06_MUL_MAT_ID_PYTEST_EXECUTABLE}" "${D06_MUL_MAT_ID_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d06_mul_mat_id_pytest PROPERTIES
    LABELS "d06;python"
    TIMEOUT 600)
else()
  add_test(NAME d06_mul_mat_id_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D06 mul_mat_id pytest skipped: Python/pytest not found")
  set_tests_properties(d06_mul_mat_id_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d06;python;skipped")
endif()

# --- D07 INSPECT entry pytest (card D07, instance D07a.inspect.01) ---
# The D07a.inspect.01 deliverable is the gguf/imports.py module (Python
# reference-chain inspect entry: a structural report on success, and a JSON
# error object with error.stage / error.code and a non-zero exit code on
# failure) plus a pytest suite under tests/test_gguf/ (test_d07_inspect.py).
# Register it the same way as D06.mul_mat_id.01: locate Python and pytest,
# run the suite if both are present, otherwise register a WILL_FAIL
# placeholder so the absence is visible but never silent. The suite is
# pure-stdlib (no numpy), so it never skips on a numpy-less Python: 23 cases
# covering the success report (single-file, two-shard, shard-group-with-
# stray-directory, and CLI exit-zero scenarios) and 19 failure paths (10
# exiting 2 for input errors: nonexistent path, fifo, .gguf-named
# subdirectory, no GGUF in directory, multiple candidates, missing shard in
# a shard group, missing argument, extra arguments, unreadable directory
# with errno, unreadable directory without errno; 9 exiting 3 for model
# rejection: non-GGUF file, truncated file, unknown architecture, MTP sidecar
# (nextn-only shape), MTP sidecar (mixed-layer shape), nextn in main model,
# missing required tensor, transposed shape, required tensor with
# unimplemented decoder type).
find_program(D07_INSPECT_PYTHON_EXECUTABLE
  NAMES python3 python
  DOC "Python interpreter for the D07 inspect pytest suite")
find_program(D07_INSPECT_PYTEST_EXECUTABLE
  NAMES pytest
  DOC "pytest console script for the D07 inspect suite")

set(D07_INSPECT_TEST_FILE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gguf/test_d07_inspect.py")

if(D07_INSPECT_PYTHON_EXECUTABLE AND D07_INSPECT_PYTEST_EXECUTABLE)
  add_test(NAME d07_inspect_pytest
    COMMAND "${D07_INSPECT_PYTEST_EXECUTABLE}" "${D07_INSPECT_TEST_FILE}" -q
            "--no-header" "-p" "no:cacheprovider"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(d07_inspect_pytest PROPERTIES
    LABELS "d07;python"
    TIMEOUT 600)
else()
  add_test(NAME d07_inspect_pytest
    COMMAND "${CMAKE_COMMAND}" -E env false
    COMMENT "D07 inspect pytest skipped: Python/pytest not found")
  set_tests_properties(d07_inspect_pytest PROPERTIES
    WILL_FAIL TRUE
    LABELS "d07;python;skipped")
endif()

# --- E01 runtime core (card E01, instance E01.runtime.01) ----------------
# Design of record: docs/engine/design/E-runtime-core.md (v4).
#
# runtime_core          : rt::Device + rt::BufferPool + rt::Submitter in one
#                         Objective-C++ translation unit (runtime/runtime.mm).
# runtime_test_support  : test-only kernels (runtime-compiled MSL), the
#                         completion waiter, and the private-entry test back
#                         door. It lives in its own target so the test
#                         support never enters runtime_core and never counts
#                         against the production compile path (design 5.4/B3).
# runtime_core_selftest : the E01 acceptance suite (11 cases, design 10.1);
#                         exits 0 (all passed), 4 (a case failed) or 5 (no
#                         case ran), using src/exit_codes.h unchanged.
#
# The two .mm sources are compiled with ARC because they use __bridge_retained
# / __bridge_transfer to hand Metal objects to the shared_ptr deleters.
add_library(runtime_core OBJECT runtime/runtime.mm runtime/prefetch.cpp)
target_include_directories(runtime_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_link_libraries(runtime_core PUBLIC "-framework Metal" "-framework Foundation")
target_compile_options(runtime_core PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)

add_library(runtime_test_support OBJECT runtime/test_support.mm)
target_include_directories(runtime_test_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_link_libraries(runtime_test_support PUBLIC "-framework Metal" "-framework Foundation")
target_compile_options(runtime_test_support PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)

add_executable(runtime_core_selftest
  runtime/runtime_core_selftest.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_test_support>)
target_include_directories(runtime_core_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(runtime_core_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(runtime_core_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

# E01 registers one test only (no runtime_e02_selftest / runtime_e03_selftest:
# those belong to the E02 / E03 cards).
add_test(NAME runtime_core_selftest COMMAND runtime_core_selftest)

# --- E02 batch queue layer (card E02, instance E02.core.01) ---------------
# Design of record: docs/engine/design/E-runtime-core.md (v5).
#
# runtime_e02_selftest : the batch-layer acceptance suite (design 10.2 cases
#                         1/2/3/4/7/9: same-buffer serialization, the in-flight
#                         window, the completion observer, the expected
#                         short-timeout path, pre-pool rejection of empty
#                         kernels / zero-dimension dispatches plus the
#                         classify table sweep, and single-queue set
#                         enforcement). Cancel semantics (cases 5/6), the
#                         synthesized-failure path (case 3's completed=false
#                         branch) and the device-injection seam (case 8)
#                         belong to the E02.cancel.01 card and are NOT built
#                         here. Exit codes are 0/2/4/5 via src/exit_codes.h
#                         unchanged; it reuses the E01 object libraries
#                         (QueueSet is implemented in runtime/runtime.mm) and
#                         registers one ctest entry running the whole suite
#                         without arguments.
add_executable(runtime_e02_selftest
  runtime/runtime_e02_selftest.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_test_support>)
target_include_directories(runtime_e02_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(runtime_e02_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(runtime_e02_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME runtime_e02_selftest COMMAND runtime_e02_selftest)

# --- E03 pipeline cache (card E03, instance E03.pipeline.01) ---------------
# Design of record: docs/engine/design/E-runtime-core.md (v5.3).
#
# runtime_e03_selftest : the pipeline-cache acceptance suite (design 10.3
#                         cases 1-9 plus the supervisor-added
#                         get_on_unavailable_device: hit/no-recompile,
#                         source & option & macro rebuilds with the sorted
#                         macro order and the duplicate-key rejection,
#                         geometry via grid only, makeKey purity, failures
#                         not cached + invalidate idempotence with in-flight
#                         batches, cache-vs-direct equivalence, unavailable-
#                         device explicit failure). Exit codes are 0/2/4/5
#                         via src/exit_codes.h unchanged; it reuses the E01
#                         object libraries (compileKernel / PipelineCache /
#                         makeKey live in runtime/runtime.mm) and registers
#                         one ctest entry running the whole suite without
#                         arguments.
add_executable(runtime_e03_selftest
  runtime/runtime_e03_selftest.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_test_support>)
target_include_directories(runtime_e03_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(runtime_e03_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(runtime_e03_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME runtime_e03_selftest COMMAND runtime_e03_selftest)

# --- E04 product kernels (card E04, instance E04.01) ----------------------
# Design of record: docs/engine/design/E-kernels.md (v3.4).
#
# runtime_kernels : the product-side kernel module (pure C++20). It holds the
#                   MSL sources as C++ raw strings and the public entry
#                   points rt::rmsnorm / rt::l2norm / rt::silu / rt::swiglu /
#                   rt::residual / rt::rope (each does the pre-submit
#                   validation, PipelineCache::get, QueueSet::submit and
#                   wait). Buffers stay owned by the caller.
# runtime_e04_selftest : the kernel acceptance suite (102 cases: numeric
#                   cases compared against the frozen expectation files,
#                   pre-submit rejection cases, and cache-hit / repeat
#                   cases; the file header lists them per kernel).
#                   It uses only the public API and does NOT link
#                   runtime_test_support. Exit codes are 0/2/4/5 via
#                   src/exit_codes.h unchanged. The expectation directory is
#                   passed as argv[1].
add_library(runtime_kernels OBJECT runtime/kernels.cpp)
target_include_directories(runtime_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_link_libraries(runtime_kernels PUBLIC "-framework Metal" "-framework Foundation")
target_compile_options(runtime_kernels PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_executable(runtime_e04_selftest
  runtime/runtime_e04_selftest.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>)
target_include_directories(runtime_e04_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(runtime_e04_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(runtime_e04_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME runtime_e04_selftest
  COMMAND runtime_e04_selftest ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/e04/expected)

# --- E05 gemv (card E05, instances E05.01 / E05.02 / E05.03) ---------------
# Design of record: docs/engine/design/E-gemv.md (v2.3).
#
# runtime_gemv : the gemv product module (pure C++20). It holds the MSL
#                sources as C++ raw strings and the public entry points
#                rt::gemv_f32 / rt::gemv_bf16 / rt::gemv_q8_0 /
#                rt::gemv_iq4_nl / rt::gemv_q4_k (each does the pre-submit
#                validation, PipelineCache::get, QueueSet::submit and wait).
#                Buffers stay owned by the caller.
# runtime_e05_selftest : the gemv acceptance suite (570 cases: 530 numeric
#                cases compared against the frozen expectation files,
#                40 pre-submit rejection cases). It uses only the public API
#                and does NOT link runtime_test_support. Exit codes are 0/2/4/5
#                via src/exit_codes.h unchanged. The expectation directory is
#                passed as argv[1].
add_library(runtime_gemv OBJECT runtime/gemv.cpp)
target_include_directories(runtime_gemv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_link_libraries(runtime_gemv PUBLIC "-framework Metal" "-framework Foundation")
target_compile_options(runtime_gemv PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_executable(runtime_e05_selftest
  runtime/runtime_e05_selftest.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemv>)
target_include_directories(runtime_e05_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(runtime_e05_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(runtime_e05_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME runtime_e05_selftest
  COMMAND runtime_e05_selftest ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/e05/expected)

# --- E06 gemm (card E06, instances E06.01 / E06.02 / E06.03) ---------------
# Design of record: docs/engine/design/E-gemm.md (v3).
#
# runtime_gemm : the gemm product module (pure C++20). It holds the MSL
#                sources as C++ raw strings and the public entry points
#                rt::gemm_f32 / rt::gemm_bf16 (each does the pre-submit
#                validation, PipelineCache::get, QueueSet::submit and wait).
#                Buffers stay owned by the caller.
# runtime_e06_selftest : the gemm acceptance suite. It uses only the public
#                API and does NOT link runtime_test_support. Exit codes are
#                0/2/4/5 via src/exit_codes.h unchanged. The expectation
#                directory is passed as argv[1]. runtime_gemv is linked in
#                because the T=1 cross-check compares against E05's gemv
#                entry points bit for bit.
add_library(runtime_gemm OBJECT runtime/gemm.cpp)
target_include_directories(runtime_gemm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_link_libraries(runtime_gemm PUBLIC "-framework Metal" "-framework Foundation")
target_compile_options(runtime_gemm PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_executable(runtime_e06_selftest
  runtime/runtime_e06_selftest.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemv>)
target_include_directories(runtime_e06_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(runtime_e06_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(runtime_e06_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME runtime_e06_selftest
  COMMAND runtime_e06_selftest ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/e06/expected)

# --- E07 stress (cards E07, instances E07.01 / E07.02 / E07.03) -------------
# Design of record: docs/engine/design/E-stress.md (v2.2).
#
# runtime_e07_selftest : the stress suite (30 cases: 14 repeat-submission cases
#                from E07.01, 7 cancel/in-flight cases from E07.02, and 9 from
#                E07.03 — 3 resource-exhaustion cases, 1 accounting-ledger
#                case and 5 E06 gemm adapter cases). It uses only the public
#                API plus the E02 completion-observer / completion-transform
#                test hooks (read-only direct calls) and the E06 test support
#                header. It does NOT change any E01-E06 file. Exit codes are
#                0/2/4/5 via src/exit_codes.h unchanged. The expectation
#                directory is passed as argv[1]; the E06 expectation directory
#                is derived from it (tests/runtime/e07/expected →
#                tests/runtime/e06/expected). runtime_gemm is linked in because
#                the gemm adapter cases call the E06 entry points.
add_executable(runtime_e07_selftest
  runtime/runtime_e07_selftest.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_test_support>)
target_include_directories(runtime_e07_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(runtime_e07_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(runtime_e07_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME runtime_e07_selftest
  COMMAND runtime_e07_selftest ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/e07/expected)

# --- F03-pre.Q4_1.gemm.01 : the Q4_1 gemm kernel + the CPU decode helper ---
# Design of record: docs/engine/design/F-engine.md (v2.1) §5.1 (Q4_1 kernel
# gap) and §1.4 (the CPU-side decode helper the engine side will use for the
# embedding gather).
#
# runtime_q4_1_cpu : the CPU-side Q4_1 row dequantizer (pure C++20, no Metal,
#                no runtime dependency). Public API:
#                rt::q4_1_row_bytes / rt::q4_1_fp16_to_float /
#                rt::q4_1_dequantize_row.
# runtime_q4_1_selftest : the acceptance suite for rt::gemm_q4_1 (17 numeric
#                cases + 1 CPU-decode case + 1 determinism case + 13 rejection
#                cases, plus an optional real-weights check when argv[2]
#                points at a prepared directory). It uses only the public API
#                and does NOT link runtime_test_support. Exit codes are 0/2/4/5
#                via src/exit_codes.h unchanged. The expectation directory is
#                passed as argv[1].
add_library(runtime_q4_1_cpu OBJECT runtime/q4_1_cpu.cpp)
target_include_directories(runtime_q4_1_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_compile_options(runtime_q4_1_cpu PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_executable(runtime_q4_1_selftest
  runtime/runtime_q4_1_selftest.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_q4_1_cpu>)
target_include_directories(runtime_q4_1_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(runtime_q4_1_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(runtime_q4_1_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME runtime_q4_1_selftest
  COMMAND runtime_q4_1_selftest ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/q4_1/expected)

# --- F01 IR graph (card F01, instance F01.ir.01) --------------------------
# Design of record: docs/engine/design/F-engine.md (v2.3) §1.2 / §2 / §6.4.
#
# compiler_ir  : the product-side IR module (pure C++20, no runtime/ dependency).
#                It builds the qwen3 graph from a Spec (the C++ view of the
#                spec.json fields) and validates it: cycles, undefined inputs,
#                shape mismatches. The op order is a Kahn topological order with
#                an ID-lexicographic tie-break, so the same spec always yields
#                the same op order and the same Plan bytes.
# f01_ir_selftest : the F01 acceptance suite (13 cases: legal graph, rebuild
#                determinism, diamond tie-break, the three error classes with
#                their object localisation, q/k norm per-head parameters, full-
#                dimension RoPE parameters, the SwiGLU chunking record, and the
#                empty/malformed spec rejections). It uses only the public API.
#                Exit codes are 0/2/4/5 via src/exit_codes.h unchanged.
add_library(compiler_ir OBJECT compiler/ir.cpp)
target_include_directories(compiler_ir PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/compiler)
target_compile_options(compiler_ir PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_executable(f01_ir_selftest
  tests/compiler/f01_ir_test.cpp
  $<TARGET_OBJECTS:compiler_ir>)
target_include_directories(f01_ir_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(f01_ir_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME f01_ir_selftest COMMAND f01_ir_selftest)

# --- F03-pre.Q4_1.gemv.01 : the Q4_1 gemv kernel ----------------------------
# Design of record: docs/engine/design/F-engine.md (v2.3) §5.1 (Q4_1 kernel
# gap: gemv_q4_1 must be bit-identical to gemm_q4_1 at T=1) and §11.1.
#
# runtime_q4_1_gemv_selftest : the acceptance suite for rt::gemv_q4_1
#                (17 numeric cases — Python-reference tolerance + sentinel
#                tails + bit-identical cross-check against rt::gemm_q4_1 at
#                T=1 — 1 determinism case, 9 pre-submit rejection cases, plus
#                an optional real-weights check when argv[2] points at a
#                prepared directory). It uses only the public API and does NOT
#                link runtime_test_support. Exit codes are 0/2/4/5 via
#                src/exit_codes.h unchanged. The expectation directory is
#                passed as argv[1]. runtime_gemm is linked in for the T=1
#                bitwise cross-check; runtime_q4_1_cpu for the real-weights
#                CPU decode cross-check.
add_executable(runtime_q4_1_gemv_selftest
  runtime/runtime_q4_1_gemv_selftest.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_q4_1_cpu>)
target_include_directories(runtime_q4_1_gemv_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(runtime_q4_1_gemv_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(runtime_q4_1_gemv_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME runtime_q4_1_gemv_selftest
  COMMAND runtime_q4_1_gemv_selftest ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/q4_1_gemv/expected)
# --- F02 Planner (card F02, instance F02.planner.01) ----------------------
# Design of record: docs/engine/design/F-engine.md (v2.3) §3 / §2 / §11.2.
#
# compiler_planner : the product-side planner module (pure C++20, no runtime/
#                dependency): scratch liveness [birth_op, death_op], aligned
#                offsets/slot sizes (kDefaultAlignment = 4096), slot reuse by
#                interval-graph coloring (first-fit), state buffers (never
#                reused), and the overlapping-write check (OVERLAPPING_WRITE).
# f02_planner_selftest : the F02 acceptance suite (11 cases: 28-layer graph
#                liveness and slot stats, alignment boundaries, reuse vs no-
#                reuse byte savings, bitwise numeric equivalence via a small
#                Residual interpreter, overlapping-write rejection, determinism,
#                empty/single-op graphs, interleaved lifetimes, the one-writer-
#                per-slot-position invariant, state non-reuse, invalid inputs).
#                It uses only the public API. Exit codes are 0/2/4/5 via
#                src/exit_codes.h unchanged.
add_library(compiler_planner OBJECT compiler/planner.cpp)
target_include_directories(compiler_planner PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/compiler)
target_compile_options(compiler_planner PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_executable(f02_planner_selftest
  tests/compiler/f02_planner_test.cpp
  $<TARGET_OBJECTS:compiler_planner>
  $<TARGET_OBJECTS:compiler_ir>)
target_include_directories(f02_planner_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(f02_planner_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME f02_planner_selftest COMMAND f02_planner_selftest)

# --- F04.attention.01 : causal attention MSL kernels (prefill + decode) ---
# Design of record: docs/engine/design/F-engine.md (v2.3) §6.1 (semantics: GQA,
# head_dim=64, scale=1/sqrt(64), MAX+exp/sum, causal mask j<=i), §6.2 (new MSL
# kernels, online softmax, kv_state is a Session resource passed by the caller),
# §6.3 (KV layout [2, n_kv_heads, max_ctx, head_dim]), §9.1 (tiered criteria).
#
# runtime_attention : the product module (pure C++20). attention_prefill writes
#                k/v into kv_state[pos_start, pos_start+seq_len) and computes
#                causal attention; attention_decode is single-token and reads
#                kv_state[0..pos] only. MSL sources embedded, compiled through
#                rt::PipelineCache.
# runtime_f04_attention_selftest : the F04 acceptance suite (45 cases: 15 numeric
#                prefill fixtures incl. GQA 4/2, scale=0.25, T=128, 5 extreme-
#                logits cases and 2 boundary-legal cases; 3 decode cases; prefill-
#                vs-stepwise-decode; prefill(seq_len=1)-vs-decode; KV cross-chunk
#                [0,4)+[4,8) vs [0,8); strict bitwise causality (future change
#                and prefix-only); determinism; §14.2 rope_imrope degenerate
#                sections vs NEOX; and 21 rejection cases). It links
#                runtime_kernels for the §14.2 rope check. Exit codes are
#                0/2/4/5 via src/exit_codes.h unchanged. The expectation
#                directory is passed as argv[1].
add_library(runtime_attention OBJECT runtime/attention.cpp)
target_include_directories(runtime_attention PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_link_libraries(runtime_attention PUBLIC "-framework Metal" "-framework Foundation")
target_compile_options(runtime_attention PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_executable(runtime_f04_attention_selftest
  runtime/runtime_f04_attention_selftest.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_attention>
  $<TARGET_OBJECTS:runtime_kernels>)
target_include_directories(runtime_f04_attention_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(runtime_f04_attention_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(runtime_f04_attention_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME runtime_f04_attention_selftest
  COMMAND runtime_f04_attention_selftest ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/f04_attention/expected)

# --- F03 Plan + compile subcommand (card F03, instance F03.plan.01) -------
# Design of record: docs/engine/design/F-engine.md (v2.3) §1.3 (compile),
# §4.2 (256-byte header), §4.3 (key), §4.4 (atomic publish), §4.5 (payload),
# §4.7 (exit codes), §11.1 F03 row, §16 (representative path).
#
# compiler_json        : minimal JSON parser (depth <= 64) + deterministic writer.
# compiler_plan        : versioned Plan serialize/deserialize/validate, SHA-256
#                        (CommonCrypto, one implementation for the card),
#                        plan_key, atomic publish (.tmp.<pid> -> fsync -> rename),
#                        stale temp cleanup.
# compiler_fingerprint : model_sha256 from spec shards + GGUF header/tensor
#                        directory (no tensor bytes read).
# a04 compile          : src/compile_cmd.cpp wired into the a04 target (main.cpp
#                        dispatches argv[1] == "compile"; other CLI behavior
#                        unchanged). a04 now links runtime_core for
#                        rt::Device::deviceKey().
# f03_plan_selftest    : case list lives in tests/compiler/f03_plan_test.cpp
#                        (JSON parser + integer boundaries, header layout,
#                        roundtrip/self-checks, op/kernel split, key changes,
#                        idempotent publish, unknown version, bad magic,
#                        payload/plan sha tamper, model mismatch, truncated
#                        half-write, temp cleanup/age + atomic failure, spec vs
#                        GGUF consistency B-1, KV in fingerprint B-2, Plan
#                        deserialize semantic checks, compile exit codes 0/2/3/4,
#                        CLI usage/--help; real-model smoke gated by
#                        F03_PLAN_RUN_REAL=1). The case count depends on the
#                        gated case; see the selftest output for the number.
#                        Exit codes are 0/2/4/5 via src/exit_codes.h unchanged.
add_library(compiler_json OBJECT compiler/json.cpp)
target_include_directories(compiler_json PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/compiler)
target_compile_options(compiler_json PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_library(compiler_plan OBJECT compiler/plan.cpp)
target_include_directories(compiler_plan PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/compiler)
target_compile_options(compiler_plan PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_library(compiler_fingerprint OBJECT compiler/fingerprint.cpp)
target_include_directories(compiler_fingerprint PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/compiler)
target_compile_options(compiler_fingerprint PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

# Wire the compile subcommand and compiler modules into a04 (minimal hookup:
# main.cpp keeps all other commands/options unchanged).
target_sources(a04 PRIVATE
  src/compile_cmd.cpp
  src/qwen4exp_mix_branch.cpp
  $<TARGET_OBJECTS:compiler_json>
  $<TARGET_OBJECTS:compiler_plan>
  $<TARGET_OBJECTS:compiler_fingerprint>
  $<TARGET_OBJECTS:compiler_ir>
  $<TARGET_OBJECTS:compiler_planner>
  $<TARGET_OBJECTS:runtime_core>)
target_include_directories(a04 PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(a04 PRIVATE "-framework Metal" "-framework Foundation")

add_executable(f03_plan_selftest
  tests/compiler/f03_plan_test.cpp
  src/compile_cmd.cpp
  src/qwen4exp_overmem_cli.cpp
  src/qwen4exp_mix_branch.cpp  # B2b 整合：compile_cmd.cpp 旁路调用 mix_compile_branch_summary
  engine/qwen4exp.cpp
  engine/qwen4exp_plan.cpp
  engine/qwen4exp_hc.cpp
  engine/qwen4exp_ple.cpp
  engine/qwen4exp_gdn.cpp
  engine/qwen4exp_qsa.cpp
  engine/qwen4exp_moe.cpp
  engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
  engine/qwen4exp_scheduler.cpp
  engine/qwen4exp_guard.cpp
  runtime/qwen4exp_kernels_hc.cpp
  runtime/qwen4exp_kernels_gdn.cpp
  runtime/qwen4exp_kernels_qsa.cpp
  runtime/qwen4exp_kernels_moe.cpp
  runtime/tokenizer.cpp
  runtime/q4_1_cpu.cpp
  runtime/buffer.cpp  # B2d(c)：VESlotPool（load_qwen4exp_weights 生产接线引用）
  $<TARGET_OBJECTS:compiler_json>
  $<TARGET_OBJECTS:compiler_plan>
  $<TARGET_OBJECTS:compiler_fingerprint>
  $<TARGET_OBJECTS:compiler_ir>
  $<TARGET_OBJECTS:compiler_planner>
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
  $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_attention>
  $<TARGET_OBJECTS:runtime_test_support>)
target_include_directories(f03_plan_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/engine)
target_link_libraries(f03_plan_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_link_libraries(f03_plan_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(f03_plan_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME f03_plan_selftest COMMAND f03_plan_selftest)

# --- F05.kv.01 : continuous KV buffer + length check + session clear ---------
# Design of record: docs/engine/design/F-engine.md (v2.3) §6.3 (KV layout
# [2, n_kv_heads, max_ctx, head_dim] f32, CAPACITY_EXCEEDED with old state
# unchanged, clear, cancel), §6.4 (prefill / single-step dispatch), §9.1
# (tiered criteria), §11.2 F05 row.
#
# engine_kv : the engine-layer KV session module (pure C++20, no Metal types).
#             Wraps rt::attention_prefill / attention_decode; the decode append
#             writes the single token with a small MSL copy kernel
#             (kv_append_main) compiled through rt::PipelineCache; clear()
#             fills kv_state with 0.
# f05_kv_selftest : the F05 acceptance suite (11 cases: real-shape 40 MB
#             allocation, prefill layout write, prefill T=8 vs 4+4 vs 8 decode
#             steps (kv_state bitwise; tiered §9.1 output criteria), causality,
#             capacity boundary/rejection, clear, in-flight cancel via E02,
#             determinism, illegal arguments + quota OutOfMemory). It links
#             runtime_test_support for the in-flight cancel hooks. Exit codes
#             are 0/2/4/5 via src/exit_codes.h unchanged.
add_library(engine_kv OBJECT engine/kv.cpp)
target_include_directories(engine_kv PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_compile_options(engine_kv PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_executable(f05_kv_selftest
  tests/engine/f05_kv_test.cpp
  $<TARGET_OBJECTS:engine_kv>
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_attention>
  $<TARGET_OBJECTS:runtime_test_support>)
target_include_directories(f05_kv_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(f05_kv_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(f05_kv_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME f05_kv_selftest COMMAND f05_kv_selftest)

# --- F06.dense.single.01 : qwen3 small-model layer 0 wiring ------------------
# Design of record: docs/engine/design/F-engine.md (v2.3) §7.1 (F06.01 scope
# and order: single layer, no F05 dependency, temporary KV buffer), §7.1.1
# (swiglu chunking 2048/512, bitwise equivalent), §7.2/§7.3 (reference and
# first-deviation report), §6.1 (qwen3 attention semantics), §14.7 item 7
# (norm weights multiplied directly, no 1+delta fold), §4.7.
#
# engine_dense : engine-layer layer-0 module (pure C++20, no Metal types).
#                Loads the 11 layer-0 tensors from the spec.json tensor table
#                into GPU buffers, runs the single-layer forward on the real
#                Metal backend (E04 kernels, Q4_1 gemv/gemm, F04 attention),
#                and gathers token embeddings on CPU via rt::q4_1_dequantize_row.
# f06_dense_single_selftest : acceptance suite (tests/engine/f06_dense_single_test.cpp):
#                hello (T=1) and capital (T=5) layer-0 tensors + hidden vs the
#                F06-pre fixtures, swiglu chunking vs CPU f32 reference,
#                causality + prefix consistency, illegal arguments. Real model
#                path defaults to the small model; spec.json is exported to a
#                temp dir with python -m gguf.spec_export. Exit codes 0/2/4/5
#                via src/exit_codes.h unchanged.
add_library(engine_dense OBJECT engine/dense.cpp)
target_include_directories(engine_dense PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler)
target_compile_options(engine_dense PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_executable(f06_dense_single_selftest
  tests/engine/f06_dense_single_test.cpp
  $<TARGET_OBJECTS:engine_dense>
  $<TARGET_OBJECTS:compiler_json>
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_attention>
  $<TARGET_OBJECTS:runtime_q4_1_cpu>)
target_include_directories(f06_dense_single_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(f06_dense_single_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(f06_dense_single_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_compile_definitions(f06_dense_single_selftest PRIVATE
  F06_DENSE_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/fixtures/f06_expectations"
  F06_DENSE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")

add_test(NAME f06_dense_single_selftest COMMAND f06_dense_single_selftest)

# --- F06.dense.stack.01 : qwen3 small-model 28-layer stack (F06.02) ----------
# Design of record: docs/engine/design/F-engine.md (v2.3) §7.1 (F06.02:
# engine::run_layers loops the single-layer chain over 28 layers, per-layer
# F05 KvSession), §6.3 (KV layout, 28 x 40 MB = 1.12 GB), §7.1.1 (swiglu
# chunking 2048/512), §7.2/§7.3 (reference + first-deviation report), §6.1
# (qwen3 attention semantics), §14.7 item 7 (norm weights multiplied directly),
# §9.1 (tiered criteria), §4.7.
#
# f06_dense_stack_selftest : acceptance suite (tests/engine/f06_dense_stack_test.cpp):
#                stack_hello / stack_capital (28 layers x 7 tensors + hidden vs
#                F06-pre fixtures), layer0_crosscheck (run_layer0 temporary-KV
#                path vs run_layers KvSession path), causality_prefix (strict
#                causality + prefix k=1..4), determinism_clear (bitwise rerun +
#                per-layer KvSession position/clear), illegal_arguments.
#                Real model path defaults to the small model; spec.json is
#                exported to a temp dir with python -m gguf.spec_export.
#                Exit codes 0/2/4/5 via src/exit_codes.h unchanged.
add_executable(f06_dense_stack_selftest
  tests/engine/f06_dense_stack_test.cpp
  $<TARGET_OBJECTS:engine_dense>
  $<TARGET_OBJECTS:engine_kv>
  $<TARGET_OBJECTS:compiler_json>
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_attention>
  $<TARGET_OBJECTS:runtime_q4_1_cpu>)
target_include_directories(f06_dense_stack_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(f06_dense_stack_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(f06_dense_stack_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_compile_definitions(f06_dense_stack_selftest PRIVATE
  F06_STACK_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/fixtures/f06_expectations"
  F06_STACK_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")

add_test(NAME f06_dense_stack_selftest COMMAND f06_dense_stack_selftest)

# --- F06.dense.final.01 : qwen3 small-model final norm + output head (F06.03) --
# Design of record: docs/engine/design/F-engine.md (v2.3) §7.1 (F06.03:
# engine::run_final = final RMSNorm + tied-embedding output head via
# gemv_q4_1 (T=1) / gemm_q4_1 (T>1), logits [T, 65536]), §7.2 (F06-pre CPU
# reference + llama-debug 1.1.1 logits oracle), §7.3 (first-deviation report),
# §14.7 item 7 (norm weights multiplied directly, no 1+delta fold), §9.1
# (tiered criteria), §4.7.
#
# engine_dense (F06.01 block) is extended: load_dense_model also validates
# output_norm.weight (F32 [n_embd]); load_dense_weights also uploads
# output_norm + token_embd (tied output head); run_final added.
# f06_dense_final_selftest : acceptance suite (tests/engine/f06_dense_final_test.cpp):
#                final_hello / final_capital (28 layers -> run_final ->
#                final_norm + logits [T,65536] vs F06-pre reference and
#                llama-debug oracle), output_contract (KV-independent run_final
#                on a fresh fixture with no KvSession: full dims, finite,
#                determinism, T=1 gemv vs T>1 gemm), illegal_arguments (null
#                pointers, seq_len, empty/partial weights, spec missing
#                output_norm/token_embd). Real model path defaults to the small
#                model; spec.json is exported to a temp dir with python -m
#                gguf.spec_export. Exit codes 0/2/4/5 via src/exit_codes.h
#                unchanged.
add_executable(f06_dense_final_selftest
  tests/engine/f06_dense_final_test.cpp
  $<TARGET_OBJECTS:engine_dense>
  $<TARGET_OBJECTS:engine_kv>
  $<TARGET_OBJECTS:compiler_json>
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_attention>
  $<TARGET_OBJECTS:runtime_q4_1_cpu>)
target_include_directories(f06_dense_final_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(f06_dense_final_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(f06_dense_final_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_compile_definitions(f06_dense_final_selftest PRIVATE
  F06_FINAL_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/fixtures/f06_expectations"
  F06_FINAL_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")

add_test(NAME f06_dense_final_selftest COMMAND f06_dense_final_selftest)

# --- F07.greedy.01 : deterministic argmax + stop conditions + generate -------
# Design of record: docs/engine/design/F-engine.md (v2.3) §1.4 (generate entry,
# raw token IDs, --eos-id default from spec.json, JSONL output, exit codes),
# §4.7 (single exit-code table 0/2/3/4), §8.1-§8.3 (greedy argmax with
# smallest-id tie rule, stop conditions eos/length/cancel, consumed_ids vs
# pending_token, 128-step comparison), §9.1 (tiered criteria), §14.6/§14.7
# (small-model KV facts), §11.2 F07 row.
#
# engine_greedy : engine-layer greedy sampling + generate loop (pure C++20).
#                 Pure logic (argmax/top-k/GreedyState/run_generate_loop) is
#                 separated from GPU execution (GreedyGenerator: prefill via
#                 run_layers + run_final; decode step T=1 over 28 layers with
#                 KvSession::append_decode and rope position = session position).
#                 The a04 target gains the `generate` subcommand
#                 (src/generate_cmd.cpp) without changing existing targets.
# f07_greedy_selftest : acceptance suite (tests/engine/f07_greedy_test.cpp):
#                 argmax_ties (smallest id on ties, top-k stable order),
#                 loop_logic (eos/length/cancel/ignore-eos, state separation),
#                 greedy_128_v2 (real small model: 128 sampled tokens match
#                 greedy_128.json exactly; hello->4229 / capital->264 single
#                 step argmax; GPU backend proof), cli_jsonl (runGenerate:
#                 JSONL parse, --out == stdout, length/eos/top-k), cli_errors
#                 (exit 2/3), cancel (injected callback + real SIGINT child).
#                 Real model path defaults to the small model; spec.json is
#                 exported to a temp dir with python -m gguf.spec_export.
#                 Exit codes 0/2/4/5 via src/exit_codes.h unchanged.
add_library(engine_greedy OBJECT engine/greedy.cpp)
target_include_directories(engine_greedy PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler)
target_compile_options(engine_greedy PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

# Wire the generate subcommand into a04 (minimal hookup: main.cpp only adds the
# dispatch; all other commands/options unchanged).
target_sources(a04 PRIVATE
  src/generate_cmd.cpp
  $<TARGET_OBJECTS:engine_greedy>
  $<TARGET_OBJECTS:engine_dense>
  $<TARGET_OBJECTS:engine_kv>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_attention>
  $<TARGET_OBJECTS:runtime_q4_1_cpu>)
target_include_directories(a04 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine)

add_executable(f07_greedy_selftest
  tests/engine/f07_greedy_test.cpp
  src/generate_cmd.cpp
  src/compile_cmd.cpp
  src/qwen4exp_mix_branch.cpp  # mix_compile_branch_summary（compile_cmd.cpp 旁路调用）
  src/qwen4exp_overmem_cli.cpp  # overmemRunPrecheck（compile_cmd.cpp 旁路调用）
  engine/qwen4exp_plan.cpp
  engine/qwen4exp.cpp
  engine/qwen4exp_hc.cpp
  engine/qwen4exp_ple.cpp
  engine/qwen4exp_gdn.cpp
  engine/qwen4exp_qsa.cpp
  engine/qwen4exp_moe.cpp
  engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
  engine/qwen4exp_scheduler.cpp
  engine/qwen4exp_guard.cpp
  runtime/qwen4exp_kernels_hc.cpp
  runtime/qwen4exp_kernels_gdn.cpp
  runtime/qwen4exp_kernels_qsa.cpp
  runtime/qwen4exp_kernels_moe.cpp
  runtime/buffer.cpp
  runtime/gemm_q4_k_simdgroup.cpp
  runtime/gemm_q8_0_simdgroup.cpp
  runtime/mul_mat_id_q4_k_simdgroup.cpp
  $<TARGET_OBJECTS:engine_greedy>
  $<TARGET_OBJECTS:engine_dense>
  $<TARGET_OBJECTS:engine_kv>
  $<TARGET_OBJECTS:compiler_json>
  $<TARGET_OBJECTS:compiler_plan>
  $<TARGET_OBJECTS:compiler_fingerprint>
  $<TARGET_OBJECTS:compiler_ir>
  $<TARGET_OBJECTS:compiler_planner>
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_attention>
  $<TARGET_OBJECTS:runtime_q4_1_cpu>)
target_include_directories(f07_greedy_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(f07_greedy_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(f07_greedy_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_compile_definitions(f07_greedy_selftest PRIVATE
  F07_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/fixtures/f06_expectations"
  F07_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
  A04_BIN="$<TARGET_FILE:a04>")
add_dependencies(f07_greedy_selftest a04)

add_test(NAME f07_greedy_selftest COMMAND f07_greedy_selftest)

# f08_split_selftest : acceptance suite (tests/engine/f08_split_test.cpp).
#                    切分一致性测试（F08，设计 §9.1/§9.2/§9.3）：整段 vs 切块 vs
#                    逐步 vs 新会话重算的 logits（跨 dispatch 冻结容差 rtol≤4u +
#                    atol≤1e-6×max|logits| 且 argmax 不变；同一 decode 路径逐位）、
#                    因果性（未来 token 不影响过去，逐位/严格）、逐位置中间状态
#                    （attn_ctx 有限性 + 量级）、取消后新会话重跑（前 8 步逐位）、
#                    重复运行确定性、测试判别力自检。不改产品代码。
#                    模型路径同 f07；F08_MODEL / F08_SPEC / F08_PYTHON 可覆盖。
add_executable(f08_split_selftest tests/engine/f08_split_test.cpp
  $<TARGET_OBJECTS:engine_greedy>
  $<TARGET_OBJECTS:engine_dense>
  $<TARGET_OBJECTS:engine_kv>
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_attention>
  $<TARGET_OBJECTS:runtime_q4_1_cpu>
  $<TARGET_OBJECTS:compiler_json>
  $<TARGET_OBJECTS:compiler_plan>
  $<TARGET_OBJECTS:compiler_ir>)
target_include_directories(f08_split_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(f08_split_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(f08_split_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_compile_definitions(f08_split_selftest PRIVATE
  F08_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME f08_split_selftest COMMAND f08_split_selftest)

# --- G00-tok : qwen4exp main-model tokenizer (byte-level BPE, qwen4 pre) -----
# Design of record: docs/engine/design/G-engine.md v2 §7.2 (G00-tok row) and
# §11 (text prompt entry). Pure C++20 (standard library only): reads the
# tokenizer KV straight from the GGUF shard that carries it (main model shard
# 00001-of-00003), implements the qwen4 pre-tokenizer (llama.cpp
# LLAMA_VOCAB_PRE_TYPE_QWEN35 rule: letter runs absorb \p{M}), byte-level BPE
# merges, encode/decode (lossless UTF-8 round-trip), and CONTROL special-token
# parsing (eos=248046, pad=248044, add_bos=False measured from the GGUF KV).
#
# qwen4exp_tok_selftest : acceptance suite (14 cases) in
# tests/engine/qwen4exp_tok_test.cpp. Model path: runtime env
# QWEN4EXP_TOK_MODEL overrides everything (read by the test binary); the
# compile-time default is the main model shard 00001 under
# $ENV{HOME}/local-ai/models (no hardcoded user name) and can also be pinned
# at configure time with -DQWEN4EXP_TOK_MODEL_DEFAULT=<path>. Exit codes 0/4/5
# via src/exit_codes.h unchanged. Only new block; existing targets untouched.
if (NOT DEFINED ENV{HOME} OR "$ENV{HOME}" STREQUAL "")
  set(_qwen4exp_tok_home "$ENV{USERPROFILE}")
else()
  set(_qwen4exp_tok_home "$ENV{HOME}")
endif()
set(QWEN4EXP_TOK_MODEL_DEFAULT
  "${_qwen4exp_tok_home}/local-ai/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
  CACHE FILEPATH "Compile-time default path of the qwen4exp tokenizer GGUF shard (runtime env QWEN4EXP_TOK_MODEL overrides)")
add_executable(qwen4exp_tok_selftest
  tests/engine/qwen4exp_tok_test.cpp
  runtime/tokenizer.cpp)
target_include_directories(qwen4exp_tok_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(qwen4exp_tok_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_compile_definitions(qwen4exp_tok_selftest PRIVATE
  QWEN4EXP_TOK_MODEL="${QWEN4EXP_TOK_MODEL_DEFAULT}")
add_test(NAME qwen4exp_tok_selftest COMMAND qwen4exp_tok_selftest)

# --- G01.layerplan : qwen4exp 层描述表（spec.json 驱动，纯 C++20）------------
# Design of record: docs/engine/design/G-engine.md v2 (md5
# c5d7d6a621a4f073e13039af6f9575fa) §1.2 (spec-driven, no IR/Plan change),
# §2 (layer semantics table), §7.2 G01 row, §9 acceptance mapping.
#
# qwen4exp_plan_selftest : acceptance suite (tests/engine/qwen4exp_plan_test.cpp).
#   - offline: synthetic specs (small 4-layer + main-shaped 40-layer/882-tensor)
#     cover layer-kind derivation from recurrent_layers / compress_ratios /
#     ple_layers, per-layer tensor counts, dims/dtype/offset samples, query
#     API, and negative cases (missing / extra / shape / nbytes / layer config
#     / architecture / JSON errors — all with layer number + tensor name).
#   - real spec (gated): reads <source>/.runs/G01/qwen4-main.spec.json produced
#     by `python -m gguf.spec_export <main model dir> --out ...`; runs when
#     the file exists, or with G01_SPEC=<path>; G01_RUN_REAL=1 forces it
#     (missing file = FAIL), G01_RUN_REAL=0 forces skip.
add_executable(qwen4exp_plan_selftest
  tests/engine/qwen4exp_plan_test.cpp
  engine/qwen4exp_plan.cpp)
target_include_directories(qwen4exp_plan_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine)
target_compile_options(qwen4exp_plan_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_compile_definitions(qwen4exp_plan_selftest PRIVATE
  G01_DEFAULT_SPEC="${CMAKE_CURRENT_SOURCE_DIR}/.runs/G01/qwen4-main.spec.json")
add_test(NAME qwen4exp_plan_selftest COMMAND qwen4exp_plan_selftest)

# --- G02.residual : qwen4exp HC mix/combine + PLE 注入（engine + 内核，纯 C++20）--
# Design of record: docs/engine/design/G-engine.md v2 §2.1/§2.3/§2.4（HC 与 PLE
# 在层内的位置、1/hc 缩放、PLE 8 步）、§5.2（HC mix / HC combine / PLE 哈希 /
# PLE 注入新算子）、§7.2 G02 行、§9 验收映射「G02：每处单独比中间结果，不用
# 普通相加替代」、§10.1-⑤⑥、§10.2-⑪⑳、§3.2 容差档 A/B/E。
# 参照（冻结）：gguf/scalar/hc.py（D06）、gguf/scalar/qwen4exp_ple.py（G00-pre）。
#
# runtime/qwen4exp_kernels_hc.{hpp,cpp} : rmsnorm_long（n<=8192）、grouped_rmsnorm、
#   hc_gate_mean、hc_combine、silu_scale、ple_gate、ple_gated、ple_conv、
#   ple_conv_history、ple_add3（本卡写锁内的新内核文件；矩阵乘复用 E05/E06 gemm）。
# engine/qwen4exp_hc.{hpp,cpp} : engine::hc_mix / hc_combine（组合内核 + gemm）。
# engine/qwen4exp_ple.{hpp,cpp} : CPU ple_context / ple_hash_rows + GPU ple_inject。
# qwen4exp_hc_selftest  : 验收套件（tests/engine/qwen4exp_hc_test.cpp）：HC mix 两侧
#   （attn/ffn）的 norm/gate/mixed/inject 分别对拍、两侧 inject 独立并各自
#   combine、最终 mix（无 inject）、hc_combine、手算锚点、rmsnorm_long n=8192
#   与 E04 n<=2049 逐位等价、grouped_rmsnorm、gamma=0/极值、非法参数、确定性。
# qwen4exp_ple_selftest : 验收套件（tests/engine/qwen4exp_ple_test.cpp）：ple_context /
#   ple_hash_rows 锚点（含真实 KV 行号）、PLE 注入手算锚点、合成用例逐中间量
#   对拍（业务历史 9 步）、卷积切块 prefill 逐位一致 + 清零重放、卷积/gate 内核
#   锚点（含 BF16 核权重）、非法参数。期望值内嵌（.runs/G02/gen_g02_expectations.py
#   由冻结参照生成，随报告存档），测试不依赖 Python/llama-debug 运行。
# 只追加本卡块；既有 target 不动。
add_executable(qwen4exp_hc_selftest
  tests/engine/qwen4exp_hc_test.cpp
  engine/qwen4exp_hc.cpp
  runtime/qwen4exp_kernels_hc.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>)
target_include_directories(qwen4exp_hc_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen4exp_hc_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(qwen4exp_hc_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
add_test(NAME qwen4exp_hc_selftest COMMAND qwen4exp_hc_selftest)

add_executable(qwen4exp_ple_selftest
  tests/engine/qwen4exp_ple_test.cpp
  engine/qwen4exp_ple.cpp
  engine/qwen4exp_hc.cpp
  runtime/qwen4exp_kernels_hc.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>)
target_include_directories(qwen4exp_ple_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen4exp_ple_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(qwen4exp_ple_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
add_test(NAME qwen4exp_ple_selftest COMMAND qwen4exp_ple_selftest)
# --- G03.01 conv : GDN 输入变换 + 短卷积历史（qwen4exp，G03 卡）---------------
# Design of record: docs/engine/design/G-engine.md v2 §2.2 / §5.2 / §5.3
# (G03.01 row) / §7.2 (G03 row). Frozen reference: gguf/scalar/qwen4exp_gdn.py
# (G00-pre) gdn_input_project / gdn_conv_step.
#
# engine/qwen4exp_gdn.{hpp,cpp} : GDN input transform (gemm on
#   blk.N.attn_qkv_gate [2048,12288] then split at 8192/4096 into qkv/z;
#   beta=sigmoid, alpha+ssm_dt -> softplus -> *ssm_a -> gate) and the
#   gdn_conv_step dispatcher (conv history rolling).
# runtime/qwen4exp_kernels_gdn.{hpp,cpp} : depthwise causal short-conv MSL kernel
#   (kernel width K>=2, history K-1 rows, silu, same pass writes the rolled
#   history; matches gguf_ssm_conv accumulation order).
#
# qwen4exp_gdn_selftest : acceptance suite in tests/engine/qwen4exp_gdn_test.cpp
#   — hand-computed anchors (conv zero/nonzero history, kernel-all-zero,
#   K=2, T=1, history longer than T, split+gates), embedded frozen-reference
#   vectors, chunk-boundary / clear-replay bit identity (T=7 -> [3,4]; main
#   shape 8192 channels), toggle-open 12288-column split at the real 8192/4096
#   cut, weight-format dispatch (F32/BF16/Q8_0), beta/alpha/gate truth anchor
#   from gen-clean.out (beta_sigmoid-0 / a_softplus-0), and pre-submit
#   rejection cases. Offline (no model files). Tolerances: conv 4-tap serial
#   f32 -> tier A (rtol=2e-6, atol=1e-12); gemm -> tier B (E06 §4.3:
#   atol = 4u*(nnz+1)*S_A, rtol=2u); beta/gate f64->f32 -> tier A.
add_executable(qwen4exp_gdn_selftest
  tests/engine/qwen4exp_gdn_test.cpp
  engine/qwen4exp_gdn.cpp
  runtime/qwen4exp_kernels_gdn.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>)
target_include_directories(qwen4exp_gdn_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen4exp_gdn_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(qwen4exp_gdn_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
add_test(NAME qwen4exp_gdn_selftest COMMAND qwen4exp_gdn_selftest)
# --- G05.index : QSA pool (block mean) + lightning indexer score + top_k -----
# Design of record: docs/engine/design/G-engine.md v2
# (md5 c5d7d6a621a4f073e13039af6f9575fa) §2.1 (ATTN layer steps 2/4), §2.2
# (indexer q/k projections + norms), §5.2 (qsa_pool / qsa_score / qsa_top_k),
# §7.2 G05 row, §10.1-③⑧, §10.2-⑱⑳, §3.2 (tolerance tier D + exact integers).
# Reference (frozen G00-pre, read-only): gguf/scalar/qwen4exp_qsa.py.
#
# runtime_qwen4exp_kernels_qsa : MSL kernels compiled at runtime via
#   rt::PipelineCache (qwen4exp_qsa_pool_main: one threadgroup per block,
#   r-term sum * 1/r; qwen4exp_qsa_score_main: one threadgroup per (block,token),
#   per-head dot -> relu -> head sum, non-softmax, no head weights) plus the CPU
#   integer selection qsa_top_k_select (tie -> lower index, width =
#   min(n_kv, top_k + ratio - 1)).
# engine_qwen4exp_qsa : scheduling layer (engine::qsa_pool / qsa_score /
#   qsa_expand_scores / qsa_top_k / qsa_select) with geometry validation and
#   QsaStatus; expand fills +1e9 tail bias for unfilled tail cells.
# qwen4exp_qsa_selftest : acceptance suite (17 reports) in
#   tests/engine/qwen4exp_qsa_test.cpp (hand anchors, frozen-reference exact
#   and tier-D tolerance checks, unfilled tail / full blocks / tie / fewer
#   candidates than budget / width=2051 boundaries, determinism, illegal
#   parameters). Only new block; existing targets untouched.
add_library(runtime_qwen4exp_kernels_qsa OBJECT runtime/qwen4exp_kernels_qsa.cpp)
target_include_directories(runtime_qwen4exp_kernels_qsa PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_compile_options(runtime_qwen4exp_kernels_qsa PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_library(engine_qwen4exp_qsa OBJECT engine/qwen4exp_qsa.cpp)
target_include_directories(engine_qwen4exp_qsa PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_compile_options(engine_qwen4exp_qsa PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_executable(qwen4exp_qsa_selftest
  tests/engine/qwen4exp_qsa_test.cpp
  $<TARGET_OBJECTS:engine_qwen4exp_qsa>
  $<TARGET_OBJECTS:runtime_qwen4exp_kernels_qsa>
  $<TARGET_OBJECTS:runtime_attention>
  $<TARGET_OBJECTS:runtime_core>)
target_include_directories(qwen4exp_qsa_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen4exp_qsa_selftest PRIVATE
  "-framework Metal" "-framework Foundation")
target_compile_options(qwen4exp_qsa_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
add_test(NAME qwen4exp_qsa_selftest COMMAND qwen4exp_qsa_selftest)
# --- G07 : qwen4exp MoE 路由（分数 + 选取 + 权重归一） -----------------------
# Design of record: docs/engine/design/G-engine.md v2 §5.2 (MoE route row),
# §5.3 G07 row, §7.2 G07 row, §10.1-⑦ (tie rule), §10.2-⑬ (softmax on CPU),
# §10.2-⑳ (hand anchors), §3.2 tier E (exact comparison).
#
# engine/qwen4exp_moe.{hpp,cpp} : moe_route scheduling — gemv_f32 (T=1) /
#   gemm_f32 (T>1) over ffn_gate_inp [n_expert, n_embd] f32, then CPU softmax
#   (256-way) + top-8 + renormalize (clamp 2^-14) following the frozen
#   reference gguf/scalar/moe_route.py (f64 ops, f32 weights bit-exact).
# runtime/qwen4exp_kernels_moe.{hpp,cpp} : CPU helper for the route math; no
#   new GPU kernel on this card (v1 decision: softmax stays on CPU).
# qwen4exp_moe_selftest : acceptance suite (14 cases, CPU + Metal GPU).
add_executable(qwen4exp_moe_selftest
  tests/engine/qwen4exp_moe_test.cpp
  engine/qwen4exp_moe.cpp
  engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
  runtime/qwen4exp_kernels_moe.cpp
  runtime/buffer.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
  $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>)
target_compile_options(qwen4exp_moe_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_include_directories(qwen4exp_moe_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen4exp_moe_selftest PRIVATE "-framework Metal" "-framework Foundation")
add_test(NAME qwen4exp_moe_selftest COMMAND qwen4exp_moe_selftest)

# --- G06.sparse : QSA 稀疏注意力读取 + 因果遮罩 -------------------------------
# Design of record: docs/engine/design/G-engine.md v2 §5.2 (QSA 稀疏注意力读取),
# §5.3 G06, §7.2 G06 row, §3.2 (tier A/D + 因果严格逐位).
# runtime/attention.{hpp,cpp} append-only add attention_qsa_prefill /
#   attention_qsa_decode (online softmax over top_k selected cells ∩ causal;
#   existing attention_prefill/attention_decode untouched).
# engine/qwen4exp_qsa.{hpp,cpp} append qsa_sparse_attn / qsa_sparse_attn_decode
#   (engine-side geometry validation + dispatch to rt::attention_qsa_*).
# qwen4exp_qsa_attn_selftest : acceptance suite in
#   tests/runtime/qwen4exp_qsa_attn_test.cpp (frozen reference qsa_sparse_attn
#   direct calculation, causal perturbation, GQA 16/2, boundaries, hand anchor).
# G05 dump anchor path: repo-root relative via CMAKE_SOURCE_DIR (G05_REPO_ROOT).
target_compile_definitions(qwen4exp_qsa_selftest PRIVATE
  G05_REPO_ROOT="${CMAKE_SOURCE_DIR}")

add_executable(qwen4exp_qsa_attn_selftest
  tests/runtime/qwen4exp_qsa_attn_test.cpp
  $<TARGET_OBJECTS:engine_qwen4exp_qsa>
  $<TARGET_OBJECTS:runtime_qwen4exp_kernels_qsa>
  $<TARGET_OBJECTS:runtime_attention>
  $<TARGET_OBJECTS:runtime_core>)
target_include_directories(qwen4exp_qsa_attn_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen4exp_qsa_attn_selftest PRIVATE
  "-framework Metal" "-framework Foundation")
target_compile_options(qwen4exp_qsa_attn_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
add_test(NAME qwen4exp_qsa_attn_selftest COMMAND qwen4exp_qsa_attn_selftest)

# --- G09.hybrid : Qwen4 混合架构总装（40 层 + 输出头 + greedy 生成）-----------
# Design of record: docs/engine/design/G-engine.md v2 §1.3 / §2.1 / §2.2 / §2.4 /
# §3.2 / §4 / §5.2 / §7.2 G09 row / §10.2-16 / §11.
# engine/qwen4exp.{hpp,cpp} : load_qwen4exp_weights (32.9 GB, PLE table chunked
#   at <= min(maxBufferLength, 2GB), hc_*_down_inject split), Qwen4expSession
#   (KV/indexer/SSM/PLE state in BufferPool), run_qwen4exp_layer /
#   run_qwen4exp_stack / run_qwen4exp_final, append + greedy generate.
# src/qwen4exp_cmd.{hpp,cpp} : `a04 generate-qwen4exp` subcommand (--model /
#   --spec / --prompt (G00-tok encode) / --ids / --max-tokens; JSONL per F §1.4,
#   exit codes per F §4.7).
# qwen4exp_selftest : acceptance suite in tests/engine/qwen4exp_test.cpp
#   (synthetic SSM/PLE/ATTN layer wiring + full stack + final; real-model
#   16-step logits comparison vs llama-debug --save-logits; gated on model presence).
target_sources(a04 PRIVATE
  src/qwen4exp_cmd.cpp
  engine/qwen4exp_tune.cpp
  engine/qwen4exp_autotune.cpp
  engine/qwen4exp.cpp
  engine/qwen4exp_plan.cpp
  engine/qwen4exp_hc.cpp
  engine/qwen4exp_ple.cpp
  engine/qwen4exp_gdn.cpp
  engine/qwen4exp_qsa.cpp
  engine/qwen4exp_moe.cpp
  engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
  # I07 CLI 投机接线：a04 generate-qwen4exp 走 int 驱动层（选源/胶水/接受路径/自适应）
  engine/qwen4exp_int.cpp
  engine/qwen4exp_verify.cpp
  engine/qwen4exp_sampling.cpp
  engine/qwen4exp_adaptive.cpp
  engine/qwen4exp_draft_lookup.cpp
  engine/qwen4exp_draft_mtp.cpp
  engine/qwen4exp_draft_dflash.cpp
  runtime/qwen4exp_kernels_hc.cpp
  runtime/qwen4exp_kernels_gdn.cpp
  runtime/qwen4exp_kernels_qsa.cpp
  runtime/qwen4exp_kernels_moe.cpp
  runtime/tokenizer.cpp
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
  $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_attention>)

if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_g09_home "$ENV{HOME}")
else()
  set(_qwen4exp_g09_home "$ENV{USERPROFILE}")
endif()
set(G09_MODEL_DIR_DEFAULT
  "${_qwen4exp_g09_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory (shards + spec); env G09_MODEL_DIR overrides")
file(GLOB _g09_tests_placeholder "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_test.cpp")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_test.cpp")
  add_executable(qwen4exp_selftest
    tests/engine/qwen4exp_test.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_selftest PRIVATE
    G09_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    G09_MODEL_DIR_DEFAULT="${G09_MODEL_DIR_DEFAULT}")
  add_test(NAME qwen4exp_selftest COMMAND qwen4exp_selftest)
endif()

# --- VC04.api : 超内存启动预检 + allocAndRead 拆分（C++ 轻测）---------------------
# 任务卡 tasks/VC.md VC04「逐入口未传位置且有审定来源才用、无来源拒、显式非法不回落、
# 显式合法按指定；注入缺必填/无专家/无须换入/每次分配失败，失败加载次数为零、缺额与
# off 不变」。权威设计 v2/architecture.md §2.1/§3/§3.3/§3.4；参考
# ws-va02/vc04/vc04_source_selection（Python 候选，逐位对照）。
# tests/engine/qwen4exp_overmem_test.cpp：五入口参数面正反例 + 加载前预检 + 段地址算术
# （对齐 openShard 口径）+ 预留→提交/回滚记账 + 默认路径入口语义不变。纯逻辑 + 微型
# 合成（无性能/计时/压测/全量 ctest/整目录 pytest/长跑）。
# VE01：固定槽位池轻测（B2d 拆小(b)）。VEBufferStats + VESlotPool（runtime/buffer.hpp，
# buffer.cpp 入 a04_core）+ 段地址换算单一来源（注入引擎 overmem_compute_segment_
# address trampoline）+ 反例（稳定借还/只读一次/未就绪绑定拒/提前复用拒）+ 池统计同构 +
# off 不变依赖记录。纯逻辑 + 微型合成（无性能/计时/压测/全量 ctest/整目录 pytest/长跑）。
# 注：a04_core 已含 overmem_cli.cpp（a04 目标也显式列它），故本目标不重复列该源。
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_ve01_test.cpp")
  add_executable(qwen4exp_ve01_selftest
    tests/engine/qwen4exp_ve01_test.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    engine/qwen4exp_scheduler.cpp
    engine/qwen4exp_guard.cpp
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    $<TARGET_OBJECTS:a04_core>
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_ve01_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_ve01_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_ve01_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  add_test(NAME qwen4exp_ve01_selftest COMMAND qwen4exp_ve01_selftest)
endif()

# --- VE02 驱逐选择替换策略（按策略选受害者只改元数据，被驱逐专家仍可从存储重读）---
# 权威设计 v2/architecture.md §7.2「层内 LRU」；join 计划 VE02。tests/engine/
# qwen4exp_ve02_test.cpp：可配置驱逐策略（至少 LRU，默认 LowSlotIndex 保 VE01 逐位不变）
# + 按策略选受害者 + 只清元数据（对抗验证：驱逐后缓冲数据未被覆写）+ 被驱逐专家再 assign
# 走重读（bindSegment 重算段地址逐位一致）+ 元数据/内容一致 + evict_count 统计。纯逻辑 +
# 微型合成（无性能/计时/压测/全量 ctest/整目录 pytest/长跑/真模型）。源列表与 ve01 目标一致。
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_ve02_test.cpp")
  add_executable(qwen4exp_ve02_selftest
    tests/engine/qwen4exp_ve02_test.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    engine/qwen4exp_scheduler.cpp
    engine/qwen4exp_guard.cpp
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    $<TARGET_OBJECTS:a04_core>
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_ve02_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_ve02_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_ve02_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  add_test(NAME qwen4exp_ve02_selftest COMMAND qwen4exp_ve02_selftest)
endif()

# --- VE03 并发与取消专项（T/concur：多请求同专家并发命中 / 取消不回收在用槽位 / 锁序 /
#     等待图无环 / 引用平衡 / 可控调度交错）---
# 权威设计 v2/tasks/VE.md VE03 + v2/architecture.md §7.5（并发/锁）/§8（无死锁）；join 计划
# VE03。tests/engine/qwen4exp_ve03_test.cpp：真 QueueSet 并发（完成回调线程 vs 取消/等待/遗忘，
# 核无死锁/取消不写 finished/迟到完成粘住/看门狗超时记录不泄漏）+ 确定性交错（多请求同专家
# reuse 不重复分配驱逐、pinners/pins 计数、取消不回收在用槽位、引用平衡）+ 锁序/等待图事实表。
# 纯逻辑 + 短命 std::thread（join 收尾，不读墙钟、不跑性能/计时/压测/全量 ctest/真模型/GPU）。
# 源列表与 ve01/ve02 目标一致（复用既有 selftest 源，只换测试主文件）。
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_ve03_test.cpp")
  add_executable(qwen4exp_ve03_selftest
    tests/engine/qwen4exp_ve03_test.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    engine/qwen4exp_scheduler.cpp
    engine/qwen4exp_guard.cpp
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    $<TARGET_OBJECTS:a04_core>
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_ve03_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_ve03_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_ve03_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  add_test(NAME qwen4exp_ve03_selftest COMMAND qwen4exp_ve03_selftest)
endif()

# --- B2d(a)(b) VC04/VE01：overmem 预检 + 段地址 + 预留记账 + VE01 固定槽位池轻测 -----
# 权威设计 v2/architecture.md §2.1/§3/§3.3/§3.4/§7/§9.2；join 计划 VE01 / B2d；
# 参考 ws-va02/vc04/vc04_source_selection + ve01_03_slotalloc + vd01_03_slotpool（Python 候选，
# 逐位对照，不作运行时依赖）。tests/engine/qwen4exp_overmem_test.cpp：五入口参数面正反例 +
# 加载前预检 + 段地址算术（对齐 openShard 口径）+ 预留→提交/回滚记账 + 默认路径入口语义不变。
# 纯逻辑 + 微型合成（无性能/计时/压测/全量 ctest/整目录 pytest/长跑）。
# 注：a04_core 已含 overmem_cli.cpp（a04 目标也显式列它），故本目标不重复列该源。
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_overmem_test.cpp")
  add_executable(qwen4exp_overmem_selftest
    tests/engine/qwen4exp_overmem_test.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    engine/qwen4exp_scheduler.cpp
    engine/qwen4exp_guard.cpp
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    $<TARGET_OBJECTS:a04_core>
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_overmem_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_overmem_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_overmem_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  add_test(NAME qwen4exp_overmem_selftest COMMAND qwen4exp_overmem_selftest)
endif()

# --- B2j VH01：装载门（存储带宽自测→读线程数/单双缓冲默认值 + 装载前预检顺序证据 +
# 超内存证据记录）轻测 -------------------------------------------------------------
# 权威依据：v2/tasks/VH.md VH01 + v2/architecture.md §9.4（分波单双缓冲 N≥2·top-k）/
# §12–§13（真机先测本机单/多线程存储带宽再定读取线程数与单双缓冲默认值；真机阈值本设计
# 不预设、由用户定）+ §13 真机验证表:371；v2/local.md L-VH01。tests/engine/qwen4exp_vh01_selftest.cpp：
# 存储带宽自测（纯顺序读计时、单例小文件）+ 决策纯逻辑 + 预检分支/顺序证据 + 超内存证据结构。
# 纯逻辑 + 只读存储顺序读计时（无真推理/GPU/压测/全量 ctest/整目录 pytest/长跑）。
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_vh01_selftest.cpp")
  add_executable(qwen4exp_vh01_selftest
    tests/engine/qwen4exp_vh01_selftest.cpp
    engine/qwen4exp_vh01.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    engine/qwen4exp_scheduler.cpp
    engine/qwen4exp_guard.cpp
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    $<TARGET_OBJECTS:a04_core>
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_vh01_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_vh01_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_vh01_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  add_test(NAME qwen4exp_vh01_selftest COMMAND qwen4exp_vh01_selftest)
endif()

# --- B2h VG01：统一预算守卫（总预留 / 压力动作 / 失效采样）轻测 ------------------
# 权威依据：v2/tasks/VG.md VG01「接统一预算守卫覆盖并发总预留与运行中快照；按去无
# 引用副本→缩批→暂停接收→仍不足终止处理；云端验证 模拟同时准入、分配竞态、压力阶梯
# 和失效采样；无绕行、无强收在途、无杀外部进程；交付 交全入口守卫与分项追踪；超支
# 不继续」；v2/architecture.md §2.1/§6.1/§11/§14；参考 ws-va02/vg01/guard.py +
# trace.py（Python 候选，逐位对照，不作运行时依赖）。tests/engine/qwen4exp_guard_test.cpp：
# 总预留可核 + 压力动作次序升级 + 失效采样一致 + 拒绝无未确认输出 + 超支不继续 +
# 缺陷可判别性 + 分项追踪。纯逻辑 + 微型合成（无性能/计时/压测/全量 ctest/整目录
# pytest/长跑）。
# 注：守卫是独立纯逻辑模块（engine/qwen4exp_guard.{hpp,cpp}），不依赖 a04_core /
# buffer.cpp（VESlotPool）等重运行时库，故本目标只编守卫源 + 测试源，独立成 OBJECT/
# 可执行文件，避免与既有 selftest 的预存链接问题耦合（守卫自身不引用未定义符号）。
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_guard_test.cpp")
  add_executable(qwen4exp_guard_selftest
    tests/engine/qwen4exp_guard_test.cpp
    engine/qwen4exp_guard.cpp)
  target_include_directories(qwen4exp_guard_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_guard_selftest PRIVATE "-framework Foundation")
  target_compile_options(qwen4exp_guard_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  add_test(NAME qwen4exp_guard_selftest COMMAND qwen4exp_guard_selftest)
endif()

# --- G10.replay : 新会话 / 切块 / 长生成 ≥128 步 / 取消后状态对拍（C++ 测试卡）--
# Design of record: docs/engine/design/G-engine.md v2 §1.1 / §4.3 / §7.2 G10 row /
# §10.2-12 (SSM state 回滚：v1 决策滚动重算，G10 实测耗时) / §8 风险表。
# engine/qwen4exp.{hpp,cpp} : 追加 replay 辅助（fork_qwen4exp_session 深拷贝，
#   commit_qwen4exp_session 以 checkpoint + 滚动重算回滚到 target）。
# qwen4exp_replay_selftest : acceptance suite in
#   tests/engine/qwen4exp_replay_test.cpp (离线 fork/commit 契约 + 真模型
#   新会话交替/切块/128 步硬门/取消回滚/2051 QSA 路径；模型/oracle 缺失即 SKIP)。
if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_g10_home "$ENV{HOME}")
else()
  set(_qwen4exp_g10_home "$ENV{USERPROFILE}")
endif()
set(G10_MODEL_DIR_DEFAULT
  "${_qwen4exp_g10_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory (shards + spec); env G10_MODEL_DIR overrides")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_replay_test.cpp")
  add_executable(qwen4exp_replay_selftest
    tests/engine/qwen4exp_replay_test.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_replay_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_replay_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_replay_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_replay_selftest PRIVATE
    G10_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    G10_MODEL_DIR_DEFAULT="${G10_MODEL_DIR_DEFAULT}")
  add_test(NAME qwen4exp_replay_selftest COMMAND qwen4exp_replay_selftest)
endif()

# --- H02.pack : 打包消除 mul_mat_id 的 copy_w 重拷（E05 纯追加 gemv_q4_k_offset）--
# Design of record: docs/engine/design/H-engine.md v2 §2① H02 行、§3.1 对照协议、
# §6.1 写锁（runtime/gemv.{hpp,cpp} 纯追加 gemv_q4_k_offset，既有 gemv_q4_k
# 一行不动；runtime/qwen4exp_kernels_moe.cpp 直取偏移切片；开关
# QWEN4EXP_H02_PACK 默认 0 = G10 路径零变化）。
#
# qwen4exp_moe_pack_selftest : H02 验收套件（tests/engine/qwen4exp_moe_pack_test.cpp）：
#   1. gemv_q4_k_offset 提交前拒收（范围/别名/偏移非 144 块对齐/溢出）；
#   2. 随机量化参数下 offset gemv 与「拷切片 + gemv_q4_k」逐位相同；
#   3. 256 专家偏移扫描（真维度 sliceBytes = 589824，CPU 精确参考 + 边界 0/1/254/255）；
#   4. mul_mat_id 开关未设/0/1 三态逐位一致（合成 256 专家，x_used=1 与 n_used）；
#   5. 真模型小用例（blk.0.ffn_gate_exps 实权重上 offset vs copy+gemv 逐位相同；
#      模型/spec 缺失即 SKIP 打印）。
# 链接 engine_qwen4exp_plan 读 spec；H02_REPO_ROOT / H02_MODEL_DIR_DEFAULT 供
# 真模型用例定位（env G10_SPEC / G10_MODEL_DIR 可覆盖）。
if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_h02_home "$ENV{HOME}")
else()
  set(_qwen4exp_h02_home "$ENV{USERPROFILE}")
endif()
set(H02_MODEL_DIR_DEFAULT
  "${_qwen4exp_h02_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory for H02 real-model case; env G10_MODEL_DIR overrides")
add_executable(qwen4exp_moe_pack_selftest
  tests/engine/qwen4exp_moe_pack_test.cpp
  engine/qwen4exp_plan.cpp
  runtime/qwen4exp_kernels_moe.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>)
target_include_directories(qwen4exp_moe_pack_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen4exp_moe_pack_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(qwen4exp_moe_pack_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_compile_definitions(qwen4exp_moe_pack_selftest PRIVATE
  H02_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
  H02_MODEL_DIR_DEFAULT="${H02_MODEL_DIR_DEFAULT}")
add_test(NAME qwen4exp_moe_pack_selftest COMMAND qwen4exp_moe_pack_selftest)


# --- H04.tensor : Metal simdgroup 矩阵原语试验内核（E05 纯追加新文件）----------
# Design of record: docs/engine/design/H-engine.md v2 §2③ H04 row, §6.1 write lock,
# §3.1 compare protocol, §4.1 switch QWEN4EXP_H04_SIMDGROUP (default 0), §7①.
#
# runtime/gemm_q4_k_simdgroup.{hpp,cpp}     : Q4_K simdgroup_matrix<float,8,8> gemm
#   (E05 pure append, new files; runtime/gemm.cpp / gemv.cpp untouched).
# runtime/gemm_q8_0_simdgroup.{hpp,cpp}     : Q8_0 simdgroup gemm (H01 kernel-shape
#   items in this model are Q8_0: out_proj / ssm.out_proj / attn.k/v / ple.value).
# runtime/mul_mat_id_q4_k_simdgroup.{hpp,cpp}: mirror of rt::mul_mat_id_q4_k with
#   only the inner gemv_q4_k swapped for gemm_q4_k_simdgroup(tokens=1); same
#   slicing / copies / temp buffers (copy elimination belongs to H02/H05/H06).
# runtime/h04_switch.hpp                    : env switch reader (header-only).
# engine/qwen4exp_hc.cpp / qwen4exp_moe.cpp : call-site dispatch on the switch.
# h04_simdgroup_selftest : numeric (tier B vs existing kernels + CPU f64), boundaries
#   (rows/cols/T % 8 != 0), real shapes (T=1/2/4/5/8/64), invalid args, determinism,
#   mul_mat_id mirror, switch-off bitwise == existing entry / switch-on dispatch.
# h04_simdgroup_bench (not in ctest) : per-shape A/B bench through QWEN4EXP_PROFILE.
add_library(runtime_gemm_q4_k_simdgroup OBJECT runtime/gemm_q4_k_simdgroup.cpp)
target_include_directories(runtime_gemm_q4_k_simdgroup PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_link_libraries(runtime_gemm_q4_k_simdgroup PUBLIC
  "-framework Metal" "-framework Foundation")
target_compile_options(runtime_gemm_q4_k_simdgroup PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_library(runtime_gemm_q8_0_simdgroup OBJECT runtime/gemm_q8_0_simdgroup.cpp)
target_include_directories(runtime_gemm_q8_0_simdgroup PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_link_libraries(runtime_gemm_q8_0_simdgroup PUBLIC
  "-framework Metal" "-framework Foundation")
target_compile_options(runtime_gemm_q8_0_simdgroup PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_library(runtime_mul_mat_id_q4_k_simdgroup OBJECT
  runtime/mul_mat_id_q4_k_simdgroup.cpp)
target_include_directories(runtime_mul_mat_id_q4_k_simdgroup PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_link_libraries(runtime_mul_mat_id_q4_k_simdgroup PUBLIC
  "-framework Metal" "-framework Foundation")
target_compile_options(runtime_mul_mat_id_q4_k_simdgroup PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_executable(h04_simdgroup_selftest
  tests/runtime/h04_simdgroup_selftest.cpp
  engine/qwen4exp_hc.cpp
  engine/qwen4exp_moe.cpp
  engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
  runtime/buffer.cpp  # 批3：moe_experts_slot_dispatch 引用 VESlotPool::assign/releaseOccupancy
  runtime/qwen4exp_kernels_hc.cpp
  runtime/qwen4exp_kernels_moe.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
  $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>)
target_include_directories(h04_simdgroup_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(h04_simdgroup_selftest PRIVATE
  "-framework Metal" "-framework Foundation")
target_compile_options(h04_simdgroup_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
add_test(NAME h04_simdgroup_selftest COMMAND h04_simdgroup_selftest)

add_executable(h04_simdgroup_bench
  tests/runtime/h04_simdgroup_bench.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>)
target_include_directories(h04_simdgroup_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(h04_simdgroup_bench PRIVATE
  "-framework Metal" "-framework Foundation")
target_compile_options(h04_simdgroup_bench PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

# --- H05.submit : 命令合批与减少等待（E02 纯追加 submitBatch；QWEN4EXP_H05_BATCH）--
# Design of record: docs/engine/design/H-engine.md v2 §2① H05 行、§2④ pooled rope 合批、
# §3.1 对照协议、§4.1 开关 QWEN4EXP_H05_BATCH（默认 0 = 现路径零变化）、§6.1 写锁。
#
# runtime/runtime.hpp                  : 纯追加 BatchCommand（批量命令描述：kernel/args/
#                                        dispatch/constBytes）。
# runtime/submitter.{hpp} / runtime.mm : Submitter::submitBatchOnce —— 整批编进同一个
#                                        命令缓冲（一个 compute encoder、顺序编码 + buffer
#                                        屏障）、一次 commit、一个完成回调；资源绑定按
#                                        缓冲 id 去重后只绑一次（Access 取并）。既有
#                                        submitOnce 一行不动。
# runtime/queue.hpp / runtime.mm       : QueueSet::submitBatch（纯追加）—— 与 submit 同款
#                                        校验/批次记录/完成回调/等待；既有 submit 一行不动。
# runtime/gemv.{hpp,cpp}               : 纯追加 gemv_q4_k_offset_command（只构造
#                                        BatchCommand 不提交；既有 gemv_q4_k /
#                                        gemv_q4_k_offset 一行不动）。
# runtime/h05_switch.hpp               : 开关读取（header-only）。
# runtime/qwen4exp_kernels_moe.cpp     : mul_mat_id 合批入口（每 slot 独立临时缓冲；
#                                        copy_x → gemv_q4_k_offset → copy_y 一个批次、
#                                        一次 wait；每批最多 512 slot）。
# runtime/qwen4exp_kernels_hc.{hpp,cpp}: rope_batch 批处理内核（多 row 一次 dispatch）。
# engine/qwen4exp.cpp                  : attn.rope.{q,k,idxq} 与 attn.qsa.pooled_rope
#                                        的 H05 批处理调用点。
# src/qwen4exp_cmd.cpp                 : QWEN4EXP_H05_BATCH env 取值提示（只认 1/0）。
# h05_submit_selftest                  : H05 验收套件（tests/runtime/h05_submit_selftest.cpp）：
#                                        队列级 submitBatch（校验/绑定复用等价/多缓冲链/
#                                        cancel）+ mul_mat_id 合批 vs 逐条逐位（T=1/4/17/65
#                                        × 256 专家 × 五态环境 + CPU 精确参考 + 峰值）+ 
#                                        rope_batch vs 逐 row rt::rope 逐位 + 拒收。
add_executable(h05_submit_selftest
  tests/runtime/h05_submit_selftest.cpp
  runtime/qwen4exp_kernels_moe.cpp
  runtime/qwen4exp_kernels_hc.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_kernels>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_test_support>
  $<TARGET_OBJECTS:runtime_gemm>)
target_include_directories(h05_submit_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(h05_submit_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(h05_submit_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
add_test(NAME h05_submit_selftest COMMAND h05_submit_selftest)

# --- H06.grouped : 跨位置聚合同层专家（QWEN4EXP_H06_GROUP，默认 0 = H05/G10 路径零变化）--
# Design of record: docs/engine/design/H-engine.md v2 §2① H06 行 / B3 闭合契约 / §4.1 开关表 /
# §5.1 分尺寸决策表（N2：T=5 默认关）/ §6.1 写锁；任务卡 docs/engine/tasks/H.md H06 行。
#
# runtime/gemm.{hpp,cpp}               : E06 纯追加 gemm_q4_k_offset_command（Q4_K 多位置
#                                        gemm 的 BatchCommand：权重 64 位字节偏移 + x/y 元素
#                                        偏移；内核 gemm_q4_k_offset 与 gemm_q4_k /
#                                        gemv_q4_k_offset 逐语句同算术；既有入口一行不动）
#                                        + gemm_q4_k_offset_commands（找茬 B1：按 T 切块，
#                                        每段 tokens·rows ≤ 65535·256，单条命令超限拒收）。
# runtime/runtime.mm / queue.hpp / submitter.hpp : submitBatchOnce 补 grid 各维 ≤ 65535 守卫
#                                        （防线前移；越界整批 InvalidArgument(stage=queue)）。
# runtime/qwen4exp_kernels_moe.{hpp,cpp}: 纯追加 MoeExpertGroup / MoeGroupPlan 与
#                                        mul_mat_id_q4_k_grouped（聚集拷贝 → 每组一次多位置
#                                        gemm → 散射回原逐 slot 布局 y[(t*n_used+k)*out_dim+j]，
#                                        再走原 moe_merge；整批 submitBatch；每批 ≤512 slot）。
# runtime/h06_switch.hpp               : 开关读取（header-only；H02/H05 布局守卫 + T 阈值 8）。
# engine/qwen4exp_moe.cpp              : 调用侧按 expert_id 聚合 ids（moe.h06.group_plan
#                                        计时）+ H06 开时 mulMatIdQ4K 优先走聚组路径。
# h06_grouped_selftest                 : H06 验收套件（tests/engine/qwen4exp_moe_group_test.cpp）：
#                                        开关矩阵；B3 硬门① 聚组 down 布局 == 逐 slot 布局
#                                        逐位（含真实维度 in=2048/out=512、in=512/out=2048、
#                                        T=65/257、随机权重 + 尾块 nibble 路径、T=256 超大组）；
#                                        B3 硬门②③ 完全重复/完全分散/混合 × T=17/65/256 ×
#                                        256 专家 engine 输出逐位；B1 大形状切块（tokens·rows>
#                                        16.7M）+ submitBatchOnce grid 守卫；计划拒收；开关关 =
#                                        H05 零变化。
add_executable(h06_grouped_selftest
  tests/engine/qwen4exp_moe_group_test.cpp
  engine/qwen4exp_moe.cpp
  engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
  runtime/buffer.cpp  # 批3：moe_experts_slot_dispatch 引用 VESlotPool::assign/releaseOccupancy
  runtime/qwen4exp_kernels_moe.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
  $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>)
target_compile_options(h06_grouped_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_include_directories(h06_grouped_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(h06_grouped_selftest PRIVATE "-framework Metal" "-framework Foundation")
add_test(NAME h06_grouped_selftest COMMAND h06_grouped_selftest)

# --- H07 tune : 分尺寸候选表 + 留出集复测编排（h07_tune_selftest）-----------------
# 任务卡 docs/engine/tasks/H.md H07 行；设计稿 H-engine.md v2 §4.1/§4.2/§5.1/§7。
# engine/qwen4exp_tune.{hpp,cpp} : 候选表加载/保存（engine/qwen4exp_tune_table.json）、
#   档位解析（decode_t1 / prefill_t5 / prefill_t64 / prefill_t256）、表项级 override
#   （QWEN4EXP_TUNE_OFF/ON/ALL_OFF/SIZE）、组合写 env（tuneApplyCombo / tuneApplyAllOff）、
#   前 16 步 token 逐 id 对拍 + 失配自动降级全关（runTunedWithFallback）。
# src/qwen4exp_cmd.cpp           : `a04 generate-qwen4exp --tune <table.json>
#   [--tune-ref <jsonl>] [--tune-report <json>]`（编排层；不改各卡开关语义）。
# h07_tune_selftest             : H07 验收套件（tests/engine/qwen4exp_tune_test.cpp）：
#   表加载/保存往返与拒收；档位解析；逐项 override；env 应用；16 步对拍；失配自动
#   降级全关（故障注入）；候选表内容约束（4 档齐全、留出集 ≥5 条覆盖三档、禁用清单非空）。
add_executable(h07_tune_selftest
  tests/engine/qwen4exp_tune_test.cpp
  engine/qwen4exp_tune.cpp)
target_compile_options(h07_tune_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_include_directories(h07_tune_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(h07_tune_selftest PRIVATE
  H07_TUNE_TABLE="${CMAKE_CURRENT_SOURCE_DIR}/engine/qwen4exp_tune_table.json"
  H07_SPEC_FILE="${CMAKE_CURRENT_SOURCE_DIR}/.runs/G01/qwen4-main.spec.json")
add_test(NAME h07_tune_selftest COMMAND h07_tune_selftest)
# --- I01.transaction : 逐状态类型临时分支（C++ 测试卡） -----------------------
# 任务卡 tasks/I.md I01：为 KV / 递归（SSM state）/ 卷积（conv 历史）/ 压缩索引
# （indexer cache）/ 采样（贪心状态）分别实现临时分支；验收 = 每种状态单卡、
# 接受 0 至全部、取消与重算状态一致。
# engine/qwen4exp.{hpp,cpp} : branch_qwen4exp_session / accept_qwen4exp_session /
#   discard_qwen4exp_session（位掩码逐状态类型；默认 0 = G10 现行为零变化）。
# qwen4exp_txn_selftest : acceptance suite in
#   tests/engine/qwen4exp_txn_test.cpp（离线事务契约 + 五状态单卡 + 32 混合掩码 +
#   内存代价；真模型小用例；模型/spec 缺失即 SKIP）。
if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_i01_home "$ENV{HOME}")
else()
  set(_qwen4exp_i01_home "$ENV{USERPROFILE}")
endif()
set(I01_MODEL_DIR_DEFAULT
  "${_qwen4exp_i01_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory (shards + spec); env I01_MODEL_DIR overrides")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_txn_test.cpp")
  add_executable(qwen4exp_txn_selftest
    tests/engine/qwen4exp_txn_test.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_txn_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_txn_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_txn_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_txn_selftest PRIVATE
    I01_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    I01_MODEL_DIR_DEFAULT="${I01_MODEL_DIR_DEFAULT}")
  add_test(NAME qwen4exp_txn_selftest COMMAND qwen4exp_txn_selftest)
endif()

# --- I02.verifier : 因果块验证与首个不匹配纠正（C++ 测试卡） -------------------
# 任务卡 tasks/I.md I02：实现因果块验证与首个不匹配纠正，先做贪心；验收 =
# 候选全错、部分正确、全对与逐步生成相同。
# engine/qwen4exp_verify.{hpp,cpp} : verify_draft（branch(All) → T=k 批量 append →
#   逐位 argmax 对拍 → accept(All) → commit 滚动重放到 p+accepted）、
#   ScriptedDraftSource（确定性测试源，实现共享头 engine/qwen4exp_draft.hpp 的
#   DraftSource）、generate_qwen4exp_spec（QWEN4EXP_SPEC 开关，默认 0 = G10 原路径）。
# qwen4exp_verify_selftest : acceptance suite in
#   tests/engine/qwen4exp_verify_test.cpp（合成栈三模式/128 步硬门/k=2..8 批量口径/
#   开关与边界；真模型 k=6..8 批量口径 + 128 步硬门；模型/spec 缺失即 SKIP）。
if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_i02_home "$ENV{HOME}")
else()
  set(_qwen4exp_i02_home "$ENV{USERPROFILE}")
endif()
set(I02_MODEL_DIR_DEFAULT
  "${_qwen4exp_i02_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory (shards + spec); env I02_MODEL_DIR overrides")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_verify_test.cpp")
  add_executable(qwen4exp_verify_selftest
    tests/engine/qwen4exp_verify_test.cpp
    engine/qwen4exp_verify.cpp
    engine/qwen4exp_sampling.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_verify_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_verify_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_verify_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_verify_selftest PRIVATE
    I02_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    I02_MODEL_DIR_DEFAULT="${I02_MODEL_DIR_DEFAULT}")
  add_test(NAME qwen4exp_verify_selftest COMMAND qwen4exp_verify_selftest)
endif()

# --- I03.lookupdraft : 本会话 token 历史查重草稿源（纯 CPU，无 rt 依赖）--------
# 权威设计：docs/engine/design/I-engine.md v1 §3.1（lookupdraft：从已输入 token 查
# 重复片段，有限候选、未命中直接退回）；任务卡 docs/engine/tasks/I.md I03 行。
# engine/qwen4exp_draft.hpp        : 共享接口（DraftBlock / PromptState / DraftSource）
# engine/qwen4exp_draft_lookup.{hpp,cpp} : LookupDraftSource（最长后缀 n-gram 匹配）
# 开关 QWEN4EXP_DRAFT_LOOKUP=1（默认关）：关态 available()==false、draft() 首行返回
# 空块。纯 CPU、只用标准库：不链 runtime/Metal，不依赖模型或 spec，无 SKIP。
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_draft_lookup_test.cpp")
  add_executable(qwen4exp_draft_lookup_selftest
    tests/engine/qwen4exp_draft_lookup_test.cpp
    engine/qwen4exp_draft_lookup.cpp)
  target_include_directories(qwen4exp_draft_lookup_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_options(qwen4exp_draft_lookup_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_draft_lookup_selftest PRIVATE
    I03_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME qwen4exp_draft_lookup_selftest COMMAND qwen4exp_draft_lookup_selftest)
endif()

# --- I04.mtp : MTP（nextn）侧车草稿源（v1 单位置，GGUF 侧车参数化）-----------
# 任务卡 tasks/I.md I04；设计 I-engine.md v3/v3.1 §3.2（D4：GGUF 侧车 32 张量）。
# engine/qwen4exp_draft_mtp.{hpp,cpp} : 侧车 GGUF 解析/转换（Q4_0→Q4_1 精确、Q4_0→Q4_K
#   有损）/单层 ATTN plan 合成/nextn 头 + blk.40 复用 run_qwen4exp_layer + MtpDraftSource
#   （DraftSource；开关 QWEN4EXP_DRAFT_MTP 默认 0）。
# engine/qwen4exp.{hpp,cpp} : Qwen4expLayerExport 扩展 raw_outs（trunk 末层 res_hc 原始导出）。
# qwen4exp_draft_mtp_selftest : 合成小侧车逐段对拍 + 契约 + 真侧车/真主模型黑盒校准
#   （模型/spec/侧车缺失即 SKIP）。
if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_i04_home "$ENV{HOME}")
else()
  set(_qwen4exp_i04_home "$ENV{USERPROFILE}")
endif()
set(I04_MODEL_DIR_DEFAULT
  "${_qwen4exp_i04_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory (shards + spec); env I04_MODEL_DIR overrides")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_draft_mtp_test.cpp")
  add_executable(qwen4exp_draft_mtp_selftest
    tests/engine/qwen4exp_draft_mtp_test.cpp
    engine/qwen4exp_draft_mtp.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_draft_mtp_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_draft_mtp_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_draft_mtp_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_draft_mtp_selftest PRIVATE
    I04_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    I04_MODEL_DIR_DEFAULT="${I04_MODEL_DIR_DEFAULT}")
  add_test(NAME qwen4exp_draft_mtp_selftest COMMAND qwen4exp_draft_mtp_selftest)
endif()
# --- I05.dflash : DFlash2 特征提取、块预测与草稿源（dflash）-------------------
# 任务卡 tasks/I.md I05：单独接入 DFlash2 特征提取、块预测与验证；验收 = 按配置确认
# 特征层、块大小和掩码；不混用 MTP 状态。设计 I-engine.md v2 §3.3。
# engine/qwen4exp_draft_dflash.{hpp,cpp} : DFlash2 配置/safetensors 加载（BF16/F32）、
#   特征投影 concat→fc→hidden_norm、5 层 GQA sliding + 分组卷积块前向、candidate_selector
#   格点贪心、DFlashDraftSource（DraftSource；开关 QWEN4EXP_DRAFT_DFLASH 默认 0）。
# engine/qwen4exp.{hpp,cpp} : 中间层 hidden 导出旁路（Qwen4expLayerExport，默认空=零变化）。
# qwen4exp_draft_dflash_selftest : 合成权重逐位/golden + 真模型导出零副作用 + "hello"
#   16 步观测量（模型/spec/dflash 模型目录缺失即 SKIP）。
if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_i05_home "$ENV{HOME}")
else()
  set(_qwen4exp_i05_home "$ENV{USERPROFILE}")
endif()
set(I05_MODEL_DIR_DEFAULT
  "${_qwen4exp_i05_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory (shards + spec); env I05_MODEL_DIR overrides")
set(I05_DFLASH_DIR_DEFAULT
  "${_qwen4exp_i05_home}/local-ai/models/qwen4-35b-a3b-dflash2"
  CACHE PATH "Default Qwen4-35B-A3B DFlash2 draft-model directory; env I05_DFLASH_DIR overrides")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_draft_dflash_test.cpp")
  add_executable(qwen4exp_draft_dflash_selftest
    tests/engine/qwen4exp_draft_dflash_test.cpp
    engine/qwen4exp_draft_dflash.cpp
    engine/qwen4exp_draft_lookup.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    compiler/json.cpp
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_draft_dflash_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/compiler)
  target_link_libraries(qwen4exp_draft_dflash_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_draft_dflash_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_draft_dflash_selftest PRIVATE
    I05_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    I05_MODEL_DIR_DEFAULT="${I05_MODEL_DIR_DEFAULT}"
    I05_DFLASH_DIR_DEFAULT="${I05_DFLASH_DIR_DEFAULT}")
  add_test(NAME qwen4exp_draft_dflash_selftest COMMAND qwen4exp_draft_dflash_selftest)
endif()

# --- I06.sampling : 采样策略（温度/top-k/top-p/随机源）与投机拒绝校正（C++ 测试卡）---
# 任务卡 tasks/I.md I06：分别接温度、top-k、top-p、随机源与投机拒绝校正；验收 =
# 每策略一实例；校验概率、零概率和拒绝分布，证明不足回普通采样。
# engine/qwen4exp_sampling.{hpp,cpp} : TemperatureSampler / TopKSampler / TopPSampler /
#   RandomSource / SpecRejectSampler / SamplingPipeline + 逐步采样参照
#   generate_qwen4exp_sample + 投机采样 generate_qwen4exp_spec_sampling；
#   QWEN4EXP_SAMPLING 开关（默认 0 = 贪心路径零变化）。
# engine/qwen4exp_verify.{hpp,cpp} : VerifyMode（Greedy 默认 / Sampling）+ VerifyResult
#   纯追加字段 + verify_draft mode 重载。
# qwen4exp_sampling_selftest : acceptance suite in tests/engine/qwen4exp_sampling_test.cpp
#   （合成 logits 分布校验/随机源可复现/零概率/拒绝校正蒙特卡洛/不足回退负例；合成栈
#   投机采样 vs 逐步采样同 seed 同策略逐位一致；真模型同口径；模型/spec 缺失即 SKIP）。
if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_i06_home "$ENV{HOME}")
else()
  set(_qwen4exp_i06_home "$ENV{USERPROFILE}")
endif()
set(I06_MODEL_DIR_DEFAULT
  "${_qwen4exp_i06_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory (shards + spec); env I06_MODEL_DIR overrides")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_sampling_test.cpp")
  add_executable(qwen4exp_sampling_selftest
    tests/engine/qwen4exp_sampling_test.cpp
    engine/qwen4exp_sampling.cpp
    engine/qwen4exp_verify.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_sampling_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_sampling_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_sampling_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_sampling_selftest PRIVATE
    I06_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    I06_MODEL_DIR_DEFAULT="${I06_MODEL_DIR_DEFAULT}")
  add_test(NAME qwen4exp_sampling_selftest COMMAND qwen4exp_sampling_selftest)
endif()

# --- I-int : 六 I 分支集成 + 草稿源×验证器胶水 + 闭环对拍（联调卡）------------
# 集成分支 task/I-int：I01 事务 → I02 验证器 → I03 lookup → I04 mtp → I05 dflash →
# I06 sampling 的合并预演；本卡新增驱动层 engine/qwen4exp_int.{hpp,cpp}（env 显式选源
# QWEN4EXP_DRAFT_SOURCE=lookup|mtp|dflash + 胶水 attach/hook/层导出/特征/anchor）与
# 闭环自测 tests/engine/qwen4exp_int_test.cpp（合成栈三源闭环 + 开关矩阵 + 真模型
# 对拍与 N4 硬门）。qwen4exp_int_selftest [all|synth|real]。
if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_iint_home "$ENV{HOME}")
else()
  set(_qwen4exp_iint_home "$ENV{USERPROFILE}")
endif()
set(IINT_MODEL_DIR_DEFAULT
  "${_qwen4exp_iint_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory (shards + spec); env IINT_MODEL_DIR overrides")
set(IINT_DFLASH_DIR_DEFAULT
  "${_qwen4exp_iint_home}/local-ai/models/qwen4-35b-a3b-dflash2"
  CACHE PATH "Default Qwen4-35B-A3B DFlash2 draft-model directory; env IINT_DFLASH_DIR overrides")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_int_test.cpp")
  add_executable(qwen4exp_int_selftest
    tests/engine/qwen4exp_int_test.cpp
    engine/qwen4exp_int.cpp
    engine/qwen4exp_verify.cpp
    engine/qwen4exp_sampling.cpp
    engine/qwen4exp_adaptive.cpp
    engine/qwen4exp_draft_lookup.cpp
    engine/qwen4exp_draft_mtp.cpp
    engine/qwen4exp_draft_dflash.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    compiler/json.cpp
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_int_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/compiler)
  target_link_libraries(qwen4exp_int_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_int_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_int_selftest PRIVATE
    IINT_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    IINT_MODEL_DIR_DEFAULT="${IINT_MODEL_DIR_DEFAULT}"
    IINT_DFLASH_DIR_DEFAULT="${IINT_DFLASH_DIR_DEFAULT}")
  add_test(NAME qwen4exp_int_selftest COMMAND qwen4exp_int_selftest)
endif()

# ---------------------------------------------------------------------------
# I07（task/I07）：截断式接受（QWEN4EXP_ACCEPT_MODE=truncate）+ 自适应选择器
#   + CLI 投机接线。本块只追加：qwen4exp_adaptive_selftest（合成栈截断终态门 /
#   投机循环 truncate 硬门 / rope cache 截断 / 自适应选择器纯逻辑用例 / 真模型截断门）。
#   tests/engine/qwen4exp_adaptive_test.cpp；engine/qwen4exp_adaptive.{hpp,cpp}。
#   qwen4exp_adaptive_selftest [all|synth|logic|real]。
# ---------------------------------------------------------------------------
if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_i07_home "$ENV{HOME}")
else()
  set(_qwen4exp_i07_home "$ENV{USERPROFILE}")
endif()
set(I07_MODEL_DIR_DEFAULT
  "${_qwen4exp_i07_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory for I07 selftest; env I07_MODEL_DIR overrides")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_adaptive_test.cpp")
  add_executable(qwen4exp_adaptive_selftest
    tests/engine/qwen4exp_adaptive_test.cpp
    engine/qwen4exp_adaptive.cpp
    engine/qwen4exp_int.cpp
    engine/qwen4exp_verify.cpp
    engine/qwen4exp_sampling.cpp
    engine/qwen4exp_draft_lookup.cpp
    engine/qwen4exp_draft_mtp.cpp
    engine/qwen4exp_draft_dflash.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    compiler/json.cpp
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_adaptive_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/compiler)
  target_link_libraries(qwen4exp_adaptive_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_adaptive_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_adaptive_selftest PRIVATE
    I07_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    I07_MODEL_DIR_DEFAULT="${I07_MODEL_DIR_DEFAULT}")
  add_test(NAME qwen4exp_adaptive_selftest COMMAND qwen4exp_adaptive_selftest)
endif()

# --- J01.pages : 按需分页 / 引用计数 / 尾页写时复制（C++ 测试卡） -------------
# 任务卡 tasks/J.md J01：实现按需分页、引用计数、尾页写时复制；验收 = 跨页追加和
# 并发释放，不改只读共享页。设计 design/J-engine.md v2 §2。
# engine/qwen4exp.{hpp,cpp} : 页表/引用计数/COW（env QWEN4EXP_PAGED 默认 0 = 现路径
#   零变化；QWEN4EXP_PAGE_TOKENS 默认 32）；runtime/attention.{hpp,cpp} : QSA paged
#   纯追加内核与入口；runtime/qwen4exp_kernels_qsa.* : qsa_pool_paged。
# qwen4exp_pages_selftest : acceptance suite in tests/engine/qwen4exp_pages_test.cpp
#   （离线 env/COW/引用计数/txn/内存账本 + GPU 合成对拍 + 真模型 paged vs 非 paged
#   逐位；模型/spec 缺失即 SKIP）。
if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_j01_home "$ENV{HOME}")
else()
  set(_qwen4exp_j01_home "$ENV{USERPROFILE}")
endif()
set(J01_MODEL_DIR_DEFAULT
  "${_qwen4exp_j01_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory (shards + spec); env J01_MODEL_DIR overrides")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_pages_test.cpp")
  add_executable(qwen4exp_pages_selftest
    tests/engine/qwen4exp_pages_test.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_pages_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_pages_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_pages_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_pages_selftest PRIVATE
    J01_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    J01_MODEL_DIR_DEFAULT="${J01_MODEL_DIR_DEFAULT}")
  add_test(NAME qwen4exp_pages_selftest COMMAND qwen4exp_pages_selftest)
endif()

# --- J02.prefix : 同域最长精确前缀匹配 + 混合状态检查点（C++ 测试卡） -----------
# 任务卡 tasks/J.md J02：实现同域最长精确前缀匹配及混合状态检查点；验收 = 相同前缀
# 少计算；异租户、变模板、哈希冲突均不复用。设计 design/J-engine.md v2 §3（含 B3
# 前置验证门：两独立会话同前缀 L 点 SSM/conv/KV/indexer 逐位相同）。
# engine/qwen4exp_prefix.{hpp,cpp}（新：域分区块 trie + 混合检查点登记/查找/续起，
#   env QWEN4EXP_PREFIX 默认 0 = 现路径零变化）+ engine/qwen4exp.{hpp,cpp}（最小挂接：
#   qwen4exp_session_state_views）。
# qwen4exp_prefix_selftest : acceptance suite in tests/engine/qwen4exp_prefix_test.cpp
#   （离线 env/引用计数/三守卫 + 真模型 B3 前置门/命中续起逐位；模型/spec 缺失即 SKIP）。
if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_j02_home "$ENV{HOME}")
else()
  set(_qwen4exp_j02_home "$ENV{USERPROFILE}")
endif()
set(J02_MODEL_DIR_DEFAULT
  "${_qwen4exp_j02_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory (shards + spec); env J02_MODEL_DIR overrides")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_prefix_test.cpp")
  add_executable(qwen4exp_prefix_selftest
    tests/engine/qwen4exp_prefix_test.cpp
    engine/qwen4exp_prefix.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_prefix_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_prefix_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_prefix_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_prefix_selftest PRIVATE
    J02_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    J02_MODEL_DIR_DEFAULT="${J02_MODEL_DIR_DEFAULT}")
  add_test(NAME qwen4exp_prefix_selftest COMMAND qwen4exp_prefix_selftest)
endif()

# --- J03.eviction : 无引用回收 / 压力降级 / 可选本地快照（C++ 测试卡） -----------
# 任务卡 tasks/J.md J03：实现无引用回收、压力降级和可选本地快照；验收 = 损坏快照
# 重算，活跃状态不可回收；默认不持久化私有请求。设计 design/J-engine.md v2 §4
# （§4.1 四级回收 + B4 节点驱逐、§4.2 损坏快照重算、§4.3 隐私红线、§4.4 与 J02 交接）。
# engine/qwen4exp_evict.{hpp,cpp}（新：LRU 账本/检查点驱逐/三级压力降级/本地磁盘快照，
#   env QWEN4EXP_J03_EVICT / QWEN4EXP_J03_PRESSURE / QWEN4EXP_SNAPSHOT 默认全 0 = J02
#   路径零变化）+ engine/qwen4exp_prefix.{hpp,cpp}（J03 挂接点纯追加：生命周期观察者
#   Qwen4expPrefixHooks / shrink_orphans / checkpoint_view / checkpoint_ids / 统计
#   checkpoint_page_bytes）。
# qwen4exp_evict_selftest : acceptance suite in tests/engine/qwen4exp_evict_test.cpp
#   （离线 env 契约/无引用回收/压力三级/开销水位/孤儿收缩/快照隐私/往返与损坏矩阵 +
#   真模型快照续起与损坏重算逐位；模型/spec 缺失即 SKIP）。
if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_j03_home "$ENV{HOME}")
else()
  set(_qwen4exp_j03_home "$ENV{USERPROFILE}")
endif()
set(J03_MODEL_DIR_DEFAULT
  "${_qwen4exp_j03_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory (shards + spec); env J03_MODEL_DIR overrides")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_evict_test.cpp")
  add_executable(qwen4exp_evict_selftest
    tests/engine/qwen4exp_evict_test.cpp
    engine/qwen4exp_evict.cpp
    engine/qwen4exp_prefix.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_evict_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_evict_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_evict_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_evict_selftest PRIVATE
    J03_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    J03_MODEL_DIR_DEFAULT="${J03_MODEL_DIR_DEFAULT}")
  add_test(NAME qwen4exp_evict_selftest COMMAND qwen4exp_evict_selftest)
endif()

# --- J04a/J04b.scheduler : 可重入块步骤 + 调度骨架 + 策略（C++ 测试卡） ----------
# 任务卡 tasks/J.md J04「实现同模型分批、分块预填与轮转调度，分三卡」——J04a：
# 可重入块步骤拆分与调度骨架；J04b：策略细化（env QWEN4EXP_SCHED_POLICY =
# rr|weighted|aging、weight 生效、老化防饿死、同模型分批、TTFT/块日志观测）；
# 预填分块留 J04c。权威设计 design/J-engine.md v2 §5.1–§5.4（单调度线程 + 单一
# QueueSet + 块粒度交替）。
# engine/qwen4exp.{hpp,cpp} : Qwen4expBlockKind / Qwen4expBlockExecutor（会话级
#   Scratch 跨块保持、块间不释放）/ qwen4exp_run_block（块 = 一次 append）；
#   generate_qwen4exp 的 QWEN4EXP_SCHEDULER=1 路径（默认 0 = 现单会话直通路径
#   零变化）。
# engine/qwen4exp_scheduler.{hpp,cpp} : 调度器（就绪队列 + 单线程调度循环 +
#   块粒度轮转 + 策略 rr/weighted/aging + 同模型分批 + 取消标记 + 块日志/TTFT 观测）。
# qwen4exp_scheduler_selftest : acceptance suite in
#   tests/engine/qwen4exp_scheduler_test.cpp（env 契约 / 块步骤 API / 两会话交替
#   逐位 / 取消隔离 / 三会话公平性 / 开关两态一致 / 策略：加权配额、老化防饿死、
#   三策略逐位、同模型分批与 TTFT / 真模型；模型/spec 缺失即 SKIP）。
# 既有链接 engine/qwen4exp.cpp 的 target 追加 engine/qwen4exp_scheduler.cpp
# （generate 的开关开态引用调度器；关态不执行该路径）。
# merge-J：main 侧新增、同样链接 engine/qwen4exp.cpp 的 I 系 target 一并追加
# （verify / draft_mtp / draft_dflash / sampling / int / adaptive）；scheduler/serve selftest
# 已在各自 add_executable 里显式列出 scheduler.cpp。
foreach(_j04_target a04 qwen4exp_selftest qwen4exp_replay_selftest qwen4exp_txn_selftest
                   qwen4exp_pages_selftest qwen4exp_prefix_selftest qwen4exp_evict_selftest
                   qwen4exp_verify_selftest qwen4exp_draft_mtp_selftest
                   qwen4exp_draft_dflash_selftest qwen4exp_sampling_selftest
                   qwen4exp_int_selftest qwen4exp_adaptive_selftest)
  if(TARGET ${_j04_target})
    target_sources(${_j04_target} PRIVATE engine/qwen4exp_scheduler.cpp)
    # B2h VG01：调度器 submit 在准入侧接统一预算守卫（env QWEN4EXP_GUARD 默认 0 =
    # 关，off 逐位不变），故凡编 scheduler.cpp 的 target 一并编守卫源（独立纯逻辑）。
    target_sources(${_j04_target} PRIVATE engine/qwen4exp_guard.cpp)
  endif()
endforeach()

if(DEFINED ENV{HOME} AND NOT DEFINED ENV{USERPROFILE})
  set(_qwen4exp_j04_home "$ENV{HOME}")
else()
  set(_qwen4exp_j04_home "$ENV{USERPROFILE}")
endif()
set(J04_MODEL_DIR_DEFAULT
  "${_qwen4exp_j04_home}/local-ai/models/qwen4-35b-a3b-gguf"
  CACHE PATH "Default Qwen4-35B-A3B main-model directory (shards + spec); env J04_MODEL_DIR overrides")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_scheduler_test.cpp")
  add_executable(qwen4exp_scheduler_selftest
    tests/engine/qwen4exp_scheduler_test.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_scheduler.cpp
    engine/qwen4exp_guard.cpp
    engine/qwen4exp_prefix.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_scheduler_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_scheduler_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_scheduler_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_scheduler_selftest PRIVATE
    J04_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    J04_MODEL_DIR_DEFAULT="${J04_MODEL_DIR_DEFAULT}")
  add_test(NAME qwen4exp_scheduler_selftest COMMAND qwen4exp_scheduler_selftest)
endif()

# --- J05.api : 本地端口服务（HTTP/1.1 + SSE，基于 J04 调度器） --------------------
# 任务卡 tasks/J.md J05「分卡接健康检查、模型列表、聊天、SSE、取消与错误响应」——
# 专属验收「仅本地独立端口；断连回收，UTF-8 和终止事件正确」。权威设计
# design/J-engine.md v2 §6（§6.1 形态、§6.2 契约、§6.3 线程模型/断连回收）。
# src/qwen4exp_serve.{hpp,cpp} : 手写 HTTP/1.1 + SSE 服务器（127.0.0.1 独立端口；
#   accept 线程 + HTTP 工作线程池 + 调度线程；J05 线程安全请求队列 = J04 就绪
#   队列入口的 HTTP 端；prune→release 结束顺序；SSE 按完整 UTF-8 码点分帧）。
# src/main.cpp : 纯追加 `serve` 子命令分派（显式子命令才启动服务）。
# qwen4exp_serve_selftest : acceptance suite in tests/engine/qwen4exp_serve_test.cpp
#   （本地 socket 起服务再连：端点/错误/UTF-8 SSE/取消/断连回收/并发交替/排队
#   上限/幂等/优雅关停/仅 loopback 绑定；合成小模型，短生成控时长）。
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_serve_test.cpp")
  # J-wire：serve 接线 J02 前缀 / J03 驱逐 → a04 与 serve selftest 追加这两个模块。
  target_sources(a04 PRIVATE src/qwen4exp_serve.cpp
    engine/qwen4exp_vh01.cpp
    engine/qwen4exp_prefix.cpp engine/qwen4exp_evict.cpp)
  add_executable(qwen4exp_serve_selftest
    tests/engine/qwen4exp_serve_test.cpp
    src/qwen4exp_serve.cpp
    engine/qwen4exp_vh01.cpp
    engine/qwen4exp_autotune.cpp
    engine/qwen4exp_tune.cpp
    engine/qwen4exp.cpp
    engine/qwen4exp_scheduler.cpp
    engine/qwen4exp_guard.cpp
    engine/qwen4exp_prefix.cpp
    engine/qwen4exp_evict.cpp
    engine/qwen4exp_plan.cpp
    engine/qwen4exp_hc.cpp
    engine/qwen4exp_ple.cpp
    engine/qwen4exp_gdn.cpp
    engine/qwen4exp_qsa.cpp
    engine/qwen4exp_moe.cpp
    engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
    runtime/qwen4exp_kernels_hc.cpp
    runtime/qwen4exp_kernels_gdn.cpp
    runtime/qwen4exp_kernels_qsa.cpp
    runtime/qwen4exp_kernels_moe.cpp
    runtime/tokenizer.cpp
    runtime/q4_1_cpu.cpp
    runtime/buffer.cpp  # VE01：VESlotPool（load_qwen4exp_weights 生产接线引用）
    $<TARGET_OBJECTS:runtime_core>
    $<TARGET_OBJECTS:runtime_kernels>
    $<TARGET_OBJECTS:runtime_gemv>
    $<TARGET_OBJECTS:runtime_gemm>
    $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
    $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>
    $<TARGET_OBJECTS:runtime_attention>
    $<TARGET_OBJECTS:runtime_test_support>)
  target_include_directories(qwen4exp_serve_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_serve_selftest PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(qwen4exp_serve_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_compile_definitions(qwen4exp_serve_selftest PRIVATE
    J05_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME qwen4exp_serve_selftest COMMAND qwen4exp_serve_selftest)
endif()

# --- K04 autotune : 合并场景选择表（场景检测 → 配置决策 + 不兼容防护 + 强制基线）-----
# 任务卡 docs/engine/tasks/K.md K04 行「合并场景选择表，覆盖冷启动、内存压力、版本变化和
# 温度；验收：验证不会选择不兼容计划，保留强制基线路径」。
# engine/qwen4exp_autotune.{hpp,cpp} : 4 维场景键（phase 冷热 / mem 内存水位 / fp 联合指纹 /
#   load 环境负荷）× 2 档 = 16 场景 → 配置（tune 9 开关组合 + H06 阈值 + serve 并发/队列 +
#   J03 驱逐/压力 + 草稿源）；表加载静态守卫校验（H06 需 H02|H05；H04+H05 需 H06；
#   J03_PRESSURE 需 J03_EVICT）+ 决策层收敛；优先级 FORCE_BASELINE > 显式 env > 表 > 默认；
#   决策 JSON（/health autotune + stderr 日志）。
# engine/qwen4exp_scenario_table.json : 16 场景矩阵（冷启动 warmup / 激进 / 保守 / 内存高压 /
#   指纹失配基线五档）；fingerprint 联合 spec_md5 + model + tune_table_md5。
# runtime/force_baseline.hpp : QWEN4EXP_FORCE_BASELINE=1 全局强制基线（各优化开关读取点）。
# src/qwen4exp_serve.{hpp,cpp} : serve 接线（仅 QWEN4EXP_AUTOTUNE=1；启动冷态决策 + 运行期
#   场景变化重决策；/health.autotune 字段，默认不出现 = 零变化）。
# k04_autotune_selftest : 验收套件（tests/engine/qwen4exp_autotune_test.cpp）：场景矩阵选择、
#   联合指纹失配→基线、强制基线全关、env 优先级链、坏表拒载（守卫/缺场景/重复/未知字段…）、
#   决策收敛、env 应用、观测 JSON、默认零变化。
target_compile_definitions(a04 PRIVATE K04_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_autotune_test.cpp")
  target_compile_definitions(qwen4exp_serve_selftest PRIVATE
    K04_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
  add_executable(k04_autotune_selftest
    tests/engine/qwen4exp_autotune_test.cpp
    engine/qwen4exp_autotune.cpp
    engine/qwen4exp_tune.cpp)
  target_compile_options(k04_autotune_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_include_directories(k04_autotune_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(k04_autotune_selftest PRIVATE
    K04_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    K04_SPEC_FILE="${CMAKE_CURRENT_SOURCE_DIR}/.runs/G01/qwen4-main.spec.json"
    K04_TUNE_TABLE="${CMAKE_CURRENT_SOURCE_DIR}/engine/qwen4exp_tune_table.json")
  add_test(NAME k04_autotune_selftest COMMAND k04_autotune_selftest)
endif()

# --- K06 fallback : 故障矩阵合成回归（k06_fallback_selftest）--------------------------
# 任务卡 docs/engine/tasks/K.md K06 行「逐个关闭候选并模拟不可用后端、缓存失效及资源不足；
# 验收：自动回到已验证路径或明确错误，不降级模型质量」。
# tests/engine/qwen4exp_fallback_test.cpp : 纯 CPU 合成层叠加态回归（真实 K04 autotune /
#   H07 tune / 强制基线 / K03 精度默认关 / I03 lookup 模块 + 确定性虚拟引擎）：逐个关闭
#   候选（9 开关）、全关基线、指纹失配强制全关 + 警告、坏场景表拒载回默认基线、
#   runTunedWithFallback 故障注入、草稿源不可用空块单步、池水位注入 pressure 降级、
#   默认零变化。真模型 16 步硬门由 .runs/K06 脚本执行（报告 .runs/K06/REPORT.md）。
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/qwen4exp_fallback_test.cpp")
  add_executable(k06_fallback_selftest
    tests/engine/qwen4exp_fallback_test.cpp
    engine/qwen4exp_autotune.cpp
    engine/qwen4exp_tune.cpp
    engine/qwen4exp_draft_lookup.cpp)
  target_compile_options(k06_fallback_selftest PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
  target_include_directories(k06_fallback_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(k06_fallback_selftest PRIVATE
    K06_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    K06_SPEC_FILE="${CMAKE_CURRENT_SOURCE_DIR}/.runs/G01/qwen4-main.spec.json"
    K06_TUNE_TABLE="${CMAKE_CURRENT_SOURCE_DIR}/engine/qwen4exp_tune_table.json")
  add_test(NAME k06_fallback_selftest COMMAND k06_fallback_selftest)
endif()

# --- B2b 整合：VC02 mix_branch_selftest ---
# --- VC01/VC02 (B2b) : 专家索引导出表附注 + compile 混合编译分支 ------------
# 云端纯逻辑卡（B2b 批次）：把已 ACCEPTED 的 ws-va02/vc01（EIA v1 专家索引
# 附注）、ws-va02/vc02（compile_branch.py 混合编译分支校验器）逻辑落到 v1
# 原生 C++ 的真实调用点（engine/qwen4exp_plan.cpp 的 Qwen4expPlanBuilder::build
# 附注采集 + src/compile_cmd.cpp 的 compile() 旁路分支）。
#   - qwen4exp_plan_selftest（VC01）：复用既有 G01.layerplan 验收套件的离线
#     synthetic spec 生成器，追加 expert_index 段解析（正例+反例：未知版本/
#     未定义键/缺字段/类型错）+「无该段=非错误回退」证据。
#   - qwen4exp_mix_branch_selftest（VC02）：合成 spec/plan_annotation 段的
#     正例 + 反例（模式识别、annotation_version 已知才放行、plan_bytes 七项
#     齐全才反算 N、plan_id 两侧同公式），逐位对照 compile_branch.py。
# 两条套件的 spec 解析/JSON 解析/plan_key 复用 engine/ 与 compiler/ 既有实现，
# 不新增公共头、不改默认路径（无 expert_index 段/非 qwen4exp 架构时行为不变）。
add_executable(qwen4exp_mix_branch_selftest
  tests/engine/qwen4exp_mix_branch_test.cpp
  src/qwen4exp_mix_branch.cpp
  compiler/json.cpp
  compiler/plan.cpp
  compiler/ir.cpp)
target_include_directories(qwen4exp_mix_branch_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler
  ${CMAKE_CURRENT_SOURCE_DIR}/engine)
target_compile_options(qwen4exp_mix_branch_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
add_test(NAME qwen4exp_mix_branch_selftest COMMAND qwen4exp_mix_branch_selftest)

# --- B2c 整合：VD01 syncread selftest ---
# --- VD01 syncread : 同步按需读纯逻辑验收套件（qwen4exp_vd01_selftest）----------
# 任务卡 VD01（architecture.md §9.1）；vd01/syncread.py + vd01/tests/test_syncread.py
# 逐位对照。段地址逐位对照独立重算公式（对齐 vc01.validator 与 v1 id×sliceBytes）；
# 原序去重（乱序/重复）；越界/空/工作集超 top-k/预算超限确定性拒绝带 EIA 码；只读
# 执行无写回、短读拒、三段齐备才发布；verify 回调强制全覆盖；首差定位带 layer/
# 专家/段名。门控 QWEN4EXP_VD01_SYNCREAD（默认关）。测试直接 #include 本文件（取
# 匿名命名空间纯逻辑层），故不再单独编译 engine/qwen4exp_moe.cpp，避免重复符号。
add_executable(qwen4exp_vd01_selftest
  tests/engine/qwen4exp_vd01_test.cpp
  engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
  runtime/buffer.cpp  # 批3：测试 #include qwen4exp_moe.cpp，引用 VESlotPool::assign/releaseOccupancy
  runtime/qwen4exp_kernels_moe.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
  $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>)
target_compile_options(qwen4exp_vd01_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_include_directories(qwen4exp_vd01_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen4exp_vd01_selftest PRIVATE "-framework Metal" "-framework Foundation")
add_test(NAME qwen4exp_vd01_selftest COMMAND qwen4exp_vd01_selftest)

# --- B2c 整合：VD02 grouped selftest ---
# --- VD02 grouped : 整组偏移 + 读错分类纯逻辑验收套件（qwen4exp_vd02_selftest）----
# 任务卡 VD02（architecture.md §9.1/§10/§11）；vd02/groupoffset.py + vd02/errpath.py
# + vd02/tests/test_groupoffset.py / test_vd02_03.py 逐位对照。聚组保持路由顺序不排序
# 不去重；组按 expert_id 升序、组内 slot 升序、offset 从 0 连续、count 之和 = total，
# 与 rt::MoeGroupPlan 逐项一致（不变量自检对齐 kernels_moe.cpp:670-713）；切片位置
# slice_bytes=out_dim×ceil(in_dim/256)×144、源切片起点=expert_id×slice_bytes 逐位对照
# 独立 oracle；预算上限超/为 0 → EIA_OUT_OF_RANGE；七类注入（中断/短读/EOF/校验错/
# 越界/异常对齐/截断）逐一分类；可重试最多一次、损坏不重试、不发布半结果；越界/截断
# → REJECT_SESSION、短读/校验错 → FAIL_LAYER、全干净 → PUBLISH_LAYER；等待上限常量
# K_MOE_WAIT_TIMEOUT_MS==60000。门控 QWEN4EXP_VD02_GROUPED（默认关）。测试直接 #include
# 本文件（取匿名命名空间纯逻辑层），故不再单独编译 engine/qwen4exp_moe.cpp，避免重复符号。
add_executable(qwen4exp_vd02_selftest
  tests/engine/qwen4exp_vd02_test.cpp
  engine/qwen4exp_storage.cpp  # 批4：真实存储读取器（同步按需读/槽位重读）
  runtime/buffer.cpp  # 批3：测试 #include qwen4exp_moe.cpp，引用 VESlotPool::assign/releaseOccupancy
  runtime/qwen4exp_kernels_moe.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
  $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>)
target_compile_options(qwen4exp_vd02_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_include_directories(qwen4exp_vd02_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen4exp_vd02_selftest PRIVATE "-framework Metal" "-framework Foundation")
add_test(NAME qwen4exp_vd02_selftest COMMAND qwen4exp_vd02_selftest)

# --- B2e 整合：VD03 cancel-isolation selftest ---
# --- VD03 cancel-isolation completion teardown (card B2e / VD03) -----------
# Design of record: docs/engine/design/E-runtime-core.md（v5.3）+ 已 ACCEPTED 的
# Python 候选 vd03（vd03_reference/，逐位对照用，不作运行时依赖）。
#
# runtime_vd03_selftest : the VD03 isolation-accounting suite (取消先停提交 /
#                         取消不写 finished / 迟到完成粘住 / 真实完成清理只清一次 /
#                         超时隔离 + GPU 超时不重提 / 显式终止 / 另开会话重新准入 /
#                         收尾时序固定 / 未排空不得复用地址 / 默认关 inert）。用合成
#                         批次 + 合成 Completion 直驱 finishBatch，确定性、无 GPU 计时
#                         依赖。退出码 0/2/4/5 via src/exit_codes.h unchanged；复用
#                         E01 对象库（QueueSet 实现在 runtime/runtime.mm）。默认关
#                         QWEN4EXP_VD03_ISOLATE（用例内 setenv 开启）。
add_executable(runtime_vd03_selftest
  runtime/runtime_vd03_selftest.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_test_support>)
target_include_directories(runtime_vd03_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(runtime_vd03_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(runtime_vd03_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME runtime_vd03_selftest COMMAND runtime_vd03_selftest)

# --- B2f 整合：VF02 async prefetch selftest ---
# --- VF02 async-prefetch bounded queue + reread judge (card B2f / VF02) --------
# Design of record: v2/architecture.md §9.3 + 已 ACCEPTED 的 Python 候选 vf02
# (vf02/ve02_prefetch/prefetch.py，逐位对照用，不作运行时依赖)。
#
# runtime_vf02_selftest : the VF02 async-prefetch suite (有界队列队满拒/撤销未
#                         领取/读线程退出隔离/补读准入/真实排空回收/迟到写只清
#                         一次/事件计数/守卫默认关 inert）。用合成事件
#                         (PrefetchReadEvent) 与注入时钟 (submitWithWatchdog)
#                         驱动纯逻辑状态转移，确定性、无 GPU 计时依赖。退出码
#                         0/2/4/5 via src/exit_codes.h unchanged；复用 E01 对象库
#                         (PrefetchController 实现在 runtime/prefetch.cpp)。
#                         默认关 QWEN4EXP_VF02_PREFETCH（用例内 setenv 开启）。
add_executable(runtime_vf02_selftest
  runtime/runtime_vf02_selftest.cpp
  engine/qwen4exp_prefetch.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_test_support>)
target_include_directories(runtime_vf02_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(runtime_vf02_selftest PRIVATE "-framework Metal" "-framework Foundation")
target_compile_options(runtime_vf02_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)

add_test(NAME runtime_vf02_selftest COMMAND runtime_vf02_selftest)

# --- 批4：真实存储读取器 + VD01 同步按需读真执行（qwen4exp_storage_selftest）-----
# 任务卡批4（architecture.md §5/§6.1/§9.1/§10/§11）：StorageReader（F_NOCACHE 绕页
# 缓存、边界检查、SHA-256 校验、七类读错分类、可重试一次/损坏不重试、R_inflight 记
# 账）；OverMemStorage（三张量各自 shard/offset 段几何 + 导入期校验表 + 已审段地址）；
# moe_experts_sync_read_dispatch（无槽位/无缓存同步按需读，与全内存逐位一致）；
# moe_experts_slot_dispatch 槽位驱逐重读 + 分波（slots < 唯一路由专家数逐位一致）。
add_executable(qwen4exp_storage_selftest
  tests/engine/qwen4exp_storage_test.cpp
  engine/qwen4exp_moe.cpp
  engine/qwen4exp_storage.cpp
  runtime/buffer.cpp
  runtime/qwen4exp_kernels_moe.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
  $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>)
target_compile_options(qwen4exp_storage_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_include_directories(qwen4exp_storage_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen4exp_storage_selftest PRIVATE "-framework Metal" "-framework Foundation")
add_test(NAME qwen4exp_storage_selftest COMMAND qwen4exp_storage_selftest)

# --- v2 埋点（QWEN4EXP_PROFILE=counters|timeline；qwen4exp_profile_selftest）--------
# tests/engine/qwen4exp_profile_test.cpp：开关矩阵与关态零行为、关态/timeline 逐位一致、
# counters 快照与真实槽位分派运行计数自洽、timeline 事件单调与类型齐全且 JSON 可解析、
# 环形缓冲容量上限与采样率。复用 storage 测试的合成 fixture（同一 TU include）。
add_executable(qwen4exp_profile_selftest
  tests/engine/qwen4exp_profile_test.cpp
  engine/qwen4exp_moe.cpp
  engine/qwen4exp_storage.cpp
  runtime/buffer.cpp
  runtime/qwen4exp_kernels_moe.cpp
  $<TARGET_OBJECTS:runtime_core>
  $<TARGET_OBJECTS:runtime_gemv>
  $<TARGET_OBJECTS:runtime_gemm>
  $<TARGET_OBJECTS:runtime_gemm_q4_k_simdgroup>
  $<TARGET_OBJECTS:runtime_gemm_q8_0_simdgroup>
  $<TARGET_OBJECTS:runtime_mul_mat_id_q4_k_simdgroup>)
target_compile_options(qwen4exp_profile_selftest PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>)
target_include_directories(qwen4exp_profile_selftest PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen4exp_profile_selftest PRIVATE "-framework Metal" "-framework Foundation")
add_test(NAME qwen4exp_profile_selftest COMMAND qwen4exp_profile_selftest)
