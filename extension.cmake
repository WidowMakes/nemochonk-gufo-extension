# NemoChonk (Mistral 5) external model extension.

gufo_extension_target(
  NAME gufo_nemochonk
  SOURCES
    src/extension.cpp
    src/probe.cpp
    src/tool_dialect.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
)

if(TARGET gufo_nemochonk)
  target_include_directories(gufo_nemochonk PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}/src>")
  if(ENGINE_ENABLE_HIP)
    set_property(SOURCE "${GUFO_EXTENSION_BUILD_ROOT}/src/extension.cpp"
      APPEND PROPERTY COMPILE_DEFINITIONS ENGINE_ENABLE_HIP=1)
  endif()
endif()

if(ENGINE_ENABLE_HIP)
  set(BUILD_SHARED_LIBS OFF)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(CMAKE_C_VISIBILITY_PRESET hidden)
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_HIP_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
  foreach(lang C CXX HIP)
    set(CMAKE_${lang}_FLAGS_RELWITHDEBINFO "-O3 -DNDEBUG")
  endforeach()

  set(GGML_HIP ON)
  set(GGML_CPU ON)
  set(GGML_NATIVE OFF)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND EXISTS /proc/cpuinfo)
    file(STRINGS /proc/cpuinfo cpu_flags REGEX "^flags" LIMIT_COUNT 1)
    string(REPLACE " " ";" cpu_flags "${cpu_flags}")
    foreach(pair sse4_2:SSE42 avx:AVX avx2:AVX2 bmi2:BMI2 fma:FMA f16c:F16C avx_vnni:AVX_VNNI avx512f:AVX512
                 avx512vbmi:AVX512_VBMI avx512_vnni:AVX512_VNNI avx512_bf16:AVX512_BF16)
      string(REPLACE ":" ";" pair "${pair}")
      list(GET pair 0 cpu_flag)
      list(GET pair 1 ggml_option)
      if(cpu_flag IN_LIST cpu_flags)
        set(GGML_${ggml_option} ON)
      else()
        set(GGML_${ggml_option} OFF)
      endif()
    endforeach()
  endif()
  set(GGML_CUDA_GRAPHS ON)
  set(GGML_HIP_GRAPHS ON)
  set(GGML_HIP_NO_VMM ON)
  set(GGML_BACKEND_DL OFF)
  set(GGML_BUILD_TESTS OFF)
  set(GGML_BUILD_EXAMPLES OFF)
  set(GGML_CCACHE OFF)
  set(GGML_ALL_WARNINGS OFF)
  set(GGML_STANDALONE OFF)

  set(LLAMA_BUILD_TESTS OFF)
  set(LLAMA_BUILD_TOOLS OFF)
  set(LLAMA_BUILD_EXAMPLES OFF)
  set(LLAMA_BUILD_SERVER OFF)
  set(LLAMA_BUILD_APP OFF)
  set(LLAMA_BUILD_COMMON ON)
  set(LLAMA_BUILD_MTMD ON)
  set(MTMD_VIDEO OFF)
  set(LLAMA_ALL_WARNINGS OFF)
  set(LLAMA_OPENSSL OFF)
  set(LLAMA_SUBPROCESS OFF)
  set(LLAMA_LLGUIDANCE OFF)
  set(LLAMA_USE_SYSTEM_GGML OFF)

  set(LLAMA_VERSION_MAJOR 1)
  set(LLAMA_VERSION_MINOR 2)
  set(LLAMA_VERSION_PATCH 0)
  set(LLAMA_VERSION_BASE "1.2.0")
  set(LLAMA_BUILD_NUMBER 0)
  set(LLAMA_BUILD_COMMIT "c6d7b7c1")
  function(llama_add_compile_flags)
  endfunction()
  function(license_add_file)
  endfunction()

  add_subdirectory("${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/ggml"
    "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp/ggml" EXCLUDE_FROM_ALL)
  add_subdirectory("${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/src"
    "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp/src" EXCLUDE_FROM_ALL)
  add_subdirectory("${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/vendor"
    "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp/vendor" EXCLUDE_FROM_ALL)
  add_subdirectory("${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/common"
    "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp/common" EXCLUDE_FROM_ALL)
  add_subdirectory("${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/tools/mtmd"
    "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp/tools/mtmd" EXCLUDE_FROM_ALL)
endif()

gufo_extension_target(
  NAME gufo_nemochonk_text
  SOURCES
    src/provider.cpp
    src/runner.cpp
  LINK_LIBRARIES
    gufo_nemochonk
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_cache
    gufo_ext_hip
    mtmd
    llama-common
    llama
    ggml
)

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/NOTICE"
  DESTINATION share/licenses/gufo/extensions/nemochonk)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/LICENSE"
  DESTINATION share/licenses/gufo/extensions/nemochonk/llama.cpp)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/vendor/hash/xxhash/LICENSE"
  DESTINATION share/licenses/gufo/extensions/nemochonk/vendor/xxhash)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/vendor/hash/rotate-bits/LICENSE.md"
  DESTINATION share/licenses/gufo/extensions/nemochonk/vendor/rotate-bits)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/vendor/hash/sha1/LICENSE"
  DESTINATION share/licenses/gufo/extensions/nemochonk/vendor/sha1)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/vendor/hash/sha256/LICENSE"
  DESTINATION share/licenses/gufo/extensions/nemochonk/vendor/sha256)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/vendor/miniaudio/LICENSE"
  DESTINATION share/licenses/gufo/extensions/nemochonk/vendor/miniaudio)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/vendor/nlohmann/LICENSE"
  DESTINATION share/licenses/gufo/extensions/nemochonk/vendor/nlohmann)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/vendor/wuffs/LICENSE"
  DESTINATION share/licenses/gufo/extensions/nemochonk/vendor/wuffs)

if(TARGET gufo_nemochonk_text)
  target_compile_options(gufo_nemochonk_text PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)
endif()

if(BUILD_TESTING AND NOT TARGET nemochonk_tests)
  add_custom_target(nemochonk_tests)
endif()

gufo_extension_target(
  NAME nemochonk_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES gufo_nemochonk gufo_ext_runtime gufo_ext_core
)
if(TARGET nemochonk_probe_test)
  add_test(NAME nemochonk.probe COMMAND nemochonk_probe_test)
  set_tests_properties(nemochonk.probe PROPERTIES
    LABELS "cpu;nemochonk")
  if(TARGET nemochonk_tests)
    add_dependencies(nemochonk_tests nemochonk_probe_test)
  endif()
endif()

gufo_extension_target(
  NAME nemochonk_tool_dialect_test
  SOURCES tests/tool_dialect_test.cpp
  LINK_LIBRARIES gufo_nemochonk gufo_ext_runtime gufo_ext_core
)
if(TARGET nemochonk_tool_dialect_test)
  add_test(NAME nemochonk.tool_dialect COMMAND nemochonk_tool_dialect_test)
  set_tests_properties(nemochonk.tool_dialect PROPERTIES
    LABELS "cpu;nemochonk")
  if(TARGET nemochonk_tests)
    add_dependencies(nemochonk_tests nemochonk_tool_dialect_test)
  endif()
endif()

gufo_extension_target(
  NAME nemochonk_snapshot_pool_test
  SOURCES tests/snapshot_pool_test.cpp
  LINK_LIBRARIES gufo_ext_cache gufo_ext_runtime gufo_ext_core
)
if(TARGET nemochonk_snapshot_pool_test)
  target_include_directories(nemochonk_snapshot_pool_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}")
  add_test(NAME nemochonk.snapshot_pool COMMAND nemochonk_snapshot_pool_test)
  set_tests_properties(nemochonk.snapshot_pool PROPERTIES
    LABELS "cpu;nemochonk")
  if(TARGET nemochonk_tests)
    add_dependencies(nemochonk_tests nemochonk_snapshot_pool_test)
  endif()
endif()
