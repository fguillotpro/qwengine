# Modified for qwengine from fngine:cmake/Dependencies.cmake (derived from cinference). See NOTICE.
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Windows (MSVC) port: conforming preprocessor (required by CCCL), real __cplusplus, UTF-8
# sources, big objects for the kernel TUs; the same switches reach cl.exe through nvcc.
if(MSVC)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES)
  add_compile_options(
    $<$<COMPILE_LANGUAGE:C,CXX>:/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:C,CXX>:/Zc:__cplusplus>
    $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:C,CXX>:/EHsc>
    $<$<COMPILE_LANGUAGE:C,CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:C,CXX>:/permissive->
    "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler=/Zc:preprocessor,/Zc:__cplusplus,/utf-8,/EHsc,/bigobj>")
endif()

# Repository-pinned header dependencies. No configure-time downloads.
add_library(qwengine::json INTERFACE IMPORTED GLOBAL)
target_include_directories(qwengine::json INTERFACE ${PROJECT_SOURCE_DIR}/third_party)

add_library(qwengine::httplib INTERFACE IMPORTED GLOBAL)
target_include_directories(qwengine::httplib INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)

add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)
add_subdirectory(third_party/spdlog EXCLUDE_FROM_ALL)

# Internal headers: public API in include/, implementation in src/.
function(qwengine_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party)
endfunction()

function(qwengine_cuda_target target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>)
endfunction()

# Test oracles: no reassociation or contraction.
if(MSVC)
  set(QWENGINE_ORACLE_FLAGS /fp:precise)
else()
  set(QWENGINE_ORACLE_FLAGS -fno-fast-math -ffp-contract=off)
endif()
