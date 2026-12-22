# Engine-independent option parsing / report code (linked by the apps and their tests).
add_library(qwengine_cli_options STATIC cli/options.cpp)
qwengine_internal_includes(qwengine_cli_options)
target_include_directories(qwengine_cli_options PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cli)
target_link_libraries(qwengine_cli_options PUBLIC qwengine_serve_protocol)

add_library(qwengine_bench_support STATIC bench/qwengine_bench_support.cpp)
qwengine_internal_includes(qwengine_bench_support)
target_include_directories(qwengine_bench_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/bench)
target_link_libraries(qwengine_bench_support PUBLIC qwengine_serve_protocol)

# The executables need the Engine implementation.
if(TARGET qwengine_engine)
  add_executable(qwengine cli/main.cpp)
  qwengine_internal_includes(qwengine)
  target_link_libraries(qwengine PRIVATE qwengine_cli_options qwengine_engine)

  add_executable(qwengine-serve serve/main.cpp)
  qwengine_internal_includes(qwengine-serve)
  target_link_libraries(qwengine-serve PRIVATE qwengine_serve)

  if(QWENGINE_BUILD_BENCH)
    add_executable(qwengine-bench bench/qwengine_bench.cpp)
    qwengine_internal_includes(qwengine-bench)
    target_link_libraries(qwengine-bench PRIVATE qwengine_bench_support qwengine_engine CUDA::cudart)
  endif()

  if(TARGET CUDA::cublas)
    add_executable(qwengine-ablate ablate/qwengine_ablate.cpp ablate/ablate_kernels.cu)
    qwengine_internal_includes(qwengine-ablate)
    qwengine_cuda_target(qwengine-ablate)
    target_link_libraries(qwengine-ablate PRIVATE qwengine_model qwengine_text qwengine::json spdlog::spdlog CUDA::cudart CUDA::cublas)
  endif()

  add_executable(qwengine-profile profile/qwengine_profile.cpp)
  qwengine_internal_includes(qwengine-profile)
  target_link_libraries(qwengine-profile PRIVATE qwengine_model spdlog::spdlog CUDA::cudart)

  add_executable(qwengine-kv-check profile/qwengine_kv_check.cpp)
  qwengine_internal_includes(qwengine-kv-check)
  target_link_libraries(qwengine-kv-check PRIVATE qwengine_model spdlog::spdlog CUDA::cudart)
endif()
