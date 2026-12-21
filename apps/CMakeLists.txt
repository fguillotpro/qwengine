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

  add_executable(qwengine-rows-bench profile/qwengine_rows_bench.cu)
  qwengine_internal_includes(qwengine-rows-bench)
  qwengine_cuda_target(qwengine-rows-bench)
  target_link_libraries(qwengine-rows-bench PRIVATE qwengine_kernels_linear qwengine_kernels_moe
                        qwengine_kernels_gr qwengine_core CUDA::cudart)

  add_executable(qwengine-batch-check profile/qwengine_batch_check.cpp)
  qwengine_internal_includes(qwengine-batch-check)
  target_link_libraries(qwengine-batch-check PRIVATE qwengine_model spdlog::spdlog CUDA::cudart)
  # --profile (CUPTI kernel activity) when CUPTI is installed (the pip toolkit has none; a system
  # toolkit's CUPTI is used, its headers searched after the build toolkit's).
  find_path(QWENGINE_CUPTI_INCLUDE_DIR cupti.h
            HINTS ${CUDAToolkit_INCLUDE_DIRS} ${CUDAToolkit_LIBRARY_ROOT}/extras/CUPTI/include
                  /opt/cuda/targets/x86_64-linux/include /usr/local/cuda/include
            NO_DEFAULT_PATH)
  find_library(QWENGINE_CUPTI_LIBRARY cupti
               HINTS ${CUDAToolkit_LIBRARY_DIR} ${CUDAToolkit_LIBRARY_ROOT}/extras/CUPTI/lib64
                     /opt/cuda/lib64 /usr/local/cuda/lib64)
  if(QWENGINE_CUPTI_INCLUDE_DIR AND QWENGINE_CUPTI_LIBRARY)
    target_compile_options(qwengine-batch-check PRIVATE "SHELL:-idirafter ${QWENGINE_CUPTI_INCLUDE_DIR}")
    target_link_libraries(qwengine-batch-check PRIVATE ${QWENGINE_CUPTI_LIBRARY})
    target_compile_definitions(qwengine-batch-check PRIVATE QWENGINE_HAVE_CUPTI=1)
  endif()

  add_executable(qwengine-kv-check profile/qwengine_kv_check.cpp)
  qwengine_internal_includes(qwengine-kv-check)
  target_link_libraries(qwengine-kv-check PRIVATE qwengine_model spdlog::spdlog CUDA::cudart)
endif()
