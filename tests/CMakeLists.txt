add_executable(test_nvfp4_moe test_nvfp4_moe.cu)
qwengine_internal_includes(test_nvfp4_moe)
target_link_libraries(test_nvfp4_moe PRIVATE
  qwengine_kernels_moe
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME nvfp4_moe COMMAND test_nvfp4_moe)

add_executable(test_ple_and_kernels test_ple_and_kernels.cu)
qwengine_internal_includes(test_ple_and_kernels)
target_link_libraries(test_ple_and_kernels PRIVATE
  qwengine_kernels_qsa
  qwengine_kernels_ple
  qwengine_kernels_gr
  qwengine_kernels_gdn
  qwengine_kernels_head
  qwengine_kernels_linear
  qwengine_io
  qwengine_core
  CUDA::cudart)
add_test(NAME ple_and_kernels COMMAND test_ple_and_kernels)

add_executable(test_text_and_spec test_text_and_spec.cpp)
qwengine_internal_includes(test_text_and_spec)
target_link_libraries(test_text_and_spec PRIVATE
  qwengine_text
  qwengine_speculation
  qwengine_serve_protocol)
add_test(NAME text_and_spec COMMAND test_text_and_spec)

add_executable(test_dflash2 test_dflash2.cu)
qwengine_internal_includes(test_dflash2)
target_link_libraries(test_dflash2 PRIVATE
  qwengine_kernels_dflash
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME dflash2 COMMAND test_dflash2)

add_executable(test_loop test_loop.cu)
qwengine_internal_includes(test_loop)
target_link_libraries(test_loop PRIVATE
  qwengine_model
  qwengine_kernels_loop
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME loop COMMAND test_loop)

add_executable(test_draft_shape test_draft_shape.cu)
qwengine_internal_includes(test_draft_shape)
target_link_libraries(test_draft_shape PRIVATE
  qwengine_core
  CUDA::cudart)
add_test(NAME draft_shape COMMAND test_draft_shape)

add_executable(test_kv_k4v4 test_kv_k4v4.cu)
qwengine_internal_includes(test_kv_k4v4)
target_link_libraries(test_kv_k4v4 PRIVATE
  qwengine_model
  qwengine_kernels_qsa
  qwengine_core
  CUDA::cudart)
add_test(NAME kv_k4v4 COMMAND test_kv_k4v4)

add_executable(test_kv_disk_cache test_kv_disk_cache.cpp)
qwengine_internal_includes(test_kv_disk_cache)
target_link_libraries(test_kv_disk_cache PRIVATE
  qwengine_engine
  qwengine_core
  CUDA::cudart)
add_test(NAME kv_disk_cache COMMAND test_kv_disk_cache)

add_executable(test_vision test_vision.cu)
qwengine_cuda_target(test_vision)
qwengine_internal_includes(test_vision)
target_link_libraries(test_vision PRIVATE
  qwengine_kernels_vision
  qwengine_kernels_qsa
  qwengine_text
  qwengine_serve_protocol
  qwengine_core
  CUDA::cudart)
add_test(NAME vision COMMAND test_vision)

add_executable(test_batching test_batching.cu)
qwengine_internal_includes(test_batching)
target_link_libraries(test_batching PRIVATE
  qwengine_model
  qwengine_kernels_qsa
  qwengine_kernels_ple
  qwengine_kernels_gdn
  qwengine_core
  CUDA::cudart)
add_test(NAME batching COMMAND test_batching)
