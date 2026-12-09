add_library(qwengine_core STATIC
  arena.cu
  decode_graph.cpp
  device.cu
  dtype.cpp
  host_memory.cpp
  safetensors.cpp
  sysio.cpp
  tensor.cpp
)
qwengine_cuda_target(qwengine_core)
qwengine_internal_includes(qwengine_core)
target_include_directories(qwengine_core PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(qwengine_core PUBLIC CUDA::cudart Threads::Threads qwengine::json spdlog::spdlog)
