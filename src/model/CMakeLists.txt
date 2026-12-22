# qwengine_model: config, safetensors weight loader, per-sequence state, workspace,
# forward composition, CUDA step graphs, and ModelRuntime.
set(QWENGINE_MODEL_SOURCES
  batch_runner.cpp
  batch_state.cpp
  config.cpp
  dflash_weights.cpp
  dmtp_weights.cpp
  forward.cpp
  loop_weights.cpp
  runtime.cpp
  state.cpp
  step_graph.cpp
  step_kernels.cu
  vision_encoder.cpp
  weights.cpp
  workspace.cpp
)

add_library(qwengine_model STATIC ${QWENGINE_MODEL_SOURCES})
qwengine_cuda_target(qwengine_model)
qwengine_internal_includes(qwengine_model)
target_link_libraries(qwengine_model PUBLIC qwengine_core qwengine_io qwengine_kernels spdlog::spdlog)
