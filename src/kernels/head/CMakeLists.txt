add_library(qwengine_kernels_head STATIC
  argmax.cu
  embed_gather.cu
  mtp_round.cu
  sampling.cu
  speculative_round.cu
  speculative_batched.cu
)
qwengine_cuda_target(qwengine_kernels_head)
qwengine_internal_includes(qwengine_kernels_head)
target_link_libraries(qwengine_kernels_head PUBLIC qwengine_core)
