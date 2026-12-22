# DFlash2 speculative decoding kernels (dynamic grouped conv, sliding-window GQA,
# context KV ring materialization, top-16 extraction, and lazy candidate selector).
add_library(qwengine_kernels_dflash STATIC
  dflash.cu
  dflash_fp8.cu
  dmtp.cu
)
qwengine_cuda_target(qwengine_kernels_dflash)
qwengine_internal_includes(qwengine_kernels_dflash)
target_link_libraries(qwengine_kernels_dflash PUBLIC qwengine_core qwengine_kernels_head)
