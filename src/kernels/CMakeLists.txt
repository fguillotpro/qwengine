# Kernel areas. Each area directory defines qwengine_kernels_<area> (STATIC, CUDA) and owns its
# sources. qwengine_kernels links every area that exists.
add_library(qwengine_kernels INTERFACE)
foreach(area linear gr gdn qsa ple moe head mtp dflash loop vision)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${area}/CMakeLists.txt)
    add_subdirectory(${area})
    target_link_libraries(qwengine_kernels INTERFACE qwengine_kernels_${area})
  endif()
endforeach()
