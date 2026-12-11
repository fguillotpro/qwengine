# Modified for qwengine from cinference:CMakeLists.txt @ 383e5db. See NOTICE.
cmake_minimum_required(VERSION 3.28)

# Validate CMAKE_CUDA_ARCHITECTURES before CUDA compiler detection.
# Supported targets: Ampere (80, 86 / RTX 3090), Ada (89 / RTX 4090), Hopper (90),
# Blackwell (100, 100a, 120, 120a / RTX 5090), optional -real / -virtual suffixes,
# or semicolon-separated multi-arch lists (e.g. "86;89;120a").
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES 120a CACHE STRING "CUDA architectures to build")
endif()

set(_qw_enable_sm90 0)
set(_qw_has_pre_sm90 0)
set(_qw_enable_fp8_mma 0)
foreach(_qw_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(NOT _qw_arch MATCHES "^(80|86|89|90|90a|100|100a|120|120a)(-(real|virtual))?$")
    message(FATAL_ERROR
      "Unsupported CMAKE_CUDA_ARCHITECTURES entry '${_qw_arch}' in '${CMAKE_CUDA_ARCHITECTURES}'. "
      "Supported architectures: 80, 86, 89, 90, 90a, 100, 100a, 120, 120a (with optional -real/-virtual).")
  endif()
  string(REGEX REPLACE "^([0-9]+).*$" "\\1" _qw_arch_num "${_qw_arch}")
  if(_qw_arch_num GREATER_EQUAL 90)
    set(_qw_enable_sm90 1)
  else()
    set(_qw_has_pre_sm90 1)
  endif()
  if(_qw_arch_num GREATER_EQUAL 89)
    set(_qw_enable_fp8_mma 1)
  endif()
endforeach()

project(qwengine LANGUAGES C CXX CUDA)

add_compile_definitions(
  QWENGINE_ENABLE_SM90_FEATURES=${_qw_enable_sm90}
  QWENGINE_HAS_PRE_SM90=${_qw_has_pre_sm90}
  QWENGINE_ENABLE_FP8_MMA=${_qw_enable_fp8_mma}
)

option(QWENGINE_BUILD_TESTS "Build qwengine tests" OFF)
option(QWENGINE_BUILD_BENCH "Build qwengine-bench" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS qwengine_link=1)
  set(CMAKE_JOB_POOL_LINK qwengine_link)
endif()

include(cmake/Dependencies.cmake)

add_subdirectory(src)
add_subdirectory(apps)
if(QWENGINE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
