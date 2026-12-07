cmake_minimum_required(VERSION 3.18)

# ---------------------------------------------------------------------------
# Required user-provided paths
# ---------------------------------------------------------------------------
foreach(_required_path CUDA_HOME NCCL_HOME MPI_HOME)
  if((NOT DEFINED ${_required_path} OR "${${_required_path}}" STREQUAL "")
      AND DEFINED ENV{${_required_path}})
    set(${_required_path} "$ENV{${_required_path}}" CACHE PATH "${_required_path} root")
  elseif(NOT DEFINED ${_required_path})
    set(${_required_path} "" CACHE PATH "${_required_path} root")
  endif()

  if("${${_required_path}}" STREQUAL "")
    message(FATAL_ERROR
        "${_required_path} is required. Configure with -D${_required_path}=<path> or set ${_required_path} in the environment.")
  endif()
endforeach()

set(_required_headers
    NCCL_HOME "include/nccl.h"
    MPI_HOME "include/mpi.h")
while(_required_headers)
  list(POP_FRONT _required_headers _required_path _required_header)
  if(NOT EXISTS "${${_required_path}}/${_required_header}")
    message(FATAL_ERROR
        "${_required_path} does not contain ${_required_header}: ${${_required_path}}\n"
        "Configure with -D${_required_path}=<path> or clear the build directory if this value is stale.")
  endif()
endwhile()

if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "${CUDA_HOME}/bin/nvcc")
  set(CMAKE_CUDA_COMPILER "${CUDA_HOME}/bin/nvcc" CACHE FILEPATH "CUDA compiler")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
  message(FATAL_ERROR
      "CMAKE_CUDA_ARCHITECTURES is required. Configure with "
      "-DCMAKE_CUDA_ARCHITECTURES=<architecture>, for example 80 or 90.")
endif()
set(CUDAToolkit_ROOT "${CUDA_HOME}" CACHE PATH "CUDA Toolkit root" FORCE)

message(STATUS "CUDA_HOME: ${CUDA_HOME}")
message(STATUS "NCCL_HOME: ${NCCL_HOME}")
message(STATUS "MPI_HOME: ${MPI_HOME}")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

project(dma-experiments LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

option(ENABLE_GDRCOPY "Enable GDRCopy support when available" ON)
set(CE_HAVE_GDRCOPY OFF)
if(ENABLE_GDRCOPY)
  find_path(GDRCOPY_INCLUDE_DIR gdrapi.h
    PATHS /usr/local/include /usr/include)
  find_library(GDRCOPY_LIBRARY gdrapi
    PATHS /usr/local/lib /usr/lib /usr/lib64)
  if(GDRCOPY_INCLUDE_DIR AND GDRCOPY_LIBRARY)
    message(STATUS "GDRCopy: ${GDRCOPY_LIBRARY}")
    set(CE_HAVE_GDRCOPY ON)
  else()
    message(STATUS "GDRCopy: not found; CE_GDRCOPY=1 will be unavailable")
  endif()
else()
  message(STATUS "GDRCopy: disabled; CE_GDRCOPY=1 will be unavailable")
endif()

function(_cuda_imported_location output_var target)
  get_target_property(_loc "${target}" IMPORTED_LOCATION)
  if(NOT _loc)
    get_target_property(_loc "${target}" IMPORTED_LOCATION_RELEASE)
  endif()
  if(NOT _loc)
    get_target_property(_loc "${target}" IMPORTED_LOCATION_RELWITHDEBINFO)
  endif()
  if(NOT _loc)
    get_target_property(_loc "${target}" IMPORTED_LOCATION_DEBUG)
  endif()
  if(_loc)
    set(${output_var} "${_loc}" PARENT_SCOPE)
  else()
    set(${output_var} "" PARENT_SCOPE)
  endif()
endfunction()

set(CUDA_INCLUDE_DIR "${CUDAToolkit_INCLUDE_DIRS}")
set(CUDA_LIBRARY_DIR "${CUDAToolkit_LIBRARY_DIR}")
if(NOT CUDA_LIBRARY_DIR)
  _cuda_imported_location(CUDA_RUNTIME_LIBRARY CUDA::cudart)
  if(CUDA_RUNTIME_LIBRARY)
    get_filename_component(CUDA_LIBRARY_DIR "${CUDA_RUNTIME_LIBRARY}" DIRECTORY)
  endif()
endif()

set(CUDA_STUBS_DIR "")
if(TARGET CUDA::cuda_driver)
  _cuda_imported_location(CUDA_DRIVER_STUB_LIBRARY CUDA::cuda_driver)
  if(CUDA_DRIVER_STUB_LIBRARY)
    get_filename_component(CUDA_STUBS_DIR "${CUDA_DRIVER_STUB_LIBRARY}" DIRECTORY)
  endif()
endif()
if(NOT CUDA_STUBS_DIR)
  find_library(_CUDA_DRIVER_STUB_LIBRARY_FALLBACK cuda
    PATHS
      "${CUDAToolkit_LIBRARY_DIR}/stubs"
      "${CUDAToolkit_ROOT}/lib64/stubs"
      "${CUDAToolkit_ROOT}/lib/stubs"
      "${CUDAToolkit_ROOT}/targets/x86_64-linux/lib/stubs"
      "${CUDA_HOME}/lib64/stubs"
      "${CUDA_HOME}/lib/stubs"
      "${CUDA_HOME}/targets/x86_64-linux/lib/stubs"
    NO_DEFAULT_PATH)
  if(_CUDA_DRIVER_STUB_LIBRARY_FALLBACK)
    set(CUDA_DRIVER_STUB_LIBRARY "${_CUDA_DRIVER_STUB_LIBRARY_FALLBACK}")
    get_filename_component(CUDA_STUBS_DIR "${CUDA_DRIVER_STUB_LIBRARY}" DIRECTORY)
  endif()
endif()

if(NOT CUDA_INCLUDE_DIR OR NOT CUDA_LIBRARY_DIR)
  message(FATAL_ERROR "CUDAToolkit was found, but its include/library directories could not be resolved.")
endif()
if(NOT CUDA_STUBS_DIR)
  message(WARNING "Could not locate CUDA driver stub libcuda.so from CUDAToolkit. Targets that link -lcuda require LIBCUDA or a system libcuda.so.")
endif()

message(STATUS "CUDA include: ${CUDA_INCLUDE_DIR}")
message(STATUS "CUDA library dir: ${CUDA_LIBRARY_DIR}")
if(CUDA_STUBS_DIR)
  message(STATUS "CUDA stubs dir: ${CUDA_STUBS_DIR}")
endif()

# ---------------------------------------------------------------------------
# Compiler / language settings
# ---------------------------------------------------------------------------
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)

set(CMAKE_CXX_STANDARD  17)
set(CMAKE_CUDA_STANDARD 17)

# Emit ptxas resource usage for CUDA kernels.
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --ptxas-options=-v --resource-usage -O3")

# ---------------------------------------------------------------------------
# Green-context header requirement
# ---------------------------------------------------------------------------
file(STRINGS "${CUDA_INCLUDE_DIR}/cuda.h" _cuda_green_ctx_check
     REGEX "CUdevResource" LIMIT_COUNT 1)
if(NOT _cuda_green_ctx_check)
  message(FATAL_ERROR
      "CUDA headers at ${CUDA_INCLUDE_DIR} do not provide green context APIs. "
      "Use a CUDA toolkit with CUDA 12.4+ driver headers.")
endif()

# ---------------------------------------------------------------------------
# libcuda.so — real driver lib, not the toolkit stub
# ---------------------------------------------------------------------------
if(NOT DEFINED LIBCUDA)
  execute_process(
    COMMAND bash -c "ldconfig -p 2>/dev/null | grep 'libcuda.so ' | head -1 | sed 's/.*=> //'"
    OUTPUT_VARIABLE LIBCUDA
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(NOT LIBCUDA)
    foreach(_candidate
        "/usr/lib/x86_64-linux-gnu/libcuda.so"
        "/usr/lib64/libcuda.so")
      if(EXISTS "${_candidate}")
        set(LIBCUDA "${_candidate}")
        break()
      endif()
    endforeach()
  endif()
  if(LIBCUDA)
    message(STATUS "libcuda.so: ${LIBCUDA}")
  else()
    message(WARNING "Could not locate libcuda.so. Green context may fail to link.")
  endif()
endif()

function(target_link_cuda_driver target)
  if(LIBCUDA)
    target_link_libraries(${target} PRIVATE "${LIBCUDA}")
  else()
    target_link_libraries(${target} PRIVATE CUDA::cuda_driver)
  endif()
endfunction()

add_subdirectory(executor)
add_subdirectory(profiler)
add_subdirectory(evaluation)
add_subdirectory(tests/executor)
