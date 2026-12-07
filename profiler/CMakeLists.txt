add_library(activity_collector STATIC src/activity_collector.cpp)
target_include_directories(activity_collector PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(activity_collector PUBLIC CUDA::cupti)

add_executable(tandem_profiler
  src/main.cc
  src/transfer/transfer.cu
  src/reduction/reduction.cu
  src/overlap/overlap.cu
  src/control/control.cu
)
set_target_properties(tandem_profiler PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_include_directories(tandem_profiler PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${PROJECT_SOURCE_DIR}/third_party/nvidia_driver_headers/include")
target_link_libraries(tandem_profiler PRIVATE ce_runtime activity_collector)
if(CE_HAVE_GDRCOPY)
  target_include_directories(tandem_profiler PRIVATE "${GDRCOPY_INCLUDE_DIR}")
  target_compile_definitions(tandem_profiler PRIVATE CE_HAVE_GDRCOPY=1)
endif()
target_link_cuda_driver(tandem_profiler)
