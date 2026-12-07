add_library(ce_runtime STATIC
  core/communicator.cc
  core/connection.cc
  core/proxy.cc
  execution_plan.cc
  execution_plan_v2_lowering.cc
  executor.cu)
set_target_properties(ce_runtime PROPERTIES
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  POSITION_INDEPENDENT_CODE ON
  CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(ce_runtime
  PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${CUDA_INCLUDE_DIR}"
    "${MPI_HOME}/include"
  PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/nlohmann_json/include"
)
target_link_directories(ce_runtime PUBLIC
  "${CUDA_LIBRARY_DIR}"
  "${MPI_HOME}/lib"
)
if(CUDA_STUBS_DIR)
  target_link_directories(ce_runtime PUBLIC "${CUDA_STUBS_DIR}")
endif()
target_link_libraries(ce_runtime PUBLIC
  CUDA::cudart
  mpi
  pthread
)
if(CE_HAVE_GDRCOPY)
  target_include_directories(ce_runtime PRIVATE "${GDRCOPY_INCLUDE_DIR}")
  target_compile_definitions(ce_runtime PRIVATE CE_HAVE_GDRCOPY=1)
  target_link_libraries(ce_runtime PUBLIC "${GDRCOPY_LIBRARY}")
endif()
target_link_cuda_driver(ce_runtime)
