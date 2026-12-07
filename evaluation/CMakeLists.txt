function(add_evaluation_executable target)
  add_executable(${target} ${ARGN})
  set_target_properties(${target} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    CUDA_SEPARABLE_COMPILATION OFF
  )
  target_link_libraries(${target} PRIVATE ce_runtime)
endfunction()

add_evaluation_executable(ce_allreduce1_test
  check_allreduce.cu)
add_evaluation_executable(ce_plan_perf
  benchmark.cu)
target_include_directories(ce_plan_perf PRIVATE "${NCCL_HOME}/include")
target_link_directories(ce_plan_perf PRIVATE "${NCCL_HOME}/lib")
target_link_libraries(ce_plan_perf PRIVATE activity_collector nccl ${CMAKE_DL_LIBS})
add_evaluation_executable(ce_local_reduce_scatter_test
  check_reduce_scatter.cu)
set(CE_GENERATED_PLAN_DIR "${CMAKE_BINARY_DIR}/plans")
set(CE_ALLREDUCE1_NP2_PLAN
  "${CE_GENERATED_PLAN_DIR}/allreduce1_np2.json")
set(CE_ALLREDUCE1_NP4_PLAN
  "${CE_GENERATED_PLAN_DIR}/allreduce1_np4.json")
set(CE_ALLREDUCE1_OUT_OF_PLACE_NP2_PLAN
  "${CE_GENERATED_PLAN_DIR}/allreduce1_out_of_place_np2_k2.json")
set(CE_ALLREDUCE1_OUT_OF_PLACE_NP4_PLAN
  "${CE_GENERATED_PLAN_DIR}/allreduce1_out_of_place_np4_k2.json")
add_custom_command(
  OUTPUT
    "${CE_ALLREDUCE1_NP2_PLAN}"
    "${CE_ALLREDUCE1_NP4_PLAN}"
    "${CE_ALLREDUCE1_OUT_OF_PLACE_NP2_PLAN}"
    "${CE_ALLREDUCE1_OUT_OF_PLACE_NP4_PLAN}"
  COMMAND "${Python3_EXECUTABLE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/plans/generate_allreduce1.py"
          --ranks 2 --output "${CE_ALLREDUCE1_NP2_PLAN}"
  COMMAND "${Python3_EXECUTABLE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/plans/generate_allreduce1.py"
          --ranks 4 --output "${CE_ALLREDUCE1_NP4_PLAN}"
  COMMAND "${Python3_EXECUTABLE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/plans/generate_allreduce1.py"
          --ranks 2 --out-of-place --chunks-per-rank 2
          --output "${CE_ALLREDUCE1_OUT_OF_PLACE_NP2_PLAN}"
  COMMAND "${Python3_EXECUTABLE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/plans/generate_allreduce1.py"
          --ranks 4 --out-of-place --chunks-per-rank 2
          --output "${CE_ALLREDUCE1_OUT_OF_PLACE_NP4_PLAN}"
  DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/plans/generate_allreduce1.py
    ${PROJECT_SOURCE_DIR}/orchestrator/templates/executable/ring_reduce_scatter.py
  VERBATIM
)
add_custom_target(ce_allreduce1_plans
  DEPENDS
    "${CE_ALLREDUCE1_NP2_PLAN}"
    "${CE_ALLREDUCE1_NP4_PLAN}"
    "${CE_ALLREDUCE1_OUT_OF_PLACE_NP2_PLAN}"
    "${CE_ALLREDUCE1_OUT_OF_PLACE_NP4_PLAN}"
)

set(CE_LOCAL_REDUCE_SCATTER_NP2_PLAN
  "${CE_GENERATED_PLAN_DIR}/local_reduce_scatter_np2.json")
set(CE_LOCAL_REDUCE_SCATTER_NP4_PLAN
  "${CE_GENERATED_PLAN_DIR}/local_reduce_scatter_np4.json")
add_custom_command(
  OUTPUT
    "${CE_LOCAL_REDUCE_SCATTER_NP2_PLAN}"
    "${CE_LOCAL_REDUCE_SCATTER_NP4_PLAN}"
  COMMAND "${Python3_EXECUTABLE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/plans/generate_local_reduce_scatter.py"
          --ranks 2 --output "${CE_LOCAL_REDUCE_SCATTER_NP2_PLAN}"
  COMMAND "${Python3_EXECUTABLE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/plans/generate_local_reduce_scatter.py"
          --ranks 4 --output "${CE_LOCAL_REDUCE_SCATTER_NP4_PLAN}"
  DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/plans/generate_local_reduce_scatter.py
    ${PROJECT_SOURCE_DIR}/orchestrator/templates/executable/ring_reduce_scatter.py
  VERBATIM
)
add_custom_target(ce_local_reduce_scatter_plans
  DEPENDS
    "${CE_LOCAL_REDUCE_SCATTER_NP2_PLAN}"
    "${CE_LOCAL_REDUCE_SCATTER_NP4_PLAN}"
)
