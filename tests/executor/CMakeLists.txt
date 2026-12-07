add_executable(ce_plan_validate plan_validate.cc)
set_target_properties(ce_plan_validate PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_include_directories(ce_plan_validate PRIVATE "${PROJECT_SOURCE_DIR}/executor")
target_link_libraries(ce_plan_validate PRIVATE ce_runtime)
