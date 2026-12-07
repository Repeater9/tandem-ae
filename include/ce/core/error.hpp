#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <mpi.h>

#include <stdexcept>
#include <string>

namespace ce {

class Error : public std::runtime_error {
 public:
  explicit Error(const std::string& message) : std::runtime_error(message) {}
};

inline void checkCuda(cudaError_t result, const char* expression,
                      const char* file, int line) {
  if (result == cudaSuccess) return;
  throw Error(std::string(file) + ":" + std::to_string(line) + ": " +
              expression + " failed: " + cudaGetErrorString(result));
}

inline void checkCu(CUresult result, const char* expression, const char* file,
                    int line) {
  if (result == CUDA_SUCCESS) return;
  const char* name = nullptr;
  const char* message = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &message);
  throw Error(std::string(file) + ":" + std::to_string(line) + ": " +
              expression + " failed: " + (name ? name : "CUDA_ERROR") +
              ": " + (message ? message : "unknown"));
}

inline void checkMpi(int result, const char* expression, const char* file,
                     int line) {
  if (result == MPI_SUCCESS) return;
  char message[MPI_MAX_ERROR_STRING] = {};
  int length = 0;
  MPI_Error_string(result, message, &length);
  throw Error(std::string(file) + ":" + std::to_string(line) + ": " +
              expression + " failed: " + std::string(message, length));
}

}  // namespace ce

#define CE_CUDA_CHECK(expression) \
  ::ce::checkCuda((expression), #expression, __FILE__, __LINE__)
#define CE_CU_CHECK(expression) \
  ::ce::checkCu((expression), #expression, __FILE__, __LINE__)
#define CE_MPI_CHECK(expression) \
  ::ce::checkMpi((expression), #expression, __FILE__, __LINE__)
