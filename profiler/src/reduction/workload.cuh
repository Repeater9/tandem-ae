#pragma once
#include "ce/core/error.hpp"
#include "ce/executor/local_reduction.hpp"
#include "activity_collector.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>


namespace {
constexpr size_t MaxSteps = 4;

class DeviceAllocation {
 public:
  explicit DeviceAllocation(size_t bytes) {
    CE_CUDA_CHECK(cudaMalloc(&pointer_, bytes));
  }

  ~DeviceAllocation() {
    if (pointer_) cudaFree(pointer_);
  }

  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;

  void* get() const { return pointer_; }

 private:
  void* pointer_ = nullptr;
};

template <typename T>
__device__ T fromInteger(int value);

template <>
__device__ int32_t fromInteger<int32_t>(int value) {
  return value;
}

template <>
__device__ float fromInteger<float>(int value) {
  return static_cast<float>(value);
}

template <>
__device__ half fromInteger<half>(int value) {
  return __int2half_rn(value);
}

template <>
__device__ __nv_bfloat16 fromInteger<__nv_bfloat16>(
    int value) {
  return __int2bfloat16_rn(value);
}

template <typename T>
__device__ bool equalsInteger(T value, int expected);

template <>
__device__ bool equalsInteger<int32_t>(
    int32_t value, int expected) {
  return value == expected;
}

template <>
__device__ bool equalsInteger<float>(
    float value, int expected) {
  return value == static_cast<float>(expected);
}

template <>
__device__ bool equalsInteger<half>(
    half value, int expected) {
  return __half2float(value) == static_cast<float>(expected);
}

template <>
__device__ bool equalsInteger<__nv_bfloat16>(
    __nv_bfloat16 value, int expected) {
  return __bfloat162float(value) ==
         static_cast<float>(expected);
}

template <typename T>
__global__ void initializeInput(
    T* input, size_t reductionElements, int sources) {
  const size_t elements =
      MaxSteps * static_cast<size_t>(sources) *
      reductionElements;
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += gridDim.x * blockDim.x) {
    const size_t chunk = index / reductionElements;
    input[index] =
        fromInteger<T>(static_cast<int>(chunk % sources + 1));
  }
}

template <typename T>
__global__ void initializeOutput(
    T* output, size_t elements) {
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += gridDim.x * blockDim.x)
    output[index] = fromInteger<T>(-1);
}

template <typename T>
__global__ void validateOutput(
    const T* output, size_t reductionElements,
    int expected, unsigned long long* errors) {
  const size_t elements = MaxSteps * reductionElements;
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += gridDim.x * blockDim.x) {
    if (!equalsInteger(output[index], expected))
      atomicAdd(errors, 1ULL);
  }
}

template <typename T>
void initializeAndValidate(
    void* input, void* output, void* errors,
    size_t reductionElements, int sources,
    cudaStream_t stream, ce::LocalReduction& t4) {
  initializeInput<<<256, 256, 0, stream>>>(
      static_cast<T*>(input), reductionElements, sources);
  initializeOutput<<<256, 256, 0, stream>>>(
      static_cast<T*>(output), MaxSteps * reductionElements);
  CE_CUDA_CHECK(cudaStreamSynchronize(stream));
  t4.execute(stream);
  CE_CUDA_CHECK(cudaMemsetAsync(
      errors, 0, sizeof(unsigned long long), stream));
  const int expected = sources * (sources + 1) / 2;
  validateOutput<<<256, 256, 0, stream>>>(
      static_cast<const T*>(output), reductionElements,
      expected, static_cast<unsigned long long*>(errors));
}

std::vector<std::string> splitTabs(const std::string& line) {
  std::vector<std::string> fields;
  std::istringstream input(line);
  std::string field;
  while (std::getline(input, field, '\t'))
    fields.push_back(field);
  return fields;
}

}
