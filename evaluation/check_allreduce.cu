#include "ce/core/error.hpp"
#include "ce/executor/execution_plan.hpp"
#include "ce/executor/executor.hpp"
#include "executor_config.hpp"

#include <cuda_runtime_api.h>
#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

__global__ void initialize(int32_t* buffer, size_t elements, int rank,
                           int iteration) {
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += blockDim.x * gridDim.x) {
    buffer[index] =
        rank + 1 + iteration * 31 + static_cast<int32_t>(index % 17);
  }
}

void validate(const std::vector<int32_t>& output, int ranks,
              int iteration) {
  const int32_t rankSum = ranks * (ranks + 1) / 2;
  for (size_t index = 0; index < output.size(); ++index) {
    const int32_t expected =
        rankSum + ranks *
                      (iteration * 31 +
                       static_cast<int32_t>(index % 17));
    if (output[index] != expected)
      throw std::runtime_error(
          "allreduce1 mismatch at index " +
          std::to_string(index) + ": expected " +
          std::to_string(expected) + ", observed " +
          std::to_string(output[index]));
  }
}

void validateInput(const std::vector<int32_t>& input, int rank,
                   int iteration) {
  for (size_t index = 0; index < input.size(); ++index) {
    const int32_t expected =
        rank + 1 + iteration * 31 +
        static_cast<int32_t>(index % 17);
    if (input[index] != expected)
      throw std::runtime_error(
          "allreduce1 modified out-of-place input at index " +
          std::to_string(index) + ": expected " +
          std::to_string(expected) + ", observed " +
          std::to_string(input[index]));
  }
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int localFailure = 0;
  try {
    int rank = 0;
    int ranks = 0;
    CE_MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    CE_MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &ranks));
    if (argc < 2 || argc > 4)
      throw std::runtime_error(
          "usage: allreduce1_test <plan.json> [bytes] [iterations]");
    const size_t bytes =
        argc >= 3 ? std::stoull(argv[2]) : size_t{1} << 20;
    const int iterations = argc == 4 ? std::stoi(argv[3]) : 2;
    if (bytes % sizeof(int32_t) != 0)
      throw std::runtime_error("message bytes must be int32 aligned");
    if (iterations <= 0)
      throw std::runtime_error("iterations must be positive");

    ce::ExecutionPlan plan(argv[1]);
    if (plan.collective() != "allreduce" ||
        plan.rankCount() != ranks ||
        !plan.matches(bytes, ranks))
      throw std::runtime_error(
          "allreduce1 plan does not match this invocation");
    const bool inPlace =
        plan.bufferAliasing() == ce::BufferAliasing::Exact;

    const char* sharedDevice = std::getenv("CE_TEST_SHARED_DEVICE");
    const int requestedDevice =
        sharedDevice ? std::stoi(sharedDevice) : -1;
    ce::Executor executor(
        MPI_COMM_WORLD,
        ce::evaluation::executorConfigFromEnvironment(),
        requestedDevice);
    CE_CUDA_CHECK(cudaSetDevice(executor.device()));
    int32_t* input = nullptr;
    int32_t* output = nullptr;
    CE_CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&input), bytes));
    if (inPlace) {
      output = input;
    } else {
      CE_CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void**>(&output), bytes));
    }
    cudaStream_t stream = nullptr;
    CE_CUDA_CHECK(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    initialize<<<64, 256, 0, stream>>>(
        input, bytes / sizeof(int32_t), rank, 0);
    CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    auto prepared = executor.prepare(
        plan, input, bytes, output, bytes, ce::DataType::Int32);

    std::vector<int32_t> hostOutput(bytes / sizeof(int32_t));
    std::vector<int32_t> hostInput;
    if (!inPlace) hostInput.resize(hostOutput.size());
    for (int iteration = 0; iteration < iterations; ++iteration) {
      initialize<<<64, 256, 0, stream>>>(
          input, hostOutput.size(), rank, iteration);
      if (!inPlace)
        CE_CUDA_CHECK(cudaMemsetAsync(output, 0xa5, bytes, stream));
      prepared->execute(stream);
      CE_CUDA_CHECK(cudaStreamSynchronize(stream));
      CE_CUDA_CHECK(cudaMemcpy(hostOutput.data(), output, bytes,
                               cudaMemcpyDeviceToHost));
      validate(hostOutput, ranks, iteration);
      if (!inPlace) {
        CE_CUDA_CHECK(cudaMemcpy(hostInput.data(), input, bytes,
                                 cudaMemcpyDeviceToHost));
        validateInput(hostInput, rank, iteration);
      }
      CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    }

    cudaStream_t wrongStream = nullptr;
    CE_CUDA_CHECK(cudaStreamCreateWithFlags(
        &wrongStream, cudaStreamNonBlocking));
    bool rejectedWrongStream = false;
    try {
      prepared->execute(wrongStream);
    } catch (const ce::Error&) {
      rejectedWrongStream = true;
    }
    CE_CUDA_CHECK(cudaStreamDestroy(wrongStream));
    if (!rejectedWrongStream)
      throw std::runtime_error(
          "prepared execution accepted a second CUDA stream");

    prepared.reset();
    CE_CUDA_CHECK(cudaStreamDestroy(stream));
    if (output != input) CE_CUDA_CHECK(cudaFree(output));
    CE_CUDA_CHECK(cudaFree(input));
    if (rank == 0) {
      if (sharedDevice)
        std::cout << "MODE: same-GPU multi-process emulation"
                  << std::endl;
      std::cout << "PASS: planned "
                << (inPlace ? "in-place" : "out-of-place")
                << " allreduce1 NP" << ranks << ", "
                << bytes << " bytes, " << iterations
                << " cached executions"
                << std::endl;
    }
  } catch (const std::exception& exception) {
    int rank = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::cerr << "rank " << rank << " FAIL: " << exception.what()
              << std::endl;
    localFailure = 1;
  }

  int globalFailure = 0;
  MPI_Allreduce(&localFailure, &globalFailure, 1, MPI_INT, MPI_MAX,
                MPI_COMM_WORLD);
  MPI_Finalize();
  return globalFailure;
}
