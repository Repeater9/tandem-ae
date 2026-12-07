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

void validate(const std::vector<int32_t>& output, int rank, int ranks,
              int iteration) {
  const int32_t rankSum = ranks * (ranks + 1) / 2;
  const size_t globalOffset = static_cast<size_t>(rank) * output.size();
  for (size_t index = 0; index < output.size(); ++index) {
    const int32_t expected =
        rankSum +
        ranks * (iteration * 31 +
                 static_cast<int32_t>((globalOffset + index) % 17));
    if (output[index] != expected)
      throw std::runtime_error(
          "localReduceScatter mismatch at output index " +
          std::to_string(index) + ": expected " +
          std::to_string(expected) + ", observed " +
          std::to_string(output[index]));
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
          "usage: local_reduce_scatter_test <plan.json> [input-bytes] "
          "[iterations]");
    const size_t inputBytes =
        argc >= 3 ? std::stoull(argv[2]) : size_t{1} << 20;
    const int iterations = argc == 4 ? std::stoi(argv[3]) : 2;
    if (inputBytes % (ranks * sizeof(int32_t)) != 0)
      throw std::runtime_error(
          "input bytes must divide into int32-aligned rank chunks");
    if (iterations <= 0)
      throw std::runtime_error("iterations must be positive");
    const size_t outputBytes = inputBytes / ranks;

    ce::ExecutionPlan plan(argv[1]);
    if (plan.collective() != "reducescatter" ||
        plan.rankCount() != ranks ||
        !plan.matches(inputBytes, ranks))
      throw std::runtime_error(
          "localReduceScatter plan does not match this invocation");
    if (plan.bufferAliasing() != ce::BufferAliasing::Disjoint)
      throw std::runtime_error(
          "ReduceScatter plan must require disjoint buffers");

    const char* sharedDevice = std::getenv("CE_TEST_SHARED_DEVICE");
    const int requestedDevice =
        sharedDevice ? std::stoi(sharedDevice) : -1;
    ce::Executor executor(
        MPI_COMM_WORLD,
        ce::evaluation::executorConfigFromEnvironment(),
        requestedDevice);
    CE_CUDA_CHECK(cudaSetDevice(executor.device()));

    int32_t* input = nullptr;
    CE_CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&input), inputBytes));
    bool rejectedOverlap = false;
    try {
      auto invalid = executor.prepare(
          plan, input, inputBytes, input, outputBytes,
          ce::DataType::Int32);
      (void)invalid;
    } catch (const ce::Error&) {
      rejectedOverlap = true;
    }
    if (!rejectedOverlap)
      throw std::runtime_error(
          "ReduceScatter accepted overlapping input/output buffers");
    int32_t* output = nullptr;
    CE_CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&output), outputBytes));
    cudaStream_t stream = nullptr;
    CE_CUDA_CHECK(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    initialize<<<64, 256, 0, stream>>>(
        input, inputBytes / sizeof(int32_t), rank, 0);
    CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    auto prepared = executor.prepare(
        plan, input, inputBytes, output, outputBytes,
        ce::DataType::Int32);

    std::vector<int32_t> host(outputBytes / sizeof(int32_t));
    for (int iteration = 0; iteration < iterations; ++iteration) {
      initialize<<<64, 256, 0, stream>>>(
          input, inputBytes / sizeof(int32_t), rank, iteration);
      prepared->execute(stream);
      CE_CUDA_CHECK(cudaStreamSynchronize(stream));
      CE_CUDA_CHECK(cudaMemcpy(host.data(), output, outputBytes,
                               cudaMemcpyDeviceToHost));
      validate(host, rank, ranks, iteration);
      CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    }

    prepared.reset();
    CE_CUDA_CHECK(cudaStreamDestroy(stream));
    CE_CUDA_CHECK(cudaFree(output));
    CE_CUDA_CHECK(cudaFree(input));
    if (rank == 0)
      std::cout << "PASS: planned out-of-place ReduceScatter NP"
                << ranks
                << ", " << inputBytes << " input bytes, "
                << iterations << " cached executions" << std::endl;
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
