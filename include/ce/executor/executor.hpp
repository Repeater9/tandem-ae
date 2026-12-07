#pragma once

#include "ce/executor/execution_plan.hpp"

#include <cuda_runtime_api.h>
#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ce {

class Bootstrap;

enum class DataType : unsigned char {
  Float16,
  BFloat16,
  Float32,
  Int32,
};

struct ExecutorConfig {
  size_t fifoSlotBytes = 0;
  size_t scratchBytes = 0;
  size_t executionSharedMemoryBytes = 0;
};

class PreparedExecution {
 public:
  ~PreparedExecution();

  PreparedExecution(const PreparedExecution&) = delete;
  PreparedExecution& operator=(const PreparedExecution&) = delete;

  void execute(cudaStream_t stream);
  const ExecutionPlan& plan() const;
  size_t inputBytes() const;
  size_t outputBytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit PreparedExecution(std::unique_ptr<Impl> impl);
  friend class Executor;
};

class Executor {
 public:
  explicit Executor(
      MPI_Comm communicator, ExecutorConfig config,
      int device = -1);
  explicit Executor(
      std::shared_ptr<Bootstrap> bootstrap,
      ExecutorConfig config,
      int device = -1);
  ~Executor();

  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;

  std::unique_ptr<PreparedExecution> prepare(
      const ExecutionPlan& plan, void* input, size_t inputBytes,
      void* output, size_t outputBytes, DataType dataType);

  int rank() const;
  int size() const;
  int device() const;

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
  friend class PreparedExecution;
};

}  // namespace ce
