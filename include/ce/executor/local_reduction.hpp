#pragma once

#include "ce/executor/executor.hpp"

namespace ce {

// A local sequence of disjoint reductions through the executor step loop.
// input holds steps * sources chunks and output holds steps chunks of bytes each.
class LocalReduction {
 public:
  LocalReduction(int steps, int sources, size_t bytes, int blocks, int threads,
                 DataType type, void* input, void* output);
  ~LocalReduction();
  void execute(cudaStream_t stream, uint64_t* timestamps = nullptr,
               const uint32_t* gate = nullptr, uint32_t* ready = nullptr);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}
