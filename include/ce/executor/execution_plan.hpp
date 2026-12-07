#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace ce {

enum class BufferAliasing : unsigned char {
  Disjoint,
  Exact,
  Either,
};

class ExecutionPlan {
 public:
  explicit ExecutionPlan(const std::string& path);
  ~ExecutionPlan();

  ExecutionPlan(const ExecutionPlan&) = default;
  ExecutionPlan& operator=(const ExecutionPlan&) = default;
  ExecutionPlan(ExecutionPlan&&) noexcept = default;
  ExecutionPlan& operator=(ExecutionPlan&&) noexcept = default;

  const std::string& path() const;
  const std::string& name() const;
  const std::string& collective() const;
  BufferAliasing bufferAliasing() const;
  size_t minMessageSize() const;
  size_t maxMessageSize() const;
  int rankCount() const;
  int blockCount() const;
  int threadsPerBlock() const;
  bool matches(size_t messageBytes, int ranks) const;

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;

  friend class Executor;
  friend class PreparedExecution;
};

}  // namespace ce
