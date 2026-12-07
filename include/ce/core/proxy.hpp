#pragma once

#include "ce/core/connection.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ce {

struct ProxyMemoryRef {
  void* base = nullptr;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  bool fifo = false;
  // Number of receive steps that may be outstanding beyond recv.head.
  // This is meaningful only for a transfer destination.
  uint32_t receiveWindow = 0;
};

struct ProxyTransfer {
  int peer = -1;
  ProxyMemoryRef source;
  ProxyMemoryRef destination;
};

// One immutable, globally ordered list of CE copies. The GPU publishes one
// send step for every entry; the peer GPU consumes one matching recv step.
struct ProxyProgram {
  std::vector<ProxyTransfer> transfers;
};

class ProxyService {
 public:
  ProxyService(int device, ConnectionSet& connections);
  ~ProxyService();

  ProxyService(const ProxyService&) = delete;
  ProxyService& operator=(const ProxyService&) = delete;

  void start();
  void validateProgram(const ProxyProgram& program) const;
  void submit(std::shared_ptr<const ProxyProgram> program);
  void stop();
  void checkError() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ce
