#pragma once

#include "ce/core/connection.hpp"

#include <mpi.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace ce {

enum class BufferKind : uint8_t {
  Input = 0,
  Output = 1,
  Scratch = 2,
  SendFifo = 3,
  RecvFifo = 4,
  Count = 5,
};

constexpr size_t BufferKindCount =
    static_cast<size_t>(BufferKind::Count);

struct BufferBinding {
  void* pointer = nullptr;
  size_t bytes = 0;
};

class Bootstrap {
 public:
  virtual ~Bootstrap() = default;
  virtual int rank() const = 0;
  virtual int size() const = 0;
  virtual void allGather(
      const void* local, size_t bytes, void* gathered) = 0;
  virtual void barrier() = 0;
};

class MemoryTable {
 public:
  MemoryTable();
  ~MemoryTable();
  MemoryTable(MemoryTable&&) noexcept;
  MemoryTable& operator=(MemoryTable&&) noexcept;

  MemoryTable(const MemoryTable&) = delete;
  MemoryTable& operator=(const MemoryTable&) = delete;

  void* pointer(int rank, BufferKind kind) const;
  size_t bytes(int rank, BufferKind kind) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit MemoryTable(std::unique_ptr<Impl> impl);
  friend class Communicator;
};

class Communicator {
 public:
  explicit Communicator(MPI_Comm communicator, int device = -1);
  explicit Communicator(
      std::shared_ptr<Bootstrap> bootstrap, int device = -1);
  ~Communicator();

  Communicator(const Communicator&) = delete;
  Communicator& operator=(const Communicator&) = delete;

  int rank() const;
  int size() const;
  int device() const;
  void barrier() const;

  std::unique_ptr<ConnectionSet> connect(size_t slotBytes) const;

  MemoryTable exchangeMemory(
      const std::array<BufferBinding, BufferKindCount>&
          localBuffers) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ce
