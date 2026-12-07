#include "ce/core/communicator.hpp"

#include "ce/core/error.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace ce {
namespace {

struct MemoryDescriptor {
  uint64_t present;
  uint64_t allocationBytes;
  uint64_t logicalOffset;
  uint64_t logicalBytes;
  cudaIpcMemHandle_t handle;
};

struct OpenedAllocation {
  cudaIpcMemHandle_t handle;
  void* pointer;
};

bool sameHandle(const cudaIpcMemHandle_t& left,
                const cudaIpcMemHandle_t& right) {
  return std::memcmp(&left, &right, sizeof(left)) == 0;
}

bool mpiCanSynchronize() {
  int initialized = 0;
  int finalized = 0;
  MPI_Initialized(&initialized);
  if (initialized) MPI_Finalized(&finalized);
  return initialized && !finalized;
}

class MpiBootstrap final : public Bootstrap {
 public:
  explicit MpiBootstrap(MPI_Comm source) {
    CE_MPI_CHECK(MPI_Comm_dup(source, &communicator_));
    CE_MPI_CHECK(MPI_Comm_rank(communicator_, &rank_));
    CE_MPI_CHECK(MPI_Comm_size(communicator_, &size_));
  }

  ~MpiBootstrap() override {
    if (communicator_ != MPI_COMM_NULL && mpiCanSynchronize())
      MPI_Comm_free(&communicator_);
  }

  int rank() const override { return rank_; }
  int size() const override { return size_; }

  void allGather(
      const void* local, size_t bytes, void* gathered) override {
    if (bytes > static_cast<size_t>(std::numeric_limits<int>::max()))
      throw Error("bootstrap all-gather payload exceeds MPI int range");
    CE_MPI_CHECK(MPI_Allgather(
        local, static_cast<int>(bytes), MPI_BYTE, gathered,
        static_cast<int>(bytes), MPI_BYTE, communicator_));
  }

  void barrier() override {
    CE_MPI_CHECK(MPI_Barrier(communicator_));
  }

 private:
  MPI_Comm communicator_ = MPI_COMM_NULL;
  int rank_ = -1;
  int size_ = 0;
};

}  // namespace

struct Communicator::Impl {
  std::shared_ptr<Bootstrap> bootstrap;
  int rank = -1;
  int size = 0;
  int device = -1;

  Impl(std::shared_ptr<Bootstrap> source, int requestedDevice)
      : bootstrap(std::move(source)) {
    if (!bootstrap)
      throw Error("communicator bootstrap is null");
    rank = bootstrap->rank();
    size = bootstrap->size();
    if (rank < 0 || rank >= size || size < 1)
      throw Error("communicator bootstrap rank/size is invalid");

    int deviceCount = 0;
    CE_CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0)
      throw Error("no CUDA device is visible");
    device = requestedDevice >= 0 ? requestedDevice : rank;
    if (device < 0 || device >= deviceCount)
      throw Error(
          "MPI rank " + std::to_string(rank) +
          " has no matching visible CUDA device");
    CE_CUDA_CHECK(cudaSetDevice(device));
  }

  ~Impl() {
    if (device >= 0) cudaSetDevice(device);
    if (bootstrap) {
      try {
        bootstrap->barrier();
      } catch (...) {
      }
    }
  }
};

struct MemoryTable::Impl {
  std::shared_ptr<Bootstrap> bootstrap;
  int device = -1;
  int ranks = 0;
  std::vector<void*> pointers;
  std::vector<size_t> sizes;
  std::vector<OpenedAllocation> openedAllocations;

  ~Impl() {
    if (device >= 0) cudaSetDevice(device);
    if (bootstrap) {
      try {
        bootstrap->barrier();
      } catch (...) {
      }
    }
    for (const OpenedAllocation& allocation : openedAllocations)
      if (allocation.pointer)
        cudaIpcCloseMemHandle(allocation.pointer);
  }
};

MemoryTable::MemoryTable() = default;
MemoryTable::~MemoryTable() = default;
MemoryTable::MemoryTable(MemoryTable&&) noexcept = default;
MemoryTable& MemoryTable::operator=(MemoryTable&&) noexcept = default;

MemoryTable::MemoryTable(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

void* MemoryTable::pointer(int rank, BufferKind kind) const {
  const size_t kindIndex = static_cast<size_t>(kind);
  if (!impl_ || rank < 0 || rank >= impl_->ranks)
    throw Error("memory table rank is out of range");
  if (kindIndex >= BufferKindCount)
    throw Error("memory table buffer kind is out of range");
  const size_t index =
      static_cast<size_t>(rank) * BufferKindCount + kindIndex;
  return impl_->pointers[index];
}

size_t MemoryTable::bytes(int rank, BufferKind kind) const {
  const size_t kindIndex = static_cast<size_t>(kind);
  if (!impl_ || rank < 0 || rank >= impl_->ranks)
    throw Error("memory table rank is out of range");
  if (kindIndex >= BufferKindCount)
    throw Error("memory table buffer kind is out of range");
  const size_t index =
      static_cast<size_t>(rank) * BufferKindCount + kindIndex;
  return impl_->sizes[index];
}

Communicator::Communicator(MPI_Comm communicator, int device)
    : Communicator(
          std::make_shared<MpiBootstrap>(communicator), device) {}

Communicator::Communicator(
    std::shared_ptr<Bootstrap> bootstrap, int device)
    : impl_(std::make_unique<Impl>(
          std::move(bootstrap), device)) {}

Communicator::~Communicator() = default;

int Communicator::rank() const { return impl_->rank; }
int Communicator::size() const { return impl_->size; }
int Communicator::device() const { return impl_->device; }
void Communicator::barrier() const { impl_->bootstrap->barrier(); }

std::unique_ptr<ConnectionSet> Communicator::connect(
    size_t slotBytes) const {
  CE_CUDA_CHECK(cudaSetDevice(impl_->device));
  return std::unique_ptr<ConnectionSet>(
      new ConnectionSet(
          impl_->bootstrap, impl_->device, slotBytes));
}

MemoryTable Communicator::exchangeMemory(
    const std::array<BufferBinding, BufferKindCount>&
        localBuffers) const {
  CE_CUDA_CHECK(cudaSetDevice(impl_->device));

  std::array<MemoryDescriptor, BufferKindCount> localDescriptors{};
  for (size_t kind = 0; kind < BufferKindCount; ++kind) {
    const BufferBinding& binding = localBuffers[kind];
    if (!binding.pointer || binding.bytes == 0) continue;

    CUdeviceptr allocationBase = 0;
    size_t allocationBytes = 0;
    CE_CU_CHECK(cuMemGetAddressRange(
        &allocationBase, &allocationBytes,
        reinterpret_cast<CUdeviceptr>(binding.pointer)));
    const CUdeviceptr logical =
        reinterpret_cast<CUdeviceptr>(binding.pointer);
    if (logical < allocationBase ||
        binding.bytes >
            allocationBytes - (logical - allocationBase))
      throw Error("buffer binding exceeds its CUDA allocation");

    MemoryDescriptor& descriptor = localDescriptors[kind];
    descriptor.present = 1;
    descriptor.allocationBytes = allocationBytes;
    descriptor.logicalOffset = logical - allocationBase;
    descriptor.logicalBytes = binding.bytes;
    CE_CUDA_CHECK(cudaIpcGetMemHandle(
        &descriptor.handle,
        reinterpret_cast<void*>(allocationBase)));
  }

  std::vector<MemoryDescriptor> descriptors(
      static_cast<size_t>(impl_->size) * BufferKindCount);
  impl_->bootstrap->allGather(
      localDescriptors.data(), sizeof(localDescriptors),
      descriptors.data());

  auto table = std::make_unique<MemoryTable::Impl>();
  table->bootstrap = impl_->bootstrap;
  table->device = impl_->device;
  table->ranks = impl_->size;
  table->pointers.resize(
      static_cast<size_t>(impl_->size) * BufferKindCount, nullptr);
  table->sizes.resize(
      static_cast<size_t>(impl_->size) * BufferKindCount, 0);

  for (int owner = 0; owner < impl_->size; ++owner) {
    for (size_t kind = 0; kind < BufferKindCount; ++kind) {
      const size_t index =
          static_cast<size_t>(owner) * BufferKindCount + kind;
      const MemoryDescriptor& descriptor = descriptors[index];
      if (!descriptor.present) continue;

      void* allocation = nullptr;
      if (owner == impl_->rank) {
        allocation =
            static_cast<char*>(localBuffers[kind].pointer) -
            descriptor.logicalOffset;
      } else {
        const auto found = std::find_if(
            table->openedAllocations.begin(),
            table->openedAllocations.end(),
            [&](const OpenedAllocation& item) {
              return sameHandle(item.handle, descriptor.handle);
            });
        if (found != table->openedAllocations.end()) {
          allocation = found->pointer;
        } else {
          CE_CUDA_CHECK(cudaIpcOpenMemHandle(
              &allocation, descriptor.handle,
              cudaIpcMemLazyEnablePeerAccess));
          table->openedAllocations.push_back(
              {descriptor.handle, allocation});
        }
      }

      table->pointers[index] =
          static_cast<char*>(allocation) +
          descriptor.logicalOffset;
      table->sizes[index] = descriptor.logicalBytes;
    }
  }

  return MemoryTable(std::move(table));
}

}  // namespace ce
