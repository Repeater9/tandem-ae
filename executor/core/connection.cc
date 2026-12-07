#include "ce/core/connection.hpp"

#include "ce/core/communicator.hpp"
#include "ce/core/error.hpp"

#include <cuda_runtime_api.h>

#if defined(CE_HAVE_GDRCOPY)
#include <gdrapi.h>
#endif

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace ce {
namespace {

struct SendTailRecord {
  ConnectionCounter tail;
};

struct RecvHeadRecord {
  ConnectionCounter head;
};

struct SendHeadRecord {
  ConnectionCounter head;
};

struct RecvTailRecord {
  ConnectionCounter tail;
};

struct SharedName {
  char text[128];
};

static_assert(sizeof(SendTailRecord) == ConnectionCacheLineBytes);
static_assert(sizeof(RecvHeadRecord) == ConnectionCacheLineBytes);
static_assert(sizeof(SendHeadRecord) == ConnectionCacheLineBytes);
static_assert(sizeof(RecvTailRecord) == ConnectionCacheLineBytes);

std::string makeSharedName(int rank) {
  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  char value[sizeof(SharedName::text)]{};
  const int length = std::snprintf(
      value, sizeof(value), "/ce_recv_%ld_%d_%lld",
      static_cast<long>(getpid()), rank,
      static_cast<long long>(stamp));
  if (length <= 0 ||
      static_cast<size_t>(length) >= sizeof(value))
    throw Error("failed to construct receive-connection shared name");
  return value;
}

void* mapShared(int fd, size_t bytes) {
  void* mapping =
      mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (mapping == MAP_FAILED)
    throw Error("failed to map receive-connection shared memory");
  return mapping;
}

enum class GdrMode : uint8_t { Host, Required, Auto };

GdrMode requestedGdrMode() {
  const char* value = std::getenv("CE_GDRCOPY");
  if (!value || std::strcmp(value, "0") == 0) return GdrMode::Host;
  if (std::strcmp(value, "1") == 0) return GdrMode::Required;
  if (std::strcmp(value, "auto") == 0) return GdrMode::Auto;
  throw Error("CE_GDRCOPY must be 0, 1, or auto");
}

}  // namespace

struct ConnectionSet::Impl {
  std::shared_ptr<Bootstrap> bootstrap;
  int rank = -1;
  int ranks = 0;
  int device = -1;
  size_t slotBytes = 0;
  size_t perDirectionFifoBytes = 0;
  bool useGdr = false;

  SendTailRecord* hostSendTails = nullptr;
  SendTailRecord* deviceSendTails = nullptr;

  int localRecvFd = -1;
  std::string localRecvName;
  RecvHeadRecord* localRecvHeads = nullptr;
  RecvHeadRecord* deviceRecvHeads = nullptr;
  RecvTailRecord* hostRecvTails = nullptr;
  size_t recvMappingBytes = 0;
  std::vector<int> remoteRecvFds;
  std::vector<RecvHeadRecord*> remoteRecvHeads;
  std::vector<RecvTailRecord*> remoteRecvTails;

  SendHeadRecord* hostSendHeads = nullptr;
  SendHeadRecord* deviceSendHeads = nullptr;
  RecvTailRecord* deviceRecvTails = nullptr;

#if defined(CE_HAVE_GDRCOPY)
  struct GdrAllocation {
    void* deviceBase = nullptr;
    void* deviceAligned = nullptr;
    void* mapping = nullptr;
    void* hostAligned = nullptr;
    size_t mapBytes = 0;
    gdr_mh_t memoryHandle{};
    bool pinned = false;
  };
  gdr_t gdr = nullptr;
  GdrAllocation gdrSendHeads;
  GdrAllocation gdrRecvTails;
#endif

  char* sendFifo = nullptr;
  char* recvFifo = nullptr;
  ConnectionDeviceHandle* deviceHandleArray = nullptr;
  ConnectionDeviceState* state = nullptr;
  std::vector<ConnectionProxyHandle> proxyHandles;

  Impl(std::shared_ptr<Bootstrap> source, int cudaDevice,
       size_t requestedSlotBytes)
      : bootstrap(std::move(source)),
        rank(bootstrap ? bootstrap->rank() : -1),
        ranks(bootstrap ? bootstrap->size() : 0),
        device(cudaDevice),
        slotBytes(requestedSlotBytes) {
    if (!bootstrap)
      throw Error("connection set requires a bootstrap");
    if (rank < 0 || rank >= ranks || ranks < 1 ||
        ranks > static_cast<int>(MaxConnectionRanks))
      throw Error("connection set rank count is out of range");
    if (slotBytes == 0 || slotBytes % 16 != 0)
      throw Error("connection FIFO slot size must be 16-byte aligned");

    CE_CUDA_CHECK(cudaSetDevice(device));
    perDirectionFifoBytes =
        static_cast<size_t>(ranks) * ConnectionDepth * slotBytes;

    try {
      selectControlBackend();
      allocateLocalSendTails();
      createLocalRecvHeadMapping();
      exchangeRecvHeadMappings();
      allocateFifosAndDeviceState();
      buildHandles();
      bootstrap->barrier();
    } catch (...) {
      cleanup(false);
      throw;
    }
  }

  ~Impl() { cleanup(true); }

  void selectControlBackend() {
    const GdrMode requested = requestedGdrMode();
    std::vector<GdrMode> modes(ranks);
    bootstrap->allGather(&requested, sizeof(requested), modes.data());
    for (const auto mode : modes) {
      if (mode != requested)
        throw Error("CE_GDRCOPY must have the same value on every rank");
    }
    if (requested == GdrMode::Host) return;

    uint8_t available = 0;
#if defined(CE_HAVE_GDRCOPY)
    try {
      gdr = gdr_open();
      if (!gdr) throw Error("gdr_open failed");
      allocateGdr(gdrSendHeads, sizeof(SendHeadRecord) * ranks);
      allocateGdr(gdrRecvTails, sizeof(RecvTailRecord) * ranks);
      available = 1;
    } catch (const Error& error) {
      std::fprintf(stderr, "Rank %d could not initialize GDRCopy: %s\n", rank, error.what());
    }
#endif
    std::vector<uint8_t> availability(ranks);
    bootstrap->allGather(&available, sizeof(available), availability.data());
    useGdr = std::all_of(availability.begin(), availability.end(),
                         [](uint8_t value) { return value != 0; });
    if (!useGdr) {
#if defined(CE_HAVE_GDRCOPY)
      releaseGdrMappings();
#endif
      if (requested == GdrMode::Required)
        throw Error("GDRCopy is unavailable on one or more ranks");
    }
    if (rank == 0 && requested == GdrMode::Auto)
      std::fprintf(stderr, "Tandem coordination: %s\n", useGdr ? "gdrcopy" : "mapped-host");
  }

  void allocateLocalSendTails() {
    CE_CUDA_CHECK(cudaHostAlloc(
        reinterpret_cast<void**>(&hostSendTails),
        sizeof(SendTailRecord) * ranks, cudaHostAllocMapped));
    std::memset(
        hostSendTails, 0, sizeof(SendTailRecord) * ranks);
    CE_CUDA_CHECK(cudaHostGetDevicePointer(
        reinterpret_cast<void**>(&deviceSendTails),
        hostSendTails, 0));
  }

  void createLocalRecvHeadMapping() {
    recvMappingBytes =
        (sizeof(RecvHeadRecord) + sizeof(RecvTailRecord)) * ranks;
    localRecvName = makeSharedName(rank);
    localRecvFd = shm_open(
        localRecvName.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (localRecvFd < 0)
      throw Error("failed to create receive-connection shared memory");
    if (ftruncate(localRecvFd,
                  static_cast<off_t>(recvMappingBytes)) != 0)
      throw Error("failed to size receive-connection shared memory");
    localRecvHeads = static_cast<RecvHeadRecord*>(
        mapShared(localRecvFd, recvMappingBytes));
    std::memset(localRecvHeads, 0, recvMappingBytes);
    hostRecvTails = reinterpret_cast<RecvTailRecord*>(
        reinterpret_cast<char*>(localRecvHeads) +
        sizeof(RecvHeadRecord) * ranks);
    CE_CUDA_CHECK(cudaHostRegister(
        localRecvHeads, recvMappingBytes,
        cudaHostRegisterMapped | cudaHostRegisterPortable));
    CE_CUDA_CHECK(cudaHostGetDevicePointer(
        reinterpret_cast<void**>(&deviceRecvHeads),
        localRecvHeads, 0));
  }

  void exchangeRecvHeadMappings() {
    SharedName local{};
    std::memcpy(local.text, localRecvName.c_str(),
                localRecvName.size() + 1);
    std::vector<SharedName> names(ranks);
    bootstrap->allGather(&local, sizeof(local), names.data());

    remoteRecvFds.assign(ranks, -1);
    remoteRecvHeads.assign(ranks, nullptr);
    remoteRecvTails.assign(ranks, nullptr);
    for (int peer = 0; peer < ranks; ++peer) {
      if (peer == rank) continue;
      if (names[peer].text[0] != '/')
        throw Error("peer receive-connection shared name is invalid");
      const int fd = shm_open(names[peer].text, O_RDWR, 0600);
      if (fd < 0)
        throw Error("failed to open peer receive-connection mapping");
      remoteRecvFds[peer] = fd;
      remoteRecvHeads[peer] =
          static_cast<RecvHeadRecord*>(
              mapShared(fd, recvMappingBytes));
      remoteRecvTails[peer] =
          reinterpret_cast<RecvTailRecord*>(
              reinterpret_cast<char*>(remoteRecvHeads[peer]) +
              sizeof(RecvHeadRecord) * ranks);
    }
  }

#if defined(CE_HAVE_GDRCOPY)
  void releaseGdrMappings() noexcept {
    auto releaseGdr = [this](GdrAllocation& allocation) {
      if (allocation.mapping)
        gdr_unmap(
            gdr, allocation.memoryHandle, allocation.mapping,
            allocation.mapBytes);
      if (allocation.pinned)
        gdr_unpin_buffer(gdr, allocation.memoryHandle);
      if (allocation.deviceBase) cudaFree(allocation.deviceBase);
      allocation = {};
    };
    releaseGdr(gdrRecvTails);
    releaseGdr(gdrSendHeads);
    if (gdr) gdr_close(gdr);
    gdr = nullptr;
  }

  void allocateGdr(GdrAllocation& allocation, size_t bytes) {
    constexpr size_t GpuPageBytes = 1UL << 16;
    const size_t mapBytes =
        (bytes + GpuPageBytes - 1) & ~(GpuPageBytes - 1);
    CE_CUDA_CHECK(cudaMalloc(
        &allocation.deviceBase, mapBytes + GpuPageBytes - 1));
    const uintptr_t aligned =
        (reinterpret_cast<uintptr_t>(allocation.deviceBase) +
         GpuPageBytes - 1) &
        ~(static_cast<uintptr_t>(GpuPageBytes) - 1);
    allocation.deviceAligned = reinterpret_cast<void*>(aligned);
    allocation.mapBytes = mapBytes;
    CE_CUDA_CHECK(cudaMemset(allocation.deviceAligned, 0, bytes));

    if (gdr_pin_buffer(
            gdr, static_cast<unsigned long>(aligned), mapBytes,
            0, 0, &allocation.memoryHandle) != 0)
      throw Error("GDRCopy failed to pin a local progress allocation");
    allocation.pinned = true;
    if (gdr_map(
            gdr, allocation.memoryHandle, &allocation.mapping,
            mapBytes) != 0)
      throw Error("GDRCopy failed to map a local progress allocation");
    gdr_info_t info{};
    if (gdr_get_info(gdr, allocation.memoryHandle, &info) != 0)
      throw Error("GDRCopy failed to query a local progress allocation");
    const ptrdiff_t offset =
        static_cast<ptrdiff_t>(info.va) -
        static_cast<ptrdiff_t>(aligned);
    allocation.hostAligned =
        static_cast<char*>(allocation.mapping) + offset;
  }
#endif

  void allocateFifosAndDeviceState() {
    if (useGdr) {
#if defined(CE_HAVE_GDRCOPY)
      deviceSendHeads =
          static_cast<SendHeadRecord*>(gdrSendHeads.deviceAligned);
      deviceRecvTails =
          static_cast<RecvTailRecord*>(gdrRecvTails.deviceAligned);
#endif
    } else {
      CE_CUDA_CHECK(cudaHostAlloc(
          reinterpret_cast<void**>(&hostSendHeads),
          sizeof(SendHeadRecord) * ranks, cudaHostAllocMapped));
      std::memset(hostSendHeads, 0, sizeof(SendHeadRecord) * ranks);
      CE_CUDA_CHECK(cudaHostGetDevicePointer(
          reinterpret_cast<void**>(&deviceSendHeads),
          hostSendHeads, 0));
      CE_CUDA_CHECK(cudaHostGetDevicePointer(
          reinterpret_cast<void**>(&deviceRecvTails),
          hostRecvTails, 0));
    }
    CE_CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&sendFifo),
        perDirectionFifoBytes));
    CE_CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&recvFifo),
        perDirectionFifoBytes));
    CE_CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&deviceHandleArray),
        sizeof(ConnectionDeviceHandle) * ranks));
    CE_CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&state),
        sizeof(ConnectionDeviceState)));
    CE_CUDA_CHECK(cudaMemset(state, 0, sizeof(ConnectionDeviceState)));
  }

  void buildHandles() {
    proxyHandles.resize(ranks);
    std::vector<ConnectionDeviceHandle> deviceHandles(ranks);
    const size_t peerFifoBytes = ConnectionDepth * slotBytes;
    for (int peer = 0; peer < ranks; ++peer) {
      if (peer == rank) continue;

      volatile uint64_t* localSendHead = nullptr;
      volatile uint64_t* localRecvTail = nullptr;
      if (!useGdr) {
        localSendHead = &hostSendHeads[peer].head.value;
      }
#if defined(CE_HAVE_GDRCOPY)
      if (useGdr) {
        localSendHead =
            &static_cast<SendHeadRecord*>(
                 gdrSendHeads.hostAligned)[peer].head.value;
        localRecvTail =
            &static_cast<RecvTailRecord*>(
                 gdrRecvTails.hostAligned)[peer].tail.value;
      }
#endif
      proxyHandles[peer] = {
          {&hostSendTails[peer].tail.value, localSendHead},
          {&remoteRecvHeads[peer][rank].head.value,
           &remoteRecvTails[peer][rank].tail.value,
           &hostRecvTails[peer].tail.value,
           localRecvTail}};

      deviceHandles[peer] = {
          &deviceSendHeads[peer].head.value,
          &deviceSendTails[peer].tail.value,
          &deviceRecvHeads[peer].head.value,
          &deviceRecvTails[peer].tail.value,
          sendFifo + static_cast<size_t>(peer) * peerFifoBytes,
          recvFifo + static_cast<size_t>(peer) * peerFifoBytes};
    }
    CE_CUDA_CHECK(cudaMemcpy(
        deviceHandleArray, deviceHandles.data(),
        sizeof(ConnectionDeviceHandle) * ranks,
        cudaMemcpyHostToDevice));
  }

  void cleanup(bool synchronizePeers) noexcept {
    if (device >= 0) cudaSetDevice(device);
    if (synchronizePeers && bootstrap) {
      try {
        bootstrap->barrier();
      } catch (...) {
      }
    }

    if (state) cudaFree(state);
    if (deviceHandleArray) cudaFree(deviceHandleArray);
    if (recvFifo) cudaFree(recvFifo);
    if (sendFifo) cudaFree(sendFifo);
#if defined(CE_HAVE_GDRCOPY)
    releaseGdrMappings();
#endif
    if (!useGdr)
    {
      if (hostSendHeads) cudaFreeHost(hostSendHeads);
    }
    state = nullptr;
    deviceHandleArray = nullptr;
    recvFifo = nullptr;
    sendFifo = nullptr;
    deviceRecvTails = nullptr;
    deviceSendHeads = nullptr;
    hostSendHeads = nullptr;

    if (localRecvHeads) {
      cudaHostUnregister(localRecvHeads);
      munmap(localRecvHeads, recvMappingBytes);
      localRecvHeads = nullptr;
      hostRecvTails = nullptr;
    }
    for (int peer = 0;
         peer < static_cast<int>(remoteRecvHeads.size()); ++peer) {
      if (remoteRecvHeads[peer])
        munmap(remoteRecvHeads[peer], recvMappingBytes);
      if (peer < static_cast<int>(remoteRecvFds.size()) &&
          remoteRecvFds[peer] >= 0)
        close(remoteRecvFds[peer]);
    }
    remoteRecvHeads.clear();
    remoteRecvTails.clear();
    remoteRecvFds.clear();

    if (localRecvFd >= 0) close(localRecvFd);
    localRecvFd = -1;
    if (!localRecvName.empty()) shm_unlink(localRecvName.c_str());
    localRecvName.clear();

    if (hostSendTails) cudaFreeHost(hostSendTails);
    hostSendTails = nullptr;
    deviceSendTails = nullptr;
  }
};

ConnectionSet::ConnectionSet(std::shared_ptr<Bootstrap> bootstrap,
                             int device, size_t slotBytes)
    : impl_(std::make_unique<Impl>(
          std::move(bootstrap), device, slotBytes)) {}

ConnectionSet::~ConnectionSet() = default;

int ConnectionSet::rank() const { return impl_->rank; }
int ConnectionSet::size() const { return impl_->ranks; }
int ConnectionSet::device() const { return impl_->device; }
size_t ConnectionSet::slotBytes() const { return impl_->slotBytes; }
bool ConnectionSet::gdrEnabled() const { return impl_->useGdr; }

const ConnectionProxyHandle& ConnectionSet::proxy(int peer) const {
  if (peer < 0 || peer >= impl_->ranks || peer == impl_->rank)
    throw Error("connection peer is invalid");
  return impl_->proxyHandles[peer];
}

const ConnectionDeviceHandle* ConnectionSet::deviceHandles() const {
  return impl_->deviceHandleArray;
}

ConnectionDeviceState* ConnectionSet::deviceState() const {
  return impl_->state;
}

void* ConnectionSet::sendFifo() const { return impl_->sendFifo; }
void* ConnectionSet::recvFifo() const { return impl_->recvFifo; }
size_t ConnectionSet::fifoBytes() const {
  return impl_->perDirectionFifoBytes;
}

}  // namespace ce
