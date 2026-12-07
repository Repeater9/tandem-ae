#include "ce/core/proxy.hpp"

#include "ce/core/error.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace ce {
namespace {

constexpr uint64_t ProxyQueueCapacity = 256;
constexpr uint32_t ProxyEventCapacity = 8;

int mappedGpuNumaNode(int device, const char* mappingPath) {
  CUdevice cudaDevice;
  CE_CU_CHECK(cuDeviceGet(&cudaDevice, device));
  CUuuid uuid;
  CE_CU_CHECK(cuDeviceGetUuid(&uuid, cudaDevice));
  std::string uuidText = "GPU-";
  for (int index = 0; index < 16; ++index) {
    if (index == 4 || index == 6 || index == 8 || index == 10)
      uuidText += '-';
    char byte[3];
    std::snprintf(
        byte, sizeof(byte), "%02x",
        static_cast<unsigned char>(uuid.bytes[index]));
    uuidText += byte;
  }

  std::ifstream mapping(mappingPath);
  if (!mapping) throw Error("cannot open CE_GPU_NUMA_MAP");
  int node = -1;
  for (std::string line; std::getline(mapping, line);) {
    std::istringstream fields(line);
    std::string mappedUuid, extra;
    if (!(fields >> mappedUuid) || mappedUuid[0] == '#') continue;
    int mappedNode;
    if (!(fields >> mappedNode) || mappedNode < 0 || (fields >> extra))
      throw Error("CE_GPU_NUMA_MAP requires GPU_UUID NUMA_NODE per line");
    if (mappedUuid != uuidText) continue;
    if (node >= 0)
      throw Error("duplicate GPU UUID in CE_GPU_NUMA_MAP: " + uuidText);
    node = mappedNode;
  }
  if (mapping.bad()) throw Error("cannot read CE_GPU_NUMA_MAP");
  if (node < 0)
    throw Error("GPU UUID missing from CE_GPU_NUMA_MAP: " + uuidText);
  return node;
}

int gpuNumaNode(int device) {
  CUdevice cudaDevice;
  if (cuDeviceGet(&cudaDevice, device) == CUDA_SUCCESS) {
    int node = -1;
    if (cuDeviceGetAttribute(
            &node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
            cudaDevice) == CUDA_SUCCESS && node >= 0)
      return node;

    char pci[32] = {};
    if (cuDeviceGetPCIBusId(pci, sizeof(pci), cudaDevice) ==
        CUDA_SUCCESS) {
      for (char& character : pci)
        character = static_cast<char>(
            std::tolower(static_cast<unsigned char>(character)));
      std::ifstream input(
          std::string("/sys/bus/pci/devices/") + pci + "/numa_node");
      if (input >> node && node >= 0) return node;
    }
  }

  // A single-node host needs no GPU-specific topology information.
  std::ifstream online("/sys/devices/system/node/online");
  std::string nodes;
  if (online >> nodes &&
      nodes.find_first_not_of("0123456789") == std::string::npos)
    return std::stoi(nodes);
  return -1;
}

void bindProxyToGpuNumaNode(int device, int rank) {
  // Called only by the worker. Preserve the application's affinity and any
  // CPU restrictions inherited from its launcher.
  const char* mappingPath = std::getenv("CE_GPU_NUMA_MAP");
  const bool explicitPlacement = mappingPath && *mappingPath;
  try {
    const int node = explicitPlacement
        ? mappedGpuNumaNode(device, mappingPath) : gpuNumaNode(device);
    if (node < 0)
      throw Error("GPU-local NUMA node is unavailable");

    std::ifstream input(
        "/sys/devices/system/node/node" + std::to_string(node) +
        "/cpulist");
    std::string list;
    if (!(input >> list))
      throw Error("cannot read the GPU-local NUMA CPU list");

    cpu_set_t local, inherited, selected;
    CPU_ZERO(&local);
    std::istringstream ranges(list);
    for (std::string range; std::getline(ranges, range, ',');) {
      const size_t dash = range.find('-');
      const int first = std::stoi(range.substr(0, dash));
      const int last = dash == std::string::npos
          ? first : std::stoi(range.substr(dash + 1));
      if (first < 0 || last < first || last >= CPU_SETSIZE)
        throw Error("NUMA CPU list exceeds the supported affinity mask");
      for (int cpu = first; cpu <= last; ++cpu) CPU_SET(cpu, &local);
    }
    if (sched_getaffinity(0, sizeof(inherited), &inherited) != 0)
      throw Error(std::string("sched_getaffinity: ") + std::strerror(errno));
    CPU_AND(&selected, &local, &inherited);
    if (CPU_COUNT(&selected) == 0)
      throw Error(
          "inherited CPU affinity excludes GPU-local NUMA node " +
          std::to_string(node) +
          "; allow GPU-local CPUs in the launcher binding");
    if (sched_setaffinity(0, sizeof(selected), &selected) != 0)
      throw Error(std::string("sched_setaffinity: ") + std::strerror(errno));
  } catch (const std::exception& exception) {
    if (explicitPlacement)
      throw Error(
          std::string("cannot apply CE_GPU_NUMA_MAP: ") + exception.what());
    std::fprintf(
        stderr,
        "CE proxy rank %d GPU %d: keeping inherited CPU affinity (%s)\n",
        rank, device, exception.what());
  }
}

inline void cpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

uint64_t loadAcquire(const uint64_t* pointer) {
  return __atomic_load_n(pointer, __ATOMIC_ACQUIRE);
}

uint64_t loadRelaxed(const uint64_t* pointer) {
  return __atomic_load_n(pointer, __ATOMIC_RELAXED);
}

void storeRelaxed(volatile uint64_t* pointer, uint64_t value) {
  __atomic_store_n(pointer, value, __ATOMIC_RELAXED);
}

inline void wcStoreFence() {
#if defined(__x86_64__) || defined(__i386__)
  _mm_sfence();
#elif defined(__aarch64__)
  std::atomic_thread_fence(std::memory_order_release);
#else
  std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

uint32_t gdrMaxInflight() {
  const char* value = std::getenv("CE_GDR_MAX_INFLIGHT");
  if (!value || value[0] == '\0') return ProxyEventCapacity;
  errno = 0;
  char* end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (errno != 0 || end == value || *end != '\0' ||
      parsed < 1 || parsed > ProxyEventCapacity)
    throw Error("CE_GDR_MAX_INFLIGHT must be in [1, 8]");
  return static_cast<uint32_t>(parsed);
}

uint64_t gdrQueryIntervalNs() {
  const char* value = std::getenv("CE_GDR_QUERY_INTERVAL_NS");
  if (!value || value[0] == '\0') return 0;
  errno = 0;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  if (errno != 0 || end == value || *end != '\0' ||
      parsed > 1000000000ULL)
    throw Error(
        "CE_GDR_QUERY_INTERVAL_NS must be in [0, 1000000000]");
  return static_cast<uint64_t>(parsed);
}

}  // namespace

struct ProxyService::Impl {
  explicit Impl(int cudaDevice, ConnectionSet& connectionSet)
      : device(cudaDevice),
        connections(connectionSet),
        useGdr(connections.gdrEnabled()),
        maxInflight(gdrMaxInflight()),
        queryInterval(gdrQueryIntervalNs()) {
    if (connections.device() != device)
      throw Error("proxy and connections belong to different devices");
    CE_CUDA_CHECK(cudaSetDevice(device));
    CE_CUDA_CHECK(cudaStreamCreateWithFlags(
        &stream, cudaStreamNonBlocking));
    for (uint32_t index = 0; index < maxInflight; ++index)
      CE_CUDA_CHECK(cudaEventCreateWithFlags(
          &events[index].event, cudaEventDisableTiming));
  }

  void validateProgram(const ProxyProgram& program) const {
    for (const ProxyTransfer& transfer : program.transfers) {
      if (transfer.peer < 0 ||
          transfer.peer >= connections.size() ||
          transfer.peer == connections.rank())
        throw Error("proxy transfer peer is invalid");
      if (!transfer.source.base || !transfer.destination.base ||
          transfer.source.bytes == 0 ||
          transfer.source.bytes != transfer.destination.bytes)
        throw Error("proxy transfer memory range is invalid");
      if (transfer.destination.receiveWindow == 0)
        throw Error("proxy transfer receive window is zero");
      if ((transfer.source.fifo || transfer.destination.fifo) &&
          transfer.source.bytes > connections.slotBytes())
        throw Error("proxy FIFO transfer exceeds one slot");
    }
  }

  ~Impl() {
    try {
      stop();
    } catch (...) {
    }
    if (device >= 0) cudaSetDevice(device);
    for (EventSlot& slot : events) {
      if (slot.event) cudaEventDestroy(slot.event);
    }
    if (stream) cudaStreamDestroy(stream);
  }

  int device = -1;
  ConnectionSet& connections;
  cudaStream_t stream = nullptr;
  bool useGdr = false;
  uint32_t maxInflight = 0;
  std::chrono::nanoseconds queryInterval{0};
  std::chrono::steady_clock::time_point nextEventQuery{};

  struct EventSlot {
    cudaEvent_t event = nullptr;
    int peer = -1;
    uint64_t target = 0;
    bool active = false;
  };
  std::array<EventSlot, ProxyEventCapacity> events{};
  uint64_t eventIssued = 0;
  uint64_t eventCompleted = 0;
  uint32_t outstanding = 0;
  std::array<uint64_t, MaxConnectionRanks> recvPublished{};

  alignas(128) std::atomic<uint64_t> queueHead{0};
  alignas(128) std::atomic<uint64_t> queueTail{0};
  std::array<
      std::shared_ptr<const ProxyProgram>,
      ProxyQueueCapacity> queue{};

  std::array<uint64_t, MaxConnectionRanks> sendIssued{};

  std::atomic<bool> running{false};
  std::atomic<bool> started{false};
  std::thread worker;
  mutable std::mutex errorMutex;
  std::string error;

  void setError(const std::string& message) {
    std::lock_guard<std::mutex> lock(errorMutex);
    if (error.empty()) error = message;
  }

  void checkError() const {
    std::lock_guard<std::mutex> lock(errorMutex);
    if (!error.empty())
      throw Error("proxy failed: " + error);
  }

  char* resolve(const ProxyMemoryRef& reference,
                uint64_t zeroBasedStep) const {
    uint64_t offset = reference.offset;
    if (reference.fifo)
      offset +=
          (zeroBasedStep % ConnectionDepth) *
          connections.slotBytes();
    return static_cast<char*>(reference.base) + offset;
  }

  bool issue(
      const ProxyProgram& program, uint64_t transferIndex) {
    if (outstanding == maxInflight)
      return false;

    const ProxyTransfer& transfer =
        program.transfers[transferIndex];
    const int peer = transfer.peer;
    const uint64_t zeroBasedStep = sendIssued[peer];
    const uint64_t target = zeroBasedStep + 1;
    const ConnectionProxyHandle& connection =
        connections.proxy(peer);

    if (loadAcquire(connection.send.tail) < target)
      return false;
    const uint64_t released = loadAcquire(connection.recv.head);
    // Initial free storage is represented by the receive window, not by
    // pre-advancing recv.head. recv.head always remains consumed progress.
    if (target > released &&
        target - released > transfer.destination.receiveWindow)
      return false;

    CE_CUDA_CHECK(cudaMemcpyAsync(
        resolve(transfer.destination, zeroBasedStep),
        resolve(transfer.source, zeroBasedStep),
        transfer.source.bytes, cudaMemcpyDeviceToDevice, stream));

    EventSlot& slot = events[eventIssued % maxInflight];
    if (slot.active)
      throw Error("completion event slot reused while active");
    CE_CUDA_CHECK(cudaEventRecord(slot.event, stream));
    slot.peer = peer;
    slot.target = target;
    slot.active = true;
    ++eventIssued;
    ++outstanding;

    sendIssued[peer] = target;
    return true;
  }

  bool retireCompletions() {
    if (outstanding == 0) return false;
    if (queryInterval.count() != 0 &&
        std::chrono::steady_clock::now() < nextEventQuery)
      return false;
    bool progressed = false;
    while (outstanding != 0) {
      EventSlot& slot = events[eventCompleted % maxInflight];
      if (!slot.active)
        throw Error("completion event order is corrupt");
      const cudaError_t status = cudaEventQuery(slot.event);
      if (status == cudaErrorNotReady) {
        if (queryInterval.count() != 0)
          nextEventQuery =
              std::chrono::steady_clock::now() + queryInterval;
        break;
      }
      if (status != cudaSuccess)
        throw Error(
            std::string("CUDA event query failed: ") +
            cudaGetErrorString(status));

      const ConnectionProxyHandle& connection =
          connections.proxy(slot.peer);
      storeRelaxed(connection.recv.remoteTail, slot.target);
      if (useGdr) {
        *connection.send.head = slot.target;
        wcStoreFence();
      } else {
        storeRelaxed(connection.send.head, slot.target);
      }

      slot.active = false;
      ++eventCompleted;
      --outstanding;
      progressed = true;
    }
    return progressed;
  }

  bool relayReceiveCompletions() {
    if (!useGdr) return false;
    bool wrote = false;
    for (int peer = 0; peer < connections.size(); ++peer) {
      if (peer == connections.rank()) continue;
      const ConnectionProxyHandle& connection =
          connections.proxy(peer);
      const uint64_t completed =
          loadRelaxed(connection.recv.localTail);
      if (completed > recvPublished[peer]) {
        *connection.recv.localGdrTail = completed;
        recvPublished[peer] = completed;
        wrote = true;
      }
    }
    if (wrote) wcStoreFence();
    return wrote;
  }

  void run() {
    try {
      CE_CUDA_CHECK(cudaSetDevice(device));
      pthread_setname_np(pthread_self(), "ce-proxy");
      bindProxyToGpuNumaNode(device, connections.rank());
      auto captureMode = cudaStreamCaptureModeRelaxed;
      CE_CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(
          &captureMode));
      started.store(true, std::memory_order_release);

      uint64_t activeQueuePosition = 0;
      uint64_t issuedInExecution = 0;
      std::shared_ptr<const ProxyProgram> activeProgram;
      bool active = false;

      for (;;) {
        bool progressed = false;
        progressed |= retireCompletions();
        progressed |= relayReceiveCompletions();

        if (!active) {
          const uint64_t head =
              queueHead.load(std::memory_order_relaxed);
          const uint64_t tail =
              queueTail.load(std::memory_order_acquire);
          if (head != tail) {
            activeQueuePosition = head;
            activeProgram = std::move(
                queue[head % ProxyQueueCapacity]);
            if (!activeProgram)
              throw Error("proxy queue contains a null program");
            issuedInExecution = 0;
            active = true;
            progressed = true;
          }
        }

        if (active &&
            issuedInExecution < activeProgram->transfers.size() &&
            issue(*activeProgram, issuedInExecution)) {
          ++issuedInExecution;
          progressed = true;
        }

        if (active &&
            issuedInExecution == activeProgram->transfers.size()) {
          queueHead.store(
              activeQueuePosition + 1, std::memory_order_release);
          active = false;
          activeProgram.reset();
          progressed = true;
        }

        if (!running.load(std::memory_order_acquire)) {
          if (!active &&
              queueHead.load(std::memory_order_relaxed) ==
                  queueTail.load(std::memory_order_acquire) &&
              outstanding == 0)
            break;
        }
        if (!progressed) cpuRelax();
      }
    } catch (const std::exception& exception) {
      setError(exception.what());
      running.store(false, std::memory_order_release);
      started.store(true, std::memory_order_release);
    }
  }

  void start() {
    if (running.exchange(true, std::memory_order_acq_rel))
      return;
    worker = std::thread([this] { run(); });
    while (!started.load(std::memory_order_acquire))
      cpuRelax();
    checkError();
  }

  void submit(std::shared_ptr<const ProxyProgram> program) {
    if (!program)
      throw Error("cannot submit a null proxy program");
    checkError();
    if (!running.load(std::memory_order_acquire))
      throw Error("proxy is not running");
    const uint64_t tail =
        queueTail.load(std::memory_order_relaxed);
    while (tail -
               queueHead.load(std::memory_order_acquire) >=
           ProxyQueueCapacity) {
      checkError();
      cpuRelax();
    }
    queue[tail % ProxyQueueCapacity] = std::move(program);
    queueTail.store(tail + 1, std::memory_order_release);
  }

  void stop() {
    if (!running.exchange(false, std::memory_order_acq_rel) &&
        !worker.joinable())
      return;
    if (worker.joinable()) worker.join();
    started.store(false, std::memory_order_release);
    if (stream) CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    checkError();
  }
};

ProxyService::ProxyService(
    int device, ConnectionSet& connections)
    : impl_(std::make_unique<Impl>(device, connections)) {}

ProxyService::~ProxyService() = default;

void ProxyService::start() { impl_->start(); }
void ProxyService::validateProgram(
    const ProxyProgram& program) const {
  impl_->validateProgram(program);
}
void ProxyService::submit(
    std::shared_ptr<const ProxyProgram> program) {
  impl_->submit(std::move(program));
}
void ProxyService::stop() { impl_->stop(); }
void ProxyService::checkError() const { impl_->checkError(); }

}  // namespace ce
