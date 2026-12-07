#include "activity_collector.hpp"
#include "driver_clock.hpp"

#include <cuda_runtime.h>
#include <cuda.h>
#if defined(CE_HAVE_GDRCOPY)
#include <gdrapi.h>
#endif
#include <mpi.h>

#include <immintrin.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <linux/mempolicy.h>
#include <numeric>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <vector>

#define CUDA_CHECK(call) do {                                                \
  cudaError_t status_ = (call);                                              \
  if (status_ != cudaSuccess) {                                              \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                 cudaGetErrorString(status_));                               \
    MPI_Abort(MPI_COMM_WORLD, 1);                                            \
  }                                                                          \
} while (0)

#define MPI_CHECK(call) do {                                                 \
  int status_ = (call);                                                      \
  if (status_ != MPI_SUCCESS) {                                              \
    std::fprintf(stderr, "MPI error %s:%d: %d\n", __FILE__, __LINE__,       \
                 status_);                                                   \
    MPI_Abort(MPI_COMM_WORLD, 1);                                            \
  }                                                                          \
} while (0)

#define DRIVER_CHECK(call) do {                                              \
  CUresult status_ = (call);                                                 \
  if (status_ != CUDA_SUCCESS) {                                             \
    const char* message_ = nullptr;                                          \
    cuGetErrorString(status_, &message_);                                    \
    std::fprintf(stderr, "CUDA driver error %s:%d: %s\n", __FILE__, __LINE__, \
                 message_ ? message_ : "unknown");                          \
    MPI_Abort(MPI_COMM_WORLD, 1);                                            \
  }                                                                         \
} while (0)

namespace {

enum class Backend { Host, Gdr };

struct Config {
  int warmup = 10;
  int iterations = 100;
  int counterIterations = 2048;
  int batches = 8;
  size_t minBytes = 1UL << 10;
  size_t maxBytes = 1UL << 28;
  std::string outputDirectory;
  Backend backend = Backend::Gdr;
  bool countersOnly = false;
};

struct alignas(128) SharedCounter {
  uint64_t value;
  unsigned char padding[128 - sizeof(uint64_t)];
};

struct SharedRelay {
  SharedCounter completion;
  SharedCounter ack;
  SharedCounter recvHead;
  SharedCounter request;
  SharedCounter ready;
};

struct ReceiverSample {
  uint64_t relayObserveNs = 0;
  uint64_t publishBeginNs = 0;
  uint64_t publishEndNs = 0;
  uint64_t gpuGlobaltimerNs = 0;
};

struct SenderSample {
  uint64_t apiBeginNs = 0;
  uint64_t apiEndNs = 0;
  uint64_t querySuccessNs = 0;
  uint64_t successfulQueryApiNs = 0;
  uint64_t notReadyCount = 0;
  uint64_t notReadyApiNs = 0;
  uint64_t recvPublishBeginNs = 0;
  uint64_t recvPublishEndNs = 0;
  uint64_t sendPublishBeginNs = 0;
  uint64_t sendPublishEndNs = 0;
  uint64_t sendHeadGpuGlobaltimerNs = 0;
};

using ClockPair = NV2080_CTRL_TIMER_GPU_CPU_TIME_SAMPLE;

struct ClockWindow {
  ClockPair before{}, check{}, after{};
  long double cpu(uint64_t gpu) const {
    if (after.gpuTime <= before.gpuTime || after.cpuTime <= before.cpuTime ||
        gpu < before.gpuTime || gpu > after.gpuTime) {
      std::fprintf(stderr, "GPU timestamp outside driver reference interval\n");
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return before.cpuTime + static_cast<long double>(gpu - before.gpuTime) *
        (after.cpuTime - before.cpuTime) / (after.gpuTime - before.gpuTime);
  }
};

enum class Component { CeApi, CeSubmit, CeCompletion, GpuHost, HostGpu, HostHost };

const char* componentName(Component component) {
  switch (component) {
    case Component::CeApi: return "ce_api";
    case Component::CeSubmit: return "ce_submit_to_start";
    case Component::CeCompletion: return "ce_completion_to_host";
    case Component::GpuHost: return "gpu_to_host";
    case Component::HostGpu: return "host_to_gpu";
    case Component::HostHost: return "host_to_host";
  }
  std::abort();
}

struct ComponentSample {
  Component component;
  int rank, peer, batch, sample;
  size_t bytes;
  long double startCpu, endCpu;
  uint64_t startGpu = 0, endGpu = 0;
};

uint64_t monotonicRawNs() {
  timespec now{};
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &now) != 0) {
    std::perror("clock_gettime");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  return static_cast<uint64_t>(now.tv_sec) * 1000000000ULL +
         static_cast<uint64_t>(now.tv_nsec);
}

uint64_t loadRelaxed(const uint64_t* pointer) {
  return __atomic_load_n(pointer, __ATOMIC_RELAXED);
}

void storeRelaxed(volatile uint64_t* pointer, uint64_t value) {
  __atomic_store_n(pointer, value, __ATOMIC_RELAXED);
}

void wcStoreFence() {
  _mm_sfence();
}

void publishCounter(
    Backend backend, volatile uint64_t* pointer, uint64_t value) {
  if (backend == Backend::Gdr) {
    *pointer = value;
    wcStoreFence();
  } else {
    storeRelaxed(pointer, value);
  }
}

const char* backendName(Backend backend) {
  return backend == Backend::Host ? "host" : "gdr";
}

size_t parseSize(const char* value) {
  errno = 0;
  char* end = nullptr;
  unsigned long long parsed = std::strtoull(value, &end, 0);
  if (errno != 0 || end == value)
    return 0;
  size_t multiplier = 1;
  if (*end != '\0') {
    if (!std::strcmp(end, "KiB")) multiplier = 1UL << 10;
    else if (!std::strcmp(end, "MiB")) multiplier = 1UL << 20;
    else if (!std::strcmp(end, "GiB")) multiplier = 1UL << 30;
    else return 0;
  }
  if (parsed > SIZE_MAX / multiplier) return 0;
  return static_cast<size_t>(parsed) * multiplier;
}

int parsePositive(const char* value) {
  errno = 0;
  char* end = nullptr;
  long parsed = std::strtol(value, &end, 10);
  if (errno != 0 || end == value || *end != '\0' ||
      parsed <= 0 || parsed > 10000000)
    return 0;
  return static_cast<int>(parsed);
}

[[noreturn]] void usage(const char* program) {
  std::fprintf(
      stderr,
      "Usage: %s --output-dir PATH [options]\n"
      "  --warmup N       warmups per memcpy size (default 10)\n"
      "  --iters N        samples per case (default 100)\n"
      "  --counter-iters N  counter/relay samples per batch (default 2048)\n"
      "  --batches N      counter/relay batches (default 8)\n"
      "  --min-size SIZE  minimum memcpy size (default 1KiB)\n"
      "  --max-size SIZE  maximum memcpy size (default 256MiB)\n"
      "  --counters-only  measure counters without peer CE transfers\n",
      program);
  std::exit(EXIT_FAILURE);
}

Config parseArguments(int argc, char** argv) {
  Config config;

  for (int index = 1; index < argc; ++index) {
    if (!std::strcmp(argv[index], "--output-dir") && index + 1 < argc) {
      config.outputDirectory = argv[++index];
    } else if (!std::strcmp(argv[index], "--counters-only")) {
      config.countersOnly = true;
    } else if (!std::strcmp(argv[index], "--warmup") &&
               index + 1 < argc) {
      config.warmup = parsePositive(argv[++index]);
    } else if (!std::strcmp(argv[index], "--iters") &&
               index + 1 < argc) {
      config.iterations = parsePositive(argv[++index]);
    } else if (!std::strcmp(argv[index], "--counter-iters") &&
               index + 1 < argc) {
      config.counterIterations = parsePositive(argv[++index]);
    } else if (!std::strcmp(argv[index], "--batches") && index + 1 < argc) {
      config.batches = parsePositive(argv[++index]);
    } else if (!std::strcmp(argv[index], "--min-size") &&
               index + 1 < argc) {
      config.minBytes = parseSize(argv[++index]);
    } else if (!std::strcmp(argv[index], "--max-size") &&
               index + 1 < argc) {
      config.maxBytes = parseSize(argv[++index]);
    } else {
      usage(argv[0]);
    }
  }
  if (config.outputDirectory.empty() || config.warmup < 0 ||
      config.iterations <= 0 || config.counterIterations < 2 || config.batches <= 0 ||
      config.minBytes == 0 || config.minBytes > config.maxBytes)
    usage(argv[0]);
  return config;
}

std::vector<size_t> makeSizes(size_t minimum, size_t maximum) {
  std::vector<size_t> sizes;
  for (size_t bytes = minimum; bytes <= maximum;) {
    sizes.push_back(bytes);
    if (bytes > maximum / 2) break;
    bytes *= 2;
  }
  if (sizes.empty() || sizes.back() != maximum) {
    std::fprintf(
        stderr, "max-size must be on the power-of-two sweep from min-size\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  return sizes;
}

std::string outputPath(const Config& config, const char* name) {
  return config.outputDirectory + "/" + name;
}

FILE* openOutput(const Config& config, const char* name) {
  const std::string path = outputPath(config, name);
  FILE* output = std::fopen(path.c_str(), "w");
  if (!output) {
    std::perror(path.c_str());
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  return output;
}

void closeOutput(FILE* output) {
  if (std::fclose(output) != 0) {
    std::perror("fclose");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
}

std::string cpuList(const cpu_set_t& cpus) {
  std::string result;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (!CPU_ISSET(cpu, &cpus)) continue;
    if (!result.empty()) result += ',';
    result += std::to_string(cpu);
  }
  return result;
}

class NumaPlacement {
 public:
  NumaPlacement(const Config& config, int rank) : gpu(rank) {
    DRIVER_CHECK(cuInit(0));
    CUdevice device;
    DRIVER_CHECK(cuDeviceGet(&device, gpu));
    DRIVER_CHECK(cuDeviceGetPCIBusId(pci_, sizeof(pci_), device));
    DRIVER_CHECK(cuDeviceGetAttribute(&node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device));
    const int reportedNode = node;
    CUuuid uuid;
    DRIVER_CHECK(cuDeviceGetUuid(&uuid, device));
    std::string uuidText = "GPU-";
    for (int index = 0; index < 16; ++index) {
      if (index == 4 || index == 6 || index == 8 || index == 10) uuidText += '-';
      char byte[3];
      std::snprintf(byte, sizeof(byte), "%02x", static_cast<unsigned char>(uuid.bytes[index]));
      uuidText += byte;
    }
    const char* mappingPath = std::getenv("CONTROL_GPU_NUMA_MAP");
    const bool useMapping = mappingPath && *mappingPath;
    if (useMapping) {
      std::ifstream mapping(mappingPath);
      if (!mapping) throw std::runtime_error("cannot open CONTROL_GPU_NUMA_MAP");
      node = -1;
      for (std::string line; std::getline(mapping, line);) {
        std::istringstream fields(line);
        std::string mappedUuid, extra;
        if (!(fields >> mappedUuid) || mappedUuid[0] == '#') continue;
        int mappedNode;
        if (!(fields >> mappedNode) || mappedNode < 0 || (fields >> extra))
          throw std::runtime_error("GPU NUMA map requires GPU_UUID NUMA_NODE per line");
        if (mappedUuid != uuidText) continue;
        if (node >= 0) throw std::runtime_error("duplicate GPU UUID in NUMA map");
        node = mappedNode;
      }
      if (node < 0) throw std::runtime_error("GPU UUID missing from NUMA map: " + uuidText);
    }
    if (node < 0) {
      std::ifstream online("/sys/devices/system/node/online");
      std::string nodes;
      online >> nodes;
      if (nodes != "0") throw std::runtime_error("GPU host NUMA node is unavailable");
      node = 0;
    }
    std::ifstream input("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string list;
    if (!(input >> list)) throw std::runtime_error("cannot read NUMA CPU list");
    cpu_set_t local, inherited;
    CPU_ZERO(&local);
    std::istringstream ranges(list);
    for (std::string range; std::getline(ranges, range, ',');) {
      const size_t dash = range.find('-');
      const int first = std::stoi(range.substr(0, dash));
      const int last = dash == std::string::npos ? first : std::stoi(range.substr(dash + 1));
      if (first < 0 || last < first || last >= CPU_SETSIZE)
        throw std::runtime_error("NUMA CPU list exceeds supported affinity mask");
      for (int cpu = first; cpu <= last; ++cpu) CPU_SET(cpu, &local);
    }
    if (sched_getaffinity(0, sizeof(inherited), &inherited) != 0)
      throw std::runtime_error("sched_getaffinity failed");
    CPU_AND(&cpus_, &local, &inherited);
    if (CPU_COUNT(&cpus_) == 0)
      throw std::runtime_error("no allowed CPUs near GPU; launch with --bind-to none and GPU-local job CPUs");
    if (sched_setaffinity(0, sizeof(cpus_), &cpus_) != 0)
      throw std::runtime_error("sched_setaffinity failed");
    const std::string name = "numa_placement_rank" + std::to_string(rank) + ".csv";
    output_ = openOutput(config, name.c_str());
    std::fprintf(output_, "kind,name,gpu,pci_bus_id,target_node,observed_node,cpu_set,bytes,method\n");
    std::fprintf(output_, "topology,%s,%d,%s,%d,%d,,0,%s\n", uuidText.c_str(), gpu, pci_,
      node, reportedNode, useMapping ? "gpu_uuid_map" : "cuda_host_numa_id");
    verifyAffinity("initial");
    std::printf("rank %d: GPU %s, NUMA node %d, allowed CPUs %s\n", rank, pci_, node, cpuList(cpus_).c_str());
  }
  ~NumaPlacement() { if (output_) closeOutput(output_); }
  NumaPlacement(const NumaPlacement&) = delete;
  NumaPlacement& operator=(const NumaPlacement&) = delete;

  void verifyAffinity(const char* phase) const {
    cpu_set_t actual;
    if (sched_getaffinity(0, sizeof(actual), &actual) != 0 || !CPU_EQUAL(&actual, &cpus_))
      throw std::runtime_error("main-thread affinity changed during profiling");
    std::fprintf(output_, "cpu,%s,%d,%s,%d,%d,\"%s\",0,sched_getaffinity\n",
      phase, gpu, pci_, node, node, cpuList(actual).c_str());
    std::fflush(output_);
  }

  void recordAllocation(const char* name, size_t bytes, int actualNode, const char* method) const {
    if (actualNode != node) throw std::runtime_error("counter allocation is on the wrong NUMA node");
    std::fprintf(output_, "memory,%s,%d,%s,%d,%d,,%zu,%s\n",
      name, gpu, pci_, node, actualNode, bytes, method);
    std::fflush(output_);
  }

  // The relay is owned by rank 1. Apply its memory policy before first touch.
  void bindSharedRelay(void* pointer, size_t bytes) const {
    constexpr size_t bits = sizeof(unsigned long) * CHAR_BIT;
    std::vector<unsigned long> mask(size_t(node) / bits + 1, 0);
    mask[size_t(node) / bits] |= 1UL << (size_t(node) % bits);
    if (syscall(SYS_mbind, pointer, bytes, MPOL_BIND, mask.data(), mask.size() * bits, MPOL_MF_STRICT) != 0)
      throw std::runtime_error(std::string("relay mbind: ") + std::strerror(errno));
    std::memset(pointer, 0, bytes);
    int actualNode = -1;
    if (syscall(SYS_get_mempolicy, &actualNode, nullptr, 0, pointer, MPOL_F_NODE | MPOL_F_ADDR) != 0)
      throw std::runtime_error(std::string("relay get_mempolicy: ") + std::strerror(errno));
    recordAllocation("shared_relay", bytes, actualNode, "mbind+get_mempolicy");
  }

  int gpu;
  int node = -1;
 private:
  char pci_[32]{};
  cpu_set_t cpus_{};
  FILE* output_ = nullptr;
};

class NumaHostAllocation {
 public:
  NumaHostAllocation() = default;
  ~NumaHostAllocation() { release(); }
  NumaHostAllocation(const NumaHostAllocation&) = delete;
  NumaHostAllocation& operator=(const NumaHostAllocation&) = delete;

  void allocate(const NumaPlacement& placement, size_t bytes, const char* name) {
    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    properties.location.id = placement.node;
    size_t granularity;
    DRIVER_CHECK(cuMemGetAllocationGranularity(&granularity, &properties, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    bytes_ = (bytes + granularity - 1) / granularity * granularity;
    DRIVER_CHECK(cuMemCreate(&handle_, bytes_, &properties, 0));
    DRIVER_CHECK(cuMemAddressReserve(&address_, bytes_, granularity, 0, 0));
    DRIVER_CHECK(cuMemMap(address_, bytes_, 0, handle_, 0));
    CUmemAccessDesc access[2]{};
    access[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access[0].location.id = placement.gpu;
    access[1].location = properties.location;
    access[0].flags = access[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    DRIVER_CHECK(cuMemSetAccess(address_, bytes_, access, 2));
    CUmemAllocationProp actual{};
    DRIVER_CHECK(cuMemGetAllocationPropertiesFromHandle(&actual, handle_));
    if (actual.location.type != CU_MEM_LOCATION_TYPE_HOST_NUMA)
      throw std::runtime_error("counter allocation is not NUMA host memory");
    std::memset(data(), 0, bytes);
    placement.recordAllocation(name, bytes_, actual.location.id, "cuMemCreate+allocation_properties");
  }
  void release() {
    if (!address_) return;
    DRIVER_CHECK(cuMemUnmap(address_, bytes_));
    DRIVER_CHECK(cuMemAddressFree(address_, bytes_));
    DRIVER_CHECK(cuMemRelease(handle_));
    address_ = 0;
  }
  void* data() const { return reinterpret_cast<void*>(address_); }
 private:
  CUdeviceptr address_ = 0;
  CUmemGenericAllocationHandle handle_{};
  size_t bytes_ = 0;
};

// B (rank 1) owns the physical pages; A opens the same POSIX shared object.
class ReceiverSharedMemory {
 public:
  explicit ReceiverSharedMemory(const NumaPlacement& placement) : owner_(placement.gpu == 1) {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    bytes_ = (sizeof(SharedRelay) + page - 1) / page * page;
    char name[128]{};
    if (owner_) {
      std::snprintf(name, sizeof(name), "/ce_control_%ld_%llu", static_cast<long>(getpid()),
                    static_cast<unsigned long long>(monotonicRawNs()));
      fd_ = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
      if (fd_ < 0 || ftruncate(fd_, bytes_) != 0)
        throw std::runtime_error("cannot create receiver shared counters");
      map();
      placement.bindSharedRelay(host_, sizeof(SharedRelay));
      CUDA_CHECK(cudaHostRegister(host_, bytes_, cudaHostRegisterMapped | cudaHostRegisterPortable));
      registered_ = true;
      CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device_), host_, 0));
    }
    MPI_CHECK(MPI_Bcast(name, sizeof(name), MPI_CHAR, 1, MPI_COMM_WORLD));
    if (!owner_) {
      fd_ = shm_open(name, O_RDWR, 0600);
      if (fd_ < 0) throw std::runtime_error("cannot open receiver shared counters");
      map();
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    if (owner_ && shm_unlink(name) != 0)
      throw std::runtime_error("cannot unlink receiver shared counters");
  }
  ~ReceiverSharedMemory() { release(); }
  ReceiverSharedMemory(const ReceiverSharedMemory&) = delete;
  ReceiverSharedMemory& operator=(const ReceiverSharedMemory&) = delete;
  SharedRelay* host() const { return host_; }
  SharedRelay* device() const { return device_; }
  void release() {
    if (registered_) { CUDA_CHECK(cudaHostUnregister(host_)); registered_ = false; }
    if (host_) { munmap(host_, bytes_); host_ = nullptr; }
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
  }
 private:
  void map() {
    void* pointer = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (pointer == MAP_FAILED) throw std::runtime_error("cannot map receiver shared counters");
    host_ = static_cast<SharedRelay*>(pointer);
  }
  bool owner_, registered_ = false;
  int fd_ = -1;
  size_t bytes_ = 0;
  SharedRelay* host_ = nullptr;
  SharedRelay* device_ = nullptr;
};

class ProgressAllocation {
 public:
  ProgressAllocation() = default;
  ~ProgressAllocation() { release(); }
  ProgressAllocation(const ProgressAllocation&) = delete;
  ProgressAllocation& operator=(const ProgressAllocation&) = delete;

  void allocate(Backend backend, size_t requestedBytes, const NumaPlacement& placement, const char* name) {
    if (backend == Backend::Host) {
      hostAllocation_.allocate(placement, requestedBytes, name);
      hostPointer_ = devicePointer_ = hostAllocation_.data();
      return;
    }
    if (!tryGdr(requestedBytes)) throw std::runtime_error("GDRCopy mapping failed");
  }

  bool tryGdr(size_t requestedBytes) {
#if defined(CE_HAVE_GDRCOPY)
    context_ = gdr_open();
    if (!context_) {
      return false;
    }
    mapBytes_ =
        (requestedBytes + GPU_PAGE_SIZE - 1) & ~size_t(GPU_PAGE_SIZE - 1);
    CUDA_CHECK(cudaMalloc(
        &deviceBase_, mapBytes_ + GPU_PAGE_SIZE - 1));
    const uintptr_t aligned =
        (reinterpret_cast<uintptr_t>(deviceBase_) + GPU_PAGE_OFFSET) &
        GPU_PAGE_MASK;
    devicePointer_ = reinterpret_cast<void*>(aligned);
    CUDA_CHECK(cudaMemset(devicePointer_, 0, requestedBytes));
    if (gdr_pin_buffer(
            context_, static_cast<unsigned long>(aligned), mapBytes_,
            0, 0, &memoryHandle_) != 0) {
      return false;
    }
    pinned_ = true;
    if (gdr_map(
            context_, memoryHandle_, &mapping_, mapBytes_) != 0) {
      return false;
    }
    gdr_info_t info{};
    if (gdr_get_info(context_, memoryHandle_, &info) != 0) {
      return false;
    }
    const ptrdiff_t offset =
        static_cast<ptrdiff_t>(aligned) - static_cast<ptrdiff_t>(info.va);
    hostPointer_ = static_cast<char*>(mapping_) + offset;
    return true;
#else
    (void)requestedBytes;
    return false;
#endif
  }

  void release() {
#if defined(CE_HAVE_GDRCOPY)
    if (mapping_)
      gdr_unmap(context_, memoryHandle_, mapping_, mapBytes_);
    if (pinned_)
      gdr_unpin_buffer(context_, memoryHandle_);
    if (deviceBase_) cudaFree(deviceBase_);
    if (context_) gdr_close(context_);
    context_ = nullptr;
    mapping_ = nullptr;
    pinned_ = false;
    deviceBase_ = nullptr;
#endif
    hostAllocation_.release();
    devicePointer_ = nullptr;
    hostPointer_ = nullptr;
  }

  void* device() const { return devicePointer_; }
  volatile uint64_t* hostCounter() const {
    return static_cast<volatile uint64_t*>(hostPointer_);
  }

 private:
#if defined(CE_HAVE_GDRCOPY)
  gdr_t context_ = nullptr;
  gdr_mh_t memoryHandle_{};
  void* deviceBase_ = nullptr;
  void* mapping_ = nullptr;
  size_t mapBytes_ = 0;
  bool pinned_ = false;
#endif
  NumaHostAllocation hostAllocation_;
  void* devicePointer_ = nullptr;
  void* hostPointer_ = nullptr;
};

__device__ __forceinline__ uint64_t globaltimerNs() {
  uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
  return value;
}

__global__ void captureGlobaltimer(uint64_t* output, int index) {
  if (blockIdx.x == 0 && threadIdx.x == 0)
    output[index] = globaltimerNs();
}

__global__ void pollProgressCounter(
    volatile const uint64_t* counter, uint64_t firstTarget,
    int samples, uint64_t* observationTimes,
    volatile uint64_t* hostAck) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  for (int sample = 0; sample < samples; ++sample) {
    const uint64_t target = firstTarget + static_cast<uint64_t>(sample);
    uint64_t observed;
    do {
      observed = *counter;
    } while (observed < target);
    observationTimes[sample] = globaltimerNs();
    __threadfence_system();
    *hostAck = target;
  }
}

class ClockProfiler {
 public:
  ClockProfiler(const Config& config, int rank) : rank_(rank) {
    char pci[32];
    CUDA_CHECK(cudaDeviceGetPCIBusId(pci, sizeof(pci), rank));
    driver_.openGpuByPci(pci);
    driver_.enableFineTimer();
    const std::string name = "clock_pairs_rank" + std::to_string(rank) + ".csv";
    output_ = openOutput(config, name.c_str());
    std::fprintf(output_, "stage,rank,batch,phase,cpu_before_ioctl_ns,cpu_ns,gpu_ns,cpu_after_ioctl_ns\n");
  }
  ~ClockProfiler() { if (output_) closeOutput(output_); }
  ClockPair read(const char* stage, int batch, const char* phase) {
    const uint64_t begin = monotonicRawNs();
    const auto pair = driver_.readPair();
    const uint64_t end = monotonicRawNs();
    if (pair.cpuTime < begin || pair.cpuTime > end || pair.gpuTime == 0) {
      std::fprintf(stderr, "invalid driver clock pair\n");
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    std::fprintf(output_, "%s,%d,%d,%s,%llu,%llu,%llu,%llu\n", stage, rank_, batch, phase,
      (unsigned long long)begin, (unsigned long long)pair.cpuTime,
      (unsigned long long)pair.gpuTime, (unsigned long long)end);
    return pair;
  }
 private:
  int rank_;
  clock_alignment::DriverClock driver_;
  FILE* output_ = nullptr;
};

__device__ __forceinline__ void storeSystem(uint64_t* pointer, uint64_t value) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(pointer), "l"(value) : "memory");
}

struct CounterGpuSample { uint64_t observed, published; };

__global__ void exchangeCounter(volatile const uint64_t* request, uint64_t* completion,
                                uint64_t* ready, CounterGpuSample* timestamps, int count) {
  storeSystem(completion, 1);
  for (int i = 0; i < count; ++i) {
    const uint64_t target = uint64_t(i) + 2;
    // Let the host start timing only after previous-sample bookkeeping.
    storeSystem(ready, uint64_t(i) + 1);
    while (*request < target) {}
    const uint64_t observed = globaltimerNs();
    const uint64_t published = globaltimerNs();
    storeSystem(completion, target);
    timestamps[i] = {observed, published};
  }
}

__global__ void publishRecvHead(SharedRelay* shared, uint64_t* timestamps, int count) {
  const auto* request = reinterpret_cast<volatile const uint64_t*>(&shared->request.value);
  for (int i = 0; i < count; ++i) {
    const uint64_t target = uint64_t(i) + 1;
    storeSystem(&shared->ready.value, target);
    while (*request < target) {}
    const uint64_t published = globaltimerNs();
    storeSystem(&shared->recvHead.value, target);
    // Save the timestamp after publication, outside the measured interval.
    timestamps[i] = published;
  }
}

__global__ void warmDevice() {
  const uint64_t begin = globaltimerNs();
  while (globaltimerNs() - begin < 100000000ULL) {}
}

__global__ void observeRecvTail(SharedRelay* shared, uint64_t* timestamps, int count) {
  const auto* counter = reinterpret_cast<volatile const uint64_t*>(&shared->completion.value);
  for (int i = 0; i < count; ++i) {
    const uint64_t target = uint64_t(i) + 1;
    storeSystem(&shared->ready.value, target);
    while (*counter < target) {}
    timestamps[i] = globaltimerNs();
    storeSystem(&shared->ack.value, target);
  }
}

__global__ void probeTimer(uint64_t* output, int count) {
  for (int i = 0; i < count; ++i) output[i] = globaltimerNs();
}

void validateClock(const Config& config, ClockProfiler& clock, cudaStream_t stream, int rank) {
  uint64_t* deviceTimes;
  CUDA_CHECK(cudaMalloc(&deviceTimes, 4096 * sizeof(uint64_t)));
  warmDevice<<<1, 1, 0, stream>>>();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::string name = "clock_checks_rank" + std::to_string(rank) + ".csv";
  FILE* output = openOutput(config, name.c_str());
  std::fprintf(output, "sample,kernel_gpu_before_ns,driver_gpu_ns,kernel_gpu_after_ns\n");
  for (int i = 0; i < 16; ++i) {
    uint64_t before, after;
    captureGlobaltimer<<<1, 1, 0, stream>>>(deviceTimes, 0);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&before, deviceTimes, sizeof(before), cudaMemcpyDeviceToHost));
    const auto pair = clock.read("validation", i, "check");
    captureGlobaltimer<<<1, 1, 0, stream>>>(deviceTimes, 0);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&after, deviceTimes, sizeof(after), cudaMemcpyDeviceToHost));
    std::fprintf(output, "%d,%llu,%llu,%llu\n", i, (unsigned long long)before,
      (unsigned long long)pair.gpuTime, (unsigned long long)after);
    if (!(before <= pair.gpuTime && pair.gpuTime <= after)) MPI_Abort(MPI_COMM_WORLD, 1);
  }
  closeOutput(output);
  probeTimer<<<1, 1, 0, stream>>>(deviceTimes, 4096);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<uint64_t> values(4096);
  CUDA_CHECK(cudaMemcpy(values.data(), deviceTimes, values.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  uint64_t quantum = 0;
  for (size_t i = 1; i < values.size(); ++i) {
    if (values[i] < values[i-1]) MPI_Abort(MPI_COMM_WORLD, 1);
    quantum = std::gcd(quantum, values[i] - values[i-1]);
  }
  if (quantum == 0 || quantum > 32) {
    std::fprintf(stderr, "rank %d: unexpected timer increment %llu ns\n", rank, (unsigned long long)quantum);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  std::printf("rank %d: driver/kernel clock checks passed, timer increment %llu ns, CPU %d\n",
    rank, (unsigned long long)quantum, sched_getcpu());
  CUDA_CHECK(cudaFree(deviceTimes));
}

void measureCeComponents(
    const Config& config, const std::vector<size_t>& sizes,
    void* remoteDestination, void* source, cudaStream_t stream,
    cudaEvent_t event, int rank, std::vector<ComponentSample>& components) {
  if (rank != 0) { MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD)); return; }
  const size_t countPerSize = config.warmup + config.iterations;
  const size_t total = sizes.size() * countPerSize;
  std::vector<SenderSample> samples(sizes.size() * config.iterations);
  ActivityCollector collector;
  collector.startInMemory(rank, total + 65);
  // Prime collection once, then warm each size in the same process.
  CUDA_CHECK(cudaMemcpyAsync(remoteDestination, source, sizes.front(), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaEventRecord(event, stream));
  CUDA_CHECK(cudaEventSynchronize(event));
  size_t index = 0;
  for (size_t bytes : sizes) {
    for (int i = 0; i < config.warmup + config.iterations; ++i) {
      const uint64_t begin = monotonicRawNs();
      CUDA_CHECK(cudaMemcpyAsync(remoteDestination, source, bytes, cudaMemcpyDeviceToDevice, stream));
      const uint64_t end = monotonicRawNs();
      CUDA_CHECK(cudaEventRecord(event, stream));
      uint64_t observed;
      for (;;) {
        const cudaError_t status = cudaEventQuery(event);
        if (status == cudaSuccess) { observed = monotonicRawNs(); break; }
        if (status != cudaErrorNotReady) CUDA_CHECK(status);
      }
      if (i >= config.warmup) {
        samples[index].apiBeginNs = begin;
        samples[index].apiEndNs = end;
        samples[index++].querySuccessNs = observed;
      }
    }
  }
  collector.finish();
  const auto activities = collector.memcpyActivities();
  if (activities.size() != total + 1) {
    std::fprintf(stderr, "CE memcpy activity count mismatch: %zu != %zu\n", activities.size(), total + 1);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  FILE* raw = openOutput(config, "ce_timestamps.csv");
  std::fprintf(raw, "backend,size_bytes,sample,api_begin_ns,api_end_ns,device_start_ns,device_end_ns,host_observe_ns\n");
  index = 0;
  for (size_t sizeIndex = 0; sizeIndex < sizes.size(); ++sizeIndex) {
    for (int i = 0; i < config.iterations; ++i, ++index) {
      const auto& gpu = activities[1 + sizeIndex * countPerSize + config.warmup + i];
      const auto& host = samples[index];
      if (gpu.bytes != sizes[sizeIndex]) MPI_Abort(MPI_COMM_WORLD, 1);
      std::fprintf(raw, "%s,%zu,%d,%llu,%llu,%llu,%llu,%llu\n", backendName(config.backend), sizes[sizeIndex], i,
        (unsigned long long)host.apiBeginNs, (unsigned long long)host.apiEndNs,
        (unsigned long long)gpu.startNs, (unsigned long long)gpu.endNs, (unsigned long long)host.querySuccessNs);
      components.push_back({Component::CeApi, 0, 1, 0, i, sizes[sizeIndex],
                            (long double)host.apiBeginNs, (long double)host.apiEndNs});
      // Retain signed offsets: device execution can begin before API return.
      components.push_back({Component::CeSubmit, 0, 1, 0, i, sizes[sizeIndex],
                            (long double)host.apiEndNs, (long double)gpu.startNs});
      components.push_back({Component::CeCompletion, 0, 1, 0, i, sizes[sizeIndex],
                            (long double)gpu.endNs, (long double)host.querySuccessNs});
    }
  }
  closeOutput(raw);
  MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
}

void measureCounters(const Config& config, ProgressAllocation& request, ClockProfiler& clock,
                     cudaStream_t stream, int rank, const NumaPlacement& placement,
                     std::vector<ComponentSample>& components) {
  NumaHostAllocation completion;
  completion.allocate(placement, 256, "counter_reply_and_ready");
  auto* completionHost = static_cast<uint64_t*>(completion.data());
  auto* completionGpu = completionHost;
  const int total = config.warmup + config.counterIterations;
  CounterGpuSample* gpuSamples;
  CUDA_CHECK(cudaMalloc(&gpuSamples, total * sizeof(CounterGpuSample)));
  std::vector<CounterGpuSample> stamps(total);
  std::vector<uint64_t> begin(total), observed(total);
  const std::string name = "counter_checks_rank" + std::to_string(rank) + ".csv";
  FILE* checks = openOutput(config, name.c_str());
  std::fprintf(checks, "batch,check_cpu_ns,interpolated_cpu_ns,residual_ns\n");
  // Each GPU is measured while the other rank waits at a barrier.
  for (int owner = 0; owner < 2; ++owner) {
    if (rank == owner) {
      for (int batch = 0; batch < config.batches; ++batch) {
        storeRelaxed(completionHost, 0);
        storeRelaxed(completionHost + 16, 0);
        publishCounter(config.backend, request.hostCounter(), 0);
        exchangeCounter<<<1, 1, 0, stream>>>(
          static_cast<volatile const uint64_t*>(request.device()), completionGpu,
          completionGpu + 16, gpuSamples, total);
        CUDA_CHECK(cudaGetLastError());
        while (loadRelaxed(completionHost) < 1) {}
        ClockWindow window;
        for (int i = 0; i < total; ++i) {
          while (loadRelaxed(completionHost + 16) < uint64_t(i) + 1) {}
          if (i == config.warmup) window.before = clock.read("counter", batch, "before");
          if (i == config.warmup + config.counterIterations / 2) window.check = clock.read("counter", batch, "check");
          const uint64_t target = uint64_t(i) + 2;
          begin[i] = monotonicRawNs();
          publishCounter(config.backend, request.hostCounter(), target);
          while (loadRelaxed(completionHost) < target) {}
          observed[i] = monotonicRawNs();
        }
        window.after = clock.read("counter", batch, "after");
        const long double check = window.cpu(window.check.gpuTime);
        std::fprintf(checks, "%d,%llu,%.3Lf,%.3Lf\n", batch,
          (unsigned long long)window.check.cpuTime, check, check - window.check.cpuTime);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(stamps.data(), gpuSamples, total * sizeof(CounterGpuSample), cudaMemcpyDeviceToHost));
        for (int i = config.warmup; i < total; ++i) {
          components.push_back({Component::HostGpu, rank, rank, batch, i-config.warmup, 8,
                                (long double)begin[i], window.cpu(stamps[i].observed), 0, stamps[i].observed});
          components.push_back({Component::GpuHost, rank, rank, batch, i-config.warmup, 8,
                                window.cpu(stamps[i].published), (long double)observed[i], stamps[i].published, 0});
        }
      }
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
  }
  closeOutput(checks);
  CUDA_CHECK(cudaFree(gpuSamples));
  publishCounter(config.backend, request.hostCounter(), 0);
}

void measureReceiveCredit(const Config& config, ReceiverSharedMemory& shared,
                          ClockProfiler& clock, cudaStream_t stream, int rank,
                          std::vector<ComponentSample>& components) {
  const int total = config.warmup + config.counterIterations;
  auto* relay = shared.host();
  std::vector<uint64_t> observed(total), published(total);
  uint64_t* deviceTimes = nullptr;
  if (rank == 1) CUDA_CHECK(cudaMalloc(&deviceTimes, total * sizeof(uint64_t)));
  for (int batch = 0; batch < config.batches; ++batch) {
    ClockWindow window;
    if (rank == 1) {
      storeRelaxed(&relay->recvHead.value, 0);
      storeRelaxed(&relay->request.value, 0);
      storeRelaxed(&relay->ready.value, 0);
      window.before = clock.read("recv_head", batch, "before");
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    if (rank == 1) {
      publishRecvHead<<<1, 1, 0, stream>>>(shared.device(), deviceTimes, total);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaStreamSynchronize(stream));
      window.after = clock.read("recv_head", batch, "after");
      CUDA_CHECK(cudaMemcpy(published.data(), deviceTimes, total * sizeof(uint64_t), cudaMemcpyDeviceToHost));
      MPI_CHECK(MPI_Recv(observed.data(), total, MPI_UINT64_T, 0, 19, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
      for (int i = config.warmup; i < total; ++i)
        components.push_back({Component::GpuHost, 1, 0, batch, i-config.warmup, 8,
                              window.cpu(published[i]), (long double)observed[i], published[i], 0});
    } else {
      for (int i = 0; i < total; ++i) {
        const uint64_t target = uint64_t(i) + 1;
        while (loadRelaxed(&relay->ready.value) < target) {}
        storeRelaxed(&relay->request.value, target);
        while (loadRelaxed(&relay->recvHead.value) < target) {}
        observed[i] = monotonicRawNs();
      }
      MPI_CHECK(MPI_Send(observed.data(), total, MPI_UINT64_T, 1, 19, MPI_COMM_WORLD));
    }
  }
  if (deviceTimes) CUDA_CHECK(cudaFree(deviceTimes));
  MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
}

void measureReceiveNotification(const Config& config, ReceiverSharedMemory& shared,
                                ClockProfiler& clock, cudaStream_t stream, int rank,
                                std::vector<ComponentSample>& components) {
  if (config.backend != Backend::Host) return;
  const int total = config.warmup + config.counterIterations;
  auto* relay = shared.host();
  std::vector<uint64_t> begin(total), observed(total);
  uint64_t* deviceTimes = nullptr;
  if (rank == 1) CUDA_CHECK(cudaMalloc(&deviceTimes, total * sizeof(uint64_t)));
  for (int batch = 0; batch < config.batches; ++batch) {
    ClockWindow window;
    if (rank == 1) {
      storeRelaxed(&relay->completion.value, 0);
      storeRelaxed(&relay->ack.value, 0);
      storeRelaxed(&relay->ready.value, 0);
      window.before = clock.read("recv_tail", batch, "before");
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    if (rank == 1) {
      observeRecvTail<<<1, 1, 0, stream>>>(shared.device(), deviceTimes, total);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaStreamSynchronize(stream));
      window.after = clock.read("recv_tail", batch, "after");
      CUDA_CHECK(cudaMemcpy(observed.data(), deviceTimes, total * sizeof(uint64_t), cudaMemcpyDeviceToHost));
      MPI_CHECK(MPI_Recv(begin.data(), total, MPI_UINT64_T, 0, 20, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
      for (int i = config.warmup; i < total; ++i)
        components.push_back({Component::HostGpu, 0, 1, batch, i-config.warmup, 8,
                              (long double)begin[i], window.cpu(observed[i]), 0, observed[i]});
    } else {
      for (int i = 0; i < total; ++i) {
        const uint64_t target = uint64_t(i) + 1;
        while (loadRelaxed(&relay->ready.value) < target) {}
        begin[i] = monotonicRawNs();
        storeRelaxed(&relay->completion.value, target);
        while (loadRelaxed(&relay->ack.value) < target) {}
      }
      MPI_CHECK(MPI_Send(begin.data(), total, MPI_UINT64_T, 1, 20, MPI_COMM_WORLD));
    }
  }
  if (deviceTimes) CUDA_CHECK(cudaFree(deviceTimes));
  MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
}

void measureHostRelay(const Config& config, SharedRelay* relay, int rank,
                      std::vector<ComponentSample>& components) {
  if (rank == 1) {
    storeRelaxed(&relay->completion.value, 0);
    storeRelaxed(&relay->ack.value, 0);
  }
  MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
  uint64_t previous = 0;
  for (int batch = 0; batch < config.batches; ++batch) {
    for (int i = 0; i < config.warmup + config.counterIterations; ++i) {
      if (rank == 0) {
        const uint64_t begin = monotonicRawNs();
        storeRelaxed(&relay->completion.value, begin);
        while (loadRelaxed(&relay->ack.value) != begin) {}
      } else {
        uint64_t begin;
        do { begin = loadRelaxed(&relay->completion.value); } while (begin == previous);
        const uint64_t end = monotonicRawNs();
        previous = begin;
        if (i >= config.warmup)
          components.push_back({Component::HostHost, 0, 1, batch, i-config.warmup, 8,
                                (long double)begin, (long double)end});
        storeRelaxed(&relay->ack.value, begin);
      }
    }
  }
  MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
}

void writeComponents(const Config& config, const std::vector<ComponentSample>& local, int rank, int numaNode) {
  int nodes[2];
  MPI_CHECK(MPI_Allgather(&numaNode, 1, MPI_INT, nodes, 1, MPI_INT, MPI_COMM_WORLD));
  if (local.size() > INT_MAX / (2 * sizeof(ComponentSample))) {
    std::fprintf(stderr, "too many component samples for MPI collection\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  const int bytes = static_cast<int>(local.size() * sizeof(ComponentSample));
  int counts[2]{};
  MPI_CHECK(MPI_Gather(&bytes, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD));
  const int offsets[2] = {0, counts[0]};
  std::vector<ComponentSample> rows;
  if (rank == 0) rows.resize((counts[0] + counts[1]) / sizeof(ComponentSample));
  MPI_CHECK(MPI_Gatherv(local.data(), bytes, MPI_BYTE, rows.data(), counts,
                       offsets, MPI_BYTE, 0, MPI_COMM_WORLD));
  if (rank != 0) return;
  FILE* output = openOutput(config, "components.csv");
  std::fprintf(output, "backend,component,rank,peer,size_bytes,batch,sample,start_cpu_ns,end_cpu_ns,start_globaltimer_ns,end_globaltimer_ns,latency_us,case,writer_kind,reader_kind,memory_owner,memory_kind,writer_numa,reader_numa,memory_numa\n");
  for (const auto& row : rows) {
    const bool ce = row.component == Component::CeApi || row.component == Component::CeSubmit ||
                    row.component == Component::CeCompletion;
    const bool hostHost = row.component == Component::HostHost;
    const bool gpuHost = row.component == Component::GpuHost;
    const bool remoteHostGpu = row.component == Component::HostGpu && row.rank != row.peer;
    const bool gpuMemory = row.component == Component::HostGpu && config.backend == Backend::Gdr;
    const char* testCase = ce ? "ce" : hostHost ? "completion" : remoteHostGpu ? "recv_tail" :
                          gpuHost && row.rank != row.peer ? "recv_head" : "local";
    const int owner = ce ? -1 : hostHost || remoteHostGpu ? row.peer : row.rank;
    std::fprintf(output, "%s,%s,%d,%d,%zu,%d,%d,%.3Lf,%.3Lf,%llu,%llu,%.9Lf,%s,%s,%s,%d,%s,%d,%d,%d\n",
      backendName(config.backend), componentName(row.component), row.rank, row.peer,
      row.bytes, row.batch, row.sample, row.startCpu, row.endCpu,
      (unsigned long long)row.startGpu, (unsigned long long)row.endGpu,
      (row.endCpu - row.startCpu) / 1000.0L, testCase,
      ce ? "none" : gpuHost ? "gpu" : "host",
      ce ? "none" : row.component == Component::HostGpu ? "gpu" : "host",
      owner, ce ? "none" : gpuMemory ? "gpu" : "host",
      ce ? -1 : nodes[row.rank], ce ? -1 : nodes[row.peer],
      ce || gpuMemory ? -1 : nodes[owner]);
  }
  closeOutput(output);
  std::printf("Coordination components: %zu samples\n", rows.size());
}

void warmupIntegrated(
    const Config& config, const std::vector<size_t>& sizes,
    void* remoteDestination, void* source, cudaStream_t stream,
    cudaEvent_t event, int rank) {
  if (rank == 0) {
    for (size_t bytes : sizes) {
      for (int sample = 0; sample < config.warmup; ++sample) {
        CUDA_CHECK(cudaMemcpyAsync(
            remoteDestination, source, bytes,
            cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaEventRecord(event, stream));
        CUDA_CHECK(cudaEventSynchronize(event));
      }
    }
  }
  MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
}

void measureIntegrated(
    const Config& config, const std::vector<size_t>& sizes,
    void* remoteDestination, void* source, cudaStream_t stream,
    cudaEvent_t event, ProgressAllocation& progress,
    ClockProfiler& clock, SharedRelay* relay, SharedRelay* deviceRelay,
    int rank, const NumaPlacement& placement) {
  const int total =
      static_cast<int>(sizes.size()) * config.iterations;
  storeRelaxed(&relay->completion.value, 0);
  storeRelaxed(&relay->ack.value, 0);
  publishCounter(config.backend, progress.hostCounter(), 0);
  MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

  ClockWindow localClock;
  localClock.before = clock.read("integrated", 0, "before");
  std::vector<SenderSample> senderSamples;
  std::vector<ReceiverSample> receiverSamples(total);
  std::vector<ActivityCollector::MemcpyActivity> activities;

  if (rank == 1) {
    uint64_t* deviceTimes = nullptr;
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&deviceTimes),
        sizeof(uint64_t) * total));
    NumaHostAllocation ack;
    ack.allocate(placement, sizeof(uint64_t), "integrated_receiver_ack");
    auto* hostAck = static_cast<uint64_t*>(ack.data());
    auto* deviceAck = hostAck;
    volatile const uint64_t* receiverCounter = nullptr;
    if (config.backend == Backend::Host) {
      receiverCounter = &deviceRelay->completion.value;
    } else {
      receiverCounter = static_cast<volatile const uint64_t*>(
          progress.device());
    }
    pollProgressCounter<<<1, 1, 0, stream>>>(
        receiverCounter,
        1, total, deviceTimes, deviceAck);

    for (int sample = 0; sample < total; ++sample) {
      const uint64_t target = static_cast<uint64_t>(sample) + 1;
      ReceiverSample& row = receiverSamples[sample];
      if (config.backend == Backend::Gdr) {
        while (loadRelaxed(&relay->completion.value) < target) {}
        row.relayObserveNs = monotonicRawNs();
        row.publishBeginNs = monotonicRawNs();
        publishCounter(config.backend, progress.hostCounter(), target);
        row.publishEndNs = monotonicRawNs();
      }
      while (loadRelaxed(hostAck) < target) {}
      storeRelaxed(&relay->ack.value, target);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint64_t> gpuTimes(total);
    CUDA_CHECK(cudaMemcpy(
        gpuTimes.data(), deviceTimes, sizeof(uint64_t) * total,
        cudaMemcpyDeviceToHost));
    for (int sample = 0; sample < total; ++sample)
      receiverSamples[sample].gpuGlobaltimerNs = gpuTimes[sample];
    ack.release();
    CUDA_CHECK(cudaFree(deviceTimes));
    localClock.after = clock.read("integrated", 0, "after");
    MPI_CHECK(MPI_Send(
        receiverSamples.data(),
        static_cast<int>(sizeof(ReceiverSample) * receiverSamples.size()),
        MPI_BYTE, 0, 17, MPI_COMM_WORLD));
    MPI_CHECK(MPI_Send(&localClock, sizeof(localClock), MPI_BYTE, 0, 18, MPI_COMM_WORLD));
  } else {
    ProgressAllocation localSendHead;
    localSendHead.allocate(config.backend, sizeof(uint64_t), placement, "integrated_send_head");
    cudaStream_t senderPollStream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(
        &senderPollStream, cudaStreamNonBlocking));
    uint64_t* senderDeviceTimes = nullptr;
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&senderDeviceTimes),
        sizeof(uint64_t) * total));
    NumaHostAllocation senderAck;
    senderAck.allocate(placement, sizeof(uint64_t), "integrated_sender_ack");
    auto* senderHostAck = static_cast<uint64_t*>(senderAck.data());
    auto* senderDeviceAck = senderHostAck;
    pollProgressCounter<<<1, 1, 0, senderPollStream>>>(
        static_cast<volatile const uint64_t*>(localSendHead.device()),
        1, total, senderDeviceTimes, senderDeviceAck);
    senderSamples.resize(total);
    ActivityCollector collector;
    collector.startInMemory(rank, total + 65);
    CUDA_CHECK(cudaMemcpyAsync(
        remoteDestination, source, sizes.front(),
        cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaEventRecord(event, stream));
    CUDA_CHECK(cudaEventSynchronize(event));
    int index = 0;
    for (size_t bytes : sizes) {
      for (int sample = 0; sample < config.iterations;
           ++sample, ++index) {
        const uint64_t target = static_cast<uint64_t>(index) + 1;
        CUDA_CHECK(cudaMemcpyAsync(
            remoteDestination, source, bytes,
            cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaEventRecord(event, stream));
        for (;;) {
          const uint64_t begin = monotonicRawNs();
          const cudaError_t result = cudaEventQuery(event);
          const uint64_t end = monotonicRawNs();
          if (result == cudaSuccess) {
            senderSamples[index].querySuccessNs = end;
            senderSamples[index].successfulQueryApiNs = end - begin;
            break;
          }
          if (result != cudaErrorNotReady) CUDA_CHECK(result);
          ++senderSamples[index].notReadyCount;
          senderSamples[index].notReadyApiNs += end - begin;
        }
        if (config.backend == Backend::Host) {
          senderSamples[index].recvPublishBeginNs = monotonicRawNs();
          storeRelaxed(&relay->completion.value, target);
          senderSamples[index].recvPublishEndNs = monotonicRawNs();
        } else {
          storeRelaxed(&relay->completion.value, target);
        }
        senderSamples[index].sendPublishBeginNs = monotonicRawNs();
        publishCounter(
            config.backend, localSendHead.hostCounter(), target);
        senderSamples[index].sendPublishEndNs = monotonicRawNs();
        while (loadRelaxed(&relay->ack.value) < target) {}
        while (loadRelaxed(senderHostAck) < target) {}
      }
    }
    CUDA_CHECK(cudaStreamSynchronize(senderPollStream));
    std::vector<uint64_t> senderGpuTimes(total);
    CUDA_CHECK(cudaMemcpy(
        senderGpuTimes.data(), senderDeviceTimes,
        sizeof(uint64_t) * total, cudaMemcpyDeviceToHost));
    for (int sample = 0; sample < total; ++sample)
      senderSamples[sample].sendHeadGpuGlobaltimerNs =
          senderGpuTimes[sample];
    collector.finish();
    activities = collector.memcpyActivities();
    if (activities.size() != static_cast<size_t>(total + 1)) {
      std::fprintf(
          stderr, "integrated memcpy count mismatch: %zu != %d\n",
          activities.size(), total + 1);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    localClock.after = clock.read("integrated", 0, "after");
    ClockWindow receiverClock;
    MPI_CHECK(MPI_Recv(
        receiverSamples.data(),
        static_cast<int>(sizeof(ReceiverSample) * receiverSamples.size()),
        MPI_BYTE, 1, 17, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    MPI_CHECK(MPI_Recv(&receiverClock, sizeof(receiverClock), MPI_BYTE, 1, 18, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    senderAck.release();
    CUDA_CHECK(cudaFree(senderDeviceTimes));
    CUDA_CHECK(cudaStreamDestroy(senderPollStream));
    localSendHead.release();

    FILE* output = openOutput(config, "integrated.csv");
    std::fprintf(
        output,
        "backend,size_bytes,sample,memcpy_end_ns,query_success_ns,"
        "relay_observe_ns,recv_publish_begin_ns,recv_publish_end_ns,"
        "recv_gpu_globaltimer_ns,recv_gpu_observe_cpu_ns,"
        "send_publish_begin_ns,send_publish_end_ns,"
        "send_gpu_globaltimer_ns,send_gpu_observe_cpu_ns,"
        "copy_end_to_recv_gpu_observe_us,event_detection_us,relay_us,"
        "recv_publish_us,recv_publish_to_gpu_observe_us,"
        "event_to_send_publish_us,send_publish_to_gpu_observe_us,"
        "copy_end_to_send_gpu_observe_us\n");
    index = 0;
    for (size_t bytes : sizes) {
      for (int sample = 0; sample < config.iterations;
           ++sample, ++index) {
        const auto& sender = senderSamples[index];
        const auto& receiver = receiverSamples[index];
        const uint64_t recvPublishBegin =
            config.backend == Backend::Host
                ? sender.recvPublishBeginNs
                : receiver.publishBeginNs;
        const uint64_t recvPublishEnd =
            config.backend == Backend::Host
                ? sender.recvPublishEndNs
                : receiver.publishEndNs;
        const uint64_t gpuObserve = static_cast<uint64_t>(receiverClock.cpu(receiver.gpuGlobaltimerNs));
        const uint64_t sendHeadGpuObserve = static_cast<uint64_t>(localClock.cpu(sender.sendHeadGpuGlobaltimerNs));
        const auto& activity = activities[index + 1];
        std::fprintf(
            output, "%s,%zu,%d,%llu,%llu,", backendName(config.backend),
            bytes, sample,
            static_cast<unsigned long long>(activity.endNs),
            static_cast<unsigned long long>(sender.querySuccessNs));
        if (config.backend == Backend::Gdr)
          std::fprintf(
              output, "%llu",
              static_cast<unsigned long long>(receiver.relayObserveNs));
        std::fprintf(
            output, ",%llu,%llu,%llu,%.3f,%llu,%llu,%llu,%.3f,"
            "%.6f,%.6f,",
            static_cast<unsigned long long>(recvPublishBegin),
            static_cast<unsigned long long>(recvPublishEnd),
            static_cast<unsigned long long>(receiver.gpuGlobaltimerNs),
            static_cast<double>(gpuObserve),
            static_cast<unsigned long long>(
                sender.sendPublishBeginNs),
            static_cast<unsigned long long>(
                sender.sendPublishEndNs),
            static_cast<unsigned long long>(
                sender.sendHeadGpuGlobaltimerNs),
            static_cast<double>(sendHeadGpuObserve),
            static_cast<double>(
                static_cast<int64_t>(gpuObserve) -
                static_cast<int64_t>(activity.endNs)) / 1000.0,
            static_cast<double>(
                sender.querySuccessNs - activity.endNs) /
                1000.0);
        if (config.backend == Backend::Gdr)
          std::fprintf(
              output, "%.6f",
              static_cast<double>(
                  receiver.relayObserveNs - sender.querySuccessNs) /
                  1000.0);
        std::fprintf(
            output, ",%.6f,%.6f,%.6f,%.6f,%.6f\n",
            static_cast<double>(
                recvPublishEnd - recvPublishBegin) /
                1000.0,
            static_cast<double>(
                static_cast<int64_t>(gpuObserve) -
                static_cast<int64_t>(recvPublishEnd)) / 1000.0,
            static_cast<double>(
                sender.sendPublishEndNs -
                sender.querySuccessNs) / 1000.0,
            static_cast<double>(
                static_cast<int64_t>(sendHeadGpuObserve) -
                static_cast<int64_t>(
                    sender.sendPublishEndNs)) / 1000.0,
            static_cast<double>(
                static_cast<int64_t>(sendHeadGpuObserve) -
                static_cast<int64_t>(activity.endNs)) / 1000.0);
      }
    }
    closeOutput(output);
  }
  MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
}

}  // namespace

int runControl(int argc, char** argv) {

  try {
  int rank = -1;
  int ranks = 0;
  MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
  MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &ranks));
  if (ranks != 2) {
    if (rank == 0)
      std::fprintf(stderr, "control requires exactly two ranks\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  Config config = parseArguments(argc, argv);
  const std::vector<size_t> sizes =
      makeSizes(config.minBytes, config.maxBytes);

  std::filesystem::create_directories(config.outputDirectory);
  NumaPlacement placement(config, rank);
  CUDA_CHECK(cudaSetDevice(rank));
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(
      &stream, cudaStreamNonBlocking));

  ClockProfiler clock(config, rank);
  validateClock(config, clock, stream, rank);
  ProgressAllocation progress;
  int localGdr = progress.tryGdr(128), allGdr = 0;
  MPI_CHECK(MPI_Allreduce(&localGdr, &allGdr, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
  config.backend = allGdr ? Backend::Gdr : Backend::Host;
  if (!allGdr) {
    progress.release();
    progress.allocate(Backend::Host, 128, placement, "host_to_gpu_counter");
  }
  if (!rank) std::fprintf(stderr, "Measured control backend: %s\n", backendName(config.backend));
  std::vector<ComponentSample> components;

  ReceiverSharedMemory shared(placement);
  auto* relay = shared.host();

  if (config.countersOnly) {
    measureCounters(config, progress, clock, stream, rank, placement, components);
    measureReceiveCredit(config, shared, clock, stream, rank, components);
    measureReceiveNotification(config, shared, clock, stream, rank, components);
    measureHostRelay(config, relay, rank, components);
    writeComponents(config, components, rank, placement.node);
    progress.release();
    CUDA_CHECK(cudaStreamDestroy(stream));
    shared.release();
    placement.verifyAffinity("final");
    
    return 0;
  }

  void* destination = nullptr;
  cudaIpcMemHandle_t destinationHandle{};
  if (rank == 1) {
    CUDA_CHECK(cudaMalloc(&destination, config.maxBytes));
    CUDA_CHECK(cudaIpcGetMemHandle(
        &destinationHandle, destination));
  }
  MPI_CHECK(MPI_Bcast(
      &destinationHandle, sizeof(destinationHandle), MPI_BYTE, 1,
      MPI_COMM_WORLD));
  void* remoteDestination = nullptr;
  void* source = nullptr;
  cudaEvent_t event = nullptr;
  if (rank == 0) {
    CUDA_CHECK(cudaMalloc(&source, config.maxBytes));
    CUDA_CHECK(cudaMemset(source, 0x5a, config.maxBytes));
    CUDA_CHECK(cudaIpcOpenMemHandle(
        &remoteDestination, destinationHandle,
        cudaIpcMemLazyEnablePeerAccess));
    CUDA_CHECK(cudaEventCreateWithFlags(
        &event, cudaEventDisableTiming));
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
  measureCounters(config, progress, clock, stream, rank, placement, components);
  measureReceiveCredit(config, shared, clock, stream, rank, components);
  measureReceiveNotification(config, shared, clock, stream, rank, components);
  measureHostRelay(config, relay, rank, components);
  measureCeComponents(config, sizes, remoteDestination, source, stream, event, rank, components);
  writeComponents(config, components, rank, placement.node);
  warmupIntegrated(
      config, sizes, remoteDestination, source, stream, event, rank);
  measureIntegrated(
      config, sizes, remoteDestination, source, stream, event,
      progress, clock, relay, shared.device(), rank, placement);

  MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
  if (rank == 0) {
    CUDA_CHECK(cudaEventDestroy(event));
    CUDA_CHECK(cudaIpcCloseMemHandle(remoteDestination));
    CUDA_CHECK(cudaFree(source));
  } else {
    CUDA_CHECK(cudaFree(destination));
  }
  progress.release();
  CUDA_CHECK(cudaStreamDestroy(stream));
  shared.release();
  placement.verifyAffinity("final");
  if (rank == 0)
    std::printf("Control profile: %s\n", config.outputDirectory.c_str());
  
  return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "control profiler: %s\n", error.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
