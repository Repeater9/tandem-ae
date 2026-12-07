#include "ce/core/error.hpp"
#include "ce/executor/execution_plan.hpp"
#include "ce/executor/executor.hpp"
#include "activity_collector.hpp"
#include "executor_config.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <mpi.h>
#include <nccl.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename T>
__device__ T fromInteger(int value);

template <>
__device__ int32_t fromInteger<int32_t>(int value) {
  return value;
}

template <>
__device__ float fromInteger<float>(int value) {
  return static_cast<float>(value);
}

template <>
__device__ half fromInteger<half>(int value) {
  return __int2half_rn(value);
}

template <>
__device__ __nv_bfloat16 fromInteger<__nv_bfloat16>(
    int value) {
  return __int2bfloat16_rn(value);
}

template <typename T>
__device__ bool equalsInteger(T value, int expected);

template <>
__device__ bool equalsInteger<int32_t>(
    int32_t value, int expected) {
  return value == expected;
}

template <>
__device__ bool equalsInteger<float>(float value, int expected) {
  return value == static_cast<float>(expected);
}

template <>
__device__ bool equalsInteger<half>(half value, int expected) {
  return __half2float(value) == static_cast<float>(expected);
}

template <>
__device__ bool equalsInteger<__nv_bfloat16>(
    __nv_bfloat16 value, int expected) {
  return __bfloat162float(value) ==
         static_cast<float>(expected);
}

template <typename T>
__global__ void initialize(T* buffer, size_t elements, int rank) {
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += gridDim.x * blockDim.x)
    buffer[index] =
        fromInteger<T>(static_cast<int>(index % 8) + rank);
}

template <typename T>
__global__ void validate(
    const T* output, size_t elements, size_t globalOffset,
    int ranks, unsigned long long* errors) {
  unsigned long long localErrors = 0;
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += gridDim.x * blockDim.x) {
    const int base =
        static_cast<int>((globalOffset + index) % 8);
    const int expected =
        base * ranks + ranks * (ranks - 1) / 2;
    if (!equalsInteger(output[index], expected))
      ++localErrors;
  }
  if (localErrors) atomicAdd(errors, localErrors);
}

template <typename T>
__global__ void validateInput(
    const T* input, size_t elements, int rank,
    unsigned long long* errors) {
  unsigned long long localErrors = 0;
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += gridDim.x * blockDim.x) {
    const int expected =
        static_cast<int>(index % 8) + rank;
    if (!equalsInteger(input[index], expected))
      ++localErrors;
  }
  if (localErrors) atomicAdd(errors, localErrors);
}

class DeviceAllocation {
 public:
  DeviceAllocation() = default;
  ~DeviceAllocation() {
    if (pointer_) cudaFree(pointer_);
  }

  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;

  void allocate(size_t bytes) {
    if (pointer_) throw std::runtime_error("duplicate device allocation");
    CE_CUDA_CHECK(cudaMalloc(&pointer_, bytes));
  }

  void* get() const { return pointer_; }

 private:
  void* pointer_ = nullptr;
};

class Event {
 public:
  Event() { CE_CUDA_CHECK(cudaEventCreate(&event_)); }
  ~Event() {
    if (event_) cudaEventDestroy(event_);
  }

  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;

  cudaEvent_t get() const { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
};

struct TypeSpec {
  std::string name;
  ce::DataType dataType;
  ncclDataType_t ncclType;
  size_t bytes;
};

TypeSpec parseType(const std::string& name) {
  if (name == "int32")
    return {name, ce::DataType::Int32, ncclInt32, sizeof(int32_t)};
  if (name == "float32")
    return {name, ce::DataType::Float32, ncclFloat32, sizeof(float)};
  if (name == "float16")
    return {name, ce::DataType::Float16, ncclFloat16, sizeof(half)};
  if (name == "bfloat16")
    return {
        name, ce::DataType::BFloat16, ncclBfloat16, sizeof(__nv_bfloat16)};
  throw std::runtime_error("unsupported datatype: " + name);
}

bool validationEnabled() {
  const char* value = std::getenv("CE_PLAN_PERF_VALIDATE");
  if (!value || value[0] == '\0' || std::string(value) == "1")
    return true;
  if (std::string(value) == "0") return false;
  throw std::runtime_error(
      "CE_PLAN_PERF_VALIDATE must be 0 or 1");
}

template <typename T>
void initializeInput(
    void* input, size_t elements, int rank,
    cudaStream_t stream) {
  initialize<<<64, 256, 0, stream>>>(
      static_cast<T*>(input), elements, rank);
}

template <typename T>
void validateOutput(
    const void* output, size_t elements, size_t globalOffset,
    int ranks, void* errors, cudaStream_t stream) {
  validate<<<64, 256, 0, stream>>>(
      static_cast<const T*>(output), elements, globalOffset,
      ranks, static_cast<unsigned long long*>(errors));
}

struct BufferLayout {
  size_t inputBytes = 0;
  size_t outputBytes = 0;
  size_t inputOffset = 0;
  size_t outputOffset = 0;
  size_t sharedBytes = 0;
};

BufferLayout bufferLayout(const std::string& collective,
                          bool inPlace, size_t messageBytes,
                          int rank, int ranks) {
  BufferLayout layout{};
  if (collective == "allreduce" || collective == "alltoall") {
    layout.inputBytes = messageBytes;
    layout.outputBytes = messageBytes;
  } else if (collective == "reducescatter") {
    if (messageBytes % static_cast<size_t>(ranks) != 0)
      throw std::runtime_error(
          "ReduceScatter message bytes must be divisible by ranks");
    layout.inputBytes = messageBytes;
    layout.outputBytes = messageBytes / ranks;
    if (inPlace)
      layout.outputOffset =
          static_cast<size_t>(rank) * layout.outputBytes;
  } else if (collective == "allgather") {
    if (messageBytes % static_cast<size_t>(ranks) != 0)
      throw std::runtime_error(
          "AllGather message bytes must be divisible by ranks");
    layout.inputBytes = messageBytes / ranks;
    layout.outputBytes = messageBytes;
    if (inPlace)
      layout.inputOffset =
          static_cast<size_t>(rank) * layout.inputBytes;
  } else {
    throw std::runtime_error(
        "ce_plan_perf does not know the buffer geometry for collective '" +
        collective + "'");
  }

  if (inPlace)
    layout.sharedBytes =
        std::max(layout.inputOffset + layout.inputBytes,
                 layout.outputOffset + layout.outputBytes);
  return layout;
}

double busBandwidthFactor(const std::string& collective, int ranks) {
  if (collective == "allreduce")
    return 2.0 * static_cast<double>(ranks - 1) / ranks;
  if (collective == "reducescatter" ||
      collective == "allgather" ||
      collective == "alltoall")
    return static_cast<double>(ranks - 1) / ranks;
  throw std::runtime_error(
      "ce_plan_perf does not know the bus-bandwidth factor for '" +
      collective + "'");
}

struct PlanSpec {
  std::string id;
  std::string path;
  size_t messageBytes = 0;
};

struct PlanMeasurement {
  std::string name;
  std::string collective;
  double averageMilliseconds = 0.0;
  double algorithmGiBPerSecond = 0.0;
  double busGiBPerSecond = 0.0;
};

std::vector<PlanSpec> loadManifest(const std::string& path) {
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("cannot open measurement manifest: " + path);
  std::vector<PlanSpec> plans;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty()) continue;
    std::istringstream fields(line);
    PlanSpec plan;
    std::string messageBytes;
    if (!std::getline(fields, plan.id, '\t') ||
        !std::getline(fields, plan.path, '\t') ||
        !std::getline(fields, messageBytes) ||
        plan.id.empty() || plan.path.empty() || messageBytes.empty())
      throw std::runtime_error(
          "manifest rows must be "
          "<id><tab><plan-path><tab><message-bytes>");
    plan.messageBytes = std::stoull(messageBytes);
    if (plan.messageBytes == 0)
      throw std::runtime_error("manifest message bytes must be positive");
    plans.push_back(std::move(plan));
  }
  if (plans.empty())
    throw std::runtime_error("measurement manifest must not be empty");
  return plans;
}

void checkNccl(ncclResult_t result) {
  if (result != ncclSuccess) throw std::runtime_error(ncclGetErrorString(result));
}

class NcclBaseline {
 public:
  NcclBaseline(int rank, int ranks) {
    ncclUniqueId id{};
    if (rank == 0) checkNccl(ncclGetUniqueId(&id));
    CE_MPI_CHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    checkNccl(ncclCommInitRank(&comm_, ranks, id, rank));
  }

  ~NcclBaseline() { ncclCommDestroy(comm_); }
  NcclBaseline(const NcclBaseline&) = delete;
  NcclBaseline& operator=(const NcclBaseline&) = delete;

  void execute(const std::string& collective, void* input, void* output,
               size_t outputElements, ncclDataType_t type, cudaStream_t stream) {
    if (collective == "allreduce")
      checkNccl(ncclAllReduce(input, output, outputElements, type, ncclSum, comm_, stream));
    else if (collective == "reducescatter")
      checkNccl(ncclReduceScatter(input, output, outputElements, type, ncclSum, comm_, stream));
    else
      throw std::runtime_error("unsupported NCCL comparison: " + collective);
  }

 private:
  ncclComm_t comm_{};
};

PlanMeasurement measurePlan(
    const PlanSpec& spec, size_t messageBytes, int warmups,
    int iterations, const TypeSpec& type, int rank, int ranks,
    ce::Executor* executor, NcclBaseline* baseline, cudaStream_t stream,
    bool validatePlanOutput) {
  ce::ExecutionPlan plan(spec.path);
  if (plan.rankCount() != ranks ||
      !plan.matches(messageBytes, ranks))
    throw std::runtime_error(
        "execution plan does not match this invocation: " +
        spec.path);
  if (plan.bufferAliasing() == ce::BufferAliasing::Either)
    throw std::runtime_error(
        "plan_perf requires an explicit disjoint or exact aliasing "
        "variant");
  const bool inPlace =
      plan.bufferAliasing() == ce::BufferAliasing::Exact;
  const BufferLayout layout =
      bufferLayout(plan.collective(), inPlace, messageBytes,
                   rank, ranks);
  if (layout.inputBytes % type.bytes != 0 ||
      layout.outputBytes % type.bytes != 0)
    throw std::runtime_error(
        "derived input/output buffers are not datatype aligned");

  DeviceAllocation sharedAllocation;
  DeviceAllocation inputAllocation;
  DeviceAllocation outputAllocation;
  DeviceAllocation errors;
  void* input = nullptr;
  void* output = nullptr;
  if (inPlace) {
    sharedAllocation.allocate(layout.sharedBytes);
    input = static_cast<char*>(sharedAllocation.get()) +
            layout.inputOffset;
    output = static_cast<char*>(sharedAllocation.get()) +
             layout.outputOffset;
  } else {
    inputAllocation.allocate(layout.inputBytes);
    outputAllocation.allocate(layout.outputBytes);
    input = inputAllocation.get();
    output = outputAllocation.get();
  }
  errors.allocate(sizeof(unsigned long long));

  std::unique_ptr<ce::PreparedExecution> prepared;
  if (executor) {
    prepared = executor->prepare(plan, input, layout.inputBytes, output,
                                 layout.outputBytes, type.dataType);
  }
  const auto execute = [&] {
    if (prepared) prepared->execute(stream);
    else baseline->execute(plan.collective(), input, output,
                           layout.outputBytes / type.bytes, type.ncclType, stream);
  };

  const auto initializeCurrentInput = [&] {
    switch (type.dataType) {
      case ce::DataType::Float16:
        initializeInput<half>(
            input, layout.inputBytes / type.bytes, rank, stream);
        break;
      case ce::DataType::BFloat16:
        initializeInput<__nv_bfloat16>(
            input, layout.inputBytes / type.bytes, rank, stream);
        break;
      case ce::DataType::Float32:
        initializeInput<float>(
            input, layout.inputBytes / type.bytes, rank, stream);
        break;
      case ce::DataType::Int32:
        initializeInput<int32_t>(
            input, layout.inputBytes / type.bytes, rank, stream);
        break;
    }
  };
  const size_t outputElements = layout.outputBytes / type.bytes;
  const size_t outputGlobalOffset =
      plan.collective() == "reducescatter"
          ? static_cast<size_t>(rank) * outputElements
          : 0;
  const auto validateCurrentOutput = [&] {
    CE_CUDA_CHECK(cudaMemsetAsync(
        errors.get(), 0, sizeof(unsigned long long), stream));
    switch (type.dataType) {
      case ce::DataType::Float16:
        validateOutput<half>(
            output, outputElements, outputGlobalOffset, ranks,
            errors.get(), stream);
        break;
      case ce::DataType::BFloat16:
        validateOutput<__nv_bfloat16>(
            output, outputElements, outputGlobalOffset, ranks,
            errors.get(), stream);
        break;
      case ce::DataType::Float32:
        validateOutput<float>(
            output, outputElements, outputGlobalOffset, ranks,
            errors.get(), stream);
        break;
      case ce::DataType::Int32:
        validateOutput<int32_t>(
            output, outputElements, outputGlobalOffset, ranks,
            errors.get(), stream);
        break;
    }
    unsigned long long hostErrors = 0;
    CE_CUDA_CHECK(cudaMemcpyAsync(
        &hostErrors, errors.get(), sizeof(hostErrors),
        cudaMemcpyDeviceToHost, stream));
    CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (hostErrors != 0)
      throw std::runtime_error(
          "plan correctness failed with " +
          std::to_string(hostErrors) + " mismatches");
  };
  const auto validateImmutableInput = [&] {
    if (inPlace) return;
    CE_CUDA_CHECK(cudaMemsetAsync(
        errors.get(), 0, sizeof(unsigned long long), stream));
    switch (type.dataType) {
      case ce::DataType::Float16:
        validateInput<<<64, 256, 0, stream>>>(
            static_cast<const half*>(input),
            layout.inputBytes / type.bytes, rank,
            static_cast<unsigned long long*>(errors.get()));
        break;
      case ce::DataType::BFloat16:
        validateInput<<<64, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input),
            layout.inputBytes / type.bytes, rank,
            static_cast<unsigned long long*>(errors.get()));
        break;
      case ce::DataType::Float32:
        validateInput<<<64, 256, 0, stream>>>(
            static_cast<const float*>(input),
            layout.inputBytes / type.bytes, rank,
            static_cast<unsigned long long*>(errors.get()));
        break;
      case ce::DataType::Int32:
        validateInput<<<64, 256, 0, stream>>>(
            static_cast<const int32_t*>(input),
            layout.inputBytes / type.bytes, rank,
            static_cast<unsigned long long*>(errors.get()));
        break;
    }
    unsigned long long hostErrors = 0;
    CE_CUDA_CHECK(cudaMemcpyAsync(
        &hostErrors, errors.get(), sizeof(hostErrors),
        cudaMemcpyDeviceToHost, stream));
    CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (hostErrors != 0)
      throw std::runtime_error(
          "out-of-place plan modified input with " +
          std::to_string(hostErrors) + " mismatches");
  };

  if (validatePlanOutput) {
    initializeCurrentInput();
    execute();
    CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    validateCurrentOutput();
    validateImmutableInput();
  }

  for (int iteration = 0; iteration < warmups; ++iteration) {
    if (inPlace && validatePlanOutput) {
      initializeCurrentInput();
      CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    execute();
    CE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  Event start;
  Event stop;
  ActivityCollector activityCollector;
  std::string activityPath;
  const char* activityDirectory =
      std::getenv("CE_CUPTI_ACTIVITY_DIR");
  if (activityDirectory && activityDirectory[0] != '\0') {
    activityPath =
        std::string(activityDirectory) + "/activity_rank_" +
        std::to_string(rank) + ".csv";
    activityCollector.start(
        activityPath.c_str(), rank,
        static_cast<size_t>(iterations) * 8 + 1024);
    CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
  }
  double globalTotalMilliseconds = 0.0;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    if (inPlace && validatePlanOutput) {
      initializeCurrentInput();
      CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    CE_CUDA_CHECK(cudaEventRecord(start.get(), stream));
    execute();
    CE_CUDA_CHECK(cudaEventRecord(stop.get(), stream));
    CE_CUDA_CHECK(cudaEventSynchronize(stop.get()));

    float localMilliseconds = 0.0F;
    CE_CUDA_CHECK(cudaEventElapsedTime(
        &localMilliseconds, start.get(), stop.get()));
    const double local = localMilliseconds;
    double global = 0.0;
    CE_MPI_CHECK(MPI_Allreduce(
        &local, &global, 1, MPI_DOUBLE, MPI_MAX,
        MPI_COMM_WORLD));
    globalTotalMilliseconds += global;
  }
  if (!activityPath.empty()) {
    CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    activityCollector.finish();
  }
  const double averageMilliseconds =
      globalTotalMilliseconds / iterations;
  constexpr double bytesPerGiB =
      static_cast<double>(uint64_t{1} << 30);
  const double algorithmGiBPerSecond =
      static_cast<double>(messageBytes) * 1000.0 /
      (averageMilliseconds * bytesPerGiB);
  const double busGiBPerSecond =
      algorithmGiBPerSecond *
      busBandwidthFactor(plan.collective(), ranks);

  prepared.reset();
  return {
      plan.name(), plan.collective(), averageMilliseconds,
      algorithmGiBPerSecond, busGiBPerSecond};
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
    const bool ncclMode = argc >= 2 && std::string(argv[1]) == "--nccl";
    if (ncclMode) {
      ++argv;
      --argc;
    }
    const bool manifestMode =
        argc >= 2 && std::string(argv[1]) == "--manifest";
    if ((!manifestMode && (argc < 2 || argc > 6)) ||
        (manifestMode && argc != 6))
      throw std::runtime_error(
          "usage: ce_plan_perf <plan.json> [message-bytes] "
          "[warmups] [iterations] "
          "[float16|bfloat16|float32|int32]\n"
          "   or: ce_plan_perf --manifest <manifest.tsv> "
          "<warmups> <iterations> "
          "<float16|bfloat16|float32|int32>");

    const size_t singleMessageBytes =
        !manifestMode && argc >= 3
            ? std::stoull(argv[2])
            : size_t{1} << 28;
    const int warmups = manifestMode
        ? std::stoi(argv[3])
        : (argc >= 4 ? std::stoi(argv[3]) : 50);
    const int iterations = manifestMode
        ? std::stoi(argv[4])
        : (argc >= 5 ? std::stoi(argv[4]) : 100);
    const TypeSpec type = parseType(manifestMode
        ? argv[5]
        : (argc >= 6 ? argv[5] : "int32"));
    const bool validatePlanOutput = validationEnabled();
    if (!manifestMode &&
        (singleMessageBytes == 0 ||
         singleMessageBytes % type.bytes != 0))
      throw std::runtime_error(
          "message bytes must be positive and datatype aligned");
    if (warmups < 0 || iterations <= 0)
      throw std::runtime_error(
          "warmups must be non-negative and iterations positive");

    const char* sharedDevice = std::getenv("CE_TEST_SHARED_DEVICE");
    const int requestedDevice =
        sharedDevice ? std::stoi(sharedDevice) : -1;
    const std::vector<PlanSpec> plans =
        manifestMode
            ? loadManifest(argv[2])
            : std::vector<PlanSpec>{{"", argv[1], singleMessageBytes}};
    std::unique_ptr<ce::Executor> executor;
    std::unique_ptr<NcclBaseline> baseline;
    if (ncclMode) {
      CE_CUDA_CHECK(cudaSetDevice(rank));
      baseline = std::make_unique<NcclBaseline>(rank, ranks);
      if (rank == 0) {
        int version = 0;
        checkNccl(ncclGetVersion(&version));
        Dl_info library{};
        if (!dladdr(reinterpret_cast<void*>(ncclGetVersion), &library))
          throw std::runtime_error("cannot identify the loaded NCCL library");
        std::cout << "NCCL version=" << version << " library=" << library.dli_fname << std::endl;
      }
    } else {
      executor = std::make_unique<ce::Executor>(
          MPI_COMM_WORLD, ce::evaluation::executorConfigFromEnvironment(), requestedDevice);
      CE_CUDA_CHECK(cudaSetDevice(executor->device()));
    }
    cudaStream_t stream = nullptr;
    CE_CUDA_CHECK(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaDeviceProp deviceInfo{};
    if (rank == 0 && manifestMode) {
      int device = 0;
      CE_CUDA_CHECK(cudaGetDevice(&device));
      CE_CUDA_CHECK(cudaGetDeviceProperties(&deviceInfo, device));
    }
    if (rank == 0 && !validatePlanOutput)
      std::cout << "VALIDATION: disabled" << std::endl;
    for (const PlanSpec& spec : plans) {
      if (spec.messageBytes % type.bytes != 0)
        throw std::runtime_error(
            "manifest message bytes are not datatype aligned");
      const PlanMeasurement measurement = measurePlan(
          spec, spec.messageBytes, warmups, iterations, type, rank,
          ranks, executor.get(), baseline.get(), stream, validatePlanOutput);
      if (rank != 0) continue;
      if (sharedDevice)
        std::cout << "MODE: same-GPU multi-process emulation"
                  << std::endl;
      if (manifestMode) {
        std::cout << "MEASUREMENT\t" << spec.id << '\t' << deviceInfo.name << '\t'
                  << std::fixed << std::setprecision(6)
                  << measurement.averageMilliseconds * 1000.0 << '\t'
                  << measurement.busGiBPerSecond << '\n';
      }
      if (manifestMode) std::cout << "RESULT id=" << spec.id << " ";
      std::cout << std::fixed << std::setprecision(6)
                << "plan " << measurement.name
                << ", collective " << measurement.collective
                << ", datatype " << type.name
                << ", NP" << ranks << ", " << spec.messageBytes
                << " message bytes: average "
                << measurement.averageMilliseconds
                << " ms, algbw "
                << measurement.algorithmGiBPerSecond
                << " GiB/s, busbw "
                << measurement.busGiBPerSecond
                << " GiB/s" << std::endl;
    }
    CE_CUDA_CHECK(cudaStreamDestroy(stream));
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
