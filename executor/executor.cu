#include "ce/executor/local_reduction.hpp"
#include "ce/executor/executor.hpp"

#include "ce/core/communicator.hpp"
#include "ce/core/error.hpp"
#include "ce/core/proxy.hpp"
#include "ce/device/device_syncer.cuh"
#include "execution_common.cuh"
#include "execution_plan_internal.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace ce {
namespace {

class DeviceAllocation {
 public:
  DeviceAllocation() = default;
  explicit DeviceAllocation(size_t bytes) { allocate(bytes); }
  ~DeviceAllocation() {
    if (pointer_) cudaFree(pointer_);
  }

  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;

  void allocate(size_t bytes) {
    if (pointer_)
      throw Error("device allocation is already initialized");
    bytes_ = bytes;
    if (bytes_ != 0)
      CE_CUDA_CHECK(cudaMalloc(&pointer_, bytes_));
  }

  void copyFrom(const void* source, size_t bytes) {
    if (bytes > bytes_)
      throw Error("host-to-device copy exceeds allocation");
    if (bytes != 0)
      CE_CUDA_CHECK(cudaMemcpy(
          pointer_, source, bytes, cudaMemcpyHostToDevice));
  }

  void zero() {
    if (bytes_ != 0)
      CE_CUDA_CHECK(cudaMemset(pointer_, 0, bytes_));
  }

  void* get() const { return pointer_; }
  size_t bytes() const { return bytes_; }

  template <typename T>
  T* as() const {
    return static_cast<T*>(pointer_);
  }

 private:
  void* pointer_ = nullptr;
  size_t bytes_ = 0;
};

size_t dataTypeBytes(DataType dataType) {
  switch (dataType) {
    case DataType::Float16:
    case DataType::BFloat16:
      return 2;
    case DataType::Float32:
    case DataType::Int32:
      return 4;
  }
  throw Error("unsupported executor datatype");
}

bool rangesOverlap(
    const void* left, size_t leftBytes,
    const void* right, size_t rightBytes) {
  const uintptr_t leftBegin = reinterpret_cast<uintptr_t>(left);
  const uintptr_t rightBegin = reinterpret_cast<uintptr_t>(right);
  const uintptr_t leftEnd = leftBegin + leftBytes;
  const uintptr_t rightEnd = rightBegin + rightBytes;
  if (leftEnd < leftBegin || rightEnd < rightBegin)
    throw Error("executor buffer address range overflows");
  return leftBegin < rightEnd && rightBegin < leftEnd;
}

#if defined(__CUDACC__)

// Match NCCL Simple protocol ordering: volatile progress loads must be
// paired with volatile payload loads; data readiness is published with one
// system fence followed by one relaxed system store.
__device__ __forceinline__ uint64_t loadVolatileGlobal(
    const uint64_t* pointer) {
  uint64_t value;
  asm volatile(
      "ld.volatile.global.u64 %0, [%1];"
      : "=l"(value)
      : "l"(pointer)
      : "memory");
  return value;
}

__device__ __forceinline__ void storeRelaxedSystem(
    uint64_t* pointer, uint64_t value) {
  asm volatile(
      "st.relaxed.sys.global.u64 [%0], %1;"
      :
      : "l"(pointer), "l"(value)
      : "memory");
}

__device__ __forceinline__ void fenceAcquireReleaseSystem() {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ char* resolveBuffer(
    const detail::DeviceBufferRef& reference,
    void* input, void* output, void* scratch,
    const ConnectionDeviceHandle* connections,
    const ConnectionDeviceState* state,
    uint64_t slotBytes) {
  switch (reference.type) {
    case detail::DeviceBufferType::Input:
      return static_cast<char*>(input) + reference.offset;
    case detail::DeviceBufferType::Output:
      return static_cast<char*>(output) + reference.offset;
    case detail::DeviceBufferType::Scratch:
      return static_cast<char*>(scratch) + reference.offset;
    case detail::DeviceBufferType::SendFifo: {
      const int peer = reference.peer;
      const uint64_t target = state->activeSendStep[peer];
      const uint64_t step = target - 1;
      return connections[peer].sendFifo +
             (step % ConnectionDepth) * slotBytes +
             reference.offset;
    }
    case detail::DeviceBufferType::RecvFifo: {
      const int peer = reference.peer;
      const uint64_t step = state->activeRecvStep[peer] - 1;
      return connections[peer].recvFifo +
             (step % ConnectionDepth) * slotBytes +
             reference.offset;
    }
  }
  return nullptr;
}

union __align__(16) Pack16 {
  uint4 bits;
  uint64_t u64[2];
};

struct ResolvedOperation {
  const char* inputs[detail::MaxOperationOperands];
  char* outputs[detail::MaxOperationOperands];
};

__device__ __forceinline__ void resolveOperation(
    const detail::DeviceOperation& operation,
    void* input, void* output, void* scratch,
    const ConnectionDeviceHandle* connections,
    const ConnectionDeviceState* state,
    uint64_t slotBytes,
    ResolvedOperation& resolved) {
  if (threadIdx.x < operation.nInputs)
    resolved.inputs[threadIdx.x] = resolveBuffer(
        operation.inputs[threadIdx.x], input, output, scratch,
        connections, state, slotBytes);
  if (threadIdx.x < operation.nOutputs)
    resolved.outputs[threadIdx.x] = resolveBuffer(
        operation.outputs[threadIdx.x], input, output, scratch,
        connections, state, slotBytes);
  __syncthreads();
}

__device__ __forceinline__ Pack16 loadVolatilePack16(
    const Pack16* pointer) {
  Pack16 value;
  asm volatile(
      "ld.volatile.global.v2.b64 {%0, %1}, [%2];"
      : "=l"(value.u64[0]), "=l"(value.u64[1])
      : "l"(pointer)
      : "memory");
  return value;
}

template <typename T>
__device__ __forceinline__ T loadVolatileScalar(
    const T* pointer);

template <>
__device__ __forceinline__ int32_t loadVolatileScalar<int32_t>(
    const int32_t* pointer) {
  uint32_t bits;
  asm volatile(
      "ld.volatile.global.u32 %0, [%1];"
      : "=r"(bits)
      : "l"(pointer)
      : "memory");
  return static_cast<int32_t>(bits);
}

template <>
__device__ __forceinline__ float loadVolatileScalar<float>(
    const float* pointer) {
  uint32_t bits;
  asm volatile(
      "ld.volatile.global.u32 %0, [%1];"
      : "=r"(bits)
      : "l"(pointer)
      : "memory");
  return __uint_as_float(bits);
}

template <>
__device__ __forceinline__ half loadVolatileScalar<half>(
    const half* pointer) {
  uint16_t bits;
  asm volatile(
      "ld.volatile.global.u16 %0, [%1];"
      : "=h"(bits)
      : "l"(pointer)
      : "memory");
  return __ushort_as_half(bits);
}

template <>
__device__ __forceinline__ __nv_bfloat16
loadVolatileScalar<__nv_bfloat16>(
    const __nv_bfloat16* pointer) {
  uint16_t bits;
  asm volatile(
      "ld.volatile.global.u16 %0, [%1];"
      : "=h"(bits)
      : "l"(pointer)
      : "memory");
  return __ushort_as_bfloat16(bits);
}

__device__ __forceinline__ char loadVolatileByte(
    const char* pointer) {
  uint32_t bits;
  asm volatile(
      "ld.volatile.global.u8 %0, [%1];"
      : "=r"(bits)
      : "l"(pointer)
      : "memory");
  return static_cast<char>(bits);
}

template <typename T>
__device__ __forceinline__ void addPack(
    Pack16& value, const Pack16& addend);

template <>
__device__ __forceinline__ void addPack<int32_t>(
    Pack16& value, const Pack16& addend) {
  int4& values = reinterpret_cast<int4&>(value);
  const int4& addends = reinterpret_cast<const int4&>(addend);
  values.x += addends.x;
  values.y += addends.y;
  values.z += addends.z;
  values.w += addends.w;
}

template <>
__device__ __forceinline__ void addPack<float>(
    Pack16& value, const Pack16& addend) {
  float4& values = reinterpret_cast<float4&>(value);
  const float4& addends =
      reinterpret_cast<const float4&>(addend);
  values.x += addends.x;
  values.y += addends.y;
  values.z += addends.z;
  values.w += addends.w;
}

template <>
__device__ __forceinline__ void addPack<half>(
    Pack16& value, const Pack16& addend) {
  half2* values = reinterpret_cast<half2*>(&value);
  const half2* addends =
      reinterpret_cast<const half2*>(&addend);
#pragma unroll
  for (uint32_t index = 0; index < 4; ++index)
    values[index] = __hadd2(values[index], addends[index]);
}

template <>
__device__ __forceinline__ void addPack<__nv_bfloat16>(
    Pack16& value, const Pack16& addend) {
  __nv_bfloat162* values =
      reinterpret_cast<__nv_bfloat162*>(&value);
  const __nv_bfloat162* addends =
      reinterpret_cast<const __nv_bfloat162*>(&addend);
#pragma unroll
  for (uint32_t index = 0; index < 4; ++index)
    values[index] = __hadd2(values[index], addends[index]);
}

template <typename T>
__device__ __forceinline__ T addScalar(T left, T right) {
  return left + right;
}

template <>
__device__ __forceinline__ half addScalar(
    half left, half right) {
  return __hadd(left, right);
}

template <>
__device__ __forceinline__ __nv_bfloat16 addScalar(
    __nv_bfloat16 left, __nv_bfloat16 right) {
  return __hadd(left, right);
}

template <typename T, uint32_t Sources>
__device__ __forceinline__ void executeReduceSources(
    const detail::DeviceOperation& operation,
    const ResolvedOperation& resolved) {
  static_assert(
      Sources >= 2 && Sources <= detail::MaxOperationOperands);
  const uint64_t elements =
      operation.outputs[0].bytes / sizeof(T);

  bool vectorized = true;
#pragma unroll
  for (uint32_t source = 0; source < Sources; ++source)
    vectorized &=
        (reinterpret_cast<uintptr_t>(resolved.inputs[source]) &
         (alignof(Pack16) - 1)) == 0;
  for (uint32_t destination = 0;
       destination < operation.nOutputs; ++destination)
    vectorized &=
        (reinterpret_cast<uintptr_t>(
             resolved.outputs[destination]) &
         (alignof(Pack16) - 1)) == 0;

  const uint64_t globalThread =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x +
      threadIdx.x;
  const uint64_t globalStride =
      static_cast<uint64_t>(gridDim.x) * blockDim.x;
  uint64_t processed = 0;
  if (vectorized) {
    constexpr uint64_t Unroll =
        Sources <= 4 ? 4 : 2;
    constexpr uint64_t ElementsPerPack =
        sizeof(Pack16) / sizeof(T);
    const uint64_t packs = elements / ElementsPerPack;
    const uint64_t unrolledStride = globalStride * Unroll;
    const uint64_t unrolledPacks =
        packs / unrolledStride * unrolledStride;
    for (uint64_t base = globalThread; base < unrolledPacks;
         base += unrolledStride) {
      Pack16 values[Unroll];
#pragma unroll
      for (uint32_t item = 0; item < Unroll; ++item)
        values[item] = loadVolatilePack16(
            reinterpret_cast<const Pack16*>(
                resolved.inputs[0]) +
            base + item * globalStride);
#pragma unroll
      for (uint32_t source = 1; source < Sources; ++source) {
#pragma unroll
        for (uint32_t item = 0; item < Unroll; ++item)
          addPack<T>(
              values[item],
              loadVolatilePack16(
                  reinterpret_cast<const Pack16*>(
                      resolved.inputs[source]) +
                  base +
                  item * globalStride));
      }
      for (uint32_t destination = 0;
           destination < operation.nOutputs; ++destination) {
#pragma unroll
        for (uint32_t item = 0; item < Unroll; ++item)
          reinterpret_cast<Pack16*>(
              resolved.outputs[destination])[
              base + item * globalStride] = values[item];
      }
    }
    for (uint64_t index = unrolledPacks + globalThread;
         index < packs; index += globalStride) {
      Pack16 value =
          loadVolatilePack16(
              reinterpret_cast<const Pack16*>(
                  resolved.inputs[0]) +
              index);
#pragma unroll
      for (uint32_t source = 1; source < Sources; ++source)
        addPack<T>(
            value,
            loadVolatilePack16(
                reinterpret_cast<const Pack16*>(
                    resolved.inputs[source]) +
                index));
      for (uint32_t destination = 0;
           destination < operation.nOutputs; ++destination)
        reinterpret_cast<Pack16*>(
            resolved.outputs[destination])[index] = value;
    }
    processed = packs * ElementsPerPack;
  }

  for (uint64_t index = processed + globalThread;
       index < elements; index += globalStride) {
    T value = loadVolatileScalar(
        reinterpret_cast<const T*>(resolved.inputs[0]) + index);
#pragma unroll
    for (uint32_t source = 1; source < Sources; ++source)
      value = addScalar(
          value,
          loadVolatileScalar(
              reinterpret_cast<const T*>(
                  resolved.inputs[source]) +
              index));
    for (uint32_t destination = 0;
         destination < operation.nOutputs; ++destination)
      reinterpret_cast<T*>(
          resolved.outputs[destination])[index] = value;
  }
}

template <typename T>
__device__ __forceinline__ void executeReduceType(
    const detail::DeviceOperation& operation,
    const ResolvedOperation& resolved) {
#define CE_REDUCE_CASE(count)                                      \
  case count:                                                      \
    executeReduceSources<T, count>(                                \
        operation, resolved);                                      \
    break
  switch (operation.nInputs) {
    CE_REDUCE_CASE(2);
    CE_REDUCE_CASE(3);
    CE_REDUCE_CASE(4);
    CE_REDUCE_CASE(5);
    CE_REDUCE_CASE(6);
    CE_REDUCE_CASE(7);
    CE_REDUCE_CASE(8);
  }
#undef CE_REDUCE_CASE
}

__device__ __forceinline__ void executeReduce(
    const detail::DeviceOperation& operation,
    DataType dataType,
    const ResolvedOperation& resolved) {
  switch (dataType) {
    case DataType::Float16:
      executeReduceType<half>(
          operation, resolved);
      break;
    case DataType::BFloat16:
      executeReduceType<__nv_bfloat16>(
          operation, resolved);
      break;
    case DataType::Float32:
      executeReduceType<float>(
          operation, resolved);
      break;
    case DataType::Int32:
      executeReduceType<int32_t>(
          operation, resolved);
      break;
  }
}

__device__ __forceinline__ void executeCopy(
    const detail::DeviceOperation& operation,
    const ResolvedOperation& resolved) {
  const char* source = resolved.inputs[0];
  bool vectorized =
      (reinterpret_cast<uintptr_t>(source) &
       (alignof(Pack16) - 1)) == 0;
  for (uint32_t destination = 0;
       destination < operation.nOutputs; ++destination) {
    vectorized &=
        (reinterpret_cast<uintptr_t>(
             resolved.outputs[destination]) &
         (alignof(Pack16) - 1)) == 0;
  }
  const uint64_t globalThread =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x +
      threadIdx.x;
  const uint64_t globalStride =
      static_cast<uint64_t>(gridDim.x) * blockDim.x;
  uint64_t processed = 0;
  if (vectorized) {
    const uint64_t packs =
        operation.inputs[0].bytes / sizeof(Pack16);
    const Pack16* sourcePacks =
        reinterpret_cast<const Pack16*>(source);
    for (uint64_t index = globalThread; index < packs;
         index += globalStride) {
      const Pack16 value =
          loadVolatilePack16(sourcePacks + index);
      for (uint32_t destination = 0;
           destination < operation.nOutputs; ++destination)
        reinterpret_cast<Pack16*>(
            resolved.outputs[destination])[index] = value;
    }
    processed = packs * sizeof(Pack16);
  }
  for (uint64_t index = processed + globalThread;
       index < operation.inputs[0].bytes; index += globalStride) {
    const char value = loadVolatileByte(source + index);
    for (uint32_t destination = 0;
         destination < operation.nOutputs; ++destination)
      resolved.outputs[destination][index] = value;
  }
}

struct DynamicOperationExecutor {
  __device__ __forceinline__ static void execute(
      const detail::DeviceOperation& operation,
      DataType dataType,
      const ResolvedOperation& resolved) {
    if (operation.kind == detail::DeviceOperationKind::Copy) {
      executeCopy(operation, resolved);
    } else if (
        operation.kind == detail::DeviceOperationKind::Reduce) {
      executeReduce(operation, dataType, resolved);
    } else {
      asm volatile("trap;");
    }
  }
};

template <typename OperationExecutor, bool ProfileSteps = false>
__device__ __forceinline__ void executeProgram(
    void* input, void* output, void* scratch,
    DataType dataType,
    const detail::DeviceOperation* operations,
    const detail::DeviceGpuStep* steps,
    uint32_t stepCount,
    const ConnectionDeviceHandle* connections,
    ConnectionDeviceState* state,
    int rank, int ranks, uint64_t slotBytes,
    DeviceSyncer* syncer, uint64_t* stepTimestamps = nullptr) {
  __shared__ ResolvedOperation resolved;
  const int lane = threadIdx.x & 31;
  const bool controller =
      blockIdx.x == 0 && threadIdx.x < 32 && lane < ranks &&
      lane != rank;

  uint64_t sendStep = 0;
  uint64_t executionSendBase = 0;
  uint64_t recvStep = 0;
  uint64_t sendHeadCache = 0;
  uint64_t recvTailCache = 0;
  if (controller) {
    sendStep = state->sendStep[lane];
    executionSendBase = sendStep;
    recvStep = state->recvStep[lane];
    sendHeadCache = state->sendHeadCache[lane];
    recvTailCache = state->recvTailCache[lane];
  }

  for (uint32_t stepIndex = 0;
       stepIndex < stepCount; ++stepIndex) {
    uint64_t stepStart = 0;
    if constexpr (ProfileSteps) {
      if (threadIdx.x == 0)
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stepStart) :: "memory");
    }
    const detail::DeviceGpuStep& step = steps[stepIndex];
    const uint32_t bit =
        controller ? (uint32_t{1} << lane) : 0;
    const uint32_t sendAdvance =
        controller ? step.sendAdvance[lane] : 0;
    const bool sends = controller && sendAdvance != 0;
    const bool sendsFromFifo =
        sends && (step.sendFifoMask & bit);
    const bool sendNeedsFence =
        sends && (step.sendNeedsFenceMask & bit);
    const bool waitsForSendCompletion =
        controller && (step.sendCompletionMask & bit);
    const bool receives = controller && (step.recvMask & bit);

    if (sendsFromFifo) {
      const uint64_t target = sendStep + sendAdvance;
      if (sendAdvance != 1)
        asm volatile("trap;");
      if (sendHeadCache + ConnectionDepth < target) {
        do {
          sendHeadCache =
              loadVolatileGlobal(connections[lane].sendHead);
        } while (
            sendHeadCache + ConnectionDepth < target);
      }
      state->activeSendStep[lane] = target;
    }
    if (waitsForSendCompletion) {
      const uint64_t target =
          executionSendBase +
          step.sendCompletedCount[lane];
      if (sendHeadCache < target) {
        do {
          sendHeadCache =
              loadVolatileGlobal(connections[lane].sendHead);
        } while (sendHeadCache < target);
      }
    }
    if (receives) {
      const uint64_t target = recvStep + 1;
      if (recvTailCache < target) {
        do {
          recvTailCache =
              loadVolatileGlobal(connections[lane].recvTail);
        } while (recvTailCache < target);
      }
      state->activeRecvStep[lane] = target;
    }

    // Only data work needs a controller-to-worker gate. A control-only step
    // can advance directly: workers will rendezvous at the next data step or
    // leave the kernel, while the control lanes retain program order.
    if (step.operationCount != 0)
      syncer->sync(gridDim.x, -1);

    for (uint32_t operationIndex = 0;
         operationIndex < step.operationCount; ++operationIndex) {
      const detail::DeviceOperation& operation =
          operations[step.operationOffset + operationIndex];
      resolveOperation(
          operation, input, output, scratch, connections, state,
          slotBytes, resolved);
      OperationExecutor::execute(operation, dataType, resolved);
      // An automatically inserted staging copy may consume the preceding
      // reduction result, so operations have explicit grid order.
      syncer->sync(gridDim.x, -1);
    }

    if constexpr (ProfileSteps) {
      if (threadIdx.x == 0) {
        uint64_t stepEnd;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stepEnd) :: "memory");
        const size_t index = 2 * (size_t(stepIndex) * gridDim.x + blockIdx.x);
        stepTimestamps[index] = stepStart;
        stepTimestamps[index + 1] = stepEnd;
      }
    }

    // A control-only fused relay can wait on one peer lane and publish on
    // another. Volta+ independent thread scheduling requires an explicit
    // control-warp rendezvous to preserve that step dependency.
    if (step.operationCount == 0 &&
        blockIdx.x == 0 && threadIdx.x < 32)
      __syncwarp();

    if (controller && receives) {
      const uint64_t target = recvStep + 1;
      storeRelaxedSystem(connections[lane].recvHead, target);
      recvStep = target;
      state->recvStep[lane] = target;
    }
    if (controller && sends) {
      const uint64_t target = sendStep + sendAdvance;
      // Only newly stored payload needs ordering before readiness. A
      // control-only publication of immutable user input has no GPU payload
      // store to fence.
      if (sendNeedsFence)
        fenceAcquireReleaseSystem();
      storeRelaxedSystem(connections[lane].sendTail, target);
      sendStep = target;
      state->sendStep[lane] = target;
    }
  }

  // Execution completion contract: stream completion means every user or
  // scratch source exposed by this execution is no longer read by the CE.
  if (controller) {
    if (sendHeadCache < sendStep) {
      do {
        sendHeadCache =
            loadVolatileGlobal(connections[lane].sendHead);
      } while (sendHeadCache < sendStep);
    }
    state->sendStep[lane] = sendStep;
    state->recvStep[lane] = recvStep;
    state->sendHeadCache[lane] = sendHeadCache;
    state->recvTailCache[lane] = recvTailCache;
  }
}

#define CE_EXECUTION_KERNEL_ARGUMENTS                                 \
    void* input, void* output, void* scratch, DataType dataType,      \
        const detail::DeviceOperation* operations,                    \
        const detail::DeviceGpuStep* steps, uint32_t stepCount,       \
        const ConnectionDeviceHandle* connections,                    \
        ConnectionDeviceState* state, int rank, int ranks,            \
        uint64_t slotBytes, DeviceSyncer* syncer

#define CE_EXECUTION_KERNEL_VALUES                                    \
    input, output, scratch, dataType, operations, steps, stepCount,   \
        connections, state, rank, ranks, slotBytes, syncer

__global__ __launch_bounds__(512, 1) void executionKernel(
    CE_EXECUTION_KERNEL_ARGUMENTS) {
  executeProgram<DynamicOperationExecutor>(
      CE_EXECUTION_KERNEL_VALUES);
}

__global__ __launch_bounds__(512, 1) void profiledExecutionKernel(
    CE_EXECUTION_KERNEL_ARGUMENTS, uint64_t* stepTimestamps,
    volatile const uint32_t* startGate, uint32_t* ready) {
  if (startGate) {
    // Residency and start gating are outside the measured reduction step.
    syncer->sync(gridDim.x, -1);
    if (blockIdx.x == 0 && threadIdx.x == 0)
      asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(ready), "r"(1) : "memory");
    if (blockIdx.x == 0 && threadIdx.x == 0)
      while (*startGate == 0) {}
    syncer->sync(gridDim.x, -1);
  }
  executeProgram<DynamicOperationExecutor, true>(
      CE_EXECUTION_KERNEL_VALUES, stepTimestamps);
}

#undef CE_EXECUTION_KERNEL_VALUES
#undef CE_EXECUTION_KERNEL_ARGUMENTS
#endif

ProxyMemoryRef resolveProxySource(
    const detail::DeviceBufferRef& reference,
    int peer, void* input, void* output, void* scratch,
    ConnectionSet& connections) {
  ProxyMemoryRef result{};
  result.bytes = reference.bytes;
  result.offset = reference.offset;
  switch (reference.type) {
    case detail::DeviceBufferType::Input:
      result.base = input;
      break;
    case detail::DeviceBufferType::Output:
      result.base = output;
      break;
    case detail::DeviceBufferType::Scratch:
      result.base = scratch;
      break;
    case detail::DeviceBufferType::SendFifo:
      result.base = connections.sendFifo();
      result.offset +=
          static_cast<uint64_t>(peer) * ConnectionDepth *
          connections.slotBytes();
      result.fifo = true;
      break;
    case detail::DeviceBufferType::RecvFifo:
      throw Error("proxy source cannot be a receive FIFO");
  }
  return result;
}

ProxyMemoryRef resolveProxyDestination(
    const detail::DeviceBufferRef& reference,
    int localRank, int peer, const MemoryTable& memories,
    ConnectionSet& connections) {
  ProxyMemoryRef result{};
  result.bytes = reference.bytes;
  result.offset = reference.offset;
  if (reference.type == detail::DeviceBufferType::RecvFifo) {
    result.base = memories.pointer(peer, BufferKind::RecvFifo);
    result.offset +=
        static_cast<uint64_t>(localRank) * ConnectionDepth *
        connections.slotBytes();
    result.fifo = true;
  } else if (
      reference.type == detail::DeviceBufferType::Output) {
    result.base = memories.pointer(peer, BufferKind::Output);
  } else if (
      reference.type == detail::DeviceBufferType::Scratch) {
    result.base = memories.pointer(peer, BufferKind::Scratch);
  } else {
    throw Error(
        "proxy destination must be receive FIFO, output, or scratch");
  }
  return result;
}

}  // namespace

struct LocalReduction::Impl {
  DeviceAllocation operations, steps, syncer;
  int count, blocks, threads;
  DataType type;
  void* input;
  void* output;
};

LocalReduction::LocalReduction(int count, int sources, size_t bytes, int blocks,
                               int threads, DataType type, void* input, void* output)
    : impl_(std::make_unique<Impl>()) {
  int device;
  cudaDeviceProp prop{};
  CE_CUDA_CHECK(cudaGetDevice(&device));
  CE_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  if (count < 1 || count > 4 || sources < 2 || sources > 8 ||
      blocks < 1 || blocks > prop.multiProcessorCount ||
      threads < 32 || threads > 512 || threads % 32 ||
      !input || !output || !bytes || bytes % 16 ||
      bytes > SIZE_MAX / count / sources)
    throw Error("invalid local reduction workload");
  impl_->count = count;
  impl_->blocks = blocks;
  impl_->threads = threads;
  impl_->type = type;
  impl_->input = input;
  impl_->output = output;
  std::vector<detail::DeviceOperation> operations(count);
  std::vector<detail::DeviceGpuStep> steps(count);
  for (int i = 0; i < count; ++i) {
    auto& op = operations[i];
    op.kind = detail::DeviceOperationKind::Reduce;
    op.nInputs = sources;
    op.nOutputs = 1;
    for (int j = 0; j < sources; ++j)
      op.inputs[j] = {detail::DeviceBufferType::Input, -1, 0, (i * sources + j) * bytes, bytes};
    op.outputs[0] = {detail::DeviceBufferType::Output, -1, 0, i * bytes, bytes};
    steps[i].operationOffset = i;
    steps[i].operationCount = 1;
  }
  impl_->operations.allocate(count * sizeof(operations[0]));
  impl_->operations.copyFrom(operations.data(), impl_->operations.bytes());
  impl_->steps.allocate(count * sizeof(steps[0]));
  impl_->steps.copyFrom(steps.data(), impl_->steps.bytes());
  impl_->syncer.allocate(sizeof(DeviceSyncer));
  impl_->syncer.zero();
}

LocalReduction::~LocalReduction() = default;

void LocalReduction::execute(cudaStream_t stream, uint64_t* timestamps,
                             const uint32_t* gate, uint32_t* ready) {
  auto& w = *impl_;
  auto ops = w.operations.as<detail::DeviceOperation>();
  auto steps = w.steps.as<detail::DeviceGpuStep>();
  auto syncer = w.syncer.as<DeviceSyncer>();
  if (timestamps)
    profiledExecutionKernel<<<w.blocks, w.threads, 0, stream>>>(
        w.input, w.output, nullptr, w.type, ops, steps, w.count, nullptr,
        nullptr, 0, 1, 0, syncer, timestamps, gate, ready);
  else
    executionKernel<<<w.blocks, w.threads, 0, stream>>>(
        w.input, w.output, nullptr, w.type, ops, steps, w.count, nullptr,
        nullptr, 0, 1, 0, syncer);
  CE_CUDA_CHECK(cudaGetLastError());
}

struct Executor::Impl {
  explicit Impl(
      MPI_Comm mpiCommunicator, ExecutorConfig executorConfig,
      int device)
      : communicator(
            std::make_shared<Communicator>(
                mpiCommunicator, device)),
        config(executorConfig) {
    initializeResources();
  }
  explicit Impl(
      std::shared_ptr<Bootstrap> bootstrap,
      ExecutorConfig executorConfig, int device)
      : communicator(std::make_shared<Communicator>(
            std::move(bootstrap), device)),
        config(executorConfig) {
    initializeResources();
  }

  ~Impl() {
    if (communicator) cudaSetDevice(communicator->device());
    if (proxy) {
      try {
        proxy->stop();
      } catch (...) {
      }
    }
  }

  void initializeResources() {
    if (config.fifoSlotBytes == 0 ||
        config.fifoSlotBytes % 16 != 0)
      throw Error(
          "executor fifoSlotBytes must be a non-zero multiple of 16");
    if (config.scratchBytes % 16 != 0)
      throw Error(
          "executor scratchBytes must be a multiple of 16");
    CE_CUDA_CHECK(cudaSetDevice(communicator->device()));
    int maxSharedMemoryBytes = 0;
    CE_CUDA_CHECK(cudaDeviceGetAttribute(
        &maxSharedMemoryBytes,
        cudaDevAttrMaxSharedMemoryPerBlockOptin,
        communicator->device()));
    cudaFuncAttributes functionAttributes{};
    CE_CUDA_CHECK(cudaFuncGetAttributes(
        &functionAttributes, executionKernel));
    const size_t maxDynamicSharedMemoryBytes =
        static_cast<size_t>(maxSharedMemoryBytes) -
        functionAttributes.sharedSizeBytes;
    if (config.executionSharedMemoryBytes >
        maxDynamicSharedMemoryBytes)
      throw Error(
          "executor executionSharedMemoryBytes exceeds the "
          "execution kernel's dynamic shared-memory maximum");
    if (config.executionSharedMemoryBytes != 0)
      CE_CUDA_CHECK(cudaFuncSetAttribute(
          executionKernel,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(
              config.executionSharedMemoryBytes)));
    scratch.allocate(config.scratchBytes);
    scratch.zero();
    connections =
        communicator->connect(config.fifoSlotBytes);
    proxy = std::make_unique<ProxyService>(
        communicator->device(), *connections);
    proxy->start();
  }

  std::shared_ptr<Communicator> communicator;
  ExecutorConfig config;
  DeviceAllocation scratch;
  std::unique_ptr<ConnectionSet> connections;
  std::unique_ptr<ProxyService> proxy;
  std::mutex mutex;
  cudaStream_t boundStream = nullptr;
  bool streamBound = false;
};

struct PreparedExecution::Impl {
  std::shared_ptr<Executor::Impl> owner;
  std::shared_ptr<Communicator> communicator;
  ExecutionPlan executionPlan;
  DataType dataType = DataType::Int32;
  void* input = nullptr;
  void* output = nullptr;
  size_t inputSize = 0;
  size_t outputSize = 0;
  uint32_t threadsPerBlock = 0;
  uint32_t blockCount = 0;
  uint32_t stepCount = 0;
  MemoryTable memories;
  std::shared_ptr<ProxyProgram> proxyProgram;
  DeviceAllocation deviceOperations;
  DeviceAllocation deviceSteps;
  DeviceAllocation deviceSyncer;

  Impl(std::shared_ptr<Executor::Impl> executor,
       const ExecutionPlan& plan)
      : owner(std::move(executor)),
        communicator(owner->communicator),
        executionPlan(plan) {}

  ~Impl() {
    if (communicator) {
      cudaSetDevice(communicator->device());
      cudaDeviceSynchronize();
    }
  }
};

Executor::Executor(
    MPI_Comm communicator, ExecutorConfig config, int device)
    : impl_(std::make_shared<Impl>(
          communicator, config, device)) {}

Executor::Executor(
    std::shared_ptr<Bootstrap> bootstrap,
    ExecutorConfig config, int device)
    : impl_(std::make_shared<Impl>(
          std::move(bootstrap), config, device)) {}

Executor::~Executor() = default;

std::unique_ptr<PreparedExecution> Executor::prepare(
    const ExecutionPlan& plan, void* input, size_t inputBytes,
    void* output, size_t outputBytes, DataType dataType) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (!input || !output || inputBytes == 0 || outputBytes == 0)
    throw Error("executor buffers must be non-null and non-empty");
  const size_t elementBytes = dataTypeBytes(dataType);
  if ((reinterpret_cast<uintptr_t>(input) % elementBytes) != 0 ||
      (reinterpret_cast<uintptr_t>(output) % elementBytes) != 0 ||
      (inputBytes % elementBytes) != 0 ||
      (outputBytes % elementBytes) != 0)
    throw Error(
        "executor buffers and sizes are not datatype-aligned");
  if (plan.rankCount() != impl_->communicator->size())
    throw Error(
        "execution plan rank count does not match communicator");

  const bool exactAliasing = input == output;
  const bool overlap =
      rangesOverlap(input, inputBytes, output, outputBytes);
  if (overlap && !exactAliasing)
    throw Error(
        "partial input/output overlap is unsupported");
  if (plan.collective() == "reducescatter" && overlap)
    throw Error(
        "ReduceScatter requires disjoint input/output buffers");
  if (exactAliasing && inputBytes != outputBytes)
    throw Error(
        "exact input/output aliasing requires equal buffer sizes");

  CE_CUDA_CHECK(cudaSetDevice(impl_->communicator->device()));
  cudaDeviceProp properties{};
  CE_CUDA_CHECK(cudaGetDeviceProperties(
      &properties, impl_->communicator->device()));
  if (plan.blockCount() > properties.multiProcessorCount)
    throw Error(
        "plan block count exceeds the resident one-block-per-SM "
        "execution contract");
  impl_->communicator->barrier();

  if (plan.impl_->document.slotBytes >
      impl_->config.fifoSlotBytes)
    throw Error(
        "execution plan requires larger FIFO slots than the executor");
  detail::PlanDocument boundDocument = plan.impl_->document;
  boundDocument.slotBytes = impl_->config.fifoSlotBytes;
  detail::LoweredRankPlan lowered = detail::lowerIdentityPlan(
      boundDocument, impl_->communicator->rank(),
      inputBytes, outputBytes, elementBytes, exactAliasing);
  if (lowered.scratchBytes > impl_->config.scratchBytes)
    throw Error(
        "execution plan requires more Scratch than the executor");

  auto prepared =
      std::make_unique<PreparedExecution::Impl>(impl_, plan);
  prepared->proxyProgram = std::make_shared<ProxyProgram>();
  prepared->dataType = dataType;
  prepared->input = input;
  prepared->output = output;
  prepared->inputSize = inputBytes;
  prepared->outputSize = outputBytes;
  prepared->threadsPerBlock =
      plan.impl_->document.threadsPerBlock;
  prepared->blockCount = plan.impl_->document.blocks;
  prepared->stepCount =
      static_cast<uint32_t>(lowered.gpuSteps.size());
  std::array<BufferBinding, BufferKindCount> bindings{};
  bindings[static_cast<size_t>(BufferKind::Input)] =
      {input, inputBytes};
  bindings[static_cast<size_t>(BufferKind::Output)] =
      {output, outputBytes};
  bindings[static_cast<size_t>(BufferKind::Scratch)] =
      {impl_->scratch.get(), impl_->scratch.bytes()};
  bindings[static_cast<size_t>(BufferKind::SendFifo)] =
      {impl_->connections->sendFifo(),
       impl_->connections->fifoBytes()};
  bindings[static_cast<size_t>(BufferKind::RecvFifo)] =
      {impl_->connections->recvFifo(),
       impl_->connections->fifoBytes()};
  prepared->memories =
      prepared->communicator->exchangeMemory(bindings);

  prepared->proxyProgram->transfers.reserve(
      lowered.proxyTransfers.size());
  for (const detail::LoweredProxyTransfer& transfer :
       lowered.proxyTransfers) {
    prepared->proxyProgram->transfers.push_back(
        {transfer.peer,
         resolveProxySource(
             transfer.source, transfer.peer, input, output,
             impl_->scratch.get(), *impl_->connections),
         resolveProxyDestination(
             transfer.destination,
             prepared->communicator->rank(), transfer.peer,
             prepared->memories, *impl_->connections)});
    prepared->proxyProgram->transfers.back().destination.receiveWindow =
        transfer.receiveWindow;
  }

  prepared->deviceOperations.allocate(
      lowered.operations.size() *
      sizeof(detail::DeviceOperation));
  prepared->deviceOperations.copyFrom(
      lowered.operations.data(),
      lowered.operations.size() *
          sizeof(detail::DeviceOperation));
  prepared->deviceSteps.allocate(
      lowered.gpuSteps.size() *
      sizeof(detail::DeviceGpuStep));
  prepared->deviceSteps.copyFrom(
      lowered.gpuSteps.data(),
      lowered.gpuSteps.size() *
          sizeof(detail::DeviceGpuStep));
  prepared->deviceSyncer.allocate(sizeof(DeviceSyncer));
  prepared->deviceSyncer.zero();

  impl_->proxy->validateProgram(*prepared->proxyProgram);
  return std::unique_ptr<PreparedExecution>(
      new PreparedExecution(std::move(prepared)));
}

int Executor::rank() const {
  return impl_->communicator->rank();
}
int Executor::size() const {
  return impl_->communicator->size();
}
int Executor::device() const {
  return impl_->communicator->device();
}

PreparedExecution::PreparedExecution(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

PreparedExecution::~PreparedExecution() = default;

void PreparedExecution::execute(cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(impl_->owner->mutex);
  if (!stream)
    throw Error("execution requires an explicit CUDA stream");
  if (!impl_->owner->streamBound) {
    impl_->owner->boundStream = stream;
    impl_->owner->streamBound = true;
  } else if (impl_->owner->boundStream != stream) {
    throw Error(
        "an executor is bound to one CUDA stream");
  }

  CE_CUDA_CHECK(cudaSetDevice(impl_->communicator->device()));
  impl_->owner->proxy->checkError();
  executionKernel
    <<<impl_->blockCount, impl_->threadsPerBlock,
       impl_->owner->config.executionSharedMemoryBytes,
       stream>>>(
        impl_->input, impl_->output,
        impl_->owner->scratch.get(), impl_->dataType,
        impl_->deviceOperations.as<detail::DeviceOperation>(),
        impl_->deviceSteps.as<detail::DeviceGpuStep>(),
        impl_->stepCount,
        impl_->owner->connections->deviceHandles(),
        impl_->owner->connections->deviceState(),
        impl_->communicator->rank(),
        impl_->communicator->size(),
        impl_->owner->config.fifoSlotBytes,
        impl_->deviceSyncer.as<DeviceSyncer>());
  CE_CUDA_CHECK(cudaGetLastError());
  // One CPU-only SPSC entry describes this entire immutable execution.
  impl_->owner->proxy->submit(impl_->proxyProgram);
}

const ExecutionPlan& PreparedExecution::plan() const {
  return impl_->executionPlan;
}
size_t PreparedExecution::inputBytes() const {
  return impl_->inputSize;
}
size_t PreparedExecution::outputBytes() const {
  return impl_->outputSize;
}

}  // namespace ce
