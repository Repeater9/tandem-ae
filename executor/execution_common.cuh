#pragma once

#include "ce/core/connection.hpp"

#include <cstdint>

namespace ce::detail {

constexpr uint32_t MaxOperationOperands = 8;

enum class DeviceBufferType : uint8_t {
  Input,
  Output,
  Scratch,
  SendFifo,
  RecvFifo,
};

struct DeviceBufferRef {
  DeviceBufferType type;
  int16_t peer;
  uint8_t reserved;
  uint64_t offset;
  uint64_t bytes;
};

enum class DeviceOperationKind : uint8_t {
  Copy,
  Reduce,
};

// One source is a copy; two or more sources are an elementwise sum. Every
// destination receives the same result, which lets a reduction write its
// reusable local result and its protected SendFifo slot in one pass.
struct DeviceOperation {
  DeviceOperationKind kind;
  uint8_t nInputs;
  uint8_t nOutputs;
  uint8_t reserved;
  DeviceBufferRef inputs[MaxOperationOperands];
  DeviceBufferRef outputs[MaxOperationOperands];
};

struct DeviceGpuStep {
  uint32_t operationOffset;
  uint32_t operationCount;
  uint32_t recvMask;
  uint32_t sendFifoMask;
  uint32_t sendNeedsFenceMask;
  uint32_t sendCompletionMask;
  uint32_t sendAdvance[MaxConnectionRanks];
  uint32_t sendCompletedCount[MaxConnectionRanks];
};

}  // namespace ce::detail
