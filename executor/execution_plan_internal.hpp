#pragma once

#include "ce/executor/execution_plan.hpp"
#include "execution_common.cuh"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ce::detail {

enum class LogicalBuffer : uint8_t {
  Input,
  Output,
  Scratch,
  Send,
  Recv,
};

struct NormalizedRangeSpec {
  uint64_t offsetUnits = 0;
  uint64_t lengthUnits = 0;
  uint64_t totalUnits = 0;
};

struct IdentityBufferRef {
  LogicalBuffer buffer = LogicalBuffer::Input;
  NormalizedRangeSpec range{};
  std::string transfer;
};

struct IdentityOperationSpec {
  std::string id;
  DeviceOperationKind primitive = DeviceOperationKind::Copy;
  std::vector<IdentityBufferRef> sources;
  std::vector<IdentityBufferRef> destinations;
};

struct IdentityGpuStepSpec {
  std::string id;
  std::vector<std::string> consume;
  std::vector<std::string> waitSendCompleted;
  std::vector<IdentityOperationSpec> operations;
  std::vector<std::string> publish;
};

struct IdentityTransferSpec {
  std::string id;
  int sender = -1;
  int receiver = -1;
  NormalizedRangeSpec extent{};
  IdentityBufferRef source;
  IdentityBufferRef destination;
};

struct IdentityRankDocument {
  int id = -1;
  std::vector<IdentityGpuStepSpec> gpuSteps;
  std::vector<std::string> proxyTransfers;
};

struct PlanDocument {
  std::string path;
  std::string name;
  std::string collective;
  BufferAliasing aliasing = BufferAliasing::Disjoint;
  uint32_t blocks = 0;
  uint32_t threadsPerBlock = 0;
  uint32_t bufferAlignment = 0;
  uint64_t slotBytes = 0;
  uint64_t minMessageSize = 0;
  uint64_t maxMessageSize = 0;
  uint64_t messageMultiple = 1;
  std::vector<IdentityTransferSpec> identityTransfers;
  std::vector<IdentityRankDocument> identityRanks;
};

struct LoweredProxyTransfer {
  int peer = -1;
  DeviceBufferRef source{};
  DeviceBufferRef destination{};
  uint32_t receiveWindow = 0;
};

struct LoweredRankPlan {
  std::vector<DeviceOperation> operations;
  std::vector<DeviceGpuStep> gpuSteps;
  std::vector<LoweredProxyTransfer> proxyTransfers;
  size_t scratchBytes = 0;
};

LoweredRankPlan lowerIdentityPlan(
    const PlanDocument& document, int rank, size_t inputBytes,
    size_t outputBytes, size_t elementBytes, bool exactAliasing);

void validatePlanLowering(
    const std::string& path, size_t inputBytes,
    size_t outputBytes, size_t elementBytes, bool exactAliasing);

}  // namespace ce::detail

struct ce::ExecutionPlan::Impl {
  detail::PlanDocument document;
};
