#include "ce/executor/execution_plan.hpp"

#include "ce/core/error.hpp"
#include "execution_plan_internal.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ce {
namespace {

using Json = nlohmann::json;

template <typename T>
T required(const Json& object, const char* field,
           const std::string& location) {
  if (!object.contains(field))
    throw Error(
        location + " is missing required field '" + field + "'");
  try {
    return object.at(field).get<T>();
  } catch (const Json::exception& exception) {
    throw Error(
        location + "." + field + ": " + exception.what());
  }
}

detail::LogicalBuffer parseBuffer(
    const std::string& value, const std::string& location) {
  if (value == "input") return detail::LogicalBuffer::Input;
  if (value == "output") return detail::LogicalBuffer::Output;
  if (value == "scratch") return detail::LogicalBuffer::Scratch;
  if (value == "send" || value == "send_fifo")
    return detail::LogicalBuffer::Send;
  if (value == "recv" || value == "recv_fifo")
    return detail::LogicalBuffer::Recv;
  throw Error(location + ".buffer is invalid");
}

BufferAliasing parseAliasing(
    const std::string& value, const std::string& collective) {
  BufferAliasing result;
  if (value == "disjoint") {
    result = BufferAliasing::Disjoint;
  } else if (value == "exact") {
    result = BufferAliasing::Exact;
  } else if (value == "either") {
    result = BufferAliasing::Either;
  } else {
    throw Error("$.buffer_aliasing must be disjoint, exact, or either");
  }
  if (collective == "reducescatter" &&
      result != BufferAliasing::Disjoint)
    throw Error(
        "ReduceScatter supports only disjoint input/output buffers");
  return result;
}

detail::NormalizedRangeSpec parseNormalizedRange(
    const Json& value, const std::string& location) {
  if (!value.is_object())
    throw Error(location + " must be an object");
  detail::NormalizedRangeSpec result{
      required<uint64_t>(value, "offset_units", location),
      required<uint64_t>(value, "length_units", location),
      required<uint64_t>(value, "total_units", location)};
  if (result.lengthUnits == 0 || result.totalUnits == 0 ||
      result.offsetUnits > result.totalUnits ||
      result.lengthUnits >
          result.totalUnits - result.offsetUnits)
    throw Error(location + " is outside its normalized buffer");
  return result;
}

detail::IdentityBufferRef parseIdentityReference(
    const Json& value, const std::string& location) {
  if (!value.is_object())
    throw Error(location + " must be an object");
  detail::IdentityBufferRef result{};
  result.buffer = parseBuffer(
      required<std::string>(value, "buffer", location), location);
  const bool fifo =
      result.buffer == detail::LogicalBuffer::Send ||
      result.buffer == detail::LogicalBuffer::Recv;
  if (fifo) {
    result.transfer =
        required<std::string>(value, "transfer", location);
    if (result.transfer.empty())
      throw Error(location + ".transfer must not be empty");
    if (value.contains("range"))
      throw Error(location + " FIFO reference cannot contain range");
  } else {
    if (value.contains("transfer"))
      throw Error(
          location + " local reference cannot contain transfer");
    result.range = parseNormalizedRange(
        required<Json>(value, "range", location),
        location + ".range");
  }
  return result;
}

std::vector<std::string> parseIdentityList(
    const Json& object, const char* field,
    const std::string& location) {
  const Json values = object.value(field, Json::array());
  if (!values.is_array())
    throw Error(location + "." + field + " must be an array");
  std::vector<std::string> result;
  std::set<std::string> seen;
  for (size_t index = 0; index < values.size(); ++index) {
    if (!values[index].is_string())
      throw Error(
          location + "." + field + " entries must be strings");
    std::string id = values[index].get<std::string>();
    if (id.empty() || !seen.insert(id).second)
      throw Error(
          location + "." + field +
          " contains an empty or duplicate transfer ID");
    result.push_back(std::move(id));
  }
  return result;
}

detail::PlanDocument parseIdentityPlan(
    const Json& root, const std::string& path) {
  detail::PlanDocument document{};
  document.path = path;
  document.name = required<std::string>(root, "name", "$");
  document.collective =
      required<std::string>(root, "collective", "$");
  if (document.collective != "allreduce" &&
      document.collective != "reducescatter" &&
      document.collective != "allgather")
    throw Error("$.collective is unsupported");
  document.aliasing = parseAliasing(
      required<std::string>(root, "buffer_aliasing", "$"),
      document.collective);
  document.blocks = required<uint32_t>(root, "num_blocks", "$");
  document.threadsPerBlock =
      required<uint32_t>(root, "num_threads_per_block", "$");
  document.bufferAlignment =
      required<uint32_t>(root, "buffer_alignment", "$");
  const Json constraints =
      required<Json>(root, "message_size_constraints", "$");
  if (!constraints.is_object())
    throw Error("$.message_size_constraints must be an object");
  document.minMessageSize =
      required<uint64_t>(constraints, "min_bytes",
                         "$.message_size_constraints");
  document.maxMessageSize =
      required<uint64_t>(constraints, "max_bytes",
                         "$.message_size_constraints");
  document.messageMultiple =
      required<uint64_t>(constraints, "multiple_of",
                         "$.message_size_constraints");

  if (document.name.empty())
    throw Error("$.name must not be empty");
  if (document.blocks == 0 || document.blocks > 64)
    throw Error("$.num_blocks must be in [1, 64]");
  if (document.threadsPerBlock < 32 ||
      document.threadsPerBlock > 512 ||
      document.threadsPerBlock % 32 != 0)
    throw Error(
        "$.num_threads_per_block must be a warp multiple in [32, 512]");
  if (document.bufferAlignment < 16 ||
      document.bufferAlignment % 16 != 0)
    throw Error(
        "$.buffer_alignment must be a positive multiple of 16");
  if (document.minMessageSize == 0 ||
      document.minMessageSize > document.maxMessageSize ||
      document.messageMultiple == 0)
    throw Error("$.message_size_constraints is invalid");

  const Json transfers = required<Json>(root, "transfers", "$");
  if (!transfers.is_array())
    throw Error("$.transfers must be an array");
  std::unordered_map<std::string, size_t> transferIndexes;
  for (size_t index = 0; index < transfers.size(); ++index) {
    const Json& source = transfers[index];
    const std::string location =
        "$.transfers[" + std::to_string(index) + "]";
    if (!source.is_object())
      throw Error(location + " must be an object");
    detail::IdentityTransferSpec transfer{};
    transfer.id = required<std::string>(source, "id", location);
    transfer.sender = required<int>(source, "sender", location);
    transfer.receiver = required<int>(source, "receiver", location);
    transfer.extent = parseNormalizedRange(
        required<Json>(source, "extent", location),
        location + ".extent");
    transfer.source = parseIdentityReference(
        required<Json>(source, "source", location),
        location + ".source");
    transfer.destination = parseIdentityReference(
        required<Json>(source, "destination", location),
        location + ".destination");
    if (transfer.id.empty() ||
        !transferIndexes.emplace(
             transfer.id, document.identityTransfers.size()).second)
      throw Error(location + ".id must be globally unique");
    if (transfer.sender < 0 || transfer.receiver < 0 ||
        transfer.sender == transfer.receiver)
      throw Error(location + " has invalid endpoints");
    if (transfer.source.buffer == detail::LogicalBuffer::Recv ||
        transfer.destination.buffer == detail::LogicalBuffer::Send)
      throw Error(location + " has an invalid FIFO direction");
    if (transfer.source.buffer == detail::LogicalBuffer::Send &&
        transfer.source.transfer != transfer.id)
      throw Error(location + ".source FIFO identity differs from transfer");
    if (transfer.destination.buffer == detail::LogicalBuffer::Recv &&
        transfer.destination.transfer != transfer.id)
      throw Error(
          location + ".destination FIFO identity differs from transfer");
    document.identityTransfers.push_back(std::move(transfer));
  }

  const Json programs = required<Json>(root, "rank_programs", "$");
  if (!programs.is_array() || programs.empty() ||
      programs.size() > MaxConnectionRanks)
    throw Error("$.rank_programs must contain 1 to 32 ranks");
  const int ranks = static_cast<int>(programs.size());
  if (ranks > 1 && transfers.empty())
    throw Error("multi-rank plans require at least one transfer");
  document.identityRanks.resize(programs.size());
  std::vector<bool> rankSeen(programs.size(), false);
  std::unordered_map<std::string, int> publisher;
  std::unordered_map<std::string, int> consumer;
  std::unordered_map<std::string, int> proxyOwner;
  std::set<std::string> stepIds;
  std::set<std::string> operationIds;

  for (size_t programIndex = 0;
       programIndex < programs.size(); ++programIndex) {
    const Json& source = programs[programIndex];
    const std::string location =
        "$.rank_programs[" + std::to_string(programIndex) + "]";
    if (!source.is_object())
      throw Error(location + " must be an object");
    const int rank = required<int>(source, "rank", location);
    if (rank < 0 || rank >= ranks || rankSeen[rank])
      throw Error(location + ".rank must be a unique dense rank ID");
    rankSeen[rank] = true;
    detail::IdentityRankDocument program{};
    program.id = rank;
    program.proxyTransfers = parseIdentityList(
        source, "proxy_transfers", location);
    for (const std::string& id : program.proxyTransfers) {
      const auto found = transferIndexes.find(id);
      if (found == transferIndexes.end())
        throw Error(location + " references unknown proxy transfer " + id);
      if (document.identityTransfers[found->second].sender != rank)
        throw Error(location + " owns another rank's proxy transfer " + id);
      if (!proxyOwner.emplace(id, rank).second)
        throw Error("transfer " + id + " has multiple proxy owners");
    }

    const Json steps = required<Json>(source, "gpu_steps", location);
    if (!steps.is_array() || steps.empty())
      throw Error(location + ".gpu_steps must be a non-empty array");
    std::set<std::string> rankPublished;
    for (size_t stepIndex = 0; stepIndex < steps.size(); ++stepIndex) {
      const Json& sourceStep = steps[stepIndex];
      const std::string stepLocation =
          location + ".gpu_steps[" + std::to_string(stepIndex) + "]";
      if (!sourceStep.is_object())
        throw Error(stepLocation + " must be an object");
      detail::IdentityGpuStepSpec step{};
      step.id = required<std::string>(sourceStep, "id", stepLocation);
      if (step.id.empty() || !stepIds.insert(step.id).second)
        throw Error(stepLocation + ".id must be globally unique");
      step.consume = parseIdentityList(
          sourceStep, "consume", stepLocation);
      step.waitSendCompleted = parseIdentityList(
          sourceStep, "wait_send_completed", stepLocation);
      step.publish = parseIdentityList(
          sourceStep, "publish", stepLocation);

      for (const std::string& id : step.publish) {
        const auto found = transferIndexes.find(id);
        if (found == transferIndexes.end() ||
            document.identityTransfers[found->second].sender != rank)
          throw Error(stepLocation + " publishes invalid transfer " + id);
        if (!publisher.emplace(id, rank).second)
          throw Error("transfer " + id + " has multiple publishers");
        rankPublished.insert(id);
      }
      for (const std::string& id : step.consume) {
        const auto found = transferIndexes.find(id);
        if (found == transferIndexes.end() ||
            document.identityTransfers[found->second].receiver != rank)
          throw Error(stepLocation + " consumes invalid transfer " + id);
        if (!consumer.emplace(id, rank).second)
          throw Error("transfer " + id + " has multiple consumers");
      }
      for (const std::string& id : step.waitSendCompleted) {
        const auto found = transferIndexes.find(id);
        if (found == transferIndexes.end() ||
            document.identityTransfers[found->second].sender != rank ||
            rankPublished.count(id) == 0)
          throw Error(
              stepLocation +
              " waits for a transfer not published by an earlier step: " +
              id);
      }

      const Json operations =
          sourceStep.value("operations", Json::array());
      if (!operations.is_array())
        throw Error(stepLocation + ".operations must be an array");
      for (size_t operationIndex = 0;
           operationIndex < operations.size(); ++operationIndex) {
        const Json& sourceOperation = operations[operationIndex];
        const std::string operationLocation =
            stepLocation + ".operations[" +
            std::to_string(operationIndex) + "]";
        if (!sourceOperation.is_object())
          throw Error(operationLocation + " must be an object");
        detail::IdentityOperationSpec operation{};
        operation.id =
            required<std::string>(
                sourceOperation, "id", operationLocation);
        const std::string primitive =
            required<std::string>(
                sourceOperation, "primitive", operationLocation);
        if (operation.id.empty() ||
            !operationIds.insert(operation.id).second)
          throw Error(operationLocation + ".id must be globally unique");
        if (primitive != "copy" && primitive != "reduce")
          throw Error(operationLocation + ".primitive is unsupported");
        operation.primitive =
            primitive == "copy"
                ? detail::DeviceOperationKind::Copy
                : detail::DeviceOperationKind::Reduce;
        const Json sources =
            required<Json>(
                sourceOperation, "sources", operationLocation);
        const Json destinations =
            required<Json>(
                sourceOperation, "destinations", operationLocation);
        if (!sources.is_array() || sources.empty() ||
            sources.size() > detail::MaxOperationOperands ||
            !destinations.is_array() || destinations.empty() ||
            destinations.size() > detail::MaxOperationOperands)
          throw Error(
              operationLocation +
              " requires 1 to 8 sources and destinations");
        if (primitive == "copy" && sources.size() != 1)
          throw Error(operationLocation + " copy requires one source");
        if (primitive == "reduce" && sources.size() < 2)
          throw Error(
              operationLocation + " reduction requires two sources");
        for (size_t index = 0; index < sources.size(); ++index)
          operation.sources.push_back(parseIdentityReference(
              sources[index], operationLocation + ".sources[" +
                                  std::to_string(index) + "]"));
        for (size_t index = 0; index < destinations.size(); ++index)
          operation.destinations.push_back(parseIdentityReference(
              destinations[index],
              operationLocation + ".destinations[" +
                  std::to_string(index) + "]"));
        step.operations.push_back(std::move(operation));
      }
      program.gpuSteps.push_back(std::move(step));
    }
    document.identityRanks[rank] = std::move(program);
  }

  for (const detail::IdentityTransferSpec& transfer :
       document.identityTransfers) {
    if (transfer.sender >= ranks || transfer.receiver >= ranks)
      throw Error("transfer " + transfer.id + " endpoint exceeds rank count");
    if (publisher.count(transfer.id) != 1 ||
        consumer.count(transfer.id) != 1 ||
        proxyOwner.count(transfer.id) != 1)
      throw Error(
          "transfer " + transfer.id +
          " requires exactly one publisher, consumer, and proxy owner");
  }

  for (int sender = 0; sender < ranks; ++sender) {
    std::vector<std::vector<std::string>> proxyByPeer(ranks);
    std::vector<std::vector<std::string>> publishByPeer(ranks);
    for (const std::string& id :
         document.identityRanks[sender].proxyTransfers) {
      const auto& transfer =
          document.identityTransfers[transferIndexes.at(id)];
      proxyByPeer[transfer.receiver].push_back(id);
    }
    for (const auto& step : document.identityRanks[sender].gpuSteps)
      for (const std::string& id : step.publish) {
        const auto& transfer =
            document.identityTransfers[transferIndexes.at(id)];
        publishByPeer[transfer.receiver].push_back(id);
      }
    if (proxyByPeer != publishByPeer)
      throw Error(
          "rank " + std::to_string(sender) +
          " publication order differs from per-peer proxy order");
    for (int receiver = 0; receiver < ranks; ++receiver) {
      if (receiver == sender) continue;
      std::vector<std::string> consumed;
      for (const auto& step :
           document.identityRanks[receiver].gpuSteps)
        for (const std::string& id : step.consume) {
          const auto& transfer =
              document.identityTransfers[transferIndexes.at(id)];
          if (transfer.sender == sender)
            consumed.push_back(id);
        }
      if (consumed != proxyByPeer[receiver])
        throw Error(
            "connection " + std::to_string(sender) + "->" +
            std::to_string(receiver) +
            " consumption order differs from proxy order");
    }
  }
  return document;
}

detail::PlanDocument parsePlan(const std::string& path) {
  std::ifstream stream(path);
  if (!stream)
    throw Error("cannot open execution plan: " + path);

  Json root;
  try {
    root = Json::parse(stream);
  } catch (const Json::exception& exception) {
    throw Error(
        "cannot parse execution plan '" + path + "': " +
        exception.what());
  }
  if (!root.is_object())
    throw Error("execution plan root must be an object");
  const std::string format =
      required<std::string>(root, "format", "$");
  if (format != "ce-connection-v2")
    throw Error("$.format must be 'ce-connection-v2'");
  return parseIdentityPlan(root, path);
}

}  // namespace

namespace detail {

void validatePlanLowering(
    const std::string& path, size_t inputBytes,
    size_t outputBytes, size_t elementBytes, bool exactAliasing) {
  PlanDocument document = parsePlan(path);
  for (int rank = 0;
       rank < static_cast<int>(document.identityRanks.size()); ++rank)
    (void)lowerIdentityPlan(
        document, rank, inputBytes, outputBytes,
        elementBytes, exactAliasing);
}


}  // namespace detail

ExecutionPlan::ExecutionPlan(const std::string& path)
    : impl_(std::make_shared<Impl>()) {
  impl_->document = parsePlan(path);
}

ExecutionPlan::~ExecutionPlan() = default;

const std::string& ExecutionPlan::path() const {
  return impl_->document.path;
}
const std::string& ExecutionPlan::name() const {
  return impl_->document.name;
}
const std::string& ExecutionPlan::collective() const {
  return impl_->document.collective;
}
BufferAliasing ExecutionPlan::bufferAliasing() const {
  return impl_->document.aliasing;
}
size_t ExecutionPlan::minMessageSize() const {
  return impl_->document.minMessageSize;
}
size_t ExecutionPlan::maxMessageSize() const {
  return impl_->document.maxMessageSize;
}
int ExecutionPlan::rankCount() const {
  return static_cast<int>(impl_->document.identityRanks.size());
}
int ExecutionPlan::blockCount() const {
  return static_cast<int>(impl_->document.blocks);
}
int ExecutionPlan::threadsPerBlock() const {
  return static_cast<int>(impl_->document.threadsPerBlock);
}
bool ExecutionPlan::matches(size_t messageBytes, int ranks) const {
  return ranks == rankCount() &&
         messageBytes >= minMessageSize() &&
         messageBytes <= maxMessageSize() &&
         messageBytes % impl_->document.messageMultiple == 0;
}

}  // namespace ce
