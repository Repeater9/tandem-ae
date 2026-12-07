#include "execution_plan_internal.hpp"

#include "ce/core/error.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ce::detail {
namespace {

struct BoundTransfer {
  const IdentityTransferSpec* spec = nullptr;
  DeviceBufferRef source{};
  DeviceBufferRef destination{};
  uint32_t ordinal = 0;
  size_t proxyIndex = 0;
  size_t publishStep = 0;
  size_t consumeStep = 0;
  uint32_t receiveWindow = 0;
};

uint64_t checkedProduct(
    uint64_t left, uint64_t right, const std::string& location) {
  if (left != 0 &&
      right > std::numeric_limits<uint64_t>::max() / left)
    throw Error(location + " overflows");
  return left * right;
}

std::pair<uint64_t, uint64_t> bindRange(
    const NormalizedRangeSpec& range, uint64_t bufferBytes,
    uint32_t alignment, const std::string& location) {
  if (bufferBytes == 0 || range.totalUnits == 0 ||
      bufferBytes % range.totalUnits != 0)
    throw Error(location + " does not divide its logical buffer");
  const uint64_t unitBytes = bufferBytes / range.totalUnits;
  const uint64_t offset =
      checkedProduct(range.offsetUnits, unitBytes, location);
  const uint64_t bytes =
      checkedProduct(range.lengthUnits, unitBytes, location);
  if (bytes == 0 || offset > bufferBytes ||
      bytes > bufferBytes - offset ||
      offset % alignment != 0 || bytes % alignment != 0)
    throw Error(location + " binds to an invalid byte range");
  return {offset, bytes};
}

DeviceBufferType deviceType(LogicalBuffer buffer) {
  switch (buffer) {
    case LogicalBuffer::Input:
      return DeviceBufferType::Input;
    case LogicalBuffer::Output:
      return DeviceBufferType::Output;
    case LogicalBuffer::Scratch:
      return DeviceBufferType::Scratch;
    case LogicalBuffer::Send:
      return DeviceBufferType::SendFifo;
    case LogicalBuffer::Recv:
      return DeviceBufferType::RecvFifo;
  }
  throw Error("invalid v2 logical buffer");
}

uint64_t logicalBufferBytes(
    LogicalBuffer buffer, uint64_t inputBytes,
    uint64_t outputBytes, uint64_t messageBytes) {
  switch (buffer) {
    case LogicalBuffer::Input:
      return inputBytes;
    case LogicalBuffer::Output:
      return outputBytes;
    case LogicalBuffer::Scratch:
      return messageBytes;
    case LogicalBuffer::Send:
    case LogicalBuffer::Recv:
      break;
  }
  throw Error("FIFO values do not have normalized buffer geometry");
}

DeviceBufferRef bindLocalReference(
    const IdentityBufferRef& reference, uint64_t inputBytes,
    uint64_t outputBytes, uint64_t messageBytes,
    uint32_t alignment, const std::string& location) {
  if (reference.buffer == LogicalBuffer::Send ||
      reference.buffer == LogicalBuffer::Recv)
    throw Error(location + " requires a local normalized buffer");
  const auto [offset, bytes] = bindRange(
      reference.range,
      logicalBufferBytes(
          reference.buffer, inputBytes, outputBytes, messageBytes),
      alignment, location);
  return {
      deviceType(reference.buffer), -1, 0, offset, bytes};
}

bool samePhysicalBuffer(
    DeviceBufferType left, DeviceBufferType right,
    bool exactAliasing) {
  if (left == right) return true;
  if (!exactAliasing) return false;
  const bool leftUser =
      left == DeviceBufferType::Input ||
      left == DeviceBufferType::Output;
  const bool rightUser =
      right == DeviceBufferType::Input ||
      right == DeviceBufferType::Output;
  return leftUser && rightUser;
}

bool rangesOverlap(
    const DeviceBufferRef& left, const DeviceBufferRef& right,
    bool exactAliasing) {
  if (!samePhysicalBuffer(
          left.type, right.type, exactAliasing))
    return false;
  return left.offset < right.offset + right.bytes &&
         right.offset < left.offset + left.bytes;
}

uint32_t peerBit(int peer) {
  return uint32_t{1} << static_cast<uint32_t>(peer);
}

class DependencyGraph {
 public:
  size_t addNode() {
    edges_.emplace_back();
    return edges_.size() - 1;
  }

  void addEdge(size_t source, size_t destination) {
    edges_[source].push_back(destination);
  }

  void validateAcyclic() const {
    std::vector<size_t> indegree(edges_.size(), 0);
    for (const auto& edges : edges_)
      for (size_t destination : edges)
        ++indegree[destination];
    std::deque<size_t> ready;
    for (size_t node = 0; node < indegree.size(); ++node)
      if (indegree[node] == 0) ready.push_back(node);
    size_t visited = 0;
    while (!ready.empty()) {
      const size_t source = ready.front();
      ready.pop_front();
      ++visited;
      for (size_t destination : edges_[source])
        if (--indegree[destination] == 0)
          ready.push_back(destination);
    }
    if (visited != edges_.size())
      throw Error("v2 GPU/proxy dependency graph contains a cycle");
  }

  bool reaches(size_t source, size_t destination) const {
    std::vector<bool> seen(edges_.size(), false);
    std::vector<size_t> pending{source};
    seen[source] = true;
    while (!pending.empty()) {
      const size_t current = pending.back();
      pending.pop_back();
      for (size_t next : edges_[current]) {
        if (next == destination) return true;
        if (!seen[next]) {
          seen[next] = true;
          pending.push_back(next);
        }
      }
    }
    return false;
  }

 private:
  std::vector<std::vector<size_t>> edges_;
};

struct DependencyNodes {
  std::vector<std::vector<size_t>> stepReady;
  std::vector<std::vector<size_t>> stepDone;
  std::vector<std::vector<size_t>> copyStart;
  std::vector<std::vector<size_t>> copyDone;
};

void validateDirectSourceSafety(
    const PlanDocument& document,
    const std::vector<BoundTransfer>& transfers,
    const std::unordered_map<std::string, size_t>& indexes,
    uint64_t inputBytes, uint64_t outputBytes,
    uint64_t messageBytes, bool exactAliasing) {
  const size_t ranks = document.identityRanks.size();
  DependencyGraph graph;
  DependencyNodes nodes;
  nodes.stepReady.resize(ranks);
  nodes.stepDone.resize(ranks);
  nodes.copyStart.resize(ranks);
  nodes.copyDone.resize(ranks);

  for (size_t rank = 0; rank < ranks; ++rank) {
    const IdentityRankDocument& program =
        document.identityRanks[rank];
    nodes.stepReady[rank].resize(program.gpuSteps.size());
    nodes.stepDone[rank].resize(program.gpuSteps.size());
    for (size_t step = 0; step < program.gpuSteps.size(); ++step) {
      nodes.stepReady[rank][step] = graph.addNode();
      nodes.stepDone[rank][step] = graph.addNode();
      graph.addEdge(
          nodes.stepReady[rank][step],
          nodes.stepDone[rank][step]);
      if (step != 0)
        graph.addEdge(
            nodes.stepDone[rank][step - 1],
            nodes.stepReady[rank][step]);
    }
    nodes.copyStart[rank].resize(program.proxyTransfers.size());
    nodes.copyDone[rank].resize(program.proxyTransfers.size());
    for (size_t copy = 0;
         copy < program.proxyTransfers.size(); ++copy) {
      nodes.copyStart[rank][copy] = graph.addNode();
      nodes.copyDone[rank][copy] = graph.addNode();
      graph.addEdge(
          nodes.copyStart[rank][copy],
          nodes.copyDone[rank][copy]);
      if (copy != 0)
        graph.addEdge(
            nodes.copyDone[rank][copy - 1],
            nodes.copyStart[rank][copy]);
    }
  }

  for (size_t sender = 0; sender < ranks; ++sender) {
    const IdentityRankDocument& program =
        document.identityRanks[sender];
    for (size_t copy = 0;
         copy < program.proxyTransfers.size(); ++copy) {
      const BoundTransfer& transfer =
          transfers[indexes.at(program.proxyTransfers[copy])];
      const size_t receiver =
          static_cast<size_t>(transfer.spec->receiver);
      graph.addEdge(
          nodes.stepDone[sender][transfer.publishStep],
          nodes.copyStart[sender][copy]);
      graph.addEdge(
          nodes.copyDone[sender][copy],
          nodes.stepReady[receiver][transfer.consumeStep]);
    }

    for (size_t step = 0; step < program.gpuSteps.size(); ++step)
      for (const std::string& id :
           program.gpuSteps[step].waitSendCompleted) {
        const BoundTransfer& transfer = transfers[indexes.at(id)];
        graph.addEdge(
            nodes.copyDone[sender][transfer.proxyIndex],
            nodes.stepReady[sender][step]);
      }

    for (size_t peer = 0; peer < ranks; ++peer) {
      if (peer == sender) continue;
      std::vector<const BoundTransfer*> ordered;
      for (const std::string& id : program.proxyTransfers) {
        const BoundTransfer& transfer = transfers[indexes.at(id)];
        if (transfer.spec->receiver == static_cast<int>(peer))
          ordered.push_back(&transfer);
      }
      for (size_t ordinal = 0;
           ordinal < ordered.size(); ++ordinal) {
        const BoundTransfer& transfer = *ordered[ordinal];
        if (ordinal >= transfer.receiveWindow) {
          const BoundTransfer& released =
              *ordered[ordinal - transfer.receiveWindow];
          graph.addEdge(
              nodes.stepDone[peer][released.consumeStep],
              nodes.copyStart[sender][transfer.proxyIndex]);
        }
        if (transfer.source.type ==
                DeviceBufferType::SendFifo &&
            ordinal >= ConnectionDepth)
          graph.addEdge(
              nodes.copyDone[sender][
                  ordered[ordinal - ConnectionDepth]->proxyIndex],
              nodes.stepReady[sender][transfer.publishStep]);
      }
    }
  }
  graph.validateAcyclic();

  for (size_t sender = 0; sender < ranks; ++sender) {
    const IdentityRankDocument& program =
        document.identityRanks[sender];
    for (const std::string& id : program.proxyTransfers) {
      const BoundTransfer& transfer = transfers[indexes.at(id)];
      if (transfer.source.type == DeviceBufferType::SendFifo)
        continue;
      const size_t readStart =
          nodes.copyStart[sender][transfer.proxyIndex];
      const size_t readDone =
          nodes.copyDone[sender][transfer.proxyIndex];

      for (size_t step = 0; step < program.gpuSteps.size(); ++step)
        for (const IdentityOperationSpec& operation :
             program.gpuSteps[step].operations)
          for (const IdentityBufferRef& destination :
               operation.destinations) {
            if (destination.buffer == LogicalBuffer::Send)
              continue;
            const DeviceBufferRef write = bindLocalReference(
                destination, inputBytes, outputBytes, messageBytes,
                document.bufferAlignment,
                "operation " + operation.id + " destination");
            if (!rangesOverlap(
                    transfer.source, write, exactAliasing))
              continue;
            const bool writeBeforeRead = graph.reaches(
                nodes.stepDone[sender][step], readStart);
            const bool readBeforeWrite = graph.reaches(
                readDone, nodes.stepReady[sender][step]);
            if (!writeBeforeRead && !readBeforeWrite)
              throw Error(
                  "v2 transfer " + id +
                  " has an unsafe direct source overlapping GPU "
                  "operation " + operation.id);
          }

      for (size_t remote = 0; remote < ranks; ++remote) {
        if (remote == sender) continue;
        const IdentityRankDocument& remoteProgram =
            document.identityRanks[remote];
        for (const std::string& incomingId :
             remoteProgram.proxyTransfers) {
          const BoundTransfer& incoming =
              transfers[indexes.at(incomingId)];
          if (incoming.spec->receiver !=
                  static_cast<int>(sender) ||
              incoming.destination.type ==
                  DeviceBufferType::RecvFifo ||
              !rangesOverlap(
                  transfer.source, incoming.destination,
                  exactAliasing))
            continue;
          const bool writeBeforeRead = graph.reaches(
              nodes.copyDone[remote][incoming.proxyIndex],
              readStart);
          const bool readBeforeWrite = graph.reaches(
              readDone,
              nodes.copyStart[remote][incoming.proxyIndex]);
          if (!writeBeforeRead && !readBeforeWrite)
            throw Error(
                "v2 transfer " + id +
                " has an unsafe direct source overlapping incoming "
                "transfer " + incomingId);
        }
      }
    }
  }
}

}  // namespace

LoweredRankPlan lowerIdentityPlan(
    const PlanDocument& document, int selectedRank,
    size_t inputBytes, size_t outputBytes, size_t elementBytes,
    bool exactAliasing) {
  const int ranks =
      static_cast<int>(document.identityRanks.size());
  if (selectedRank < 0 || selectedRank >= ranks)
    throw Error("communicator rank is outside the v2 execution plan");
  if (elementBytes == 0 ||
      document.bufferAlignment % elementBytes != 0)
    throw Error(
        "v2 plan alignment is incompatible with the executor datatype");
  const uint64_t messageBytes =
      document.collective == "allgather" ? outputBytes : inputBytes;
  if (messageBytes < document.minMessageSize ||
      messageBytes > document.maxMessageSize ||
      messageBytes % document.messageMultiple != 0)
    throw Error("message size does not satisfy the v2 plan constraints");
  if (exactAliasing &&
      document.aliasing == BufferAliasing::Disjoint)
    throw Error("execution plan requires disjoint input/output buffers");
  if (!exactAliasing &&
      document.aliasing == BufferAliasing::Exact)
    throw Error("execution plan requires exact input/output aliasing");

  std::unordered_map<std::string, size_t> indexes;
  indexes.reserve(document.identityTransfers.size());
  for (size_t index = 0;
       index < document.identityTransfers.size(); ++index)
    indexes.emplace(document.identityTransfers[index].id, index);

  std::vector<BoundTransfer> transfers(
      document.identityTransfers.size());
  for (size_t index = 0; index < transfers.size(); ++index) {
    BoundTransfer& bound = transfers[index];
    bound.spec = &document.identityTransfers[index];
    const IdentityTransferSpec& transfer = *bound.spec;
    const auto [unusedOffset, extentBytes] = bindRange(
        transfer.extent, messageBytes, document.bufferAlignment,
        "transfer " + transfer.id + " extent");
    (void)unusedOffset;
    if (extentBytes % elementBytes != 0)
      throw Error(
          "transfer " + transfer.id + " is datatype-unaligned");

    if (transfer.source.buffer == LogicalBuffer::Send) {
      bound.source = {
          DeviceBufferType::SendFifo,
          static_cast<int16_t>(transfer.receiver), 0, 0,
          extentBytes};
    } else {
      bound.source = bindLocalReference(
          transfer.source, inputBytes, outputBytes, messageBytes,
          document.bufferAlignment,
          "transfer " + transfer.id + " source");
      if (bound.source.bytes != extentBytes)
        throw Error(
            "transfer " + transfer.id +
            " source size differs from its extent");
    }
    if (transfer.destination.buffer == LogicalBuffer::Recv) {
      bound.destination = {
          DeviceBufferType::RecvFifo,
          static_cast<int16_t>(transfer.sender), 0, 0,
          extentBytes};
    } else {
      bound.destination = bindLocalReference(
          transfer.destination, inputBytes, outputBytes,
          messageBytes, document.bufferAlignment,
          "transfer " + transfer.id + " destination");
      if (bound.destination.bytes != extentBytes)
        throw Error(
            "transfer " + transfer.id +
            " destination size differs from its extent");
    }
    if ((bound.source.type == DeviceBufferType::SendFifo ||
         bound.destination.type == DeviceBufferType::RecvFifo) &&
        document.slotBytes != 0 &&
        extentBytes > document.slotBytes)
      throw Error(
          "transfer " + transfer.id +
          " exceeds the executor FIFO slot capacity");
  }

  std::vector<std::array<uint32_t, MaxConnectionRanks>>
      nextOrdinal(ranks);
  for (int sender = 0; sender < ranks; ++sender) {
    const IdentityRankDocument& program =
        document.identityRanks[sender];
    for (size_t proxyIndex = 0;
         proxyIndex < program.proxyTransfers.size(); ++proxyIndex) {
      const std::string& id = program.proxyTransfers[proxyIndex];
      BoundTransfer& transfer = transfers[indexes.at(id)];
      const int receiver = transfer.spec->receiver;
      transfer.ordinal = ++nextOrdinal[sender][receiver];
      transfer.proxyIndex = proxyIndex;
    }
    for (size_t stepIndex = 0;
         stepIndex < program.gpuSteps.size(); ++stepIndex) {
      for (const std::string& id :
           program.gpuSteps[stepIndex].publish)
        transfers[indexes.at(id)].publishStep = stepIndex;
      for (const std::string& id :
           program.gpuSteps[stepIndex].consume)
        transfers[indexes.at(id)].consumeStep = stepIndex;
    }
  }

  // A direct receive published without consuming another direct receive is
  // generation zero. Forwarding steps advance the generation mechanically.
  // This partitions each connection into readiness cohorts without exposing
  // raw receive-window counts in the executable schedule.
  std::vector<int> directGeneration(transfers.size(), -1);
  size_t unresolvedDirect = 0;
  for (const BoundTransfer& transfer : transfers)
    unresolvedDirect +=
        transfer.destination.type != DeviceBufferType::RecvFifo;
  while (unresolvedDirect != 0) {
    bool progress = false;
    for (size_t index = 0; index < transfers.size(); ++index) {
      const BoundTransfer& transfer = transfers[index];
      if (transfer.destination.type ==
              DeviceBufferType::RecvFifo ||
          directGeneration[index] >= 0)
        continue;
      const IdentityGpuStepSpec& publishStep =
          document.identityRanks[transfer.spec->sender]
              .gpuSteps[transfer.publishStep];
      int generation = 0;
      bool ready = true;
      for (const std::string& consumedId : publishStep.consume) {
        const size_t consumedIndex = indexes.at(consumedId);
        if (transfers[consumedIndex].destination.type ==
            DeviceBufferType::RecvFifo)
          continue;
        if (directGeneration[consumedIndex] < 0) {
          ready = false;
          break;
        }
        generation = std::max(
            generation, directGeneration[consumedIndex] + 1);
      }
      if (!ready) continue;
      directGeneration[index] = generation;
      --unresolvedDirect;
      progress = true;
    }
    if (!progress)
      throw Error(
          "cannot derive direct-receive generations from GPU "
          "dependencies");
  }

  // RecvFifo always uses protocol depth. Direct destinations use the smaller
  // of their readiness-cohort capacity and cyclic physical-safety limit.
  for (int sender = 0; sender < ranks; ++sender) {
    for (int receiver = 0; receiver < ranks; ++receiver) {
      if (sender == receiver) continue;
      std::vector<BoundTransfer*> ordered;
      for (const std::string& id :
           document.identityRanks[sender].proxyTransfers) {
        BoundTransfer& transfer = transfers[indexes.at(id)];
        if (transfer.spec->receiver == receiver)
          ordered.push_back(&transfer);
      }
      std::vector<uint32_t> physicalWindow(ordered.size(), 0);
      for (size_t index = 0; index < ordered.size(); ++index) {
        BoundTransfer& current = *ordered[index];
        if (current.destination.type ==
            DeviceBufferType::RecvFifo) {
          current.receiveWindow = ConnectionDepth;
          continue;
        }
        for (size_t distance = 1;
             distance <= ordered.size(); ++distance) {
          const size_t previous =
              (index + ordered.size() -
               distance % ordered.size()) %
              ordered.size();
          if (!rangesOverlap(
                  current.destination,
                  ordered[previous]->destination, false))
            continue;
          physicalWindow[index] =
              static_cast<uint32_t>(distance);
          break;
        }
        if (physicalWindow[index] == 0)
          throw Error(
              "cannot derive physical receive window for transfer " +
              current.spec->id);
      }
      size_t begin = 0;
      while (begin < ordered.size()) {
        if (ordered[begin]->destination.type ==
            DeviceBufferType::RecvFifo) {
          ++begin;
          continue;
        }
        const size_t transferIndex = static_cast<size_t>(
            ordered[begin] - transfers.data());
        const int generation = directGeneration[transferIndex];
        size_t end = begin + 1;
        while (end < ordered.size() &&
               ordered[end]->destination.type !=
                   DeviceBufferType::RecvFifo &&
               directGeneration[static_cast<size_t>(
                   ordered[end] - transfers.data())] == generation)
          ++end;
        const uint32_t cohortWindow =
            static_cast<uint32_t>(end - begin);
        for (size_t index = begin; index < end; ++index)
          ordered[index]->receiveWindow = std::min(
              cohortWindow, physicalWindow[index]);
        begin = end;
      }
    }
  }

  validateDirectSourceSafety(
      document, transfers, indexes, inputBytes, outputBytes,
      messageBytes, exactAliasing);

  const IdentityRankDocument& program =
      document.identityRanks[selectedRank];
  LoweredRankPlan result{};
  std::array<uint32_t, MaxConnectionRanks> published{};
  std::array<uint32_t, MaxConnectionRanks> consumed{};

  for (const IdentityGpuStepSpec& sourceStep :
       program.gpuSteps) {
    DeviceGpuStep step{};
    step.operationOffset =
        static_cast<uint32_t>(result.operations.size());
    std::array<uint32_t, MaxConnectionRanks> publishTarget =
        published;
    std::array<uint32_t, MaxConnectionRanks> consumeTarget =
        consumed;

    for (const std::string& id : sourceStep.publish) {
      const BoundTransfer& transfer = transfers[indexes.at(id)];
      const int peer = transfer.spec->receiver;
      if (transfer.ordinal != ++publishTarget[peer])
        throw Error(
            "GPU publication order is not contiguous for transfer " +
            id);
      ++step.sendAdvance[peer];
      if (transfer.source.type == DeviceBufferType::SendFifo)
        step.sendFifoMask |= peerBit(peer);
      if (transfer.source.type == DeviceBufferType::SendFifo) {
        bool produced = false;
        for (const IdentityOperationSpec& operation :
             sourceStep.operations)
          for (const IdentityBufferRef& destination :
               operation.destinations)
            produced |=
                destination.buffer == LogicalBuffer::Send &&
                destination.transfer == id;
        if (!produced)
          throw Error(
              "SendFifo transfer " + id +
              " has no producer in its publishing step");
      }
    }
    for (const std::string& id : sourceStep.consume) {
      const BoundTransfer& transfer = transfers[indexes.at(id)];
      const int peer = transfer.spec->sender;
      if (step.recvMask & peerBit(peer))
        throw Error(
            "one GPU step cannot consume multiple transfers from "
            "the same peer");
      if (transfer.ordinal != ++consumeTarget[peer])
        throw Error(
            "GPU consumption order is not contiguous for transfer " +
            id);
      step.recvMask |= peerBit(peer);
      if (transfer.destination.type ==
          DeviceBufferType::RecvFifo) {
        bool read = false;
        for (const IdentityOperationSpec& operation :
             sourceStep.operations)
          for (const IdentityBufferRef& source :
               operation.sources)
            read |= source.buffer == LogicalBuffer::Recv &&
                    source.transfer == id;
        if (!read)
          throw Error(
              "RecvFifo transfer " + id +
              " is not read by its consuming step");
      }
    }
    for (const std::string& id :
         sourceStep.waitSendCompleted) {
      const BoundTransfer& transfer = transfers[indexes.at(id)];
      const int peer = transfer.spec->receiver;
      step.sendCompletionMask |= peerBit(peer);
      step.sendCompletedCount[peer] = std::max(
          step.sendCompletedCount[peer], transfer.ordinal);
    }
    for (int peer = 0; peer < ranks; ++peer) {
      if ((step.sendFifoMask & peerBit(peer)) &&
          step.sendAdvance[peer] != 1)
        throw Error(
            "one GPU step cannot publish multiple transfers to a "
            "peer when any source is SendFifo");
    }

    auto lowerOperationReference =
        [&](const IdentityBufferRef& reference,
            bool destination) -> DeviceBufferRef {
      if (reference.buffer != LogicalBuffer::Send &&
          reference.buffer != LogicalBuffer::Recv)
        return bindLocalReference(
            reference, inputBytes, outputBytes, messageBytes,
            document.bufferAlignment, "GPU operation reference");
      const auto found = indexes.find(reference.transfer);
      if (found == indexes.end())
        throw Error(
            "GPU operation references unknown FIFO transfer " +
            reference.transfer);
      const BoundTransfer& transfer = transfers[found->second];
      DeviceBufferRef resultRef{};
      if (reference.buffer == LogicalBuffer::Send) {
        if (!destination ||
            transfer.spec->sender != selectedRank ||
            std::find(
                sourceStep.publish.begin(), sourceStep.publish.end(),
                reference.transfer) == sourceStep.publish.end())
          throw Error(
              "SendFifo value must be produced by its publishing step");
        resultRef = transfer.source;
        if (publishTarget[transfer.spec->receiver] !=
            transfer.ordinal)
          throw Error(
              "SendFifo must be the only transfer published to its "
              "peer by a GPU step");
      } else {
        if (destination ||
            transfer.spec->receiver != selectedRank ||
            std::find(
                sourceStep.consume.begin(), sourceStep.consume.end(),
                reference.transfer) == sourceStep.consume.end())
          throw Error(
              "RecvFifo value must be read by its consuming step");
        resultRef = transfer.destination;
        if (consumeTarget[transfer.spec->sender] !=
            transfer.ordinal)
          throw Error(
              "one GPU step cannot consume multiple transfers from "
              "the same peer");
      }
      return resultRef;
    };

    for (const IdentityOperationSpec& sourceOperation :
         sourceStep.operations) {
      DeviceOperation operation{};
      operation.kind = sourceOperation.primitive;
      operation.nInputs =
          static_cast<uint8_t>(sourceOperation.sources.size());
      operation.nOutputs =
          static_cast<uint8_t>(sourceOperation.destinations.size());
      uint64_t operationBytes = 0;
      for (size_t index = 0;
           index < sourceOperation.sources.size(); ++index) {
        operation.inputs[index] = lowerOperationReference(
            sourceOperation.sources[index], false);
        if (operation.inputs[index].type ==
            DeviceBufferType::Scratch)
          result.scratchBytes = std::max(
              result.scratchBytes,
              static_cast<size_t>(
                  operation.inputs[index].offset +
                  operation.inputs[index].bytes));
        if (operationBytes == 0)
          operationBytes = operation.inputs[index].bytes;
        else if (operation.inputs[index].bytes != operationBytes)
          throw Error(
              "GPU operation " + sourceOperation.id +
              " has unequal source ranges");
      }
      for (size_t index = 0;
           index < sourceOperation.destinations.size(); ++index) {
        operation.outputs[index] = lowerOperationReference(
            sourceOperation.destinations[index], true);
        if (operationBytes == 0)
          operationBytes = operation.outputs[index].bytes;
        else if (operation.outputs[index].bytes != operationBytes)
          throw Error(
              "GPU operation " + sourceOperation.id +
              " has unequal source/destination ranges");
        if (operation.outputs[index].type ==
            DeviceBufferType::Scratch)
          result.scratchBytes = std::max(
              result.scratchBytes,
              static_cast<size_t>(
                  operation.outputs[index].offset +
                  operation.outputs[index].bytes));
      }
      if (operationBytes == 0 ||
          operationBytes % elementBytes != 0)
        throw Error(
            "GPU operation " + sourceOperation.id +
            " has an invalid datatype extent");
      result.operations.push_back(operation);
    }

    // Publication fencing is derived from payload writes in this exact step.
    for (const std::string& id : sourceStep.publish) {
      const BoundTransfer& transfer = transfers[indexes.at(id)];
      const int peer = transfer.spec->receiver;
      bool newlyStored = false;
      for (size_t operationIndex = step.operationOffset;
           operationIndex < result.operations.size();
           ++operationIndex) {
        const DeviceOperation& operation =
            result.operations[operationIndex];
        for (uint32_t output = 0;
             output < operation.nOutputs; ++output)
          newlyStored |= rangesOverlap(
              transfer.source, operation.outputs[output],
              exactAliasing);
      }
      if (newlyStored)
        step.sendNeedsFenceMask |= peerBit(peer);
    }
    step.operationCount =
        static_cast<uint32_t>(result.operations.size()) -
        step.operationOffset;
    result.gpuSteps.push_back(step);
    published = publishTarget;
    consumed = consumeTarget;
  }

  for (const std::string& id : program.proxyTransfers) {
    const BoundTransfer& transfer = transfers[indexes.at(id)];
    result.proxyTransfers.push_back(
        {transfer.spec->receiver, transfer.source,
         transfer.destination, transfer.receiveWindow});
    if (transfer.source.type == DeviceBufferType::Scratch)
      result.scratchBytes = std::max(
          result.scratchBytes,
          static_cast<size_t>(
              transfer.source.offset + transfer.source.bytes));
    if (transfer.destination.type == DeviceBufferType::Scratch)
      result.scratchBytes = std::max(
          result.scratchBytes,
          static_cast<size_t>(
              transfer.destination.offset +
              transfer.destination.bytes));
  }
  return result;
}

}  // namespace ce::detail
