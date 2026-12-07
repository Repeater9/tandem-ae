#include "mscclpp_runtime.h"

#include <mscclpp/concurrency_device.hpp>
#include <mscclpp/core.hpp>
#include <mscclpp/port_channel.hpp>

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

int mscclppLaunchBlocks();
void launchMscclppAllreduce1(
    mscclpp::PortChannelDeviceHandle*,
    mscclpp::PortChannelDeviceHandle*,
    int*,
    int*,
    int,
    int,
    size_t,
    int,
    mscclpp::DeviceSyncer*,
    int,
    cudaStream_t);
void launchMscclppReduceScatter(
    mscclpp::PortChannelDeviceHandle*,
    int*,
    int*,
    int,
    int,
    size_t,
    int,
    mscclpp::DeviceSyncer*,
    int,
    cudaStream_t);

namespace {

void setError(char* output, size_t bytes, const std::string& message) {
  if (output == nullptr || bytes == 0) return;
  std::snprintf(output, bytes, "%s", message.c_str());
}

void checkCuda(cudaError_t error) {
  if (error != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(error));
  }
}

class Runtime {
 public:
  Runtime(int rank, int worldSize, int device, const mscclpp::UniqueId& uniqueId)
      : rank_(rank), worldSize_(worldSize), device_(device) {
    checkCuda(cudaSetDevice(device_));
    bootstrap_ = std::make_shared<mscclpp::TcpBootstrap>(rank_, worldSize_);
    bootstrap_->initialize(uniqueId);
    communicator_ = std::make_unique<mscclpp::Communicator>(bootstrap_);
    proxy_ = std::make_unique<mscclpp::ProxyService>();

    std::vector<std::shared_future<mscclpp::Connection>> futures;
    for (int peer = 0; peer < worldSize_; ++peer) {
      if (peer == rank_) continue;
      peers_.push_back(peer);
      futures.push_back(
          communicator_->connect(mscclpp::Transport::CudaIpc, peer, 0));
    }
    for (auto& future : futures) connections_.push_back(future.get());

    checkCuda(cudaMalloc(&deviceSyncer_, sizeof(mscclpp::DeviceSyncer)));
    checkCuda(cudaMemset(deviceSyncer_, 0, sizeof(mscclpp::DeviceSyncer)));
    checkCuda(cudaStreamCreateWithFlags(&commStream_, cudaStreamNonBlocking));
    launchBlocks_ = mscclppLaunchBlocks();
    bootstrap_->barrier();
  }

  ~Runtime() { close(false); }

  void registerBuffer(void* buffer, size_t count, int dtype) {
    if (closed_) throw std::runtime_error("MSCCL++ runtime is closed");
    if (buffer == nullptr || count == 0 || count % worldSize_ != 0) {
      throw std::runtime_error("invalid registered buffer");
    }
    if (dtype < 0 || dtype > 3) {
      throw std::runtime_error("unsupported MSCCL++ dtype");
    }
    if (buffers_.find(buffer) != buffers_.end()) {
      throw std::runtime_error("buffer is already registered");
    }

    checkCuda(cudaSetDevice(device_));
    checkCuda(cudaDeviceSynchronize());
    if (proxyStarted_) {
      proxy_->stopProxy();
      proxyStarted_ = false;
    }
    bootstrap_->barrier();

    auto state = std::make_unique<BufferState>();
    state->buffer = static_cast<int*>(buffer);
    state->elementCount = count;
    state->dtype = dtype;
    state->bytes =
        count * ((dtype == 1 || dtype == 2) ? sizeof(uint16_t) : sizeof(int));
    if (state->bytes % sizeof(int) != 0 ||
        (state->bytes / sizeof(int)) % worldSize_ != 0) {
      throw std::runtime_error(
          "MSCCL++ buffer byte size must be divisible by 4 * world_size");
    }
    state->wordCount = state->bytes / sizeof(int);
    state->inputMemory = communicator_->registerMemory(
        state->buffer, state->bytes, mscclpp::Transport::CudaIpc);
    state->scratch = scratchFor(state->bytes);

    int tag = 2 * registrationSequence_ + 1;
    state->firstRemoteMemories =
        exchangeMemory(state->scratch->memory, tag);
    state->secondRemoteMemories =
        exchangeMemory(state->inputMemory, tag + 1);
    setupChannels(
        *state,
        state->firstRemoteMemories,
        state->firstChannels);
    setupChannels(
        *state,
        state->secondRemoteMemories,
        state->secondChannels);
    copyHandles(state->firstChannels, &state->firstDeviceHandles);
    copyHandles(state->secondChannels, &state->secondDeviceHandles);

    buffers_.emplace(buffer, std::move(state));
    ++registrationSequence_;
    proxy_->startProxy(true);
    proxyStarted_ = true;
    bootstrap_->barrier();
  }

  void collective(
      void* buffer, size_t count, cudaStream_t callerStream,
      bool reduceScatter) {
    BufferState& state = bufferState(buffer, count);
    EventTriplet events = acquireEvents();

    checkCuda(cudaEventRecord(events.inputReady, callerStream));
    checkCuda(cudaStreamWaitEvent(commStream_, events.inputReady, 0));
    if (reduceScatter) {
      launchMscclppReduceScatter(
          state.firstDeviceHandles, state.buffer, state.scratch->pointer,
          rank_, worldSize_, state.wordCount, state.dtype,
          deviceSyncer_, launchBlocks_, commStream_);
    } else {
      launchMscclppAllreduce1(
          state.firstDeviceHandles, state.secondDeviceHandles,
          state.buffer, state.scratch->pointer,
          rank_, worldSize_, state.wordCount, state.dtype,
          deviceSyncer_, launchBlocks_, commStream_);
    }
    checkCuda(cudaGetLastError());
    checkCuda(cudaEventRecord(events.completion, commStream_));
    checkCuda(cudaStreamWaitEvent(callerStream, events.completion, 0));
    checkCuda(cudaEventRecord(events.callerDone, callerStream));

    if (state.firstOperation) {
      checkCuda(cudaEventSynchronize(events.completion));
      state.firstOperation = false;
    }
    pendingEvents_.push_back(events);
  }

  void close(bool collectiveBarrier) {
    if (closed_) return;
    checkCuda(cudaSetDevice(device_));
    checkCuda(cudaDeviceSynchronize());
    if (proxyStarted_) {
      proxy_->stopProxy();
      proxyStarted_ = false;
    }
    if (collectiveBarrier) bootstrap_->barrier();

    for (auto& [pointer, state] : buffers_) {
      (void)pointer;
      if (state->firstDeviceHandles != nullptr) {
        cudaFree(state->firstDeviceHandles);
      }
      if (state->secondDeviceHandles != nullptr) {
        cudaFree(state->secondDeviceHandles);
      }
    }
    buffers_.clear();
    for (auto& [bytes, scratch] : scratches_) {
      (void)bytes;
      if (scratch->pointer != nullptr) cudaFree(scratch->pointer);
    }
    scratches_.clear();
    destroyEvents(pendingEvents_);
    destroyEvents(availableEvents_);
    if (commStream_ != nullptr) cudaStreamDestroy(commStream_);
    commStream_ = nullptr;
    if (deviceSyncer_ != nullptr) cudaFree(deviceSyncer_);
    deviceSyncer_ = nullptr;
    proxy_.reset();
    connections_.clear();
    communicator_.reset();
    bootstrap_.reset();
    closed_ = true;
  }

 private:
  struct ScratchState {
    int* pointer = nullptr;
    size_t bytes = 0;
    mscclpp::RegisteredMemory memory;
  };

  struct BufferState {
    int* buffer = nullptr;
    size_t elementCount = 0;
    size_t wordCount = 0;
    size_t bytes = 0;
    int dtype = 0;
    bool firstOperation = true;
    ScratchState* scratch = nullptr;
    mscclpp::RegisteredMemory inputMemory;
    std::vector<mscclpp::RegisteredMemory> firstRemoteMemories;
    std::vector<mscclpp::RegisteredMemory> secondRemoteMemories;
    std::vector<mscclpp::PortChannel> firstChannels;
    std::vector<mscclpp::PortChannel> secondChannels;
    mscclpp::PortChannelDeviceHandle* firstDeviceHandles = nullptr;
    mscclpp::PortChannelDeviceHandle* secondDeviceHandles = nullptr;
  };

  struct EventTriplet {
    cudaEvent_t inputReady = nullptr;
    cudaEvent_t completion = nullptr;
    cudaEvent_t callerDone = nullptr;
  };

  ScratchState* scratchFor(size_t bytes) {
    auto found = scratches_.find(bytes);
    if (found != scratches_.end()) return found->second.get();

    auto scratch = std::make_unique<ScratchState>();
    scratch->bytes = bytes;
    checkCuda(cudaMalloc(&scratch->pointer, bytes));
    scratch->memory = communicator_->registerMemory(
        scratch->pointer, bytes, mscclpp::Transport::CudaIpc);
    ScratchState* result = scratch.get();
    scratches_.emplace(bytes, std::move(scratch));
    return result;
  }

  std::vector<mscclpp::RegisteredMemory> exchangeMemory(
      const mscclpp::RegisteredMemory& localMemory, int tag) {
    std::vector<std::shared_future<mscclpp::RegisteredMemory>> futures;
    for (int peer : peers_) {
      communicator_->sendMemory(localMemory, peer, tag);
      futures.push_back(communicator_->recvMemory(peer, tag));
    }
    std::vector<mscclpp::RegisteredMemory> remoteMemories;
    for (auto& future : futures) remoteMemories.push_back(future.get());
    return remoteMemories;
  }

  void setupChannels(
      BufferState& state,
      const std::vector<mscclpp::RegisteredMemory>& remoteDestinations,
      std::vector<mscclpp::PortChannel>& channels) {
    for (size_t peer = 0; peer < connections_.size(); ++peer) {
      auto semaphore =
          proxy_->buildAndAddSemaphore(*communicator_, connections_[peer]);
      auto destination = proxy_->addMemory(remoteDestinations[peer]);
      auto source = proxy_->addMemory(state.inputMemory);
      channels.push_back(
          proxy_->portChannel(semaphore, destination, source));
    }
  }

  void copyHandles(
      const std::vector<mscclpp::PortChannel>& channels,
      mscclpp::PortChannelDeviceHandle** output) {
    std::vector<mscclpp::PortChannelDeviceHandle> handles;
    handles.reserve(channels.size());
    for (const auto& channel : channels) {
      handles.push_back(channel.deviceHandle());
    }
    size_t bytes = handles.size() * sizeof(mscclpp::PortChannelDeviceHandle);
    checkCuda(cudaMalloc(output, bytes));
    checkCuda(cudaMemcpy(
        *output, handles.data(), bytes, cudaMemcpyHostToDevice));
  }

  BufferState& bufferState(void* buffer, size_t count) {
    auto found = buffers_.find(buffer);
    if (found == buffers_.end() || found->second->elementCount != count) {
      throw std::runtime_error(
          "operation must use a registered MSCCL++ workspace");
    }
    return *found->second;
  }

  EventTriplet acquireEvents() {
    while (!pendingEvents_.empty()) {
      cudaError_t error = cudaEventQuery(pendingEvents_.front().callerDone);
      if (error == cudaErrorNotReady) break;
      checkCuda(error);
      availableEvents_.push_back(pendingEvents_.front());
      pendingEvents_.pop_front();
    }
    if (!availableEvents_.empty()) {
      EventTriplet events = availableEvents_.back();
      availableEvents_.pop_back();
      return events;
    }

    EventTriplet events;
    checkCuda(cudaEventCreateWithFlags(
        &events.inputReady, cudaEventDisableTiming));
    checkCuda(cudaEventCreateWithFlags(
        &events.completion, cudaEventDisableTiming));
    checkCuda(cudaEventCreateWithFlags(
        &events.callerDone, cudaEventDisableTiming));
    return events;
  }

  template <typename Container>
  static void destroyEvents(Container& events) {
    for (const EventTriplet& event : events) {
      if (event.inputReady != nullptr) cudaEventDestroy(event.inputReady);
      if (event.completion != nullptr) cudaEventDestroy(event.completion);
      if (event.callerDone != nullptr) cudaEventDestroy(event.callerDone);
    }
    events.clear();
  }

  int rank_;
  int worldSize_;
  int device_;
  int launchBlocks_ = 0;
  int registrationSequence_ = 0;
  bool proxyStarted_ = false;
  bool closed_ = false;
  cudaStream_t commStream_ = nullptr;
  mscclpp::DeviceSyncer* deviceSyncer_ = nullptr;
  std::deque<EventTriplet> pendingEvents_;
  std::vector<EventTriplet> availableEvents_;
  std::vector<int> peers_;
  std::vector<mscclpp::Connection> connections_;
  std::unordered_map<void*, std::unique_ptr<BufferState>> buffers_;
  std::unordered_map<size_t, std::unique_ptr<ScratchState>> scratches_;
  std::shared_ptr<mscclpp::TcpBootstrap> bootstrap_;
  std::unique_ptr<mscclpp::Communicator> communicator_;
  std::unique_ptr<mscclpp::ProxyService> proxy_;
};

template <typename Function>
int guarded(Function&& function, char* error, size_t errorBytes) {
  try {
    function();
    setError(error, errorBytes, "");
    return 0;
  } catch (const std::exception& exception) {
    setError(error, errorBytes, exception.what());
    return -1;
  }
}

}  // namespace

struct MscclppRuntime {
  std::unique_ptr<Runtime> impl;
};

size_t mscclppUniqueIdBytes() { return mscclpp::UniqueIdBytes; }

int mscclppCreateUniqueId(
    void* output,
    size_t bytes,
    char* error,
    size_t errorBytes) {
  return guarded([&] {
    if (output == nullptr || bytes != mscclpp::UniqueIdBytes) {
      throw std::runtime_error("invalid unique ID output");
    }
    auto id = mscclpp::TcpBootstrap::createUniqueId();
    std::memcpy(output, id.data(), id.size());
  }, error, errorBytes);
}

MscclppRuntime* mscclppRuntimeCreate(
    int rank,
    int worldSize,
    int device,
    const void* uniqueId,
    size_t uniqueIdBytes,
    char* error,
    size_t errorBytes) {
  MscclppRuntime* runtime = nullptr;
  int result = guarded([&] {
    if (uniqueId == nullptr || uniqueIdBytes != mscclpp::UniqueIdBytes) {
      throw std::runtime_error("invalid MSCCL++ unique ID");
    }
    mscclpp::UniqueId id = {};
    std::memcpy(id.data(), uniqueId, id.size());
    runtime = new MscclppRuntime{
        std::make_unique<Runtime>(rank, worldSize, device, id)};
  }, error, errorBytes);
  return result == 0 ? runtime : nullptr;
}

int mscclppRuntimeRegisterBuffer(
    MscclppRuntime* runtime,
    void* buffer,
    size_t count,
    int dtype,
    char* error,
    size_t errorBytes) {
  return guarded([&] {
    if (runtime == nullptr) {
      throw std::runtime_error("MSCCL++ runtime is closed");
    }
    runtime->impl->registerBuffer(buffer, count, dtype);
  }, error, errorBytes);
}

int mscclppRuntimeAllreduce1(
    MscclppRuntime* runtime,
    void* buffer,
    size_t count,
    cudaStream_t stream,
    char* error,
    size_t errorBytes) {
  return guarded([&] {
    if (runtime == nullptr) {
      throw std::runtime_error("MSCCL++ runtime is closed");
    }
    runtime->impl->collective(buffer, count, stream, false);
  }, error, errorBytes);
}

int mscclppRuntimeReduceScatter(
    MscclppRuntime* runtime,
    void* buffer,
    size_t count,
    cudaStream_t stream,
    char* error,
    size_t errorBytes) {
  return guarded([&] {
    if (runtime == nullptr) {
      throw std::runtime_error("MSCCL++ runtime is closed");
    }
    runtime->impl->collective(buffer, count, stream, true);
  }, error, errorBytes);
}

int mscclppRuntimeDestroy(
    MscclppRuntime* runtime,
    bool collectiveBarrier,
    char* error,
    size_t errorBytes) {
  return guarded([&] {
    if (runtime == nullptr) return;
    runtime->impl->close(collectiveBarrier);
    delete runtime;
  }, error, errorBytes);
}
