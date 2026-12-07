#include <mscclpp/concurrency_device.hpp>
#include <mscclpp/port_channel_device.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace {

int launchBlocks() {
  const char* value = std::getenv("DMA_MSCCLPP_BLOCKS");
  if (value == nullptr || value[0] == '\0') return 24;
  int parsed = std::atoi(value);
  return parsed > 0 ? parsed : 24;
}

template <int Dtype>
__forceinline__ __device__ int addWord(int lhs, int rhs) {
  if constexpr (Dtype == 1) {
    union Word {
      int raw;
      __half2 value;
    } left = {}, right = {}, result = {};
    left.raw = lhs;
    right.raw = rhs;
    result.value = __hadd2(left.value, right.value);
    return result.raw;
  } else if constexpr (Dtype == 2) {
    union Word {
      int raw;
      __nv_bfloat162 value;
    } left = {}, right = {}, result = {};
    left.raw = lhs;
    right.raw = rhs;
    result.value = __hadd2(left.value, right.value);
    return result.raw;
  } else if constexpr (Dtype == 3) {
    union Word {
      int raw;
      float value;
    } left = {}, right = {}, result = {};
    left.raw = lhs;
    right.raw = rhs;
    result.value = __fadd_rn(left.value, right.value);
    return result.raw;
  } else {
    return lhs + rhs;
  }
}

template <int Dtype>
__forceinline__ __device__ void vectorSum(
    int* dst, int* src, size_t words) {
  size_t vectors = words / 4;
  int4* dst4 = reinterpret_cast<int4*>(dst);
  int4* src4 = reinterpret_cast<int4*>(src);
  for (size_t i = threadIdx.x + blockIdx.x * blockDim.x;
       i < vectors;
       i += blockDim.x * gridDim.x) {
    int4 left = dst4[i];
    int4 right = src4[i];
    left.x = addWord<Dtype>(left.x, right.x);
    left.y = addWord<Dtype>(left.y, right.y);
    left.z = addWord<Dtype>(left.z, right.z);
    left.w = addWord<Dtype>(left.w, right.w);
    dst4[i] = left;
  }

  for (size_t i = vectors * 4 + threadIdx.x + blockIdx.x * blockDim.x;
       i < words;
       i += blockDim.x * gridDim.x) {
    dst[i] = addWord<Dtype>(dst[i], src[i]);
  }
}

template <int Dtype>
__global__ void __launch_bounds__(1024) allreduce1(
    mscclpp::PortChannelDeviceHandle* firstRoundChannels,
    mscclpp::PortChannelDeviceHandle* secondRoundChannels,
    int* buffer,
    int* scratch,
    int rank,
    int worldSize,
    size_t words,
    mscclpp::DeviceSyncer* syncer) {
  int isComm = threadIdx.x == 0 && blockIdx.x == 0;
  int sendRank = (rank + 1) % worldSize;
  int recvRank = (rank + worldSize - 1) % worldSize;
  int sendPeer = sendRank < rank ? sendRank : sendRank - 1;
  int recvPeer = recvRank < rank ? recvRank : recvRank - 1;

  auto& firstSend = firstRoundChannels[sendPeer];
  auto& firstRecv = firstRoundChannels[recvPeer];
  auto& secondSend = secondRoundChannels[sendPeer];
  auto& secondRecv = secondRoundChannels[recvPeer];

  size_t chunkIndex = (rank + worldSize - 1) % worldSize;
  size_t chunkWords = words / worldSize;
  size_t offset = chunkIndex * chunkWords * sizeof(int);
  if (isComm && chunkWords > 1) {
    firstSend.putWithSignal(offset, chunkWords / 2 * sizeof(int));
  }

  for (int step = 2; step < worldSize; ++step) {
    if (isComm) {
      if (chunkWords > 1) {
        firstRecv.wait();
        firstSend.flush();
      }
      firstSend.putWithSignal(
          offset + chunkWords / 2 * sizeof(int),
          (chunkWords - chunkWords / 2) * sizeof(int));
    }
    syncer->sync(gridDim.x);

    chunkIndex = (rank + worldSize - step) % worldSize;
    offset = chunkIndex * chunkWords * sizeof(int);
    int* dst = reinterpret_cast<int*>(
        reinterpret_cast<char*>(buffer) + offset);
    int* src = reinterpret_cast<int*>(
        reinterpret_cast<char*>(scratch) + offset);
    vectorSum<Dtype>(dst, src, chunkWords / 2);

    if (isComm) {
      firstRecv.wait();
      firstSend.flush();
      if (chunkWords > 1) {
        firstSend.putWithSignal(offset, chunkWords / 2 * sizeof(int));
      }
    }
    syncer->sync(gridDim.x);
    vectorSum<Dtype>(
        dst + chunkWords / 2,
        src + chunkWords / 2,
        chunkWords - chunkWords / 2);
  }

  if (isComm) {
    if (chunkWords > 1) {
      firstRecv.wait();
      firstSend.flush();
    }
    firstSend.putWithSignal(
        offset + chunkWords / 2 * sizeof(int),
        (chunkWords - chunkWords / 2) * sizeof(int));
  }
  syncer->sync(gridDim.x);

  offset = rank * chunkWords * sizeof(int);
  int* dst = reinterpret_cast<int*>(
      reinterpret_cast<char*>(buffer) + offset);
  int* src = reinterpret_cast<int*>(
      reinterpret_cast<char*>(scratch) + offset);
  vectorSum<Dtype>(dst, src, chunkWords / 2);

  if (isComm) {
    firstRecv.wait();
    firstSend.flush();
    if (chunkWords > 1) {
      secondSend.putWithSignal(offset, chunkWords / 2 * sizeof(int));
    }
  }
  syncer->sync(gridDim.x);
  vectorSum<Dtype>(
      dst + chunkWords / 2,
      src + chunkWords / 2,
      chunkWords - chunkWords / 2);

  if (isComm) {
    if (chunkWords > 1) {
      secondRecv.wait();
      secondSend.flush();
    }
    secondSend.putWithSignalAndFlush(
        offset + chunkWords / 2 * sizeof(int),
        (chunkWords - chunkWords / 2) * sizeof(int));
  }

  for (int step = 1; step < worldSize - 1; ++step) {
    if (isComm) secondRecv.wait();
    syncer->sync(gridDim.x);
    chunkIndex = (rank + worldSize - step) % worldSize;
    if (isComm) {
      secondSend.putWithSignalAndFlush(
          chunkIndex * chunkWords * sizeof(int),
          chunkWords * sizeof(int));
    }
  }
  if (isComm) secondRecv.wait();
}

template <int Dtype>
__global__ void __launch_bounds__(1024) localReduceScatter(
    mscclpp::PortChannelDeviceHandle* channels,
    int* buffer,
    int* scratch,
    int rank,
    int worldSize,
    size_t words,
    mscclpp::DeviceSyncer* syncer) {
  const bool isComm = threadIdx.x == 0 && blockIdx.x == 0;
  const size_t chunkWords = words / worldSize;
  for (int round = 1; round < worldSize; ++round) {
    const int sendRank = (rank + round) % worldSize;
    const int recvRank = (rank + worldSize - round) % worldSize;
    const int sendPeer = sendRank < rank ? sendRank : sendRank - 1;
    const int recvPeer = recvRank < rank ? recvRank : recvRank - 1;
    const size_t sourceOffset = sendRank * chunkWords * sizeof(int);
    const size_t destinationOffset = rank * chunkWords * sizeof(int);

    if (round == 1) {
      if (isComm) {
        channels[sendPeer].putWithSignal(
            destinationOffset, sourceOffset, chunkWords * sizeof(int));
      }
    } else {
      const int previousRank = (rank + worldSize - round + 1) % worldSize;
      const int previousPeer =
          previousRank < rank ? previousRank : previousRank - 1;
      if (isComm) {
        channels[previousPeer].wait();
        channels[sendPeer].putWithSignal(
            destinationOffset, sourceOffset, chunkWords * sizeof(int));
      }
      syncer->sync(gridDim.x);
      vectorSum<Dtype>(
          buffer + rank * chunkWords,
          scratch + previousRank * chunkWords, chunkWords);
    }
    if (round == worldSize - 1) {
      if (isComm) channels[recvPeer].wait();
      syncer->sync(gridDim.x);
      vectorSum<Dtype>(
          buffer + rank * chunkWords,
          scratch + recvRank * chunkWords, chunkWords);
    }
  }
}

}  // namespace

int mscclppLaunchBlocks() { return launchBlocks(); }

void launchMscclppAllreduce1(
    mscclpp::PortChannelDeviceHandle* firstRoundChannels,
    mscclpp::PortChannelDeviceHandle* secondRoundChannels,
    int* buffer,
    int* scratch,
    int rank,
    int worldSize,
    size_t words,
    int dtype,
    mscclpp::DeviceSyncer* syncer,
    int blocks,
    cudaStream_t stream) {
  if (dtype == 1) {
    allreduce1<1><<<blocks, 1024, 0, stream>>>(
        firstRoundChannels, secondRoundChannels, buffer, scratch,
        rank, worldSize, words, syncer);
  } else if (dtype == 2) {
    allreduce1<2><<<blocks, 1024, 0, stream>>>(
        firstRoundChannels, secondRoundChannels, buffer, scratch,
        rank, worldSize, words, syncer);
  } else if (dtype == 3) {
    allreduce1<3><<<blocks, 1024, 0, stream>>>(
        firstRoundChannels, secondRoundChannels, buffer, scratch,
        rank, worldSize, words, syncer);
  } else {
    allreduce1<0><<<blocks, 1024, 0, stream>>>(
        firstRoundChannels, secondRoundChannels, buffer, scratch,
        rank, worldSize, words, syncer);
  }
}

void launchMscclppReduceScatter(
    mscclpp::PortChannelDeviceHandle* channels,
    int* buffer,
    int* scratch,
    int rank,
    int worldSize,
    size_t words,
    int dtype,
    mscclpp::DeviceSyncer* syncer,
    int blocks,
    cudaStream_t stream) {
  if (dtype == 1) {
    localReduceScatter<1><<<blocks, 1024, 0, stream>>>(
        channels, buffer, scratch, rank, worldSize, words, syncer);
  } else if (dtype == 2) {
    localReduceScatter<2><<<blocks, 1024, 0, stream>>>(
        channels, buffer, scratch, rank, worldSize, words, syncer);
  } else if (dtype == 3) {
    localReduceScatter<3><<<blocks, 1024, 0, stream>>>(
        channels, buffer, scratch, rank, worldSize, words, syncer);
  } else {
    localReduceScatter<0><<<blocks, 1024, 0, stream>>>(
        channels, buffer, scratch, rank, worldSize, words, syncer);
  }
}
