#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#include "ce/device/atomic.cuh"
#include "ce/device/poll.cuh"
#endif

namespace ce {

struct DeviceSyncer {
  static constexpr unsigned int NumCounters = 3U;

#if defined(__CUDACC__)
  __device__ __forceinline__ void sync(
      int blockCount,
      int64_t maxSpinCount = 100000000) {
    const unsigned int targetCount = blockCount;
    __syncthreads();
    if (blockCount == 1) return;

    if (threadIdx.x == 0) {
      const unsigned int countIndex =
          (currentCountIndex_ + 1) % NumCounters;
      const unsigned int nextCountIndex =
          (countIndex + 1) % NumCounters;
      unsigned int* count = &counts_[countIndex];
      counts_[nextCountIndex] = 0;
      detail::atomicFetchAdd<unsigned int,
                             cuda::thread_scope_device>(
          count, 1U, cuda::memory_order_release);
      CE_POLL_MAYBE_JAILBREAK(
          (detail::atomicLoad<unsigned int,
                              cuda::thread_scope_device>(
               count, cuda::memory_order_acquire) !=
           targetCount),
          maxSpinCount);
      currentCountIndex_ = countIndex;
    }
    __syncthreads();
  }
#endif

 private:
  unsigned int counts_[NumCounters];
  unsigned int currentCountIndex_;
};

}  // namespace ce
