#pragma once

#if defined(__CUDACC__)

#include <cuda/atomic>

namespace ce::detail {

template <typename T, cuda::thread_scope Scope>
__device__ __forceinline__ T atomicLoad(
    T* pointer, cuda::memory_order order) {
  return cuda::atomic_ref<T, Scope>{*pointer}.load(order);
}

template <typename T, cuda::thread_scope Scope>
__device__ __forceinline__ T atomicFetchAdd(
    T* pointer, T value, cuda::memory_order order) {
  return cuda::atomic_ref<T, Scope>{*pointer}.fetch_add(value, order);
}

}  // namespace ce::detail

#endif
