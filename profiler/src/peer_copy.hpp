#pragma once
#include "ce/core/error.hpp"
#include <cuda_runtime.h>

inline constexpr size_t PredecessorBytes = 64UL << 20;

inline void* openPeerDestination(void* local, int rank) {
  cudaIpcMemHandle_t handle, peerHandle;
  CE_CUDA_CHECK(cudaIpcGetMemHandle(&handle, local));
  CE_MPI_CHECK(MPI_Sendrecv(&handle, sizeof(handle), MPI_BYTE, 1 - rank, 0,
                            &peerHandle, sizeof(handle), MPI_BYTE, 1 - rank, 0,
                            MPI_COMM_WORLD, MPI_STATUS_IGNORE));
  void* peer = nullptr;
  CE_CUDA_CHECK(cudaIpcOpenMemHandle(&peer, peerHandle, cudaIpcMemLazyEnablePeerAccess));
  return peer;
}
