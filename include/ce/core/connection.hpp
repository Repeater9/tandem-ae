#pragma once

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ce {

class Bootstrap;

constexpr uint32_t ConnectionDepth = 4;
constexpr uint32_t MaxConnectionRanks = 32;
constexpr size_t ConnectionCacheLineBytes = 128;

struct alignas(ConnectionCacheLineBytes) ConnectionCounter {
  uint64_t value;
  unsigned char padding[ConnectionCacheLineBytes - sizeof(uint64_t)];
};

static_assert(sizeof(ConnectionCounter) == ConnectionCacheLineBytes);

// One local GPU -> local proxy SPSC protocol. The proxy polls tail through its
// CPU mapping and publishes head after observing CE completion.
struct SendConnectionProxyHandle {
  const uint64_t* tail = nullptr;
  volatile uint64_t* head = nullptr;
};

// One sender proxy -> remote GPU SPSC protocol. The proxy polls the
// receiver-owned shared head mapping and publishes completion through a
// receiver-owned shared host watermark.
struct RecvConnectionProxyHandle {
  const uint64_t* head = nullptr;
  uint64_t* remoteTail = nullptr;
  // In GDR mode the receiver proxy relays this host watermark into GPU memory.
  const uint64_t* localTail = nullptr;
  volatile uint64_t* localGdrTail = nullptr;
};

struct ConnectionProxyHandle {
  SendConnectionProxyHandle send;
  RecvConnectionProxyHandle recv;
};

// GPU-visible view of the two protocols used by one local rank and one peer.
// send belongs to local GPU/local proxy. recv belongs to peer proxy/local GPU.
struct ConnectionDeviceHandle {
  uint64_t* sendHead = nullptr;
  uint64_t* sendTail = nullptr;
  uint64_t* recvHead = nullptr;
  uint64_t* recvTail = nullptr;
  char* sendFifo = nullptr;
  char* recvFifo = nullptr;
};

// Persistent communicator state. A connection step is consumed even when a
// transfer uses a direct user-buffer address and therefore leaves a FIFO hole.
struct ConnectionDeviceState {
  uint64_t sendStep[MaxConnectionRanks];
  uint64_t recvStep[MaxConnectionRanks];
  uint64_t sendHeadCache[MaxConnectionRanks];
  uint64_t recvTailCache[MaxConnectionRanks];
  uint64_t activeSendStep[MaxConnectionRanks];
  uint64_t activeRecvStep[MaxConnectionRanks];
};

class ConnectionSet {
 public:
  ~ConnectionSet();

  ConnectionSet(const ConnectionSet&) = delete;
  ConnectionSet& operator=(const ConnectionSet&) = delete;

  int rank() const;
  int size() const;
  int device() const;
  size_t slotBytes() const;
  bool gdrEnabled() const;

  const ConnectionProxyHandle& proxy(int peer) const;
  const ConnectionDeviceHandle* deviceHandles() const;
  ConnectionDeviceState* deviceState() const;

  void* sendFifo() const;
  void* recvFifo() const;
  size_t fifoBytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  ConnectionSet(std::shared_ptr<Bootstrap> bootstrap, int device,
                size_t slotBytes);
  friend class Communicator;
};

}  // namespace ce
