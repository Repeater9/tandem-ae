#include "reduction/workload.cuh"
#include "peer_copy.hpp"
#include "driver_clock.hpp"
namespace {
struct OverlapConfig {
  std::string state;
  int blocks = 0, sources = 0, warmups = 0, iterations = 0;
  size_t reductionBytes = 0, ceBytes = 0;
};

__global__ void readOverlapClock(uint64_t* value) {
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(*value) :: "memory");
}

using OverlapClockPair = NV2080_CTRL_TIMER_GPU_CPU_TIME_SAMPLE;

uint64_t mapOverlapClock(uint64_t gpu, const OverlapClockPair& first,
                         const OverlapClockPair& last) {
  if (last.gpuTime <= first.gpuTime || last.cpuTime <= first.cpuTime ||
      gpu < first.gpuTime || gpu > last.gpuTime)
    throw std::runtime_error("GPU timestamp outside clock reference interval");
  const long double delta = static_cast<long double>(gpu - first.gpuTime) *
      (last.cpuTime - first.cpuTime) / (last.gpuTime - first.gpuTime);
  return first.cpuTime + static_cast<uint64_t>(std::llround(delta));
}

class OverlapReduction {
 public:
  OverlapReduction(const OverlapConfig& config, int gpu) : gpu_(gpu), blocks_(config.blocks) {
    CE_CUDA_CHECK(cudaSetDevice(gpu));

    CE_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const size_t oneInput = config.sources * config.reductionBytes;
    input_ = std::make_unique<DeviceAllocation>(MaxSteps * oneInput);
    output_ = std::make_unique<DeviceAllocation>(MaxSteps * config.reductionBytes);
    errors_ = std::make_unique<DeviceAllocation>(sizeof(unsigned long long));
    timestamps_ = std::make_unique<DeviceAllocation>(
        size_t(2) * config.blocks * sizeof(uint64_t));
    ce::LocalReduction validation(4, config.sources, config.reductionBytes, config.blocks, 512,
                                  ce::DataType::BFloat16, input_->get(), output_->get());
    initializeAndValidate<__nv_bfloat16>(input_->get(), output_->get(), errors_->get(),
        config.reductionBytes / 2, config.sources, stream, validation);
    checkOutput();
    // Rotate four distinct source/output regions, preserving the T4 baseline's
    // working set rather than repeatedly reducing a single cache-resident region.
    for (size_t slot = 0; slot < MaxSteps; ++slot)
      prepared_[slot] = std::make_unique<ce::LocalReduction>(
          1, config.sources, config.reductionBytes, config.blocks, 512, ce::DataType::BFloat16,
          static_cast<char*>(input_->get()) + slot * oneInput,
          static_cast<char*>(output_->get()) + slot * config.reductionBytes);
    char pci[32];
    CE_CUDA_CHECK(cudaDeviceGetPCIBusId(pci, sizeof(pci), gpu));
    clock_.openGpuByPci(pci);
    clock_.enableFineTimer();
    DeviceAllocation probe(2 * sizeof(uint64_t));
    auto* deviceProbe = static_cast<uint64_t*>(probe.get());
    readOverlapClock<<<1, 1, 0, stream>>>(deviceProbe);
    CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto pair = clockPair();
    readOverlapClock<<<1, 1, 0, stream>>>(deviceProbe + 1);
    uint64_t host[2];
    CE_CUDA_CHECK(cudaMemcpyAsync(host, deviceProbe, sizeof(host), cudaMemcpyDeviceToHost, stream));
    CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!(host[0] <= pair.gpuTime && pair.gpuTime <= host[1]))
      throw std::runtime_error("driver and kernel clock ordering check failed");
  }
  ~OverlapReduction() {
    cudaSetDevice(gpu_);
    for (auto& prepared : prepared_) prepared.reset();
    if (stream) cudaStreamDestroy(stream);
  }
  void checkOutput() {
    unsigned long long errors = 0;
    CE_CUDA_CHECK(cudaMemcpyAsync(&errors, errors_->get(), sizeof(errors), cudaMemcpyDeviceToHost, stream));
    CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (errors) throw std::runtime_error("overlap reduction output mismatch");
  }
  void clearOutput(const OverlapConfig& config) {
    CE_CUDA_CHECK(cudaSetDevice(gpu_));
    initializeOutput<<<256, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(output_->get()),
                                            MaxSteps * config.reductionBytes / 2);
    CE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  void validate(const OverlapConfig& config) {
    CE_CUDA_CHECK(cudaSetDevice(gpu_));
    CE_CUDA_CHECK(cudaMemsetAsync(errors_->get(), 0, sizeof(unsigned long long), stream));
    validateOutput<<<256, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(output_->get()),
        config.reductionBytes / 2, config.sources * (config.sources + 1) / 2,
        static_cast<unsigned long long*>(errors_->get()));
    checkOutput();
  }
  void execute(int slot, uint32_t* gate, uint32_t* ready) {
    CE_CUDA_CHECK(cudaSetDevice(gpu_));
    prepared_[slot % MaxSteps]->execute(stream,
        static_cast<uint64_t*>(timestamps_->get()),
        gate, ready);
  }
  std::vector<uint64_t> timestamps() {
    CE_CUDA_CHECK(cudaSetDevice(gpu_));
    std::vector<uint64_t> values(size_t(2) * blocks_);
    CE_CUDA_CHECK(cudaMemcpy(values.data(), timestamps_->get(), values.size() * sizeof(uint64_t),
                            cudaMemcpyDeviceToHost));
    return values;
  }
  OverlapClockPair clockPair() {
    std::array<OverlapClockPair, 5> pairs;
    for (auto& pair : pairs) {
      const uint64_t before = clock_alignment::cpuTime();
      pair = clock_.readPair();
      const uint64_t after = clock_alignment::cpuTime();
      if (!pair.gpuTime || pair.cpuTime < before || pair.cpuTime > after)
        throw std::runtime_error("driver CPU clock bracket check failed");
    }
    // A preempted driver call can give a poor midpoint. Select the median
    // offset from nearby references; retain an independent midpoint check.
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
      return int64_t(a.cpuTime) - int64_t(a.gpuTime) < int64_t(b.cpuTime) - int64_t(b.gpuTime);
    });
    return pairs[2];
  }
  cudaStream_t stream = nullptr;
 private:
  int gpu_, blocks_;

  std::unique_ptr<DeviceAllocation> input_, output_, errors_, timestamps_;
  std::array<std::unique_ptr<ce::LocalReduction>, MaxSteps> prepared_;
  clock_alignment::DriverClock clock_;
};

struct Sample {
  uint64_t ceStart, ceEnd, reductionStart, reductionEnd, predStart, predEnd, apiEnd, residual;
};

void collectCoordinate(const OverlapConfig& c, int rank, std::ostream& output) {
  CE_CUDA_CHECK(cudaSetDevice(rank));
  OverlapReduction reduction(c, rank);
  const bool busy = c.state == "busy";
  const size_t capacity = std::max(PredecessorBytes, c.ceBytes);
  DeviceAllocation source(capacity), destination(capacity);
  CE_CUDA_CHECK(cudaMemset(source.get(), 0, capacity));
  void* peer = openPeerDestination(destination.get(), rank);
  cudaStream_t copies;
  CE_CUDA_CHECK(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking));
  uint32_t *host, *device;
  CE_CUDA_CHECK(cudaHostAlloc(&host, 3 * sizeof(*host), cudaHostAllocMapped));
  CE_CUDA_CHECK(cudaHostGetDevicePointer(&device, host, 0));
  // [0] kernel resident, [1] reduction may run, [2] copy stream may run.
  volatile uint32_t* flags = host;
  ActivityCollector collector;
  collector.startInMemory(rank, 4 * size_t(c.iterations + c.warmups) + 128);
  uint64_t latency = 0;
  std::vector<uint64_t> calibration;
  std::vector<Sample> samples(c.iterations);
  for (int n = -c.warmups; n < c.iterations; ++n) {
    int slot = n < 0 ? n + c.warmups : n;
    if (!n) reduction.clearOutput(c);
    flags[0] = flags[1] = flags[2] = 0;
    // Unblock resident work on an exception before CUDA allocations unwind.
    struct ReleaseGates {
      volatile uint32_t* flags;
      ~ReleaseGates() { flags[1] = 1; flags[2] = 1; }
    } release{flags};
    const auto first = reduction.clockPair();
    reduction.execute(slot, device + 1, device);
    uint64_t deadline = clock_alignment::cpuTime() + 5000000000ULL;
    while (!flags[0])
      if (clock_alignment::cpuTime() > deadline) MPI_Abort(MPI_COMM_WORLD, 1);
    CE_CU_CHECK(cuStreamWaitValue32(copies, reinterpret_cast<CUdeviceptr>(device+2), 1, CU_STREAM_WAIT_VALUE_EQ));
    if (busy) {
      CE_CUDA_CHECK(cudaMemcpyAsync(peer, source.get(), PredecessorBytes,
                                    cudaMemcpyDeviceToDevice, copies));
    } else {
      CE_CU_CHECK(cuStreamWriteValue32(copies, reinterpret_cast<CUdeviceptr>(device+1), 1, 0));
      CE_CUDA_CHECK(cudaMemcpyAsync(peer, source.get(), c.ceBytes,
                                    cudaMemcpyDeviceToDevice, copies));
    }
    uint64_t local = clock_alignment::cpuTime(), start;
    CE_MPI_CHECK(MPI_Allreduce(&local, &start, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD));
    // Give both host ranks time to leave the collective before releasing
    // their streams against the same CLOCK_MONOTONIC_RAW deadline.
    start += 100000;
    while (clock_alignment::cpuTime() < start) {}
    flags[2] = 1;
    uint64_t apiEnd = clock_alignment::cpuTime();
    if (busy) {
      // Submit the target while the 64 MiB predecessor is in flight.
      // The CUPTI interval check decides whether the sample qualifies.
      while (clock_alignment::cpuTime() < start + 10000) {}
      CE_CUDA_CHECK(cudaMemcpyAsync(peer, source.get(), c.ceBytes,
                                    cudaMemcpyDeviceToDevice, copies));
      apiEnd = clock_alignment::cpuTime();
      if (n < 0) CE_CUDA_CHECK(cudaStreamSynchronize(copies));
      else while (clock_alignment::cpuTime() < start + latency) {}
      flags[1] = 1;
    }
    CE_CUDA_CHECK(cudaStreamSynchronize(copies));
    const auto middle = reduction.clockPair();
    CE_CUDA_CHECK(cudaStreamSynchronize(reduction.stream));
    const auto last = reduction.clockPair();
    if (busy && n < 0) {
      const auto acts = collector.flushMemcpyActivities();
      if (acts.size() < 2 || acts[acts.size()-2].bytes != PredecessorBytes)
        throw std::runtime_error("missing overlap calibration copy");
      uint64_t elapsed = acts[acts.size()-2].endNs - start, slower;
      CE_MPI_CHECK(MPI_Allreduce(&elapsed, &slower, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD));
      calibration.push_back(slower);
      auto sorted = calibration;
      std::sort(sorted.begin(), sorted.end());
      latency = sorted[sorted.size()/2];
    }
    if (n >= 0) {
      const auto times = reduction.timestamps();
      uint64_t begin = UINT64_MAX, end = 0;
      for (int b = 0; b < c.blocks; ++b) {
        size_t idx = 2 * size_t(b);
        if (times[idx+1] <= times[idx]) throw std::runtime_error("invalid reduction interval");
        begin = std::min(begin, times[idx]);
        end = std::max(end, times[idx+1]);
      }
      auto& sample = samples[n];
      sample.apiEnd = apiEnd;
      sample.reductionStart = mapOverlapClock(begin, first, last);
      sample.reductionEnd = mapOverlapClock(end, first, last);
      sample.residual = std::abs(int64_t(mapOverlapClock(middle.gpuTime, first, last)) - int64_t(middle.cpuTime));
    }
  }
  collector.finish();
  const auto activities = collector.memcpyActivities();
  const size_t stride = busy ? 2 : 1;
  // Only peer traffic belongs to this measurement. Timestamp readbacks may
  // also be present on drivers that report ordinary memcpy activity.
  std::vector<ActivityCollector::MemcpyActivity> traffic;
  for (const auto& a : activities)
    if (a.srcDeviceId == rank && a.dstDeviceId == 1-rank) traffic.push_back(a);
  if (traffic.size() != stride * (c.warmups + c.iterations))
    throw std::runtime_error("unexpected overlap peer-copy count");
  reduction.validate(c);
  for (int i = 0; i < c.iterations; ++i) {
    auto& sample = samples[i];
    auto index = stride * (c.warmups + i);
    const auto& target = traffic[index + stride - 1];
    if (target.bytes != c.ceBytes) throw std::runtime_error("invalid target copy size");
    sample.ceStart = target.startNs;
    sample.ceEnd = target.endNs;
    if (busy) {
      if (traffic[index].bytes != PredecessorBytes)
        throw std::runtime_error("invalid predecessor copy size");
      sample.predStart = traffic[index].startNs;
      sample.predEnd = traffic[index].endNs;
    }
    Sample pair[2];
    CE_MPI_CHECK(MPI_Gather(&sample, sizeof(sample), MPI_BYTE, pair, sizeof(sample), MPI_BYTE, 0, MPI_COMM_WORLD));
    if (!rank) for (int g = 0; g < 2; ++g) {
      const auto& a = pair[g];
      const auto& p = pair[1-g];
      output << "bfloat16," << c.blocks << ',' << c.sources << ',' << c.reductionBytes << ','
             << c.ceBytes << ',' << c.state << ',' << g << ',' << i << ',' << a.ceStart << ','
             << a.ceEnd << ',' << a.reductionStart << ',' << a.reductionEnd << ',' << a.predStart
             << ',' << a.predEnd << ',' << p.predEnd << ',' << a.apiEnd << ',' << p.ceStart << ','
             << p.ceEnd << ',' << a.residual << '\n';
    }
  }
  CE_CUDA_CHECK(cudaIpcCloseMemHandle(peer));
  CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
  CE_CUDA_CHECK(cudaFreeHost(host));
  CE_CUDA_CHECK(cudaStreamDestroy(copies));
}
}

int runOverlap(int argc, char** argv) {
  if (argc != 5 || std::string(argv[1]) != "--manifest" || std::string(argv[3]) != "--output")
    throw std::runtime_error("overlap requires --manifest PATH --output PATH");
  int rank;
  CE_MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
  std::ifstream input(argv[2]);
  if (!input) throw std::runtime_error("cannot open overlap manifest");
  std::ofstream output;
  if (!rank) {
    output.open(argv[4]);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << "datatype,blocks,sources,reduction_bytes,ce_bytes,state,gpu,sample,ce_start_ns,ce_end_ns,"
              "reduction_start_ns,reduction_end_ns,predecessor_start_ns,predecessor_end_ns,"
              "peer_predecessor_end_ns,target_api_end_ns,peer_ce_start_ns,peer_ce_end_ns,clock_residual_ns\n";
  }
  std::string line;
  std::getline(input, line);
  while (std::getline(input, line)) {
    auto f = splitTabs(line);
    if (f.size() != 7) throw std::runtime_error("invalid overlap coordinate");
    OverlapConfig c{f[4], std::stoi(f[0]), std::stoi(f[1]), std::stoi(f[5]),
                    std::stoi(f[6]), std::stoull(f[2]), std::stoull(f[3])};
    if (c.warmups < 3 || c.iterations < 4 || (c.state != "idle" && c.state != "busy"))
      throw std::runtime_error("invalid overlap settings");
    collectCoordinate(c, rank, output);
  }
  return 0;
}
