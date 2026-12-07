#pragma once
// Userspace access to the NVIDIA driver clock-pair control command.
#include <nvos.h>
#include <nv_escape.h>
#include <nv-ioctl.h>
#include <class/cl0080.h>
#include <class/cl2080.h>
#include <ctrl/ctrl0000/ctrl0000gpu.h>
#include <ctrl/ctrl2080/ctrl2080tmr.h>

#include <sys/ioctl.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace clock_alignment {
inline uint64_t cpuTime() {
  timespec ts{};
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts))
    throw std::runtime_error("clock_gettime failed");
  return uint64_t(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}

template<class T> void driverIoctl(int fd, unsigned command, T& args) {
  if (ioctl(fd, _IOC(_IOC_READ | _IOC_WRITE, NV_IOCTL_MAGIC, command, sizeof(T)), &args) < 0)
    throw std::runtime_error("ioctl " + std::to_string(command) + ": " + std::strerror(errno));
}

inline void checkStatus(NvU32 status, const char* operation) {
  if (status) {
    char message[160];
    std::snprintf(message, sizeof(message), "%s: NVIDIA status 0x%08x", operation, status);
    throw std::runtime_error(message);
  }
}

class DriverClock {
 public:
  DriverClock() = default;
  DriverClock(const DriverClock&) = delete;
  DriverClock& operator=(const DriverClock&) = delete;

  ~DriverClock() {
    if (client_) {
      NVOS00_PARAMETERS release{};
      release.hRoot = client_;
      release.hObjectOld = client_;
      if (ioctl(ctl_, _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_FREE, NVOS00_PARAMETERS), &release) < 0 || release.status)
        std::fprintf(stderr, "driver root cleanup failed; file close will release remaining objects\n");
    }
    if (gpuFd_ >= 0) close(gpuFd_);
    if (ctl_ >= 0) close(ctl_);
  }

  void openGpu(unsigned minor) {
    if (ctl_ >= 0) throw std::runtime_error("driver clock already initialized");
    ctl_ = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    if (ctl_ < 0) throw std::runtime_error("open /dev/nvidiactl failed");
    nv_ioctl_card_info_t cards[64]{};
    driverIoctl(ctl_, NV_ESC_CARD_INFO, cards);
    const nv_ioctl_card_info_t* card = nullptr;
    for (const auto& candidate : cards)
      if (candidate.valid && candidate.minor_number == minor) card = &candidate;
    if (!card) throw std::runtime_error("GPU minor number not found");

    client_ = allocate(0, NV01_ROOT_CLIENT, nullptr, 0);
    const std::string device = "/dev/nvidia" + std::to_string(minor);
    gpuFd_ = open(device.c_str(), O_RDWR | O_CLOEXEC);
    if (gpuFd_ < 0) throw std::runtime_error("open GPU device failed");
    nv_ioctl_register_fd_t registration{ctl_};
    driverIoctl(gpuFd_, NV_ESC_REGISTER_FD, registration);

    NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS identity{};
    identity.gpuId = card->gpu_id;
    control(client_, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, identity);
    NV0080_ALLOC_PARAMETERS deviceArgs{};
    deviceArgs.deviceId = identity.deviceInstance;
    deviceArgs.hClientShare = client_;
    deviceArgs.vaMode = NV_DEVICE_ALLOCATION_VAMODE_OPTIONAL_MULTIPLE_VASPACES;
    const NvHandle deviceHandle = allocate(client_, NV01_DEVICE_0, &deviceArgs, sizeof(deviceArgs));
    NV2080_ALLOC_PARAMETERS subdeviceArgs{};
    subdeviceArgs.subDeviceId = identity.subDeviceInstance;
    subdevice_ = allocate(deviceHandle, NV20_SUBDEVICE_0, &subdeviceArgs, sizeof(subdeviceArgs));
    std::fprintf(stderr, "GPU /dev/nvidia%u pci=%04x:%02x:%02x.%u gpu_id=0x%x driver handles ready\n",
        minor, card->pci_info.domain, card->pci_info.bus, card->pci_info.slot,
        card->pci_info.function, card->gpu_id);
  }

  void openGpuByPci(const char* address) {
    unsigned domain, bus, slot, function;
    if (std::sscanf(address, "%x:%x:%x.%x", &domain, &bus, &slot, &function) != 4)
      throw std::runtime_error("invalid CUDA PCI address");
    const int fd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("open /dev/nvidiactl failed");
    nv_ioctl_card_info_t cards[64]{};
    try { driverIoctl(fd, NV_ESC_CARD_INFO, cards); }
    catch (...) { close(fd); throw; }
    close(fd);
    for (const auto& card : cards) {
      if (card.valid && card.pci_info.domain == domain && card.pci_info.bus == bus &&
          card.pci_info.slot == slot && card.pci_info.function == function) {
        openGpu(card.minor_number);
        return;
      }
    }
    throw std::runtime_error("CUDA PCI address not found in driver GPU list");
  }

  void enableFineTimer() {
    NV2080_CTRL_CMD_TIMER_SET_GR_TICK_FREQ_PARAMS params{};
    params.bSetMaxFreq = 1;
    control(subdevice_, NV2080_CTRL_CMD_TIMER_SET_GR_TICK_FREQ, params);
    // The driver releases this reference when the client is freed, including
    // process termination. Other clients' requests remain effective.
  }

  NV2080_CTRL_TIMER_GPU_CPU_TIME_SAMPLE readPair() {
    NV2080_CTRL_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO_PARAMS params{};
    params.cpuClkId = NV2080_TIMER_GPU_CPU_TIME_CPU_CLK_ID_PLATFORM_API;
    params.sampleCount = 1;
    control(subdevice_, NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO, params);
    return params.samples[0];
  }

 private:
  NvHandle allocate(NvHandle parent, NvU32 objectClass, void* params, NvU32 size) {
    NVOS21_PARAMETERS request{};
    request.hRoot = client_;
    request.hObjectParent = parent;
    request.hClass = objectClass;
    request.pAllocParms = NV_PTR_TO_NvP64(params);
    request.paramsSize = size;
    driverIoctl(ctl_, NV_ESC_RM_ALLOC, request);
    checkStatus(request.status, "RM_ALLOC");
    return request.hObjectNew;
  }

  template<class T> void control(NvHandle object, NvU32 command, T& params) {
    NVOS54_PARAMETERS request{};
    request.hClient = client_;
    request.hObject = object;
    request.cmd = command;
    request.params = NV_PTR_TO_NvP64(&params);
    request.paramsSize = sizeof(params);
    driverIoctl(ctl_, NV_ESC_RM_CONTROL, request);
    checkStatus(request.status, "RM_CONTROL");
  }

  int ctl_ = -1, gpuFd_ = -1;
  NvHandle client_ = 0, subdevice_ = 0;
};
} // namespace clock_alignment
