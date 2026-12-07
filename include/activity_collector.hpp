#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

class ActivityCollector {
public:
    enum class Kind { Copies, Kernels, All };
    struct MemcpyActivity {
        uint64_t startNs = 0;
        uint64_t endNs = 0;
        uint64_t bytes = 0;
        uint32_t streamId = 0;
        int32_t srcDeviceId = -1;
        int32_t dstDeviceId = -1;
        uint32_t correlationId = 0;
        uint32_t runtimeCorrelationId = 0;
    };

    struct KernelActivity {
        uint64_t startNs = 0;
        uint64_t endNs = 0;
        uint32_t streamId = 0;
        uint32_t correlationId = 0;
    };

    ActivityCollector();
    ~ActivityCollector();
    void start(const char* path, int rank);
    void start(const char* path, int rank, size_t maxRows);
    void startInMemory(int rank, size_t maxRows, Kind kind = Kind::Copies);
    std::vector<MemcpyActivity> memcpyActivities() const;
    std::vector<MemcpyActivity> flushMemcpyActivities();
    std::vector<KernelActivity> kernelActivities() const;
    void finish();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
