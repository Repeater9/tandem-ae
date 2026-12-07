#include "activity_collector.hpp"

#include <cupti.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <time.h>
#include <vector>

#if CUPTI_API_VERSION >= 26
using CeCuptiActivityMemcpy = CUpti_ActivityMemcpy6;
#else
using CeCuptiActivityMemcpy = CUpti_ActivityMemcpy5;
#endif

struct ActivityCollector::Impl {
    Kind kind = Kind::All;
    void start(const char* path, int rank) {
        if (path == nullptr || path[0] == '\0') return;
        start_impl(path, rank, kMaxRows);
    }

    void start(const char* path, int rank, size_t maxRows) {
        if (path == nullptr || path[0] == '\0') fail("activity path is empty");
        if (maxRows == 0) fail("maxRows must be positive");
        start_impl(path, rank, maxRows);
    }

    void startInMemory(int rank, size_t maxRows) {
        if (maxRows == 0) fail("maxRows must be positive");
        start_impl(nullptr, rank, maxRows);
    }

    std::vector<MemcpyActivity> memcpyActivities() const {
        if (active_) fail("finish collector before reading activities");
        return memcpySnapshot();
    }

    // Call after the measured streams have completed. Keep collection enabled
    // while inspecting completed copies to calibrate the next start gate.
    std::vector<MemcpyActivity> flushMemcpyActivities() {
        check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED),
              "cuptiActivityFlushAll");
        return memcpySnapshot();
    }

private:
    std::vector<MemcpyActivity> memcpySnapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<MemcpyActivity> output;
        const bool hasP2p = std::any_of(rows_.begin(), rows_.end(), [](const Row& row) {
            return row.type == RECORD_MEMCPY_P2P;
        });
        for (const Row& row : rows_) {
            if (hasP2p ? row.type != RECORD_MEMCPY_P2P
                       : row.type != RECORD_MEMCPY) {
                continue;
            }
            output.push_back({
                row.start,
                row.end,
                row.bytes,
                row.streamId,
                row.srcDeviceId,
                row.dstDeviceId,
                row.correlationId,
                row.runtimeCorrelationId,
            });
        }
        std::stable_sort(output.begin(), output.end(),
                         [](const MemcpyActivity& lhs, const MemcpyActivity& rhs) {
                             return lhs.startNs < rhs.startNs;
                         });
        return output;
    }

public:
    std::vector<KernelActivity> kernelActivities() const {
        if (active_) fail("finish collector before reading activities");
        std::vector<KernelActivity> output;
        for (const Row& row : rows_) {
            if (row.type != RECORD_KERNEL) continue;
            output.push_back(
                {row.start, row.end, row.streamId, row.correlationId});
        }
        std::stable_sort(
            output.begin(), output.end(),
            [](const KernelActivity& lhs, const KernelActivity& rhs) {
                return lhs.startNs < rhs.startNs;
            });
        return output;
    }

private:
    void start_impl(const char* path, int rank, size_t maxRows) {
        if (active_ || instance_ != nullptr) fail("collector already active");

        path_ = path != nullptr ? path : "";
        rank_ = rank;
        rows_.clear();
        rows_.reserve(maxRows);
        dropped_records_ = 0;
        overflow_records_ = 0;
        instance_ = this;

        check(cuptiActivityRegisterTimestampCallback(monotonic_raw_timestamp),
              "cuptiActivityRegisterTimestampCallback");
        check(cuptiActivityRegisterCallbacks(request_buffer, complete_buffer),
              "cuptiActivityRegisterCallbacks");
        if (kind != Kind::Copies) check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL),
              "cuptiActivityEnable(CONCURRENT_KERNEL)");
        if (kind != Kind::Kernels) check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY),
              "cuptiActivityEnable(MEMCPY)");
        if (kind != Kind::Kernels) check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY2),
              "cuptiActivityEnable(MEMCPY2)");
        active_ = true;
    }

public:

    void finish() {
        if (!active_) return;
        check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED),
              "cuptiActivityFlushAll");
        if (kind != Kind::Kernels) check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY2),
              "cuptiActivityDisable(MEMCPY2)");
        if (kind != Kind::Kernels) check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY),
              "cuptiActivityDisable(MEMCPY)");
        if (kind != Kind::Copies) check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL),
              "cuptiActivityDisable(CONCURRENT_KERNEL)");
        active_ = false;

        size_t globalDropped = 0;
        CUptiResult droppedResult =
            cuptiActivityGetNumDroppedRecords(nullptr, 0, &globalDropped);
        if (droppedResult == CUPTI_SUCCESS) dropped_records_ += globalDropped;

        if (dropped_records_ != 0 || overflow_records_ != 0) {
            fprintf(stderr,
                    "CUPTI collector rejected trace: dropped=%zu local_overflow=%zu\n",
                    dropped_records_, overflow_records_);
            instance_ = nullptr;
            exit(EXIT_FAILURE);
        }
        if (!path_.empty()) write_csv();
        instance_ = nullptr;
    }

    ~Impl() {
        if (active_) finish();
    }

private:
    enum RecordType : uint8_t {
        RECORD_KERNEL = 0,
        RECORD_MEMCPY = 1,
        RECORD_MEMCPY_P2P = 2,
    };

    struct Row {
        uint64_t start = 0;
        uint64_t end = 0;
        uint64_t bytes = 0;
        uint32_t deviceId = 0;
        uint32_t contextId = 0;
        uint32_t streamId = 0;
        int32_t srcDeviceId = -1;
        int32_t dstDeviceId = -1;
        uint32_t correlationId = 0;
        uint32_t runtimeCorrelationId = 0;
        uint32_t channelId = 0;
        int32_t channelType = 0;
        uint8_t copyKind = 0;
        uint8_t type = 0;
        char name[512] = {};
    };

    static constexpr size_t kBufferSize = 8 * 1024 * 1024;
    static constexpr size_t kBufferAlignment = 8;
    static constexpr size_t kMaxRows = 4096;

    static inline Impl* instance_ = nullptr;
    std::string path_;
    int rank_ = -1;
    bool active_ = false;
    std::vector<Row> rows_;
    size_t dropped_records_ = 0;
    size_t overflow_records_ = 0;
    mutable std::mutex mutex_;

    static uint64_t CUPTIAPI monotonic_raw_timestamp() {
        struct timespec ts = {};
        if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts) != 0) return 0;
        return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    }

    static void check(CUptiResult result, const char* operation) {
        if (result == CUPTI_SUCCESS) return;
        const char* error = nullptr;
        cuptiGetResultString(result, &error);
        fprintf(stderr, "CUPTI error in %s: %s\n", operation,
                error != nullptr ? error : "unknown");
        exit(EXIT_FAILURE);
    }

    [[noreturn]] static void fail(const char* message) {
        fprintf(stderr, "CUPTI collector error: %s\n", message);
        exit(EXIT_FAILURE);
    }

    static void CUPTIAPI request_buffer(uint8_t** buffer, size_t* size,
                                        size_t* maxNumRecords) {
        void* allocation = nullptr;
        if (posix_memalign(&allocation, kBufferAlignment, kBufferSize) != 0) {
            fail("activity buffer allocation failed");
        }
        *buffer = static_cast<uint8_t*>(allocation);
        *size = kBufferSize;
        *maxNumRecords = 0;
    }

    void append(const Row& row) {
        if (rows_.size() == rows_.capacity()) {
            overflow_records_++;
            return;
        }
        rows_.push_back(row);
    }

    static void copy_name(char* dst, size_t capacity, const char* src) {
        if (capacity == 0) return;
        if (src == nullptr) src = "";
        strncpy(dst, src, capacity - 1);
        dst[capacity - 1] = '\0';
    }

    static void CUPTIAPI complete_buffer(CUcontext context, uint32_t streamId,
                                         uint8_t* buffer, size_t,
                                         size_t validSize) {
        Impl* collector = instance_;
        if (collector == nullptr) {
            free(buffer);
            return;
        }

        std::lock_guard<std::mutex> lock(collector->mutex_);
        CUpti_Activity* record = nullptr;
        CUptiResult result = CUPTI_SUCCESS;
        while ((result = cuptiActivityGetNextRecord(buffer, validSize, &record)) ==
               CUPTI_SUCCESS) {
            Row row = {};
            if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
                const auto* kernel =
                    reinterpret_cast<const CUpti_ActivityKernel9*>(record);
                row.type = RECORD_KERNEL;
                row.start = kernel->start;
                row.end = kernel->end;
                row.deviceId = kernel->deviceId;
                row.contextId = kernel->contextId;
                row.streamId = kernel->streamId;
                row.correlationId = kernel->correlationId;
                row.channelId = kernel->channelID;
                row.channelType = (int32_t)kernel->channelType;
                copy_name(row.name, sizeof(row.name), kernel->name);
                collector->append(row);
            } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
                const auto* copy =
                    reinterpret_cast<const CeCuptiActivityMemcpy*>(record);
                row.type = RECORD_MEMCPY;
                row.start = copy->start;
                row.end = copy->end;
                row.bytes = copy->bytes;
                row.deviceId = copy->deviceId;
                row.contextId = copy->contextId;
                row.streamId = copy->streamId;
                row.correlationId = copy->correlationId;
                row.runtimeCorrelationId = copy->runtimeCorrelationId;
                row.channelId = copy->channelID;
                row.channelType = (int32_t)copy->channelType;
                row.copyKind = copy->copyKind;
                collector->append(row);
            } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY2) {
                const auto* copy =
                    reinterpret_cast<const CUpti_ActivityMemcpyPtoP4*>(record);
                row.type = RECORD_MEMCPY_P2P;
                row.start = copy->start;
                row.end = copy->end;
                row.bytes = copy->bytes;
                row.deviceId = copy->deviceId;
                row.contextId = copy->contextId;
                row.streamId = copy->streamId;
                row.srcDeviceId = (int32_t)copy->srcDeviceId;
                row.dstDeviceId = (int32_t)copy->dstDeviceId;
                row.correlationId = copy->correlationId;
                row.channelId = copy->channelID;
                row.channelType = (int32_t)copy->channelType;
                row.copyKind = copy->copyKind;
                collector->append(row);
            }
        }
        if (result != CUPTI_ERROR_MAX_LIMIT_REACHED) {
            check(result, "cuptiActivityGetNextRecord");
        }

        size_t dropped = 0;
        CUptiResult droppedResult =
            cuptiActivityGetNumDroppedRecords(context, streamId, &dropped);
        if (droppedResult == CUPTI_SUCCESS) collector->dropped_records_ += dropped;
        free(buffer);
    }

    static void write_csv_string(FILE* output, const char* value) {
        fputc('"', output);
        for (const char* p = value != nullptr ? value : ""; *p != '\0'; p++) {
            if (*p == '"') fputc('"', output);
            fputc(*p, output);
        }
        fputc('"', output);
    }

    void write_csv() const {
        FILE* output = fopen(path_.c_str(), "w");
        if (output == nullptr) {
            perror(path_.c_str());
            exit(EXIT_FAILURE);
        }
        fprintf(output,
                "rank,activity_index,record_type,name,copy_kind,bytes,device_id,"
                "context_id,stream_id,src_device_id,dst_device_id,start_ns,end_ns,"
                "correlation_id,runtime_correlation_id,channel_id,channel_type\n");
        for (size_t i = 0; i < rows_.size(); i++) {
            const Row& row = rows_[i];
            const char* type = row.type == RECORD_KERNEL
                ? "kernel" : (row.type == RECORD_MEMCPY ? "memcpy" : "memcpy_p2p");
            fprintf(output, "%d,%zu,%s,", rank_, i, type);
            write_csv_string(output, row.name);
            fprintf(output,
                    ",%u,%llu,%u,%u,%u,%d,%d,%llu,%llu,%u,%u,%u,%d\n",
                    (unsigned)row.copyKind,
                    (unsigned long long)row.bytes,
                    row.deviceId,
                    row.contextId,
                    row.streamId,
                    row.srcDeviceId,
                    row.dstDeviceId,
                    (unsigned long long)row.start,
                    (unsigned long long)row.end,
                    row.correlationId,
                    row.runtimeCorrelationId,
                    row.channelId,
                    row.channelType);
        }
        if (fclose(output) != 0) {
            fprintf(stderr, "failed to close CUPTI trace %s\n", path_.c_str());
            exit(EXIT_FAILURE);
        }
    }
};

ActivityCollector::ActivityCollector() : impl_(std::make_unique<Impl>()) {}
ActivityCollector::~ActivityCollector() = default;
void ActivityCollector::start(const char* path, int rank) {
    impl_->kind = Kind::All;
    impl_->start(path, rank);
}
void ActivityCollector::start(const char* path, int rank, size_t maxRows) {
    impl_->kind = Kind::All;
    impl_->start(path, rank, maxRows);
}
void ActivityCollector::startInMemory(int rank, size_t maxRows, Kind kind) {
    impl_->kind = kind;
    impl_->startInMemory(rank, maxRows);
}
void ActivityCollector::finish() { impl_->finish(); }
std::vector<ActivityCollector::MemcpyActivity> ActivityCollector::memcpyActivities() const {
    return impl_->memcpyActivities();
}
std::vector<ActivityCollector::MemcpyActivity> ActivityCollector::flushMemcpyActivities() {
    return impl_->flushMemcpyActivities();
}
std::vector<ActivityCollector::KernelActivity> ActivityCollector::kernelActivities() const {
    return impl_->kernelActivities();
}
