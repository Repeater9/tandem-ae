#include "modes.hpp"
#include "benchmark_utils.hpp"
#include "peer_copy.hpp"
#include "activity_collector.hpp"

#include <cuda_runtime.h>
#include <mpi.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <time.h>
#include <vector>

struct Config {
    int warmup = 3;
    int iters = 30;
    size_t min_size = 1UL << 10;
    size_t max_size = 512UL << 20;
    const char* output_path = nullptr;
    enum class QueueState { Idle, Busy };
    std::vector<QueueState> queue_states = {QueueState::Idle, QueueState::Busy};
};
using QueueState = Config::QueueState;
static const char* queue_state_name(QueueState queue_state) {
    switch (queue_state) {
    case QueueState::Idle: return "idle";
    case QueueState::Busy: return "busy";
    }
    return "unknown";
}

static void usage(const char* prog) {
    fprintf(stderr, "Usage: %s --output PATH [--min-size SIZE] [--max-size SIZE] "
            "[--warmup N] [--iters N]\n", prog);
}

static Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--output") && i + 1 < argc) {
            cfg.output_path = argv[++i];
        } else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) {
            cfg.warmup = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--iters") && i + 1 < argc) {
            cfg.iters = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--min-size") && i + 1 < argc) {
            cfg.min_size = parseSize(argv[++i]);
        } else if (!strcmp(argv[i], "--max-size") && i + 1 < argc) {
            cfg.max_size = parseSize(argv[++i]);
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            usage(argv[0]);
            MPI_Finalize();
            exit(EXIT_SUCCESS);
        } else {
            usage(argv[0]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    if (cfg.warmup < 0 || cfg.iters <= 0 || cfg.min_size == 0 ||
        cfg.max_size < cfg.min_size || !cfg.output_path) {
        usage(argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return cfg;
}

static std::vector<size_t> make_size_sweep(size_t min_size, size_t max_size) {
    std::vector<size_t> sizes;
    for (size_t n = min_size; n <= max_size; ) {
        sizes.push_back(n);
        if (n > max_size / 2) break;
        n *= 2;
    }
    return sizes;
}

static unsigned char pattern_for_rank(int rank) {
    return (unsigned char)(0xa0 + (rank % 31));
}

static bool verify_region(int rank, const void* recvbuf, size_t offset, size_t bytes,
                          unsigned char expected, const char* label) {
    std::vector<unsigned char> sample(std::min(bytes, (size_t)4096));
    CE_CUDA_CHECK(cudaMemcpy(sample.data(), (const char*)recvbuf + offset, sample.size(),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < sample.size(); i++) {
        if (sample[i] != expected) {
            fprintf(stderr,
                    "rank %d: %s verify failed at byte %zu got=0x%02x expected=0x%02x\n",
                    rank, label, i, sample[i], expected);
            return false;
        }
    }
    return true;
}

struct PhysicalResult {
    std::vector<uint64_t> target_api_end_ns;
};

static uint64_t monotonic_raw_ns() {
    struct timespec now = {};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &now) != 0) {
        perror("clock_gettime(CLOCK_MONOTONIC_RAW)");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec;
}

static PhysicalResult bench_physical(
    QueueState queue_state, void* remote_dst, const void* sendbuf,
    size_t target_bytes, size_t predecessor_bytes,
    cudaStream_t stream, int iters
) {
    PhysicalResult result;
    result.target_api_end_ns.reserve((size_t)iters);
    for (int i = 0; i < iters; i++) {
        CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
        if (queue_state == QueueState::Busy) {
            CE_CUDA_CHECK(cudaMemcpyAsync(remote_dst, sendbuf, predecessor_bytes,
                                          cudaMemcpyDeviceToDevice, stream));
        }
        CE_CUDA_CHECK(cudaMemcpyAsync(remote_dst, sendbuf, target_bytes,
                                      cudaMemcpyDeviceToDevice, stream));
        result.target_api_end_ns.push_back(monotonic_raw_ns());
        CE_CUDA_CHECK(cudaStreamSynchronize(stream));
        CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    }
    return result;
}

struct PhysicalMeasurement {
    size_t bytes = 0;
    QueueState queue_state = QueueState::Idle;
    PhysicalResult result;
    BenchResult gpu_activity;
};

static void attach_physical_activities(
    std::vector<PhysicalMeasurement>* measurements,
    const std::vector<ActivityCollector::MemcpyActivity>& activities,
    int rank, int activity_iters, size_t predecessor_bytes
) {
    size_t activity_index = 0;
    for (PhysicalMeasurement& measurement : *measurements) {
        std::vector<float> local_service_ms((size_t)activity_iters);
        if (measurement.result.target_api_end_ns.size() != (size_t)activity_iters) {
            fprintf(stderr, "rank %d: invalid physical CUPTI timestamp count\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        for (int i = 0; i < activity_iters; i++) {
            const ActivityCollector::MemcpyActivity* predecessor = nullptr;
            if (measurement.queue_state == QueueState::Busy) {
                if (activity_index >= activities.size()) {
                    fprintf(stderr, "rank %d: missing predecessor CUPTI activity\n", rank);
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
                predecessor = &activities[activity_index++];
                if (predecessor->bytes != predecessor_bytes ||
                    predecessor->endNs < predecessor->startNs) {
                    fprintf(stderr,
                            "rank %d: unexpected predecessor CUPTI activity: expected_bytes=%zu "
                            "actual_bytes=%llu\n",
                            rank,
                            predecessor_bytes,
                            (unsigned long long)predecessor->bytes);
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
            }
            if (activity_index >= activities.size()) {
                fprintf(stderr, "rank %d: missing target CUPTI activity\n", rank);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            const auto& target = activities[activity_index++];
            if (target.bytes != measurement.bytes || target.endNs < target.startNs) {
                fprintf(stderr,
                        "rank %d: unexpected target CUPTI activity: expected_bytes=%zu "
                        "actual_bytes=%llu\n",
                        rank,
                        measurement.bytes, (unsigned long long)target.bytes);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            local_service_ms[(size_t)i] =
                (float)((double)(target.endNs - target.startNs) / 1.0e6);
            const uint64_t api_end_ns =
                measurement.result.target_api_end_ns[(size_t)i];
            if (measurement.queue_state == QueueState::Busy) {
                if (target.startNs < predecessor->startNs) {
                    fprintf(stderr, "rank %d: busy CUPTI activities are out of order\n", rank);
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
                if (api_end_ns >= predecessor->endNs) {
                    fprintf(stderr,
                            "rank %d: busy target was submitted after predecessor activity ended\n",
                            rank);
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
            }
        }
        std::vector<float> rank_max_service((size_t)activity_iters);
        CE_MPI_CHECK(MPI_Reduce(
            local_service_ms.data(), rank_max_service.data(), activity_iters,
            MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD));
        if (rank == 0) {
            measurement.gpu_activity = computeStats(rank_max_service);
        }
    }
    if (activity_index != activities.size()) {
        fprintf(stderr, "unexpected extra CUPTI memcpy activities: expected=%zu actual=%zu\n",
                activity_index, activities.size());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

int runTransfer(int argc, char** argv) {


    int rank = 0;

    CE_MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));


    Config cfg = parse_args(argc, argv);

    int dev = rank;
    CE_CUDA_CHECK(cudaSetDevice(dev));
    CE_CUDA_CHECK(cudaFree(nullptr));

    std::vector<size_t> sizes = make_size_sweep(cfg.min_size, cfg.max_size);
    size_t max_size = sizes.back();

    void* sendbuf = nullptr;
    void* recvbuf = nullptr;
    const size_t recv_bytes = std::max(max_size, PredecessorBytes);
    CE_CUDA_CHECK(cudaMalloc(&sendbuf, recv_bytes));
    CE_CUDA_CHECK(cudaMalloc(&recvbuf, recv_bytes));
    CE_CUDA_CHECK(cudaMemset(sendbuf, pattern_for_rank(rank), recv_bytes));
    CE_CUDA_CHECK(cudaMemset(recvbuf, 0, recv_bytes));
    void* remote_recv = openPeerDestination(recvbuf, rank);

    cudaStream_t stream;
    CE_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    size_t verify_bytes = std::min(max_size, (size_t)4096);
    CE_CUDA_CHECK(cudaMemsetAsync(recvbuf, 0, recv_bytes, stream));
    CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    int peer = 1 - rank;
    CE_CUDA_CHECK(cudaMemcpyAsync(remote_recv, sendbuf, verify_bytes,
                                  cudaMemcpyDeviceToDevice, stream));
    CE_CUDA_CHECK(cudaStreamSynchronize(stream));
    CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    int local_ok = verify_region(
        rank, recvbuf, 0, verify_bytes, pattern_for_rank(peer),
        "physical");
    int all_ok = 0;
    CE_MPI_CHECK(MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN,
                           MPI_COMM_WORLD));
    if (!all_ok) MPI_Abort(MPI_COMM_WORLD, 1);

    FILE* csv = nullptr;
    if (rank == 0) {
        csv = fopen(cfg.output_path, "w");
        if (!csv) {
            perror(cfg.output_path);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fprintf(csv, "size_bytes,state,ce_duration_us\n");
    }

    if (cfg.warmup > 0) {
        for (size_t bytes : sizes) {
            for (QueueState queue_state : cfg.queue_states) {
                (void)bench_physical(
                    queue_state, remote_recv, sendbuf, bytes,
                    PredecessorBytes, stream, cfg.warmup);
            }
        }
    }

    ActivityCollector collector;
    const size_t expected = sizes.size() * static_cast<size_t>(cfg.iters) * 3;
    collector.startInMemory(rank, expected + 64);
    CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    std::vector<PhysicalMeasurement> measurements;
    measurements.reserve(sizes.size() * cfg.queue_states.size());
    for (size_t bytes : sizes) {
        for (QueueState queue_state : cfg.queue_states) {
            PhysicalResult result = bench_physical(
                queue_state, remote_recv, sendbuf, bytes,
                PredecessorBytes, stream, cfg.iters);
            measurements.push_back(
                {bytes, queue_state, std::move(result), {}});
        }
    }
    CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    collector.finish();
    attach_physical_activities(
        &measurements, collector.memcpyActivities(), rank, cfg.iters,
        PredecessorBytes);
    if (rank == 0) {
        for (const PhysicalMeasurement& measurement : measurements) {
            fprintf(csv, "%zu,%s,%.6f\n", measurement.bytes,
                    queue_state_name(measurement.queue_state),
                    measurement.gpu_activity.median_us);
        }
    }

    if (csv) {
        fclose(csv);
        printf("CSV: %s\n", cfg.output_path);
    }

    CE_CUDA_CHECK(cudaStreamDestroy(stream));
    CE_CUDA_CHECK(cudaIpcCloseMemHandle(remote_recv));
    CE_MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    CE_CUDA_CHECK(cudaFree(recvbuf));
    CE_CUDA_CHECK(cudaFree(sendbuf));


    return EXIT_SUCCESS;
}
