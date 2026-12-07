#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <cublas_v2.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <algorithm>
#include <vector>
#include <numeric>

enum CeLogLevel {
    CE_LOG_OFF = -1,
    CE_LOG_ERROR = 0,
    CE_LOG_WARN = 1,
    CE_LOG_INFO = 2,
    CE_LOG_DEBUG = 3,
};

static inline int ce_log_level() {
    static int level = -2;
    if (level != -2) return level;

    const char* env = getenv("CE_LOG_LEVEL");
    if (env == nullptr || env[0] == '\0') {
        level = CE_LOG_INFO;
    } else if (!strcasecmp(env, "off") || !strcasecmp(env, "none") || !strcasecmp(env, "quiet")) {
        level = CE_LOG_OFF;
    } else if (!strcasecmp(env, "error")) {
        level = CE_LOG_ERROR;
    } else if (!strcasecmp(env, "warn") || !strcasecmp(env, "warning")) {
        level = CE_LOG_WARN;
    } else if (!strcasecmp(env, "info")) {
        level = CE_LOG_INFO;
    } else if (!strcasecmp(env, "debug")) {
        level = CE_LOG_DEBUG;
    } else {
        level = atoi(env);
    }
    return level;
}

#define CE_LOG_AT(level, fmt, ...) do {                            \
    if (ce_log_level() >= (level)) {                               \
        fprintf(stderr, "[CE] " fmt, ##__VA_ARGS__);               \
    }                                                              \
} while (0)

#define CE_LOG(fmt, ...) do {                                      \
    CE_LOG_AT(CE_LOG_INFO, fmt, ##__VA_ARGS__);                    \
} while (0)

#define CE_DEBUG_LOG(fmt, ...) do {                                \
    CE_LOG_AT(CE_LOG_DEBUG, fmt, ##__VA_ARGS__);                   \
} while (0)

#define CE_RANK_LOG(rank, fmt, ...) do {                           \
    if (ce_log_level() >= CE_LOG_INFO) {                           \
        fprintf(stderr, "[CE][rank %d] " fmt, (rank), ##__VA_ARGS__); \
    }                                                              \
} while (0)

#define CE_RANK0_LOG(rank, fmt, ...) do {                          \
    if ((rank) == 0 && ce_log_level() >= CE_LOG_INFO) {            \
        fprintf(stderr, "[CE][rank 0] " fmt, ##__VA_ARGS__);        \
    }                                                              \
} while (0)

#define CE_DEBUG(rank, fmt, ...) do {                              \
    if (ce_log_level() >= CE_LOG_DEBUG) {                          \
        fprintf(stderr, "[CE][rank %d][debug] " fmt,               \
                (rank), ##__VA_ARGS__);                            \
    }                                                              \
} while (0)

#define CE_WARN(rank, fmt, ...) do {                               \
    if (ce_log_level() >= CE_LOG_WARN) {                           \
        fprintf(stderr, "[CE][rank %d][warn] " fmt,                \
                (rank), ##__VA_ARGS__);                            \
    }                                                              \
} while (0)

#define CE_ERROR(rank, fmt, ...) do {                              \
    if (ce_log_level() >= CE_LOG_ERROR) {                          \
        fprintf(stderr, "[CE][rank %d][error] %s:%d: " fmt,        \
                (rank), __FILE__, __LINE__, ##__VA_ARGS__);        \
    }                                                              \
} while (0)

#define CUDACHECK(cmd) do {                                       \
    cudaError_t err = (cmd);                                       \
    if (err != cudaSuccess) {                                      \
        fprintf(stderr, "CUDA error %s:%d: %s\n",                 \
                __FILE__, __LINE__, cudaGetErrorString(err));      \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while (0)

#define CUCHECK(cmd) do {                                                \
    CUresult err = (cmd);                                                \
    if (err != CUDA_SUCCESS) {                                           \
        const char* name = nullptr;                                      \
        const char* msg = nullptr;                                       \
        (void)cuGetErrorName(err, &name);                                \
        (void)cuGetErrorString(err, &msg);                               \
        fprintf(stderr, "CUDA driver error %s:%d: %s (%s)\n",           \
                __FILE__, __LINE__,                                      \
                name ? name : "unknown", msg ? msg : "unknown");        \
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
} while (0)

#define CUBLAS_CHECK(cmd) do {                                    \
    cublasStatus_t stat = (cmd);                                  \
    if (stat != CUBLAS_STATUS_SUCCESS) {                          \
        fprintf(stderr, "cuBLAS error %s:%d: status %d\n",        \
                __FILE__, __LINE__, (int)stat);                   \
        exit(EXIT_FAILURE);                                       \
    }                                                             \
} while (0)

#define NCCL_CHECK(cmd) do {                                       \
    ncclResult_t res = (cmd);                                      \
    if (res != ncclSuccess) {                                      \
        fprintf(stderr, "NCCL error %s:%d: %s\n",                 \
                __FILE__, __LINE__, ncclGetErrorString(res));      \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while (0)

#include "benchmark_utils.hpp"
