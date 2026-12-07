#pragma once

// Green Context SM Partitioning
// All green context driver API functions are loaded dynamically via
// cuGetProcAddress, since the link-time libcuda stub (CUDA 12.1) doesn't
// export them. The runtime driver (580.x) does.
// Include path must point to CUDA 12.4+ headers for type definitions.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// CU_GREEN_CTX_DEFAULT_STREAM is defined in CUDA 12.4+ headers.
// Provide a fallback so the code compiles against older toolkits.
// The value is still resolved at runtime via cuGetProcAddress.
#ifndef CU_GREEN_CTX_DEFAULT_STREAM
#  define CU_GREEN_CTX_DEFAULT_STREAM 0x1
#endif

#define CU_CHECK(cmd) do {                                              \
    CUresult res = (cmd);                                               \
    if (res != CUDA_SUCCESS) {                                          \
        const char* err = nullptr;                                      \
        cuGetErrorString(res, &err);                                    \
        fprintf(stderr, "CUDA driver error %s:%d: %s\n",               \
                __FILE__, __LINE__, err ? err : "unknown");             \
        exit(EXIT_FAILURE);                                             \
    }                                                                   \
} while (0)

// Function pointer types
using PFN_cuDeviceGetDevResource      = CUresult(CUDAAPI*)(CUdevice, CUdevResource*, CUdevResourceType);
using PFN_cuDevSmResourceSplitByCount = CUresult(CUDAAPI*)(CUdevResource*, unsigned int*, const CUdevResource*, CUdevResource*, unsigned int, unsigned int);
using PFN_cuDevResourceGenerateDesc   = CUresult(CUDAAPI*)(CUdevResourceDesc*, CUdevResource*, unsigned int);
using PFN_cuGreenCtxCreate            = CUresult(CUDAAPI*)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int);
using PFN_cuGreenCtxDestroy           = CUresult(CUDAAPI*)(CUgreenCtx);
using PFN_cuGreenCtxGetDevResource    = CUresult(CUDAAPI*)(CUgreenCtx, CUdevResource*, CUdevResourceType);
using PFN_cuCtxFromGreenCtx           = CUresult(CUDAAPI*)(CUcontext*, CUgreenCtx);
using PFN_cuGreenCtxStreamCreate      = CUresult(CUDAAPI*)(CUstream*, CUgreenCtx, unsigned int, int);

struct GreenCtxAPI {
    PFN_cuDeviceGetDevResource      DeviceGetDevResource;
    PFN_cuDevSmResourceSplitByCount DevSmResourceSplitByCount;
    PFN_cuDevResourceGenerateDesc   DevResourceGenerateDesc;
    PFN_cuGreenCtxCreate            GreenCtxCreate;
    PFN_cuGreenCtxDestroy           GreenCtxDestroy;
    PFN_cuGreenCtxGetDevResource    GreenCtxGetDevResource;
    PFN_cuCtxFromGreenCtx           CtxFromGreenCtx;
    PFN_cuGreenCtxStreamCreate      GreenCtxStreamCreate;  // may be null (CUDA < 12.5)
};

static GreenCtxAPI load_green_ctx_api() {
    int version;
    CU_CHECK(cuDriverGetVersion(&version));

    GreenCtxAPI api = {};

    auto load = [&](const char* name, void** pfn) {
        CUresult res = cuGetProcAddress(name, pfn, version, 0, nullptr);
        if (res != CUDA_SUCCESS || *pfn == nullptr) {
            fprintf(stderr, "[GreenCtx] FATAL: cuGetProcAddress(%s) failed. "
                    "Driver version %d may not support green contexts (need >= 12040).\n",
                    name, version);
            exit(EXIT_FAILURE);
        }
    };

    load("cuDeviceGetDevResource",      (void**)&api.DeviceGetDevResource);
    load("cuDevSmResourceSplitByCount", (void**)&api.DevSmResourceSplitByCount);
    load("cuDevResourceGenerateDesc",   (void**)&api.DevResourceGenerateDesc);
    load("cuGreenCtxCreate",            (void**)&api.GreenCtxCreate);
    load("cuGreenCtxDestroy",           (void**)&api.GreenCtxDestroy);
    load("cuGreenCtxGetDevResource",    (void**)&api.GreenCtxGetDevResource);
    load("cuCtxFromGreenCtx",           (void**)&api.CtxFromGreenCtx);

    // Optional: cuGreenCtxStreamCreate (CUDA 12.5+)
    cuGetProcAddress("cuGreenCtxStreamCreate", (void**)&api.GreenCtxStreamCreate,
                     version, 0, nullptr);

    return api;
}

struct GreenCtxStreams {
    cudaStream_t compute;
    cudaStream_t comm;
    int compute_sms;
    int comm_sms;
};

// Create two CUDA streams backed by green contexts with disjoint SM partitions.
//   comm_sms:  number of SMs dedicated to the comm stream
//   device:    CUDA device ordinal
// The remaining SMs go to the compute stream.
static GreenCtxStreams create_green_ctx_streams(int comm_sms, int device) {
    GreenCtxAPI api = load_green_ctx_api();

    CUdevResource input;
    CU_CHECK(api.DeviceGetDevResource((CUdevice)device, &input, CU_DEV_RESOURCE_TYPE_SM));

    int total_sms = input.sm.smCount;
    int compute_sms = total_sms - comm_sms;
    fprintf(stderr, "[GreenCtx] device %d: total SMs=%d, compute=%d, comm=%d\n",
            device, total_sms, compute_sms, comm_sms);

    if (compute_sms <= 0 || comm_sms <= 0) {
        fprintf(stderr, "[GreenCtx] invalid SM split\n");
        exit(EXIT_FAILURE);
    }

    // Step 1: Carve out (compute_sms + comm_sms) SMs from device
    CUgreenCtx gctx_parent;
    CUdevResourceDesc desc_parent;
    CUdevResource res_parent, res_remaining;
    unsigned nbGroups = 1;

    CU_CHECK(api.DevSmResourceSplitByCount(&res_parent, &nbGroups, &input,
                                            &res_remaining, 0,
                                            (unsigned)(compute_sms + comm_sms)));
    CU_CHECK(api.DevResourceGenerateDesc(&desc_parent, &res_parent, 1));
    CU_CHECK(api.GreenCtxCreate(&gctx_parent, desc_parent, (CUdevice)device,
                                 CU_GREEN_CTX_DEFAULT_STREAM));

    // Step 2: Split parent into compute and comm partitions
    CUdevResource input2;
    CU_CHECK(api.GreenCtxGetDevResource(gctx_parent, &input2, CU_DEV_RESOURCE_TYPE_SM));

    CUdevResource res_compute, res_comm;
    nbGroups = 1;
    CU_CHECK(api.DevSmResourceSplitByCount(&res_compute, &nbGroups, &input2,
                                            &res_comm, 0, (unsigned)compute_sms));

    // Step 3: Create green contexts for each partition
    CUgreenCtx gctx_compute, gctx_comm;
    CUdevResourceDesc desc_compute, desc_comm;

    CU_CHECK(api.DevResourceGenerateDesc(&desc_compute, &res_compute, 1));
    CU_CHECK(api.GreenCtxCreate(&gctx_compute, desc_compute, (CUdevice)device,
                                 CU_GREEN_CTX_DEFAULT_STREAM));

    CU_CHECK(api.DevResourceGenerateDesc(&desc_comm, &res_comm, 1));
    CU_CHECK(api.GreenCtxCreate(&gctx_comm, desc_comm, (CUdevice)device,
                                 CU_GREEN_CTX_DEFAULT_STREAM));

    int actual_compute_sms = res_compute.sm.smCount;
    int actual_comm_sms = res_comm.sm.smCount;
    fprintf(stderr, "[GreenCtx] actual partition: compute=%d, comm=%d\n",
            actual_compute_sms, actual_comm_sms);

    // Step 4: Create streams from green contexts
    CUstream cu_compute, cu_comm;

    if (api.GreenCtxStreamCreate) {
        fprintf(stderr, "[GreenCtx] using cuGreenCtxStreamCreate (direct)\n");
        CU_CHECK(api.GreenCtxStreamCreate(&cu_compute, gctx_compute, CU_STREAM_NON_BLOCKING, 0));
        CU_CHECK(api.GreenCtxStreamCreate(&cu_comm, gctx_comm, CU_STREAM_NON_BLOCKING, 0));
    } else {
        // Fallback for CUDA < 12.5
        CUcontext ctx;
        CU_CHECK(api.CtxFromGreenCtx(&ctx, gctx_compute));
        CU_CHECK(cuCtxPushCurrent(ctx));
        CU_CHECK(cuStreamCreate(&cu_compute, CU_STREAM_NON_BLOCKING));
        CU_CHECK(cuCtxPopCurrent(nullptr));

        CU_CHECK(api.CtxFromGreenCtx(&ctx, gctx_comm));
        CU_CHECK(cuCtxPushCurrent(ctx));
        CU_CHECK(cuStreamCreate(&cu_comm, CU_STREAM_NON_BLOCKING));
        CU_CHECK(cuCtxPopCurrent(nullptr));
    }

    // Destroy parent green context (children survive)
    CU_CHECK(api.GreenCtxDestroy(gctx_parent));

    GreenCtxStreams result;
    result.compute = (cudaStream_t)cu_compute;
    result.comm = (cudaStream_t)cu_comm;
    result.compute_sms = actual_compute_sms;
    result.comm_sms = actual_comm_sms;
    return result;
}
