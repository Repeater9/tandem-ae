#pragma once

#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>

struct MscclppRuntime;

size_t mscclppUniqueIdBytes();
int mscclppCreateUniqueId(void* output, size_t bytes, char* error, size_t errorBytes);
MscclppRuntime* mscclppRuntimeCreate(
    int rank,
    int worldSize,
    int device,
    const void* uniqueId,
    size_t uniqueIdBytes,
    char* error,
    size_t errorBytes);
int mscclppRuntimeRegisterBuffer(
    MscclppRuntime* runtime,
    void* buffer,
    size_t count,
    int dtype,
    char* error,
    size_t errorBytes);
int mscclppRuntimeAllreduce1(
    MscclppRuntime* runtime,
    void* buffer,
    size_t count,
    cudaStream_t stream,
    char* error,
    size_t errorBytes);
int mscclppRuntimeReduceScatter(
    MscclppRuntime* runtime,
    void* buffer,
    size_t count,
    cudaStream_t stream,
    char* error,
    size_t errorBytes);
int mscclppRuntimeDestroy(
    MscclppRuntime* runtime,
    bool collectiveBarrier,
    char* error,
    size_t errorBytes);
