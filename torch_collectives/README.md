# DMA PyTorch collectives

This directory contains the separate PyTorch integration experiment. For the
HPCA artifact, follow the [reviewer guide](../README.md).

This package dispatches exact-size `ce::Executor` plans from a Torch
`ProcessGroup`. MPI is not used by the Torch path: ProcessGroup callbacks
provide descriptor all-gather and barriers during executor preparation.

The CE path supports SUM on contiguous CUDA tensors with `torch.float16`,
`torch.bfloat16`, `torch.float32`, and `torch.int32`. In-place AllReduce
operates directly on the caller's allocation. Tensor-parallel linear
integration additionally uses persistent buffers directly as GEMM output and
in-place AllReduce input/output, with no staging copies.

The MSCCL++ backend is intentionally narrower: it supports only workspace-backed
in-place `allreduce1`. Non-workspace AllReduce and every ReduceScatter remain on
the original ProcessGroup backend.

## Build

```bash
cd /root/Projects/dma-experiments
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build --target ce_runtime -j "$(nproc)"

cd torch_collectives
MAX_JOBS=4 CE_BUILD=../build TORCH_CUDA_ARCH_LIST=8.0 \
  python -m pip install --no-build-isolation -e .
```

`MSCCLPP_HOME` defaults to `/root/Projects/mscclpp` because the extension also
retains the independent MSCCL++ backend.

## Runtime selection

Set:

```bash
export DMA_COLLECTIVE_BACKEND=ce
export DMA_CE_PLAN_CATALOG=/absolute/path/to/catalog.json
export DMA_CE_SM_ALLOCATION=8
export CUDA_DEVICE_MAX_CONNECTIONS=8
```

The v2 catalog selects by collective, world size, actual input bytes, buffer
aliasing, and the explicitly requested SM allocation. It prefers a frontier
profiled for the runtime datatype and otherwise reuses the BF16 frontier.
In-place AllReduce binds the user tensor directly without staging. Missing
keys use the original ProcessGroup collective. Set `DMA_COLLECTIVE_STRICT=1`
to raise instead.

By default, non-overlapped collectives use the catalog's measured
standalone-latency winner. Set `DMA_CE_FORCE_SM_ALLOCATION=1` to force every CE
collective, including non-overlapped calls, to use
`DMA_CE_SM_ALLOCATION`.

The catalog carries one executor-wide FIFO/scratch resource envelope. Those
resources are allocated once when the communicator is created and do not
change between plans or executions.

CE and MSCCL++ share the same tensor workspace pool. The pool is keyed by
phase, producer stream, device, shape, and datatype—not by tuning class. It
uses one forward slot and two rotating backward slots. CE keeps FIFO and
Scratch in its communicator. MSCCL++ uses one process-group engine with one
proxy, communication stream, event pool, and same-size shared scratch
allocation; all registered workspace buffers execute serially on that stream.

## Online overlap tuning

Megatron can tune the SM allocation of its three repeated communication/
computation overlap classes inside one training process:

```text
attention_qkv_dgrad
mlp_fc1_dgrad
output_layer_dgrad
```

Enable the coordinate-descent tuner with:

```bash
export DMA_CE_ONLINE_TUNING=1
export DMA_CE_TUNING_OUTPUT=$PWD/results/ce_online_tuning.json
export DMA_CE_TUNING_SM_ALLOCATIONS=8,10,12,14,16,18,20,22,24
export DMA_CE_TUNING_INITIAL_WARMUPS=3
export DMA_CE_TUNING_CANDIDATE_WARMUPS=1
export DMA_CE_TUNING_ITERATIONS=3
export DMA_CE_TUNING_PASSES=1
```

Each candidate is selected synchronously on every rank at an iteration
boundary. Candidate plans are prepared and cached against the persistent
tensor workspaces, so changing SM allocations does not recreate the process,
communicator, connection state, FIFO, or Scratch. The JSON output records
message sizes and selected plans per iteration, candidate latency samples,
the final policy, and two timing scopes. `tuning_*` covers initial warmups plus
candidate search, while `search_*` covers candidate search alone. The
`*_iteration_latency_ms` fields sum synchronized max-rank iteration latency;
the `*_wall_time_ms` fields also include host time between iterations. Once
tuning completes, its winning policy remains active without per-iteration
tuning synchronization or trace writes.

Non-overlapped collectives use the lowest measured standalone latency across
the catalog's SM allocations. Older catalogs without
`measured_latency_us` retain `DMA_CE_SM_ALLOCATION` as their fallback.

## NP2 correctness

```bash
DMA_CE_PLAN_CATALOG=/absolute/path/to/catalog.json \
DMA_CE_SM_ALLOCATION=8 \
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0,1 \
  torchrun --standalone --nproc-per-node=2 \
  tests/test_dispatch_distributed.py \
  --backend ce --iterations 3 --async-op
```

This test covers ReduceScatter and AllReduce for FP16, BF16, FP32, and INT32,
including repeated asynchronous submissions and runtime selection of distinct
message-size plans.

## Direct TP buffer validation

CE:

```bash
CUDA_DEVICE_MAX_CONNECTIONS=8 \
DMA_CE_PLAN_CATALOG=/absolute/path/to/catalog.json \
DMA_CE_SM_ALLOCATION=8 \
PYTHONPATH=$PWD LD_LIBRARY_PATH=/root/Projects/mscclpp/build/lib \
  torchrun --standalone --nproc-per-node=4 \
  tests/test_tp_all_reduce_buffer.py \
  --backend ce --elements 524288 --queued-iterations 100
```

MSCCL++:

```bash
CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_MAX_CONNECTIONS=8 \
PYTHONPATH=$PWD LD_LIBRARY_PATH=/root/Projects/mscclpp/build/lib \
  torchrun --standalone --nproc-per-node=4 \
  tests/test_tp_all_reduce_buffer.py \
  --backend mscclpp --elements 524288 --queued-iterations 100
```

The default 524288 BF16 elements are exactly 1 MiB. Set
`DMA_COLLECTIVE_TP_WORKSPACE_ONLY=1` in Megatron to route only tensors
allocated through `acquire_all_reduce_buffer`; all other collectives remain on
their original ProcessGroup. Framework MSCCL++ runs must also set
`DMA_COLLECTIVE_SWITCH_AFTER_WARMUP=1`: the first iteration uses NCCL, the
second synchronously primes the registered MSCCL++ workspaces, and later
iterations run asynchronously.
