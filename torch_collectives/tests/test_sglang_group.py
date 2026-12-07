import argparse
import os

import torch
import torch.distributed as dist

import torch_collectives
from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
    set_custom_all_reduce,
)


def run_dtype(group, dtype: torch.dtype, backend: str) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    count = 1 << 20
    values = torch.arange(count * world_size, device="cuda", dtype=torch.int32)
    source = ((values % 8) + rank).to(dtype)

    expected_ar = source.clone()
    print(f"rank={rank} starting NCCL all-reduce reference", flush=True)
    dist.all_reduce(expected_ar, group=group.device_group)
    torch.cuda.synchronize()
    print(f"rank={rank} completed NCCL all-reduce reference", flush=True)
    actual_ar = source.clone()
    print(f"rank={rank} launching {backend} all-reduce", flush=True)
    group.all_reduce(actual_ar)
    assert torch.equal(actual_ar, expected_ar)
    print(f"rank={rank} completed {backend} all-reduce", flush=True)

    expected_rs = torch.empty(count, device="cuda", dtype=dtype)
    print(f"rank={rank} starting NCCL reduce-scatter reference", flush=True)
    dist.reduce_scatter_tensor(expected_rs, source.clone(), group=group.device_group)
    torch.cuda.synchronize()
    print(f"rank={rank} completed NCCL reduce-scatter reference", flush=True)
    actual_rs = torch.empty_like(expected_rs)
    actual_rs_input = source.clone()
    print(f"rank={rank} launching {backend} reduce-scatter", flush=True)
    group.reduce_scatter_tensor(actual_rs, actual_rs_input)
    assert torch.equal(actual_rs, expected_rs)
    print(f"rank={rank} completed {backend} reduce-scatter", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("ce",), required=True)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    args = parser.parse_args()
    os.environ["DMA_COLLECTIVE_BACKEND"] = args.backend
    os.environ["DMA_COLLECTIVE_STRICT"] = "1"

    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    init_distributed_environment(local_rank=local_rank)
    set_custom_all_reduce(False)
    initialize_model_parallel(tensor_model_parallel_size=world_size)
    group = get_tp_group()
    rank = dist.get_rank()

    run_dtype(group, getattr(torch, args.dtype), args.backend)

    dist.barrier()
    if rank == 0:
        print(f"PASS: SGLang GroupCoordinator with {args.backend}/{args.dtype}")
    destroy_model_parallel()
    destroy_distributed_environment()


if __name__ == "__main__":
    main()
