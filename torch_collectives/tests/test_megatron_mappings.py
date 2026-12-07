import argparse
import os

import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.tensor_parallel.mappings import (
    _reduce,
    _reduce_scatter_along_first_dim,
)


def run_dtype(group, dtype: torch.dtype) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    count = 1 << 20
    values = torch.arange(count * world_size, device="cuda", dtype=torch.int32)
    source = ((values % 8) + rank).to(dtype)

    expected_ar = source.clone()
    dist.all_reduce(expected_ar, group=group)
    torch.cuda.synchronize()
    actual_ar = source.clone()
    _reduce(actual_ar, group)
    assert torch.equal(actual_ar, expected_ar)

    expected_rs = torch.empty(count, device="cuda", dtype=dtype)
    dist.reduce_scatter_tensor(expected_rs, source.clone(), group=group)
    torch.cuda.synchronize()
    actual_rs = _reduce_scatter_along_first_dim(source.clone(), group)
    assert torch.equal(actual_rs, expected_rs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("ce",), required=True)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    args = parser.parse_args()
    os.environ["DMA_COLLECTIVE_BACKEND"] = args.backend
    os.environ["DMA_COLLECTIVE_STRICT"] = "1"

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=world_size)
    group = parallel_state.get_tensor_model_parallel_group()

    run_dtype(group, getattr(torch, args.dtype))

    dist.barrier()
    if rank == 0:
        print(
            f"PASS: Megatron tensor-parallel mappings with "
            f"{args.backend}/{args.dtype}"
        )
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
