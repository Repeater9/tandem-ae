import os

import torch
import torch.distributed as dist

import torch_collectives


def assert_equal(actual: torch.Tensor, expected: torch.Tensor, operation: str) -> None:
    if torch.equal(actual, expected):
        return
    difference = (actual.to(torch.int64) - expected.to(torch.int64)).abs().max().item()
    raise AssertionError(f"{operation} mismatch: max_abs={difference}")


def run_dtype(dtype: torch.dtype) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    count = 1 << 20
    values = torch.arange(count * world_size, device="cuda", dtype=torch.int32)
    input_tensor = ((values % 8) + rank).to(dtype)
    first_buffer = input_tensor.clone()
    second_buffer = input_tensor.clone()

    with torch_collectives.create(backend="mscclpp") as comm:
        comm.register_buffer(first_buffer)
        comm.register_buffer(second_buffer)

        expected_ar = input_tensor.clone()
        dist.all_reduce(expected_ar)
        comm.all_reduce(first_buffer)
        comm.all_reduce(second_buffer)
        comm.synchronize()
        assert_equal(first_buffer, expected_ar, "allreduce1 first workspace")
        assert_equal(second_buffer, expected_ar, "allreduce1 second workspace")


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    run_dtype(torch.int32)
    run_dtype(torch.float16)
    run_dtype(torch.bfloat16)
    run_dtype(torch.float32)

    dist.barrier()
    if rank == 0:
        print(
            f"PASS: MSCCL++ PyTorch extension int32/float16/bfloat16/float32 "
            f"on {world_size} ranks"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
