import argparse
import os

import torch
import torch.distributed as dist

import torch_collectives


def run_dtype(
    backend: str,
    dtype: torch.dtype,
    group,
    async_op: bool,
    all_reduce_first: bool,
    iterations: int,
    count: int,
) -> None:
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    values = torch.arange(count * world_size, device="cuda", dtype=torch.int32)
    source = ((values % 8) + rank).to(dtype)
    reduced = (
        (values % 8) * world_size + world_size * (world_size - 1) // 2
    ).to(dtype)
    reduce_scatter_calls = 0
    all_reduce_calls = 0

    def run_reduce_scatter() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal reduce_scatter_calls
        expected = reduced[rank * count : (rank + 1) * count].clone()
        actual = torch.empty_like(expected)
        input_tensor = source.clone()
        if reduce_scatter_calls % 2:
            input_tensor = input_tensor.view(world_size, -1)
        reduce_scatter_calls += 1
        work = torch_collectives.reduce_scatter_tensor(
            actual, input_tensor, group=group, async_op=async_op
        )
        if work is not None:
            work.wait()
        return actual, expected

    def run_all_reduce() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal all_reduce_calls
        actual = source.clone()
        expected = reduced.clone()
        if all_reduce_calls % 2:
            actual = actual.view(world_size, -1)
            expected = expected.view(world_size, -1)
        all_reduce_calls += 1
        work = torch_collectives.all_reduce(actual, group=group, async_op=async_op)
        if work is not None:
            work.wait()
        return actual, expected

    operations = (
        (run_all_reduce, run_reduce_scatter)
        if all_reduce_first
        else (run_reduce_scatter, run_all_reduce)
    )
    results = []
    for operation in operations:
        for _ in range(iterations):
            results.append((operation.__name__, *operation()))

    # Match the reference benchmark: queue the full batch, then establish one
    # explicit completion boundary before host-side correctness checks.
    torch.cuda.synchronize()

    for operation_name, actual, expected in results:
        assert torch.equal(actual, expected), (
            f"{backend} {operation_name} failed for {dtype}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("ce",), required=True)
    parser.add_argument("--subgroup", action="store_true")
    parser.add_argument("--async-op", action="store_true")
    parser.add_argument("--all-reduce-first", action="store_true")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--count", type=int, default=1 << 20)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")
    if args.count < 1:
        parser.error("--count must be at least 1")
    os.environ["DMA_COLLECTIVE_BACKEND"] = args.backend
    os.environ["DMA_COLLECTIVE_STRICT"] = "1"
    torch_collectives.collective_stats(reset=True)

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", local_rank)
    )
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    group = dist.new_group(list(range(world_size))) if args.subgroup else dist.group.WORLD
    run_dtype(
        args.backend,
        torch.float16,
        group,
        args.async_op,
        args.all_reduce_first,
        args.iterations,
        args.count,
    )
    run_dtype(
        args.backend,
        torch.bfloat16,
        group,
        args.async_op,
        args.all_reduce_first,
        args.iterations,
        args.count,
    )
    run_dtype(
        args.backend,
        torch.float32,
        group,
        args.async_op,
        args.all_reduce_first,
        args.iterations,
        args.count,
    )
    run_dtype(
        args.backend,
        torch.int32,
        group,
        args.async_op,
        args.all_reduce_first,
        args.iterations,
        args.count,
    )

    stats = torch_collectives.collective_stats()
    dtype_count = 4
    expected_calls = dtype_count * args.iterations
    assert stats[f"{args.backend}.all_reduce_calls"] == expected_calls
    assert stats[f"{args.backend}.reduce_scatter_calls"] == expected_calls
    assert stats[f"{args.backend}.fallbacks"] == 0
    assert stats["ce.communicator_creations"] == 1
    # In-place AllReduce binds the user tensor directly. The remaining
    # staging copies belong only to the out-of-place ReduceScatter path.
    assert stats["ce.staging_input_copies"] == expected_calls
    assert stats["ce.staging_output_copies"] == expected_calls

    torch_collectives.clear_group_states(group)
    stats = torch_collectives.collective_stats()
    assert stats[f"{args.backend}.group_state_cleanups"] == 1

    dist.barrier()
    if rank == 0:
        print(f"PASS: {args.backend} framework dispatch on {world_size} ranks")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
