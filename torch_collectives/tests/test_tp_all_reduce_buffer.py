import argparse
import os

import torch
import torch.distributed as dist

import torch_collectives


def expected_sum(source: torch.Tensor, group) -> torch.Tensor:
    expected = source.clone()
    dist.all_reduce(expected, group=group)
    return expected


def run_buffer(
    source: torch.Tensor,
    expected: torch.Tensor,
    group,
    phase: str,
    async_op: bool,
) -> None:
    buffer = torch_collectives.acquire_all_reduce_buffer(
        source.shape,
        source.dtype,
        source.device,
        group=group,
        phase=phase,
    )
    assert buffer is not None
    buffer.copy_(source)
    work = torch_collectives.all_reduce(
        buffer,
        group=group,
        async_op=async_op,
    )
    if work is not None:
        work.wait()
    torch.cuda.synchronize()
    assert torch.equal(buffer, expected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("ce", "mscclpp"), required=True)
    parser.add_argument("--elements", type=int, default=1 << 19)
    parser.add_argument("--queued-iterations", type=int, default=0)
    args = parser.parse_args()

    os.environ["DMA_COLLECTIVE_BACKEND"] = args.backend
    os.environ["DMA_COLLECTIVE_STRICT"] = "1"
    os.environ["DMA_COLLECTIVE_TP_WORKSPACE_ONLY"] = "1"

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl",
        device_id=torch.device("cuda", local_rank),
    )
    group = dist.group.WORLD
    rank = dist.get_rank(group)

    values = torch.arange(args.elements, device="cuda", dtype=torch.int32)
    source = ((values % 7) + rank).to(torch.bfloat16)
    expected = expected_sum(source, group)
    torch.cuda.synchronize()

    run_buffer(source, expected, group, "forward", async_op=False)
    run_buffer(source, expected, group, "forward", async_op=False)
    run_buffer(source, expected, group, "backward", async_op=True)
    run_buffer(source, expected, group, "backward", async_op=True)

    for index in range(args.queued_iterations):
        phase = "forward" if index % 3 == 0 else "backward"
        buffer = torch_collectives.acquire_all_reduce_buffer(
            source.shape,
            source.dtype,
            source.device,
            group=group,
            phase=phase,
        )
        assert buffer is not None
        buffer.copy_(source)
        work = torch_collectives.all_reduce(
            buffer,
            group=group,
            async_op=phase == "backward",
        )
        if work is not None:
            # This is deliberately a stream dependency, not a host wait.
            work.wait()
    torch.cuda.synchronize()
    if args.queued_iterations:
        assert torch.equal(buffer, expected)

    stats = torch_collectives.collective_stats()
    assert (
        stats[f"{args.backend}.all_reduce_calls"]
        == 4 + args.queued_iterations
    )
    assert stats[f"{args.backend}.fallbacks"] == 0
    assert stats[f"{args.backend}.communicator_creations"] == 1
    assert stats[f"{args.backend}.workspace_allocations"] == 3
    assert stats[f"{args.backend}.staging_input_copies"] == 0
    assert stats[f"{args.backend}.staging_output_copies"] == 0

    torch_collectives.clear_group_states(group)
    dist.barrier()
    if rank == 0:
        print(
            f"PASS: {args.backend} direct TP AllReduce buffer "
            f"on {dist.get_world_size(group)} ranks"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
