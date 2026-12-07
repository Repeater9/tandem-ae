import os

import torch
import torch.distributed as dist

import torch_collectives


def run_dtype(dtype: torch.dtype, message_bytes: int, iterations: int) -> None:
    element_size = torch.empty((), dtype=dtype).element_size()
    assert message_bytes % element_size == 0
    elements = message_bytes // element_size
    rank = dist.get_rank()
    values = torch.arange(elements, device="cuda", dtype=torch.int32)
    source = ((values % 7) + rank).to(dtype)
    expected = source.clone()
    dist.all_reduce(expected)

    buffers = [source.clone(), source.clone()]
    pending = [None, None]
    for iteration in range(iterations):
        slot = iteration % len(buffers)
        tensor = buffers[slot]
        if pending[slot] is not None:
            pending[slot].wait()
            assert torch.equal(tensor, expected)
            pending[slot] = None
        tensor.copy_(source)
        work = torch_collectives.all_reduce(
            tensor, async_op=iteration % 2 == 1
        )
        if work is not None:
            pending[slot] = work
        else:
            assert torch.equal(tensor, expected)
    for work, tensor in zip(pending, buffers):
        if work is not None:
            work.wait()
            assert torch.equal(tensor, expected)


def main() -> None:
    os.environ["DMA_COLLECTIVE_BACKEND"] = "ce"
    os.environ["DMA_COLLECTIVE_STRICT"] = "1"
    os.environ.pop("DMA_COLLECTIVE_TP_WORKSPACE_ONLY", None)
    torch_collectives.collective_stats(reset=True)

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", local_rank)
    )
    run_dtype(torch.bfloat16, 1 << 20, 10)
    run_dtype(torch.float32, 1 << 20, 10)
    torch.cuda.synchronize()

    stats = torch_collectives.collective_stats()
    assert stats["ce.all_reduce_calls"] == 20
    assert stats["ce.communicator_creations"] == 1
    assert stats["ce.staging_input_copies"] == 0
    assert stats["ce.staging_output_copies"] == 0
    assert stats["ce.cross_datatype_plan_selections"] == 1

    torch_collectives.clear_group_states(dist.group.WORLD)
    dist.barrier()
    if dist.get_rank() == 0:
        print("PASS: direct BF16/FP32 in-place CE AllReduce")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
