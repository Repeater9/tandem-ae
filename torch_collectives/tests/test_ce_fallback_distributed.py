import os

import torch
import torch.distributed as dist

import torch_collectives


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    os.environ["DMA_COLLECTIVE_BACKEND"] = "ce"
    os.environ["DMA_COLLECTIVE_STRICT"] = "0"
    os.environ.pop("DMA_CE_PLAN_CATALOG", None)
    torch_collectives.collective_stats(reset=True)

    tensor = torch.full(
        (512,),
        dist.get_rank() + 1,
        dtype=torch.float32,
        device="cuda",
    )
    torch_collectives.all_reduce(tensor)
    torch.cuda.synchronize()
    expected = dist.get_world_size() * (dist.get_world_size() + 1) // 2
    assert torch.all(tensor == expected)
    stats = torch_collectives.collective_stats()
    assert stats["ce.all_reduce_calls"] == 1
    assert stats["ce.fallbacks"] == 1

    os.environ["DMA_COLLECTIVE_TP_WORKSPACE_ONLY"] = "1"
    direct_buffer = torch_collectives.acquire_all_reduce_buffer(
        tensor.shape,
        tensor.dtype,
        tensor.device,
        group=dist.group.WORLD,
        phase="forward",
    )
    assert direct_buffer is None

    direct_miss = torch.full(
        tensor.shape,
        dist.get_rank() + 1,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    torch_collectives.all_reduce(direct_miss)
    torch.cuda.synchronize()
    assert torch.all(direct_miss == expected)
    stats = torch_collectives.collective_stats()
    assert stats["ce.fallbacks"] == 2

    if dist.get_rank() == 0:
        print("PASS: generic and direct CE catalog misses fall back to ProcessGroup")
    torch_collectives.clear_group_states(dist.group.WORLD)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
