from __future__ import annotations

from typing import Callable, Literal, Optional

import torch
import torch.distributed as dist

from . import _C


def _make_allgather_bytes(
    group: dist.ProcessGroup, world_size: int
) -> Callable[[bytes], bytes]:
    def allgather_bytes(payload: bytes) -> bytes:
        gathered: list[Optional[bytes]] = [None] * world_size
        dist.all_gather_object(gathered, payload, group=group)
        if any(item is None or len(item) != len(payload) for item in gathered):
            raise RuntimeError("collective bootstrap received inconsistent descriptor sizes")
        return b"".join(item for item in gathered if item is not None)

    return allgather_bytes


def _make_barrier(group: dist.ProcessGroup) -> Callable[[], None]:
    def barrier() -> None:
        dist.barrier(group=group)

    return barrier


class Communicator:
    """CE collective communicator associated with one Torch process group."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        fifo_slot_bytes: int,
        scratch_bytes: int,
    ) -> None:
        self.group = group
        self.device = device
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)

        if self.world_size < 2:
            raise ValueError("CE requires a process group with at least two ranks")
        if device.type != "cuda" or device.index is None:
            raise ValueError(f"CE requires an indexed CUDA device, got {device}")
        self._native = _C.CeCommunicator(
            self.rank,
            self.world_size,
            device.index,
            fifo_slot_bytes,
            scratch_bytes,
            _make_allgather_bytes(group, self.world_size),
            _make_barrier(group),
        )

    def reduce_scatter_tensor(
        self, output: torch.Tensor, input: torch.Tensor
    ) -> torch.Tensor:
        raise RuntimeError("CE ReduceScatter requires a selected execution plan")

    def reduce_scatter_plan(
        self, full_output: torch.Tensor, input: torch.Tensor, plan_path: str
    ) -> torch.Tensor:
        self._native.execute_plan(full_output, input, plan_path)
        return full_output

    def all_reduce(
        self, input: torch.Tensor, output: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        raise RuntimeError("CE AllReduce requires a selected execution plan")

    def all_reduce_plan(
        self, output: torch.Tensor, input: torch.Tensor, plan_path: str
    ) -> torch.Tensor:
        self._native.execute_plan(output, input, plan_path)
        return output

    def prepare_plan(
        self, output: torch.Tensor, input: torch.Tensor, plan_path: str
    ) -> None:
        self._native.prepare_plan(output, input, plan_path)

    def synchronize(self) -> None:
        self._native.synchronize()

    def close(self) -> None:
        if self._native is not None:
            self._native.close()
            self._native = None

    def __enter__(self) -> "Communicator":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class MscclppCommunicator:
    """Workspace-only in-place MSCCL++ allreduce1 engine."""

    def __init__(self, group: dist.ProcessGroup, device: torch.device) -> None:
        self.group = group
        self.device = device
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        if self.world_size < 2:
            raise ValueError("MSCCL++ requires a process group with at least two ranks")
        if device.type != "cuda" or device.index is None:
            raise ValueError(f"MSCCL++ requires an indexed CUDA device, got {device}")
        self._native = _C.MscclppCommunicator(
            self.rank,
            self.world_size,
            device.index,
            _make_allgather_bytes(group, self.world_size),
        )

    def register_buffer(self, buffer: torch.Tensor) -> None:
        self._native.register_buffer(buffer)

    def all_reduce(self, buffer: torch.Tensor) -> torch.Tensor:
        self._native.all_reduce(buffer)
        return buffer

    def synchronize(self) -> None:
        self._native.synchronize()

    def close(self) -> None:
        if self._native is not None:
            self._native.close()
            self._native = None

    def __enter__(self) -> "MscclppCommunicator":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def create(
    group: Optional[dist.ProcessGroup] = None,
    device: Optional[torch.device | int | str] = None,
    *,
    backend: Literal["ce", "mscclpp"] = "ce",
    fifo_slot_bytes: Optional[int] = None,
    scratch_bytes: Optional[int] = None,
) -> Communicator | MscclppCommunicator:
    if not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized before creating CE")
    if group is None:
        group = dist.group.WORLD
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device(device)
    if backend == "ce":
        if fifo_slot_bytes is None or scratch_bytes is None:
            raise ValueError(
                "CE requires explicit fifo_slot_bytes and scratch_bytes"
            )
        return Communicator(
            group, device, fifo_slot_bytes, scratch_bytes
        )
    if backend == "mscclpp":
        return MscclppCommunicator(group, device)
    raise ValueError(f"unsupported collective backend: {backend}")
