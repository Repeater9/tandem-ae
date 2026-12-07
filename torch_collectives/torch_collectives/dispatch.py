from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.distributed as dist

from .coordinator import Communicator, MscclppCommunicator, create
from .ce_policy import (
    CePlanCatalog,
    configured_catalog,
)
from .online_tuning import (
    candidate_sms,
    record_all_reduce,
    selected_sm,
)


_BACKEND_ENV = "DMA_COLLECTIVE_BACKEND"
_STRICT_ENV = "DMA_COLLECTIVE_STRICT"
_TP_WORKSPACE_ONLY_ENV = "DMA_COLLECTIVE_TP_WORKSPACE_ONLY"
_HIGH_PRIORITY_STREAM_ENV = "DMA_COLLECTIVE_HIGH_PRIORITY_STREAM"
_FORCE_SM_ALLOCATION_ENV = "DMA_CE_FORCE_SM_ALLOCATION"
_METRICS = (
    "all_reduce_calls",
    "reduce_scatter_calls",
    "fallbacks",
    "communicator_creations",
    "workspace_allocations",
    "group_state_cleanups",
    "staging_input_copies",
    "staging_output_copies",
    "cross_datatype_plan_selections",
)
_STATS = {
    f"{backend}.{metric}": 0
    for backend in ("ce", "mscclpp")
    for metric in _METRICS
}
@dataclass(frozen=True)
class _CeExecution:
    plan_path: Optional[str] = None
    use_process_group: bool = False


def _ce_datatype(dtype: torch.dtype) -> str:
    names = {
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
        torch.float32: "float32",
        torch.int32: "int32",
    }
    try:
        return names[dtype]
    except KeyError as error:
        raise ValueError(f"unsupported CE datatype: {dtype}") from error


def _increment(backend: str, metric: str) -> None:
    key = f"{backend}.{metric}"
    _STATS[key] += 1
    if metric in (
        "fallbacks",
        "communicator_creations",
        "group_state_cleanups",
    ) and os.environ.get("DMA_COLLECTIVE_LOG_STATS", "0") not in ("", "0"):
        rank = dist.get_rank() if dist.is_initialized() else -1
        print(f"DMA_COLLECTIVE_STAT rank={rank} {key}={_STATS[key]}", flush=True)


def collective_stats(*, reset: bool = False) -> dict[str, int]:
    snapshot = dict(_STATS)
    if reset:
        for key in _STATS:
            _STATS[key] = 0
    return snapshot


def selected_backend() -> str:
    return os.environ.get(_BACKEND_ENV, "nccl").strip().lower()


def backend_enabled() -> bool:
    return selected_backend() in ("ce", "mscclpp")


def _tp_workspace_only() -> bool:
    return os.environ.get(_TP_WORKSPACE_ONLY_ENV, "0").strip().lower() not in (
        "",
        "0",
        "false",
        "off",
        "no",
    )


def _strict() -> bool:
    return os.environ.get(_STRICT_ENV, "0").strip().lower() not in (
        "",
        "0",
        "false",
        "off",
        "no",
    )


def _high_priority_stream() -> bool:
    return os.environ.get(_HIGH_PRIORITY_STREAM_ENV, "0").strip().lower() not in (
        "",
        "0",
        "false",
        "off",
        "no",
    )


def _force_sm_allocation() -> bool:
    return os.environ.get(_FORCE_SM_ALLOCATION_ENV, "0").strip().lower() not in (
        "",
        "0",
        "false",
        "off",
        "no",
    )


class EventWork:
    def __init__(self, event: torch.cuda.Event) -> None:
        self.event = event

    def wait(self) -> bool:
        torch.cuda.current_stream(self.event.device).wait_event(self.event)
        return True

    def is_completed(self) -> bool:
        return self.event.query()


@dataclass
class _AllReduceWorkspace:
    tensor: torch.Tensor
    backend: str
    plan_path: Optional[str] = None
    plan_paths: dict[int, str] = field(default_factory=dict)
    ce: Optional[Communicator] = None
    mscclpp: Optional[MscclppCommunicator] = None


@dataclass
class _GroupState:
    group: dist.ProcessGroup
    backend: str
    ce: Optional[Communicator] = None
    ce_plan_buffers: dict[
        tuple[str, int, int, torch.dtype],
        tuple[torch.Tensor, torch.Tensor],
    ] = field(
        default_factory=dict
    )
    ce_catalog: Optional[CePlanCatalog] = None
    ce_catalog_loaded: bool = False
    ce_plan_selections: dict[
        tuple[str, int, bool, torch.dtype, int], _CeExecution
    ] = field(
        default_factory=dict
    )
    mscclpp: Optional[MscclppCommunicator] = None
    communication_streams: dict[int, torch.cuda.Stream] = field(default_factory=dict)
    all_reduce_workspaces: dict[
        tuple[str, int, int, tuple[int, ...], torch.dtype],
        list[_AllReduceWorkspace],
    ] = field(default_factory=dict)
    all_reduce_workspace_cursors: dict[
        tuple[str, int, int, tuple[int, ...], torch.dtype], int
    ] = field(default_factory=dict)
    all_reduce_workspaces_by_pointer: dict[int, _AllReduceWorkspace] = field(
        default_factory=dict
    )

    def load_ce_catalog(self) -> Optional[CePlanCatalog]:
        if not self.ce_catalog_loaded:
            self.ce_catalog = configured_catalog()
            self.ce_catalog_loaded = True
        return self.ce_catalog

    def ce_plan_selection(
        self,
        collective: str,
        input_bytes: int,
        dtype: torch.dtype,
        *,
        inplace: bool,
        sm_allocation: int,
    ) -> _CeExecution:
        key = (
            collective,
            input_bytes,
            inplace,
            dtype,
            sm_allocation,
        )
        if key in self.ce_plan_selections:
            return self.ce_plan_selections[key]
        catalog = self.load_ce_catalog()
        if catalog is None:
            selection = _CeExecution(use_process_group=True)
        else:
            nranks = dist.get_world_size(self.group)
            entry = catalog.lookup(
                collective,
                nranks,
                input_bytes,
                _ce_datatype(dtype),
                "exact" if inplace else "disjoint",
                sm_allocation,
            )
            if entry.profiled_datatype != _ce_datatype(dtype):
                _increment("ce", "cross_datatype_plan_selections")
            selection = _CeExecution(plan_path=str(entry.plan_path))
        self.ce_plan_selections[key] = selection
        return selection

    def ce_comm(self) -> Communicator:
        if self.ce is None:
            catalog = self.load_ce_catalog()
            if catalog is None:
                raise RuntimeError(
                    "CE communicator requires a configured plan catalog"
                )
            comm = create(
                group=self.group,
                backend="ce",
                fifo_slot_bytes=catalog.resources.fifo_slot_bytes,
                scratch_bytes=catalog.resources.scratch_bytes,
            )
            assert isinstance(comm, Communicator)
            self.ce = comm
            _increment("ce", "communicator_creations")
        return self.ce

    def mscclpp_comm(self, device: torch.device) -> MscclppCommunicator:
        if self.mscclpp is None:
            comm = create(
                group=self.group,
                device=device,
                backend="mscclpp",
            )
            assert isinstance(comm, MscclppCommunicator)
            self.mscclpp = comm
            _increment("mscclpp", "communicator_creations")
        return self.mscclpp

    def ce_sm_allocation(
        self,
        collective: str,
        input_bytes: int,
        dtype: torch.dtype,
        *,
        inplace: bool,
        overlap_class: Optional[str],
    ) -> int:
        if _force_sm_allocation():
            return selected_sm(None)
        if overlap_class is not None:
            return selected_sm(overlap_class)
        catalog = self.load_ce_catalog()
        if catalog is not None:
            try:
                entry = catalog.lookup_lowest_latency(
                    collective,
                    dist.get_world_size(self.group),
                    input_bytes,
                    _ce_datatype(dtype),
                    "exact" if inplace else "disjoint",
                )
                return entry.sm_allocation
            except KeyError:
                pass
        return selected_sm(None)

    def ce_plan_buffers_for(
        self, tensor: torch.Tensor, collective: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stream = torch.cuda.current_stream(tensor.device).cuda_stream
        key = (collective, stream, tensor.numel(), tensor.dtype)
        buffers = self.ce_plan_buffers.get(key)
        if buffers is None:
            input_staging = torch.empty_like(tensor)
            output_elements = (
                tensor.numel() // dist.get_world_size(self.group)
                if collective == "reduce_scatter"
                else tensor.numel()
            )
            output_staging = torch.empty(
                output_elements,
                dtype=tensor.dtype,
                device=tensor.device,
            )
            buffers = (input_staging, output_staging)
            self.ce_plan_buffers[key] = buffers
        return buffers

    def communication_stream(self, device: torch.device) -> torch.cuda.Stream:
        if device.index is None:
            raise ValueError("communication stream requires an indexed CUDA device")
        stream = self.communication_streams.get(device.index)
        if stream is None:
            with torch.cuda.device(device):
                stream = torch.cuda.Stream(
                    device=device,
                    priority=-1 if _high_priority_stream() else 0,
                )
            self.communication_streams[device.index] = stream
        return stream

    def acquire_all_reduce_workspace(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        phase: str,
        overlap_class: Optional[str],
    ) -> Optional[torch.Tensor]:
        if phase not in ("forward", "backward"):
            raise ValueError(f"invalid TP AllReduce phase: {phase}")
        if device.type != "cuda" or device.index is None:
            raise ValueError("TP AllReduce workspace requires an indexed CUDA device")

        caller_stream = torch.cuda.current_stream(device).cuda_stream
        key = (phase, caller_stream, device.index, shape, dtype)
        slots = 1 if phase == "forward" else 2
        workspaces = self.all_reduce_workspaces.setdefault(key, [])
        cursor = self.all_reduce_workspace_cursors.get(key, 0)
        slot = cursor % slots
        self.all_reduce_workspace_cursors[key] = cursor + 1
        if slot < len(workspaces):
            return workspaces[slot].tensor.detach()

        numel = 1
        for dimension in shape:
            numel *= dimension

        if self.backend == "ce":
            input_bytes = numel * torch.empty((), dtype=dtype).element_size()
            selections: dict[int, _CeExecution] = {}
            current_sm = self.ce_sm_allocation(
                "allreduce",
                input_bytes,
                dtype,
                inplace=True,
                overlap_class=overlap_class,
            )
            sm_allocations = (
                candidate_sms(overlap_class)
                if overlap_class is not None
                else (current_sm,)
            )
            for sm_allocation in sm_allocations:
                try:
                    candidate = self.ce_plan_selection(
                        "allreduce",
                        input_bytes,
                        dtype,
                        inplace=True,
                        sm_allocation=sm_allocation,
                    )
                except (KeyError, ValueError, RuntimeError):
                    continue
                if not candidate.use_process_group and candidate.plan_path is not None:
                    selections[sm_allocation] = candidate
            selection = selections.get(current_sm)
            if selection is None:
                return None
            for candidate in selections.values():
                assert candidate.plan_path is not None
                with open(candidate.plan_path, encoding="utf-8") as handle:
                    plan = json.load(handle)
                if plan.get("buffer_aliasing") != "exact":
                    return None
        else:
            selection = None
            selections = {}

        tensor = torch.empty(shape, dtype=dtype, device=device)
        # Communicator registration performs host-side collective bootstrap.
        # Establish a quiescent boundary before entering it from a model forward
        # or backward callback.
        torch.cuda.synchronize(device)

        if self.backend == "ce":
            assert selection is not None and selection.plan_path is not None
            comm = self.ce_comm()
            plan_paths: dict[int, str] = {}
            for sm_allocation, candidate in selections.items():
                assert candidate.plan_path is not None
                comm.prepare_plan(tensor, tensor, candidate.plan_path)
                plan_paths[sm_allocation] = candidate.plan_path
            workspace = _AllReduceWorkspace(
                tensor=tensor,
                backend="ce",
                plan_path=selection.plan_path,
                plan_paths=plan_paths,
                ce=comm,
            )
        elif self.backend == "mscclpp":
            comm = self.mscclpp_comm(device)
            comm.register_buffer(tensor)
            workspace = _AllReduceWorkspace(
                tensor=tensor,
                backend="mscclpp",
                mscclpp=comm,
            )
        else:
            raise AssertionError(f"unsupported workspace backend: {self.backend}")

        workspaces.append(workspace)
        self.all_reduce_workspaces_by_pointer[tensor.data_ptr()] = workspace
        _increment(self.backend, "workspace_allocations")
        # Reuse the registered allocation, not an autograd history. A fresh
        # TensorImpl prevents a previous custom linear Function from becoming
        # an input edge of the next invocation.
        return tensor.detach()

    def launch_all_reduce_workspace(
        self,
        workspace: _AllReduceWorkspace,
        async_op: bool,
        overlap_class: Optional[str],
    ) -> Optional[EventWork]:
        tensor = workspace.tensor
        if workspace.backend == "ce":
            assert workspace.ce is not None
            sm_allocation = self.ce_sm_allocation(
                "allreduce",
                tensor.numel() * tensor.element_size(),
                tensor.dtype,
                inplace=True,
                overlap_class=overlap_class,
            )
            plan_path = workspace.plan_paths.get(sm_allocation)
            if plan_path is None:
                raise RuntimeError(
                    f"no prepared CE plan for overlap class "
                    f"{overlap_class!r} at SM {sm_allocation}"
                )
            return self.launch_ce_all_reduce(
                tensor,
                workspace.ce,
                plan_path,
                async_op,
                overlap_class,
                sm_allocation,
            )

        caller_stream = torch.cuda.current_stream(tensor.device)
        communication_stream = self.communication_stream(tensor.device)
        input_ready = torch.cuda.Event()
        input_ready.record(caller_stream)
        communication_stream.wait_event(input_ready)

        with torch.cuda.stream(communication_stream):
            assert workspace.mscclpp is not None
            workspace.mscclpp.all_reduce(tensor)
            completion = torch.cuda.Event()
            completion.record(communication_stream)

        work = EventWork(completion)
        if async_op:
            return work
        work.wait()
        return None

    def launch_ce_all_reduce(
        self,
        tensor: torch.Tensor,
        communicator: Communicator,
        plan_path: str,
        async_op: bool,
        overlap_class: Optional[str],
        sm_allocation: int,
    ) -> Optional[EventWork]:
        caller_stream = torch.cuda.current_stream(tensor.device)
        communication_stream = self.communication_stream(tensor.device)
        input_ready = torch.cuda.Event()
        input_ready.record(caller_stream)
        communication_stream.wait_event(input_ready)

        with torch.cuda.stream(communication_stream):
            communicator.all_reduce_plan(tensor, tensor, plan_path)
            completion = torch.cuda.Event()
            completion.record(communication_stream)
        record_all_reduce(
            overlap_class=overlap_class,
            message_bytes=tensor.numel() * tensor.element_size(),
            datatype=_ce_datatype(tensor.dtype),
            sm_allocation=sm_allocation,
            outcome="ce",
        )

        work = EventWork(completion)
        if async_op:
            return work
        work.wait()
        return None

    def all_reduce_workspace_for(
        self, tensor: torch.Tensor
    ) -> Optional[_AllReduceWorkspace]:
        workspace = self.all_reduce_workspaces_by_pointer.get(tensor.data_ptr())
        if workspace is None or workspace.tensor.numel() != tensor.numel():
            return None
        return workspace

    def close(self) -> None:
        if self.ce is not None:
            self.ce.close()
            self.ce = None
        self.ce_plan_buffers.clear()
        self.ce_plan_selections.clear()
        self.ce_catalog = None
        self.ce_catalog_loaded = False
        if self.mscclpp is not None:
            self.mscclpp.close()
            self.mscclpp = None
        self.all_reduce_workspaces.clear()
        self.all_reduce_workspace_cursors.clear()
        self.all_reduce_workspaces_by_pointer.clear()
        self.communication_streams.clear()
        _increment(self.backend, "group_state_cleanups")


_GROUP_STATES: dict[tuple[int, str], _GroupState] = {}


def _state(group: dist.ProcessGroup, backend: str) -> _GroupState:
    key = (id(group), backend)
    state = _GROUP_STATES.get(key)
    if state is None:
        state = _GroupState(group=group, backend=backend)
        _GROUP_STATES[key] = state
    return state


def clear_group_states(group: Optional[dist.ProcessGroup] = None) -> None:
    keys = [
        key
        for key, state in _GROUP_STATES.items()
        if group is None or state.group is group
    ]
    states = [_GROUP_STATES.pop(key) for key in keys]
    for state in states:
        state.close()


def _unsupported_reason(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
    op: dist.ReduceOp,
    backend: str,
) -> Optional[str]:
    if op != dist.ReduceOp.SUM:
        return f"reduction op {op} is not SUM"
    if not tensor.is_cuda or not tensor.is_contiguous():
        return "tensor is not a contiguous CUDA tensor"
    supported_dtypes = (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.int32,
    )
    if tensor.dtype not in supported_dtypes:
        supported_names = ", ".join(str(dtype) for dtype in supported_dtypes)
        return f"dtype {tensor.dtype} is not one of: {supported_names}"
    world_size = dist.get_world_size(group)
    if world_size < 2 or world_size > 8:
        return f"world size {world_size} is outside [2, 8]"
    if tensor.numel() % world_size != 0:
        return "tensor element count is not divisible by world size"
    if backend == "mscclpp" and tensor.numel() * tensor.element_size() % (
        4 * world_size
    ) != 0:
        return "MSCCL++ tensor byte size is not divisible by 4 * world size"
    return None


def _fallback_or_raise(reason: str, backend: str) -> None:
    if _strict():
        raise RuntimeError(f"{backend} collective is unsupported: {reason}")
    _increment(backend, "fallbacks")


def _record_work(async_op: bool, device: torch.device) -> Optional[EventWork]:
    if not async_op:
        return None
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return EventWork(event)


def acquire_all_reduce_buffer(
    shape: tuple[int, ...] | torch.Size,
    dtype: torch.dtype,
    device: torch.device | int | str,
    *,
    group: Optional[dist.ProcessGroup] = None,
    phase: str,
    tuning_class: Optional[str] = None,
) -> Optional[torch.Tensor]:
    """Acquire a persistent buffer used directly by a TP GEMM and AllReduce."""
    backend = selected_backend()
    if backend not in ("ce", "mscclpp"):
        return None
    if group is None:
        group = dist.group.WORLD
    if dist.get_world_size(group) == 1:
        return None
    normalized_device = torch.device(device)
    return _state(group, backend).acquire_all_reduce_workspace(
        tuple(shape), dtype, normalized_device, phase, tuning_class
    )


def all_reduce(
    tensor: torch.Tensor,
    *,
    group: Optional[dist.ProcessGroup] = None,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    async_op: bool = False,
    tuning_class: Optional[str] = None,
):
    if group is None:
        group = dist.group.WORLD
    backend = selected_backend()
    if backend not in ("ce", "mscclpp"):
        return dist.all_reduce(tensor, op=op, group=group, async_op=async_op)
    if dist.get_world_size(group) == 1:
        return _record_work(async_op, tensor.device)

    reason = _unsupported_reason(tensor, group, op, backend)
    if reason is not None:
        _fallback_or_raise(reason, backend)
        if backend == "ce":
            record_all_reduce(
                overlap_class=tuning_class,
                message_bytes=tensor.numel() * tensor.element_size(),
                datatype=_ce_datatype(tensor.dtype),
                sm_allocation=selected_sm(tuning_class),
                outcome="fallback",
            )
        return dist.all_reduce(tensor, op=op, group=group, async_op=async_op)

    state = _state(group, backend)
    workspace = state.all_reduce_workspace_for(tensor)
    if workspace is not None:
        _increment(backend, "all_reduce_calls")
        return state.launch_all_reduce_workspace(
            workspace, async_op, tuning_class
        )
    if backend == "mscclpp" or _tp_workspace_only():
        _increment(backend, "fallbacks")
        if backend == "ce":
            record_all_reduce(
                overlap_class=tuning_class,
                message_bytes=tensor.numel() * tensor.element_size(),
                datatype=_ce_datatype(tensor.dtype),
                sm_allocation=selected_sm(tuning_class),
                outcome="fallback",
            )
        return dist.all_reduce(tensor, op=op, group=group, async_op=async_op)

    if backend == "ce":
        _increment(backend, "all_reduce_calls")
        sm_allocation = state.ce_sm_allocation(
            "allreduce",
            tensor.numel() * tensor.element_size(),
            tensor.dtype,
            inplace=True,
            overlap_class=tuning_class,
        )
        try:
            selection = state.ce_plan_selection(
                "allreduce",
                tensor.numel() * tensor.element_size(),
                tensor.dtype,
                inplace=True,
                sm_allocation=sm_allocation,
            )
        except (KeyError, ValueError, RuntimeError) as error:
            _fallback_or_raise(str(error), backend)
            record_all_reduce(
                overlap_class=tuning_class,
                message_bytes=tensor.numel() * tensor.element_size(),
                datatype=_ce_datatype(tensor.dtype),
                sm_allocation=sm_allocation,
                outcome="fallback",
            )
            return dist.all_reduce(tensor, op=op, group=group, async_op=async_op)
        if selection.use_process_group:
            _increment(backend, "fallbacks")
            record_all_reduce(
                overlap_class=tuning_class,
                message_bytes=tensor.numel() * tensor.element_size(),
                datatype=_ce_datatype(tensor.dtype),
                sm_allocation=sm_allocation,
                outcome="fallback",
            )
            return dist.all_reduce(tensor, op=op, group=group, async_op=async_op)
        if selection.plan_path is None:
            raise AssertionError("CE selection has no plan")
        return state.launch_ce_all_reduce(
            tensor,
            state.ce_comm(),
            selection.plan_path,
            async_op,
            tuning_class,
            sm_allocation,
        )
    raise AssertionError("unreachable MSCCL++ non-workspace path")


def reduce_scatter_tensor(
    output: torch.Tensor,
    input: torch.Tensor,
    *,
    group: Optional[dist.ProcessGroup] = None,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    async_op: bool = False,
):
    if group is None:
        group = dist.group.WORLD
    backend = selected_backend()
    if backend not in ("ce", "mscclpp"):
        return dist.reduce_scatter_tensor(
            output, input, op=op, group=group, async_op=async_op
        )
    if dist.get_world_size(group) == 1:
        output.copy_(input)
        return _record_work(async_op, input.device)
    if backend == "mscclpp":
        _increment(backend, "fallbacks")
        return dist.reduce_scatter_tensor(
            output, input, op=op, group=group, async_op=async_op
        )

    reason = _unsupported_reason(input, group, op, backend)
    if output.dtype != input.dtype or output.numel() * dist.get_world_size(
        group
    ) != input.numel():
        reason = "output dtype or element count does not match the input shard"
    if reason is not None:
        _fallback_or_raise(reason, backend)
        return dist.reduce_scatter_tensor(
            output, input, op=op, group=group, async_op=async_op
        )

    state = _state(group, backend)
    if backend == "ce":
        _increment(backend, "reduce_scatter_calls")
        try:
            selection = state.ce_plan_selection(
                "reducescatter",
                input.numel() * input.element_size(),
                input.dtype,
                inplace=False,
                sm_allocation=state.ce_sm_allocation(
                    "reducescatter",
                    input.numel() * input.element_size(),
                    input.dtype,
                    inplace=False,
                    overlap_class=None,
                ),
            )
        except (KeyError, ValueError, RuntimeError) as error:
            _fallback_or_raise(str(error), backend)
            return dist.reduce_scatter_tensor(
                output, input, op=op, group=group, async_op=async_op
            )
        if selection.use_process_group:
            _increment(backend, "fallbacks")
            return dist.reduce_scatter_tensor(
                output, input, op=op, group=group, async_op=async_op
            )
        if selection.plan_path is None:
            raise AssertionError("CE selection has no plan")
        staged_input, staged_output = state.ce_plan_buffers_for(
            input, "reduce_scatter"
        )
        staged_input.view(-1).copy_(input.view(-1))
        _increment(backend, "staging_input_copies")
        state.ce_comm().reduce_scatter_plan(
            staged_output, staged_input, selection.plan_path
        )
        output.view(-1).copy_(staged_output.view(-1))
        _increment(backend, "staging_output_copies")
    return _record_work(async_op, input.device)
