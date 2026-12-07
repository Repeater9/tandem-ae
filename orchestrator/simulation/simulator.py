"""Simulation of one authoritative executable schedule."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..evaluator import EvaluationResult, evaluate
from ..costs import ComponentControlModel
from ..pipeline import (
    BufferKind,
    BufferRef,
    Pipeline,
    PayloadOperation,
)
from ..protocol import CONNECTION_DEPTH, PROXY_EVENT_SLOTS
from ..schema import OpKind, Operation, ScheduleBuilder, ScheduleGraph
from .assumptions import relax


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Modeled result with its diagnostic timing graph."""

    graph: ScheduleGraph
    evaluation: EvaluationResult

    @property
    def latency_us(self) -> float:
        return self.evaluation.makespan_us


def _resource(rank: int, name: str) -> str:
    return f"rank{rank}.{name}"


def _reference_bytes(
    schedule: Pipeline,
    reference: BufferRef,
    message_bytes: int,
) -> int:
    if reference.region is not None:
        return reference.region.bind(
            schedule.logical_buffer_bytes(
                reference.kind, message_bytes
            ),
            alignment=schedule.buffer_alignment,
        ).length_bytes
    assert reference.transfer_id is not None
    transfer = schedule.transfer_map[reference.transfer_id]
    return transfer.extent.bind(
        message_bytes, alignment=schedule.buffer_alignment
    ).length_bytes


def _operation_bytes(
    schedule: Pipeline,
    operation: PayloadOperation,
    message_bytes: int,
) -> int:
    sizes = {
        _reference_bytes(schedule, reference, message_bytes)
        for reference in (*operation.sources, *operation.destinations)
    }
    if len(sizes) != 1:
        raise ValueError(
            f"operation {operation.id}: bound operands have different sizes "
            f"{sorted(sizes)}"
        )
    return sizes.pop()


def _derive_timing_graph(
    schedule: Pipeline,
    message_bytes: int,
    *, component_control: bool = False,
    operation_cache: dict[str, Operation] | None = None,
) -> ScheduleGraph:
    """Bind one size and derive all model-only transfer lifecycle nodes."""

    schedule.validate_binding(message_bytes)
    builder = ScheduleBuilder(
        f"{schedule.name}-{message_bytes}b",
        {
            **dict(schedule.metadata),
            "collective": schedule.collective,
            "distributed": True,
            "nranks": schedule.nranks,
            "input_bytes": message_bytes,
            "sm_allocation": schedule.num_blocks,
            "buffer_aliasing": schedule.aliasing.value,
        },
        operation_cache=operation_cache,
    )
    transfer_map = schedule.transfer_map

    publish_step: dict[str, str] = {}
    consume_step: dict[str, str] = {}
    step_entry: dict[str, str] = {}
    step_exit: dict[str, str] = {}

    # Precompute mechanically derived SendFifo wrap dependencies.
    send_fifo_credit: dict[str, str] = {}
    for program in schedule.rank_programs:
        by_peer: dict[int, list[str]] = defaultdict(list)
        for transfer_id in program.proxy_transfers:
            transfer = transfer_map[transfer_id]
            by_peer[transfer.receiver].append(transfer_id)
        for ordered in by_peer.values():
            for index, transfer_id in enumerate(ordered):
                transfer = transfer_map[transfer_id]
                if (
                    transfer.source.kind is BufferKind.SEND_FIFO
                    and index >= CONNECTION_DEPTH
                ):
                    send_fifo_credit[transfer_id] = (
                        f"{ordered[index - CONNECTION_DEPTH]}.send_completed"
                    )

    for program in schedule.rank_programs:
        builder.add(
            f"rank{program.rank}.kernel.setup",
            OpKind.CONTROL,
            resource=_resource(program.rank, "sm"),
            metadata={
                "rank": program.rank,
                "owner_rank": program.rank,
                "control_kind": "reduction_setup",
            },
        )
        for step in program.gpu_steps:
            entry_id = f"{step.id}.entry"
            entry_deps = [
                f"{transfer_id}.recv_completed"
                for transfer_id in step.consume
            ]
            entry_deps.extend(
                f"{transfer_id}.send_completed"
                for transfer_id in step.wait_send_completed
            )
            entry_deps.extend(
                send_fifo_credit[transfer_id]
                for transfer_id in step.publish
                if transfer_id in send_fifo_credit
            )
            builder.add(
                entry_id,
                OpKind.CONTROL,
                resource=_resource(program.rank, "sm"),
                deps=entry_deps,
                metadata={
                    "rank": program.rank,
                    "owner_rank": program.rank,
                    "control_kind": "gpu_step_entry",
                    "gpu_step": step.id,
                },
            )
            previous = entry_id
            for operation in step.operations:
                if operation.primitive == "copy":
                    raise ValueError(
                        "v2 simulator local-copy costing is not implemented"
                    )
                size_bytes = _operation_bytes(
                    schedule, operation, message_bytes
                )
                primitive = (
                    "publish_fifo"
                    if any(
                        reference.kind is BufferKind.SEND_FIFO
                        for reference in operation.destinations
                    )
                    else "output"
                )
                builder.add(
                    operation.id,
                    OpKind.REDUCTION,
                    resource=_resource(program.rank, "sm"),
                    size_bytes=size_bytes,
                    sources=len(operation.sources),
                    deps=(previous,),
                    metadata={
                        "rank": program.rank,
                        "owner_rank": program.rank,
                        "primitive": primitive,
                        "rows": 1,
                        "gpu_step": step.id,
                    },
                )
                previous = operation.id
            exit_id = f"{step.id}.exit"
            builder.add(
                exit_id,
                OpKind.CONTROL,
                resource=_resource(program.rank, "sm"),
                deps=(previous,),
                metadata={
                    "rank": program.rank,
                    "owner_rank": program.rank,
                    "control_kind": "gpu_step_exit",
                    "gpu_step": step.id,
                },
            )
            step_entry[step.id] = entry_id
            step_exit[step.id] = exit_id
            for transfer_id in step.publish:
                publish_step[transfer_id] = exit_id
            for transfer_id in step.consume:
                consume_step[transfer_id] = exit_id

    latest_send_completion: dict[tuple[int, int], str] = {}
    sender_publications: dict[int, list[str]] = defaultdict(list)
    incoming_order: dict[tuple[int, int], list[str]] = defaultdict(list)
    for transfer in schedule.transfers:
        incoming_order[(transfer.receiver, transfer.sender)].append(transfer.id)

    for program in schedule.rank_programs:
        previous_proxy_event: str | None = None
        for transfer_id in program.proxy_transfers:
            transfer = transfer_map[transfer_id]
            size_bytes = transfer.extent.bind(
                message_bytes, alignment=schedule.buffer_alignment
            ).length_bytes
            ready_id = f"{transfer_id}.sender_ready"
            builder.add(
                ready_id, OpKind.CONTROL, size_bytes=size_bytes,
                deps=(publish_step[transfer_id],),
                metadata={"control_kind": "transfer_sender_ready", "transfer_op": transfer_id,
                          "src_rank": transfer.sender, "dst_rank": transfer.receiver},
            )
            issue_deps = [publish_step[transfer_id], ready_id]
            if previous_proxy_event is not None:
                issue_deps.append(previous_proxy_event)
            publications = sender_publications[program.rank]
            if len(publications) >= PROXY_EVENT_SLOTS:
                issue_deps.append(publications[-PROXY_EVENT_SLOTS])

            incoming = incoming_order[(transfer.receiver, transfer.sender)]
            incoming_index = incoming.index(transfer_id)
            if incoming_index >= CONNECTION_DEPTH:
                released = incoming[incoming_index - CONNECTION_DEPTH]
                credit_id = f"{transfer_id}.receiver_credit"
                builder.add(
                    credit_id, OpKind.CONTROL, size_bytes=size_bytes,
                    deps=(consume_step[released],),
                    metadata={"control_kind": "transfer_receiver_credit", "transfer_op": transfer_id,
                              "src_rank": transfer.sender, "dst_rank": transfer.receiver},
                )
                issue_deps.append(credit_id)

            issue_id = f"{transfer_id}.issue"
            builder.add(
                issue_id,
                OpKind.CONTROL,
                resource=_resource(program.rank, "cpu_issue"),
                size_bytes=size_bytes,
                deps=issue_deps,
                metadata={
                    "rank": program.rank,
                    "owner_rank": program.rank,
                    "control_kind": "transfer_issue",
                    "transfer_op": transfer_id,
                },
            )
            event_id = f"{transfer_id}.event"
            builder.add(
                event_id,
                OpKind.CONTROL,
                resource=_resource(program.rank, "cpu_issue"),
                size_bytes=size_bytes,
                deps=(issue_id,),
                metadata={
                    "rank": program.rank,
                    "owner_rank": program.rank,
                    "control_kind": "transfer_event",
                    "transfer_op": transfer_id,
                },
            )
            builder.add(
                transfer_id,
                OpKind.TRANSFER,
                resource=_resource(program.rank, "ce"),
                size_bytes=size_bytes,
                deps=(issue_id,),
                metadata={
                    "rank": program.rank,
                    "owner_rank": program.rank,
                    "src_rank": transfer.sender,
                    "dst_rank": transfer.receiver,
                    "issue_op": issue_id,
                    "event_op": event_id,
                    "pattern": str(
                        schedule.metadata.get("transfer_pattern", "pairwise")
                    ),
                    "nranks": schedule.nranks,
                    "uses_fifo": (
                        transfer.source.kind is BufferKind.SEND_FIFO
                        or transfer.destination.kind is BufferKind.RECV_FIFO
                    ),
                },
            )
            sender_published = f"{transfer_id}.sender_published"
            send_completed = f"{transfer_id}.send_completed"
            recv_completed = f"{transfer_id}.recv_completed"
            # Component completion curves start at CE completion, including
            # any wait until the API has returned before host observation.
            completion_deps = (transfer_id,) if component_control else (transfer_id, event_id)
            builder.add(
                sender_published,
                OpKind.CONTROL,
                size_bytes=size_bytes,
                deps=completion_deps,
                metadata={
                    "rank": transfer.sender,
                    "owner_rank": transfer.sender,
                    "control_kind": "transfer_sender_published",
                    "transfer_op": transfer_id,
                },
            )
            builder.add(
                send_completed,
                OpKind.CONTROL,
                size_bytes=size_bytes,
                deps=(sender_published,),
                metadata={
                    "rank": transfer.sender,
                    "owner_rank": transfer.sender,
                    "control_kind": "transfer_send_completed",
                    "transfer_op": transfer_id,
                },
            )
            builder.add(
                recv_completed,
                OpKind.CONTROL,
                size_bytes=size_bytes,
                deps=completion_deps,
                metadata={
                    "rank": transfer.receiver,
                    "owner_rank": transfer.receiver,
                    "control_kind": "transfer_recv_completed",
                    "transfer_op": transfer_id,
                },
            )
            publications.append(sender_published)
            latest_send_completion[
                (transfer.sender, transfer.receiver)
            ] = send_completed
            previous_proxy_event = event_id

    epilogues: list[str] = []
    for program in schedule.rank_programs:
        final_sends = tuple(
            completion
            for (sender, _), completion in sorted(
                latest_send_completion.items()
            )
            if sender == program.rank
        )
        epilogue = f"rank{program.rank}.kernel.epilogue"
        builder.add(
            epilogue,
            OpKind.CONTROL,
            resource=_resource(program.rank, "sm"),
            deps=final_sends,
            metadata={
                "rank": program.rank,
                "owner_rank": program.rank,
                "control_kind": "kernel_epilogue",
            },
        )
        epilogues.append(epilogue)

    return relax(schedule, builder.build(
        {
            "kernel_epilogues": tuple(epilogues),
            "v2_executable_schedule": True,
        }
    ))


def simulate(
    schedule: Pipeline,
    message_bytes: int,
    cost_model: object,
    *,
    sm_allocation: int | None = None,
) -> SimulationResult:
    """Derive and evaluate the timing model through one public entry point."""

    overlap = getattr(cost_model, "overlap", None)
    if overlap is not None and schedule.num_threads_per_block != overlap.threads:
        raise ValueError("schedule thread count differs from the measured overlap profile")

    graph = _derive_timing_graph(
        schedule, message_bytes,
        component_control=isinstance(getattr(cost_model, "control", None), ComponentControlModel),
    )
    evaluation = evaluate(
        graph,
        cost_model,
        sm_allocation=(
            schedule.num_blocks
            if sm_allocation is None
            else sm_allocation
        ),
    )
    return SimulationResult(graph=graph, evaluation=evaluation)
