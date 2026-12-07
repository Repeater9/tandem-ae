"""Authoritative direct-replicate-reduce executable schedule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ...simulation.grouping import GroupingSearchResult, optimize_simulated_grouping
from ...artifacts.plan import BoundResourceRequirements
from ...pipeline import (
    Aliasing,
    Pipeline,
    GpuStep,
    MessageSizeConstraints,
    NormalizedRange,
    PayloadOperation,
    RankProgram,
    Transfer,
    input_range,
    output_range,
    recv_fifo,
    scratch_range,
)


class DirectReplicateCostModel(Protocol):
    def transfer_issue_cost_us(self, size_bytes: int, **kwargs: object) -> float: ...
    def transfer_event_cost_us(self, size_bytes: int, **kwargs: object) -> float: ...
    def transfer_us(self, size_bytes: int, **kwargs: object) -> float: ...
    def transfer_sender_publish_us(self, size_bytes: int) -> float: ...
    def transfer_sender_completion_us(self, size_bytes: int) -> float: ...
    def transfer_recv_completion_us(
        self, size_bytes: int, **kwargs: object
    ) -> float: ...
    def reduction_setup_us(
        self, sm_allocation: int, **kwargs: object
    ) -> float: ...
    def reduction_us(
        self,
        size_bytes: int,
        *,
        sources: int,
        sm_allocation: int,
        **kwargs: object,
    ) -> float: ...


@dataclass(frozen=True, slots=True)
class DirectReplicateReduceStructuralConfig:
    chunk_count: int
    sm_allocation: int
    inplace: bool = False


@dataclass(frozen=True, slots=True)
class DirectReplicateReduceConfig:
    chunk_count: int
    reduction_groups: tuple[tuple[int, ...], ...]
    sm_allocation: int
    inplace: bool = False
    grouping_search: GroupingSearchResult | None = None


def optimize_direct_replicate_reduce(
    *,
    nranks: int,
    representative_message_bytes: int,
    structural: DirectReplicateReduceStructuralConfig,
    cost_model: DirectReplicateCostModel,
    resource_limits: BoundResourceRequirements | None = None,
    latency_limit_us: float | None = None,
) -> DirectReplicateReduceConfig:
    """Return the single concrete-size optimal reduction grouping."""

    chunks = structural.chunk_count
    remote_sources = nranks - 1
    if nranks < 2:
        raise ValueError("nranks must be at least two")
    if chunks <= 0:
        raise ValueError("chunk count must be positive")
    if structural.sm_allocation <= 0:
        raise ValueError("SM allocation must be positive")
    if representative_message_bytes % chunks:
        raise ValueError("representative message size must be divisible by chunks")
    def build(groups):
        return build_direct_replicate_reduce(
            nranks=nranks,
            config=DirectReplicateReduceConfig(chunks, groups, structural.sm_allocation, structural.inplace),
            min_message_bytes=representative_message_bytes,
            max_message_bytes=representative_message_bytes,
        )

    result = optimize_simulated_grouping(
        chunk_count=chunks, contributions_per_chunk=remote_sources,
        message_bytes=representative_message_bytes, cost_model=cost_model, build=build,
        resource_limits=resource_limits, latency_limit_us=latency_limit_us,
    )
    return DirectReplicateReduceConfig(
        chunks, result.groups, structural.sm_allocation, structural.inplace, result,
    )


def build_direct_replicate_reduce(
    *,
    nranks: int,
    config: DirectReplicateReduceConfig,
    min_message_bytes: int,
    max_message_bytes: int,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> Pipeline:
    """Build chunk-major out-of-place direct-replicate-reduce AllReduce."""

    chunks = config.chunk_count
    groups = config.reduction_groups
    if nranks < 2:
        raise ValueError("nranks must be at least two")
    if chunks <= 0:
        raise ValueError("chunk count must be positive")
    if len(groups) != chunks:
        raise ValueError("one reduction-group row is required per chunk")
    for chunk_index, row in enumerate(groups):
        if not row or any(value <= 0 for value in row):
            raise ValueError(f"chunk {chunk_index}: reduction groups must be positive")
        if sum(row) != nranks - 1:
            raise ValueError(
                f"chunk {chunk_index}: reduction groups must sum to nranks - 1"
            )

    transfers: list[Transfer] = []
    outgoing: dict[int, list[str]] = {rank: [] for rank in range(nranks)}
    incoming: dict[tuple[int, int], list[str]] = {
        (rank, chunk): [] for rank in range(nranks) for chunk in range(chunks)
    }

    # Chunk-major is executable semantics: every rank sends chunk c to all
    # peers before any rank's proxy proceeds to chunk c + 1.
    for chunk in range(chunks):
        for round_index in range(nranks - 1):
            offset = round_index + 1
            for sender in range(nranks):
                receiver = (sender + offset) % nranks
                transfer_id = (
                    f"direct.c{chunk}.p{offset}."
                    f"r{sender}_to_r{receiver}"
                )
                transfer = Transfer(
                    id=transfer_id,
                    sender=sender,
                    receiver=receiver,
                    extent=NormalizedRange(chunk, 1, chunks),
                    source=input_range(chunk, 1, chunks),
                    destination=recv_fifo(transfer_id),
                )
                transfers.append(transfer)
                outgoing[sender].append(transfer_id)
                incoming[(receiver, chunk)].append(transfer_id)

    rank_programs: list[RankProgram] = []
    for rank in range(nranks):
        steps: list[GpuStep] = [
            GpuStep(
                id=f"rank{rank}.entry_publish",
                publish=tuple(outgoing[rank]),
            )
        ]
        for chunk in range(chunks):
            received = incoming[(rank, chunk)]
            consumed = 0
            for group_index, group_size in enumerate(groups[chunk]):
                group_transfers = tuple(received[consumed : consumed + group_size])
                consumed += group_size
                accumulator = (
                    input_range(chunk, 1, chunks)
                    if group_index == 0
                    else (
                        scratch_range(0, 1, chunks)
                        if config.inplace
                        else output_range(chunk, 1, chunks)
                    )
                )
                final_group = consumed == nranks - 1
                destination = (
                    output_range(chunk, 1, chunks)
                    if final_group or not config.inplace
                    else scratch_range(0, 1, chunks)
                )
                waits = ()
                if config.inplace and final_group:
                    waits = (
                        f"direct.c{chunk}.p{nranks - 1}."
                        f"r{rank}_to_r{(rank - 1) % nranks}",
                    )
                operation = PayloadOperation(
                    id=f"rank{rank}.chunk{chunk}.group{group_index}.reduce",
                    primitive="reduce",
                    sources=(
                        accumulator,
                        *(recv_fifo(transfer_id) for transfer_id in group_transfers),
                    ),
                    destinations=(destination,),
                )
                steps.append(
                    GpuStep(
                        id=f"rank{rank}.chunk{chunk}.group{group_index}",
                        consume=group_transfers,
                        wait_send_completed=waits,
                        operations=(operation,),
                    )
                )
        rank_programs.append(
            RankProgram(
                rank=rank,
                gpu_steps=tuple(steps),
                proxy_transfers=tuple(outgoing[rank]),
            )
        )

    minimum_multiple = chunks * buffer_alignment
    return Pipeline(
        name=(
            "allreduce_direct_replicate_reduce"
            f"_np{nranks}_m{config.sm_allocation}_k{chunks}_"
            f"{'inplace' if config.inplace else 'out_of_place'}"
        ),
        collective="allreduce",
        aliasing=Aliasing.EXACT if config.inplace else Aliasing.DISJOINT,
        nranks=nranks,
        num_blocks=config.sm_allocation,
        num_threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
        message_sizes=MessageSizeConstraints(
            min_bytes=min_message_bytes,
            max_bytes=max_message_bytes,
            multiple_of=minimum_multiple,
        ),
        transfers=tuple(transfers),
        rank_programs=tuple(rank_programs),
        metadata={
            "template": "direct_replicate_reduce",
            "chunk_count": chunks,
            "reduction_groups": groups,
            "proxy_order": "chunk_major",
            **({"grouping_search": config.grouping_search.statistics,
                "grouping_latency_us": config.grouping_search.latency_us}
               if config.grouping_search is not None else {}),
            "inplace": config.inplace,
        },
    )
