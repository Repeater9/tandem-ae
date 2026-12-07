"""Authoritative Pairwise-RS executable schedule compositions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from ...simulation.grouping import GroupingSearchResult, optimize_simulated_grouping
from ...artifacts.plan import BoundResourceRequirements
from ...pipeline import (
    Aliasing,
    Pipeline,
    GpuStep,
    MessageSizeConstraints,
    PayloadOperation,
    RankProgram,
    Transfer,
    input_range,
    output_range,
    recv_fifo,
)
from .allgather import (
    build_pairwise_allgather_phase,
    build_recursive_doubling_allgather_phase,
    build_ring_allgather_phase,
)
from .reduce_scatter import build_pairwise_reduce_scatter_phase


@dataclass(frozen=True, slots=True)
class PairwiseRsConfig:
    chunk_count: int
    reduction_groups: tuple[tuple[int, ...], ...]
    sm_allocation: int
    inplace: bool = False
    grouping_search: GroupingSearchResult | None = None


@dataclass(frozen=True, slots=True)
class PairwiseRsStructuralConfig:
    chunk_count: int
    sm_allocation: int
    inplace: bool = False


def _validate_groups(
    nranks: int,
    chunks: int,
    groups: tuple[tuple[int, ...], ...],
) -> None:
    if len(groups) != chunks:
        raise ValueError("one reduction-group row is required per chunk")
    for chunk, row in enumerate(groups):
        if not row or any(size <= 0 for size in row):
            raise ValueError(
                f"chunk {chunk}: reduction groups must be positive"
            )
        if sum(row) != nranks - 1:
            raise ValueError(
                f"chunk {chunk}: reduction groups must sum to nranks - 1"
            )


def _build_pairwise_rs_allgather(
    *,
    nranks: int,
    config: PairwiseRsConfig,
    allgather_topology: str,
    allgather_transfers: tuple[Transfer, ...],
    producer_publications: Mapping[
        int, tuple[tuple[str, ...], ...]
    ],
    allgather_control_steps: Mapping[int, tuple[GpuStep, ...]],
    allgather_proxy_transfers: Mapping[int, tuple[str, ...]],
    min_message_bytes: int,
    max_message_bytes: int,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> Pipeline:
    """Compose one specific Pairwise-RS plus AllGather template."""

    chunks = config.chunk_count
    if nranks < 2:
        raise ValueError("pairwise AllReduce requires at least two ranks")
    if chunks <= 0:
        raise ValueError("chunk count must be positive")
    if config.sm_allocation <= 0:
        raise ValueError("SM allocation must be positive")
    _validate_groups(nranks, chunks, config.reduction_groups)

    total_units = nranks * chunks
    reduce_scatter = build_pairwise_reduce_scatter_phase(
        nranks=nranks,
        chunk_count=chunks,
    )
    rank_programs: list[RankProgram] = []
    for rank in range(nranks):
        steps: list[GpuStep] = [
            GpuStep(
                id=f"rank{rank}.entry_publish",
                publish=reduce_scatter.outgoing[rank],
            )
        ]
        for chunk in range(chunks):
            received = reduce_scatter.incoming[(rank, chunk)]
            consumed = 0
            for group_index, group_size in enumerate(
                config.reduction_groups[chunk]
            ):
                group = received[consumed : consumed + group_size]
                consumed += group_size
                final_group = consumed == nranks - 1
                accumulator = (
                    input_range(
                        rank * chunks + chunk, 1, total_units
                    )
                    if group_index == 0
                    else output_range(
                        rank * chunks + chunk, 1, total_units
                    )
                )
                operation = PayloadOperation(
                    id=(
                        f"rank{rank}.rs.chunk{chunk}."
                        f"group{group_index}.reduce"
                    ),
                    primitive="reduce",
                    sources=(
                        accumulator,
                        *(recv_fifo(transfer) for transfer in group),
                    ),
                    destinations=(
                        output_range(
                            rank * chunks + chunk, 1, total_units
                        ),
                    ),
                )
                steps.append(
                    GpuStep(
                        id=(
                            f"rank{rank}.rs.chunk{chunk}."
                            f"group{group_index}"
                        ),
                        consume=group,
                        operations=(operation,),
                        publish=(
                            producer_publications[rank][chunk]
                            if final_group
                            else ()
                        ),
                    )
                )
        steps.extend(allgather_control_steps[rank])
        rank_programs.append(
            RankProgram(
                rank=rank,
                gpu_steps=tuple(steps),
                proxy_transfers=(
                    reduce_scatter.outgoing[rank]
                    + allgather_proxy_transfers[rank]
                ),
            )
        )

    minimum_multiple = nranks * chunks * buffer_alignment
    return Pipeline(
        name=(
            f"allreduce_pairwise_rs_{allgather_topology}_ag"
            f"_np{nranks}_m{config.sm_allocation}_k{chunks}_"
            f"{'inplace' if config.inplace else 'out_of_place'}"
        ),
        collective="allreduce",
        aliasing=(
            Aliasing.EXACT if config.inplace else Aliasing.DISJOINT
        ),
        nranks=nranks,
        num_blocks=config.sm_allocation,
        num_threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
        message_sizes=MessageSizeConstraints(
            min_bytes=min_message_bytes,
            max_bytes=max_message_bytes,
            multiple_of=minimum_multiple,
        ),
        transfers=reduce_scatter.transfers + allgather_transfers,
        rank_programs=tuple(rank_programs),
        metadata={
            "template": f"pairwise_rs_{allgather_topology}_ag",
            "chunk_count": chunks,
            "reduction_groups": config.reduction_groups,
            "rs_proxy_order": "chunk_major",
            **({"grouping_search": config.grouping_search.statistics,
                "grouping_latency_us": config.grouping_search.latency_us}
               if config.grouping_search is not None else {}),
            "first_ag_wave": "chunked",
            "later_ag_waves": "full_shard",
            "allgather_topology": allgather_topology,
            "inplace": config.inplace,
        },
    )


def build_pairwise_rs_ring_ag(
    *,
    nranks: int,
    config: PairwiseRsConfig,
    min_message_bytes: int,
    max_message_bytes: int,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> Pipeline:
    allgather = build_ring_allgather_phase(
        nranks=nranks, chunk_count=config.chunk_count
    )
    publications = {
        rank: tuple((transfer,) for transfer in outgoing)
        for rank, outgoing in allgather.first_outgoing.items()
    }
    return _build_pairwise_rs_allgather(
        nranks=nranks,
        config=config,
        allgather_topology="ring",
        allgather_transfers=allgather.transfers,
        producer_publications=publications,
        allgather_control_steps=allgather.control_steps,
        allgather_proxy_transfers=allgather.proxy_transfers,
        min_message_bytes=min_message_bytes,
        max_message_bytes=max_message_bytes,
        threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
    )


def build_pairwise_rs_pairwise_ag(
    *,
    nranks: int,
    config: PairwiseRsConfig,
    min_message_bytes: int,
    max_message_bytes: int,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> Pipeline:
    allgather = build_pairwise_allgather_phase(
        nranks=nranks, chunk_count=config.chunk_count
    )
    return _build_pairwise_rs_allgather(
        nranks=nranks,
        config=config,
        allgather_topology="pairwise",
        allgather_transfers=allgather.transfers,
        producer_publications=allgather.producer_publications,
        allgather_control_steps=allgather.control_steps,
        allgather_proxy_transfers=allgather.proxy_transfers,
        min_message_bytes=min_message_bytes,
        max_message_bytes=max_message_bytes,
        threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
    )


def build_pairwise_rs_recursive_doubling_ag(
    *,
    nranks: int,
    config: PairwiseRsConfig,
    min_message_bytes: int,
    max_message_bytes: int,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> Pipeline:
    allgather = build_recursive_doubling_allgather_phase(
        nranks=nranks, chunk_count=config.chunk_count
    )
    return _build_pairwise_rs_allgather(
        nranks=nranks,
        config=config,
        allgather_topology="recursive_doubling",
        allgather_transfers=allgather.transfers,
        producer_publications=allgather.producer_publications,
        allgather_control_steps=allgather.control_steps,
        allgather_proxy_transfers=allgather.proxy_transfers,
        min_message_bytes=min_message_bytes,
        max_message_bytes=max_message_bytes,
        threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
    )


def build_pairwise_reduce_scatter(
    *,
    nranks: int,
    config: PairwiseRsConfig,
    min_message_bytes: int,
    max_message_bytes: int,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> Pipeline:
    """Build out-of-place standalone Pairwise ReduceScatter."""

    if config.inplace:
        raise ValueError("standalone ReduceScatter is out-of-place only")
    chunks = config.chunk_count
    _validate_groups(nranks, chunks, config.reduction_groups)
    reduce_scatter = build_pairwise_reduce_scatter_phase(
        nranks=nranks, chunk_count=chunks
    )
    total_units = nranks * chunks
    rank_programs: list[RankProgram] = []
    for rank in range(nranks):
        steps: list[GpuStep] = [
            GpuStep(
                id=f"rank{rank}.entry_publish",
                publish=reduce_scatter.outgoing[rank],
            )
        ]
        for chunk in range(chunks):
            received = reduce_scatter.incoming[(rank, chunk)]
            consumed = 0
            for group_index, group_size in enumerate(
                config.reduction_groups[chunk]
            ):
                group = received[consumed : consumed + group_size]
                consumed += group_size
                accumulator = (
                    input_range(
                        rank * chunks + chunk, 1, total_units
                    )
                    if group_index == 0
                    else output_range(chunk, 1, chunks)
                )
                steps.append(
                    GpuStep(
                        id=(
                            f"rank{rank}.rs.chunk{chunk}."
                            f"group{group_index}"
                        ),
                        consume=group,
                        operations=(
                            PayloadOperation(
                                id=(
                                    f"rank{rank}.rs.chunk{chunk}."
                                    f"group{group_index}.reduce"
                                ),
                                primitive="reduce",
                                sources=(
                                    accumulator,
                                    *(
                                        recv_fifo(transfer)
                                        for transfer in group
                                    ),
                                ),
                                destinations=(
                                    output_range(chunk, 1, chunks),
                                ),
                            ),
                        ),
                    )
                )
        rank_programs.append(
            RankProgram(
                rank=rank,
                gpu_steps=tuple(steps),
                proxy_transfers=reduce_scatter.outgoing[rank],
            )
        )
    return Pipeline(
        name=(
            f"reduce_scatter_pairwise_np{nranks}"
            f"_m{config.sm_allocation}_k{chunks}"
        ),
        collective="reducescatter",
        aliasing=Aliasing.DISJOINT,
        nranks=nranks,
        num_blocks=config.sm_allocation,
        num_threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
        message_sizes=MessageSizeConstraints(
            min_bytes=min_message_bytes,
            max_bytes=max_message_bytes,
            multiple_of=nranks * chunks * buffer_alignment,
        ),
        transfers=reduce_scatter.transfers,
        rank_programs=tuple(rank_programs),
        metadata={
            "template": "pairwise_reduce_scatter",
            "chunk_count": chunks,
            "reduction_groups": config.reduction_groups,
            "rs_proxy_order": "chunk_major",
            **({"grouping_search": config.grouping_search.statistics,
                "grouping_latency_us": config.grouping_search.latency_us}
               if config.grouping_search is not None else {}),
            "inplace": False,
        },
    )


def optimize_pairwise_rs_grouping(
    *,
    nranks: int,
    representative_message_bytes: int,
    structural: PairwiseRsStructuralConfig,
    allgather_topology: str | None,
    cost_model: object,
    resource_limits: BoundResourceRequirements | None = None,
    latency_limit_us: float | None = None,
) -> PairwiseRsConfig:
    """Select one per-chunk grouping by complete-template end-to-end latency."""

    builders: dict[
        str | None,
        Callable[..., Pipeline],
    ] = {
        None: build_pairwise_reduce_scatter,
        "ring": build_pairwise_rs_ring_ag,
        "pairwise": build_pairwise_rs_pairwise_ag,
        "recursive_doubling": build_pairwise_rs_recursive_doubling_ag,
    }
    if allgather_topology not in builders:
        raise ValueError("unsupported AllGather topology")
    if allgather_topology is None and structural.inplace:
        raise ValueError("standalone ReduceScatter is out-of-place only")
    chunks = structural.chunk_count
    remote_sources = nranks - 1
    if nranks < 2:
        raise ValueError("nranks must be at least two")
    if chunks <= 0:
        raise ValueError("chunk count must be positive")
    if representative_message_bytes % (nranks * chunks):
        raise ValueError(
            "representative message size must divide by nranks * chunks"
        )

    builder = builders[allgather_topology]

    def build(groups: tuple[tuple[int, ...], ...]) -> Pipeline:
        return builder(
            nranks=nranks,
            config=PairwiseRsConfig(
                chunk_count=chunks,
                reduction_groups=groups,
                sm_allocation=structural.sm_allocation,
                inplace=structural.inplace,
            ),
            min_message_bytes=representative_message_bytes,
            max_message_bytes=representative_message_bytes,
        )

    result = optimize_simulated_grouping(
        chunk_count=chunks, contributions_per_chunk=remote_sources,
        message_bytes=representative_message_bytes, cost_model=cost_model, build=build,
        resource_limits=resource_limits, latency_limit_us=latency_limit_us,
    )
    return PairwiseRsConfig(
        chunks, result.groups, structural.sm_allocation, structural.inplace, result,
    )
