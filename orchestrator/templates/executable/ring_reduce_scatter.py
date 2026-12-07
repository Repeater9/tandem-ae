"""Authoritative Ring-RS plus Ring-AG executable schedule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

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
    send_fifo,
)
from .allgather import (
    build_pairwise_allgather_phase,
    build_recursive_doubling_allgather_phase,
    build_ring_allgather_phase,
)
from .reduce_scatter import build_ring_reduce_scatter_phase


@dataclass(frozen=True, slots=True)
class RingRsRingAgConfig:
    chunk_count: int
    sm_allocation: int
    inplace: bool = False


@dataclass(frozen=True, slots=True)
class RingRsPairwiseAgConfig:
    chunk_count: int
    sm_allocation: int
    inplace: bool = False


@dataclass(frozen=True, slots=True)
class RingRsRecursiveDoublingAgConfig:
    chunk_count: int
    sm_allocation: int
    inplace: bool = False


@dataclass(frozen=True, slots=True)
class RingReduceScatterConfig:
    chunk_count: int
    sm_allocation: int


def _build_ring_rs_allgather(
    *,
    nranks: int,
    chunk_count: int,
    sm_allocation: int,
    inplace: bool,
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
    """Compose one specific Ring-RS plus AllGather executable template."""

    chunks = chunk_count
    if nranks < 2:
        raise ValueError("ring AllReduce requires at least two ranks")
    if chunks <= 0:
        raise ValueError("chunk count must be positive")
    if chunks > 4:
        raise ValueError(
            "stage-major ring requires chunks <= connection depth"
        )
    if sm_allocation <= 0:
        raise ValueError("SM allocation must be positive")

    total_units = nranks * chunks
    reduce_scatter = build_ring_reduce_scatter_phase(
        nranks=nranks,
        chunk_count=chunks,
    )
    rs_ids = reduce_scatter.transfer_ids
    rank_programs: list[RankProgram] = []
    for rank in range(nranks):
        previous = (rank - 1) % nranks
        first_wave = tuple(
            rs_ids[(0, chunk, rank)] for chunk in range(chunks)
        )
        gpu_steps: list[GpuStep] = [
            GpuStep(
                id=f"rank{rank}.entry_publish",
                publish=first_wave,
            )
        ]
        proxy_transfers: list[str] = []
        for wave in range(nranks - 1):
            final_wave = wave == nranks - 2
            owner = (rank - wave - 2) % nranks
            for chunk in range(chunks):
                incoming = rs_ids[(wave, chunk, previous)]
                outgoing = (
                    producer_publications[rank][chunk]
                    if final_wave
                    else (rs_ids[(wave + 1, chunk, rank)],)
                )
                operation = PayloadOperation(
                    id=f"rank{rank}.rs.wave{wave}.chunk{chunk}.reduce",
                    primitive="reduce",
                    sources=(
                        input_range(
                            owner * chunks + chunk,
                            1,
                            total_units,
                        ),
                        recv_fifo(incoming),
                    ),
                    destinations=(
                        output_range(
                            rank * chunks + chunk,
                            1,
                            total_units,
                        )
                        if final_wave
                        else send_fifo(outgoing[0]),
                    ),
                )
                gpu_steps.append(
                    GpuStep(
                        id=f"rank{rank}.rs.wave{wave}.chunk{chunk}",
                        consume=(incoming,),
                        operations=(operation,),
                        publish=outgoing,
                    )
                )
                proxy_transfers.append(
                    rs_ids[(wave, chunk, rank)]
                )
        gpu_steps.extend(allgather_control_steps[rank])
        proxy_transfers.extend(allgather_proxy_transfers[rank])
        rank_programs.append(
            RankProgram(
                rank=rank,
                gpu_steps=tuple(gpu_steps),
                proxy_transfers=tuple(proxy_transfers),
            )
        )

    minimum_multiple = nranks * chunks * buffer_alignment
    return Pipeline(
        name=(
            f"allreduce_ring_rs_{allgather_topology}_ag"
            f"_np{nranks}_m{sm_allocation}_k{chunks}_"
            f"{'inplace' if inplace else 'out_of_place'}"
        ),
        collective="allreduce",
        aliasing=Aliasing.EXACT if inplace else Aliasing.DISJOINT,
        nranks=nranks,
        num_blocks=sm_allocation,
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
            "template": f"ring_rs_{allgather_topology}_ag",
            "chunk_count": chunks,
            "rs_proxy_order": "stage_major",
            "first_ag_wave": "chunked",
            "later_ag_waves": "full_shard",
            "allgather_topology": allgather_topology,
            "inplace": inplace,
        },
    )


def build_ring_rs_ring_ag(
    *,
    nranks: int,
    config: RingRsRingAgConfig,
    min_message_bytes: int,
    max_message_bytes: int,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> Pipeline:
    """Build stage-major Ring ReduceScatter followed by Ring AllGather."""

    allgather = build_ring_allgather_phase(
        nranks=nranks,
        chunk_count=config.chunk_count,
    )
    producer_publications = {
        rank: tuple((transfer,) for transfer in outgoing)
        for rank, outgoing in allgather.first_outgoing.items()
    }
    return _build_ring_rs_allgather(
        nranks=nranks,
        chunk_count=config.chunk_count,
        sm_allocation=config.sm_allocation,
        inplace=config.inplace,
        allgather_topology="ring",
        allgather_transfers=allgather.transfers,
        producer_publications=producer_publications,
        allgather_control_steps=allgather.control_steps,
        allgather_proxy_transfers=allgather.proxy_transfers,
        min_message_bytes=min_message_bytes,
        max_message_bytes=max_message_bytes,
        threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
    )


def build_ring_rs_pairwise_ag(
    *,
    nranks: int,
    config: RingRsPairwiseAgConfig,
    min_message_bytes: int,
    max_message_bytes: int,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> Pipeline:
    """Build stage-major Ring ReduceScatter plus direct Pairwise AllGather."""

    allgather = build_pairwise_allgather_phase(
        nranks=nranks,
        chunk_count=config.chunk_count,
    )
    return _build_ring_rs_allgather(
        nranks=nranks,
        chunk_count=config.chunk_count,
        sm_allocation=config.sm_allocation,
        inplace=config.inplace,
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


def build_ring_rs_recursive_doubling_ag(
    *,
    nranks: int,
    config: RingRsRecursiveDoublingAgConfig,
    min_message_bytes: int,
    max_message_bytes: int,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> Pipeline:
    """Build Ring ReduceScatter plus Recursive-doubling AllGather."""

    allgather = build_recursive_doubling_allgather_phase(
        nranks=nranks,
        chunk_count=config.chunk_count,
    )
    return _build_ring_rs_allgather(
        nranks=nranks,
        chunk_count=config.chunk_count,
        sm_allocation=config.sm_allocation,
        inplace=config.inplace,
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


def build_ring_reduce_scatter(
    *,
    nranks: int,
    config: RingReduceScatterConfig,
    min_message_bytes: int,
    max_message_bytes: int,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> Pipeline:
    """Build out-of-place standalone stage-major Ring ReduceScatter."""

    chunks = config.chunk_count
    if config.sm_allocation <= 0:
        raise ValueError("SM allocation must be positive")
    reduce_scatter = build_ring_reduce_scatter_phase(
        nranks=nranks,
        chunk_count=chunks,
    )
    total_units = nranks * chunks
    rank_programs: list[RankProgram] = []
    for rank in range(nranks):
        previous = (rank - 1) % nranks
        steps: list[GpuStep] = [
            GpuStep(
                id=f"rank{rank}.entry_publish",
                publish=tuple(
                    reduce_scatter.transfer_ids[(0, chunk, rank)]
                    for chunk in range(chunks)
                ),
            )
        ]
        proxy_transfers: list[str] = []
        for wave in range(nranks - 1):
            final_wave = wave == nranks - 2
            owner = (rank - wave - 2) % nranks
            for chunk in range(chunks):
                incoming = reduce_scatter.transfer_ids[
                    (wave, chunk, previous)
                ]
                outgoing = (
                    None
                    if final_wave
                    else reduce_scatter.transfer_ids[
                        (wave + 1, chunk, rank)
                    ]
                )
                operation = PayloadOperation(
                    id=f"rank{rank}.rs.wave{wave}.chunk{chunk}.reduce",
                    primitive="reduce",
                    sources=(
                        input_range(
                            owner * chunks + chunk,
                            1,
                            total_units,
                        ),
                        recv_fifo(incoming),
                    ),
                    destinations=(
                        output_range(chunk, 1, chunks)
                        if final_wave
                        else send_fifo(outgoing),
                    ),
                )
                steps.append(
                    GpuStep(
                        id=f"rank{rank}.rs.wave{wave}.chunk{chunk}",
                        consume=(incoming,),
                        operations=(operation,),
                        publish=(() if outgoing is None else (outgoing,)),
                    )
                )
                proxy_transfers.append(
                    reduce_scatter.transfer_ids[(wave, chunk, rank)]
                )
        rank_programs.append(
            RankProgram(
                rank=rank,
                gpu_steps=tuple(steps),
                proxy_transfers=tuple(proxy_transfers),
            )
        )
    return Pipeline(
        name=(
            f"reduce_scatter_ring_np{nranks}"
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
            "template": "ring_reduce_scatter",
            "chunk_count": chunks,
            "rs_proxy_order": "stage_major",
            "inplace": False,
        },
    )
