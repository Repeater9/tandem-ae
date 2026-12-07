"""Authoritative recursive-exchange executable schedule."""

from __future__ import annotations

from dataclasses import dataclass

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


@dataclass(frozen=True, slots=True)
class RecursiveExchangeConfig:
    chunk_count: int
    sm_allocation: int
    inplace: bool = False


def build_recursive_exchange(
    *,
    nranks: int,
    config: RecursiveExchangeConfig,
    min_message_bytes: int,
    max_message_bytes: int,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> Pipeline:
    """Build stage-major recursive-exchange AllReduce."""

    chunks = config.chunk_count
    if nranks < 2 or nranks & (nranks - 1):
        raise ValueError(
            "recursive exchange requires a power-of-two rank count"
        )
    if chunks <= 0:
        raise ValueError("chunk count must be positive")
    if chunks > 4:
        raise ValueError(
            "stage-major recursive exchange requires chunks <= "
            "connection depth"
        )
    if config.sm_allocation <= 0:
        raise ValueError("SM allocation must be positive")

    stages = nranks.bit_length() - 1
    transfers: list[Transfer] = []
    transfer_ids: dict[tuple[int, int, int], str] = {}
    for stage in range(stages):
        for chunk in range(chunks):
            for sender in range(nranks):
                receiver = sender ^ (1 << stage)
                transfer_id = (
                    f"recursive.s{stage}.c{chunk}."
                    f"r{sender}_to_r{receiver}"
                )
                transfer_ids[(stage, chunk, sender)] = transfer_id
                transfers.append(
                    Transfer(
                        id=transfer_id,
                        sender=sender,
                        receiver=receiver,
                        extent=NormalizedRange(chunk, 1, chunks),
                        source=(
                            input_range(chunk, 1, chunks)
                            if stage == 0
                            else scratch_range(chunk, 1, chunks)
                        ),
                        destination=recv_fifo(transfer_id),
                    )
                )

    rank_programs: list[RankProgram] = []
    for rank in range(nranks):
        first_stage = tuple(
            transfer_ids[(0, chunk, rank)]
            for chunk in range(chunks)
        )
        gpu_steps: list[GpuStep] = [
            GpuStep(
                id=f"rank{rank}.entry_publish",
                publish=first_stage,
            )
        ]
        proxy_transfers: list[str] = []
        for stage in range(stages):
            peer = rank ^ (1 << stage)
            final_stage = stage == stages - 1
            for chunk in range(chunks):
                outgoing = transfer_ids[(stage, chunk, rank)]
                incoming = transfer_ids[(stage, chunk, peer)]
                publish = (
                    ()
                    if final_stage
                    else (transfer_ids[(stage + 1, chunk, rank)],)
                )
                waits: list[str] = []
                if stage > 0 and not final_stage:
                    # This operation overwrites the Scratch value currently
                    # being read by the stage's outgoing CE transfer.
                    waits.append(outgoing)
                if config.inplace and final_stage:
                    # Output aliases Input. Preserve the stage-zero direct
                    # Input source until its CE read has completed.
                    waits.append(transfer_ids[(0, chunk, rank)])
                operation = PayloadOperation(
                    id=f"rank{rank}.stage{stage}.chunk{chunk}.reduce",
                    primitive="reduce",
                    sources=(
                        (
                            input_range(chunk, 1, chunks)
                            if stage == 0
                            else scratch_range(chunk, 1, chunks)
                        ),
                        recv_fifo(incoming),
                    ),
                    destinations=(
                        (
                            output_range(chunk, 1, chunks)
                            if final_stage
                            else scratch_range(chunk, 1, chunks)
                        ),
                    ),
                )
                gpu_steps.append(
                    GpuStep(
                        id=f"rank{rank}.stage{stage}.chunk{chunk}",
                        consume=(incoming,),
                        wait_send_completed=tuple(waits),
                        operations=(operation,),
                        publish=publish,
                    )
                )
                proxy_transfers.append(outgoing)
        rank_programs.append(
            RankProgram(
                rank=rank,
                gpu_steps=tuple(gpu_steps),
                proxy_transfers=tuple(proxy_transfers),
            )
        )

    minimum_multiple = chunks * buffer_alignment
    return Pipeline(
        name=(
            "allreduce_recursive_exchange"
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
            "template": "recursive_exchange",
            "chunk_count": chunks,
            "proxy_order": "stage_major",
            "inplace": config.inplace,
        },
    )
