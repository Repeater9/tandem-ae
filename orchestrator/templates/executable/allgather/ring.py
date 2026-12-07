"""Explicit ring AllGather phase."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from ....pipeline import (
    GpuStep,
    NormalizedRange,
    Transfer,
    output_range,
)


@dataclass(frozen=True, slots=True)
class RingAllGatherPhase:
    transfers: tuple[Transfer, ...]
    first_outgoing: Mapping[int, tuple[str, ...]]
    control_steps: Mapping[int, tuple[GpuStep, ...]]
    proxy_transfers: Mapping[int, tuple[str, ...]]

    def __post_init__(self) -> None:
        for field_name in (
            "first_outgoing",
            "control_steps",
            "proxy_transfers",
        ):
            object.__setattr__(
                self,
                field_name,
                MappingProxyType(dict(getattr(self, field_name))),
            )


def build_ring_allgather_phase(
    *,
    nranks: int,
    chunk_count: int,
) -> RingAllGatherPhase:
    """Build the chunked first wave and full-shard forwarding waves."""

    if nranks < 2:
        raise ValueError("ring AllGather requires at least two ranks")
    if chunk_count <= 0:
        raise ValueError("chunk count must be positive")

    chunks = chunk_count
    total_units = nranks * chunks
    transfers: list[Transfer] = []
    first_ids: dict[tuple[int, int], str] = {}
    full_ids: dict[tuple[int, int], str] = {}

    for sender in range(nranks):
        receiver = (sender + 1) % nranks
        for chunk in range(chunks):
            transfer_id = (
                f"ring.ag.first.c{chunk}."
                f"r{sender}_to_r{receiver}"
            )
            first_ids[(sender, chunk)] = transfer_id
            region = NormalizedRange(
                sender * chunks + chunk, 1, total_units
            )
            transfers.append(
                Transfer(
                    id=transfer_id,
                    sender=sender,
                    receiver=receiver,
                    extent=region,
                    source=output_range(
                        sender * chunks + chunk, 1, total_units
                    ),
                    destination=output_range(
                        sender * chunks + chunk, 1, total_units
                    ),
                )
            )
        for wave in range(1, nranks - 1):
            owner = (sender - wave) % nranks
            transfer_id = (
                f"ring.ag.wave{wave}.owner{owner}."
                f"r{sender}_to_r{receiver}"
            )
            full_ids[(sender, wave)] = transfer_id
            region = NormalizedRange(
                owner * chunks, chunks, total_units
            )
            transfers.append(
                Transfer(
                    id=transfer_id,
                    sender=sender,
                    receiver=receiver,
                    extent=region,
                    source=output_range(
                        owner * chunks, chunks, total_units
                    ),
                    destination=output_range(
                        owner * chunks, chunks, total_units
                    ),
                )
            )

    first_outgoing: dict[int, tuple[str, ...]] = {}
    control_steps: dict[int, tuple[GpuStep, ...]] = {}
    proxy_transfers: dict[int, tuple[str, ...]] = {}
    for rank in range(nranks):
        previous = (rank - 1) % nranks
        first_outgoing[rank] = tuple(
            first_ids[(rank, chunk)] for chunk in range(chunks)
        )
        steps: list[GpuStep] = []
        for chunk in range(chunks):
            publish = (
                (full_ids[(rank, 1)],)
                if nranks > 2 and chunk == chunks - 1
                else ()
            )
            steps.append(
                GpuStep(
                    id=f"rank{rank}.ag.first.chunk{chunk}",
                    consume=(first_ids[(previous, chunk)],),
                    publish=publish,
                )
            )
        for distance in range(2, nranks):
            incoming = full_ids[(previous, distance - 1)]
            publish = (
                (full_ids[(rank, distance)],)
                if distance < nranks - 1
                else ()
            )
            steps.append(
                GpuStep(
                    id=f"rank{rank}.ag.wave{distance}",
                    consume=(incoming,),
                    publish=publish,
                )
            )
        control_steps[rank] = tuple(steps)
        proxy_transfers[rank] = (
            first_outgoing[rank]
            + tuple(
                full_ids[(rank, wave)]
                for wave in range(1, nranks - 1)
            )
        )

    return RingAllGatherPhase(
        transfers=tuple(transfers),
        first_outgoing=first_outgoing,
        control_steps=control_steps,
        proxy_transfers=proxy_transfers,
    )
