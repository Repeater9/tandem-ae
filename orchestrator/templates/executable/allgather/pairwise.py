"""Explicit direct-pairwise AllGather phase."""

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
class PairwiseAllGatherPhase:
    transfers: tuple[Transfer, ...]
    producer_publications: Mapping[
        int, tuple[tuple[str, ...], ...]
    ]
    control_steps: Mapping[int, tuple[GpuStep, ...]]
    proxy_transfers: Mapping[int, tuple[str, ...]]

    def __post_init__(self) -> None:
        for field_name in (
            "producer_publications",
            "control_steps",
            "proxy_transfers",
        ):
            object.__setattr__(
                self,
                field_name,
                MappingProxyType(dict(getattr(self, field_name))),
            )


def build_pairwise_allgather_phase(
    *,
    nranks: int,
    chunk_count: int,
) -> PairwiseAllGatherPhase:
    """Build a chunked first peer wave and direct full-shard later waves."""

    if nranks < 2:
        raise ValueError("pairwise AllGather requires at least two ranks")
    if chunk_count <= 0:
        raise ValueError("chunk count must be positive")

    chunks = chunk_count
    total_units = nranks * chunks
    transfers: list[Transfer] = []
    first_ids: dict[tuple[int, int], str] = {}
    full_ids: dict[tuple[int, int], str] = {}
    for sender in range(nranks):
        first_peer = (sender + 1) % nranks
        for chunk in range(chunks):
            transfer_id = (
                f"pairwise.ag.first.c{chunk}."
                f"r{sender}_to_r{first_peer}"
            )
            first_ids[(sender, chunk)] = transfer_id
            region = NormalizedRange(
                sender * chunks + chunk, 1, total_units
            )
            transfers.append(
                Transfer(
                    id=transfer_id,
                    sender=sender,
                    receiver=first_peer,
                    extent=region,
                    source=output_range(
                        sender * chunks + chunk, 1, total_units
                    ),
                    destination=output_range(
                        sender * chunks + chunk, 1, total_units
                    ),
                )
            )
        for distance in range(2, nranks):
            peer = (sender + distance) % nranks
            transfer_id = (
                f"pairwise.ag.wave{distance - 1}."
                f"r{sender}_to_r{peer}"
            )
            full_ids[(sender, distance)] = transfer_id
            region = NormalizedRange(
                sender * chunks, chunks, total_units
            )
            transfers.append(
                Transfer(
                    id=transfer_id,
                    sender=sender,
                    receiver=peer,
                    extent=region,
                    source=output_range(
                        sender * chunks, chunks, total_units
                    ),
                    destination=output_range(
                        sender * chunks, chunks, total_units
                    ),
                )
            )

    producer_publications: dict[
        int, tuple[tuple[str, ...], ...]
    ] = {}
    control_steps: dict[int, tuple[GpuStep, ...]] = {}
    proxy_transfers: dict[int, tuple[str, ...]] = {}
    for rank in range(nranks):
        publications: list[tuple[str, ...]] = []
        for chunk in range(chunks):
            outgoing = [first_ids[(rank, chunk)]]
            if chunk == chunks - 1:
                outgoing.extend(
                    full_ids[(rank, distance)]
                    for distance in range(2, nranks)
                )
            publications.append(tuple(outgoing))
        producer_publications[rank] = tuple(publications)

        previous = (rank - 1) % nranks
        steps = [
            GpuStep(
                id=f"rank{rank}.ag.first.chunk{chunk}",
                consume=(first_ids[(previous, chunk)],),
            )
            for chunk in range(chunks)
        ]
        later_incoming = tuple(
            full_ids[((rank - distance) % nranks, distance)]
            for distance in range(2, nranks)
        )
        if later_incoming:
            steps.append(
                GpuStep(
                    id=f"rank{rank}.ag.later.complete",
                    consume=later_incoming,
                )
            )
        control_steps[rank] = tuple(steps)
        proxy_transfers[rank] = tuple(
            first_ids[(rank, chunk)] for chunk in range(chunks)
        ) + tuple(
            full_ids[(rank, distance)]
            for distance in range(2, nranks)
        )

    return PairwiseAllGatherPhase(
        transfers=tuple(transfers),
        producer_publications=producer_publications,
        control_steps=control_steps,
        proxy_transfers=proxy_transfers,
    )
