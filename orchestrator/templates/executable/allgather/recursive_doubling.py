"""Explicit recursive-doubling AllGather phase."""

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
class RecursiveDoublingAllGatherPhase:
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


def build_recursive_doubling_allgather_phase(
    *,
    nranks: int,
    chunk_count: int,
) -> RecursiveDoublingAllGatherPhase:
    """Build a chunked XOR-1 wave followed by doubled full ranges."""

    if nranks < 2 or nranks & (nranks - 1):
        raise ValueError(
            "recursive-doubling AllGather requires power-of-two ranks"
        )
    if chunk_count <= 0:
        raise ValueError("chunk count must be positive")

    chunks = chunk_count
    total_units = nranks * chunks
    transfers: list[Transfer] = []
    first_ids: dict[tuple[int, int], str] = {}
    stage_ids: dict[tuple[int, int], str] = {}
    for sender in range(nranks):
        first_peer = sender ^ 1
        for chunk in range(chunks):
            transfer_id = (
                f"recursive_doubling.ag.first.c{chunk}."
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
        owned = 2
        while owned < nranks:
            peer = sender ^ owned
            owner_base = sender & ~(owned - 1)
            transfer_id = (
                f"recursive_doubling.ag.owned{owned}."
                f"base{owner_base}.r{sender}_to_r{peer}"
            )
            stage_ids[(sender, owned)] = transfer_id
            region = NormalizedRange(
                owner_base * chunks,
                owned * chunks,
                total_units,
            )
            transfers.append(
                Transfer(
                    id=transfer_id,
                    sender=sender,
                    receiver=peer,
                    extent=region,
                    source=output_range(
                        owner_base * chunks,
                        owned * chunks,
                        total_units,
                    ),
                    destination=output_range(
                        owner_base * chunks,
                        owned * chunks,
                        total_units,
                    ),
                )
            )
            owned *= 2

    producer_publications: dict[
        int, tuple[tuple[str, ...], ...]
    ] = {}
    control_steps: dict[int, tuple[GpuStep, ...]] = {}
    proxy_transfers: dict[int, tuple[str, ...]] = {}
    for rank in range(nranks):
        publications: list[tuple[str, ...]] = []
        for chunk in range(chunks):
            publications.append((first_ids[(rank, chunk)],))
        producer_publications[rank] = tuple(publications)

        first_peer = rank ^ 1
        steps: list[GpuStep] = []
        for chunk in range(chunks):
            publish = (
                (stage_ids[(rank, 2)],)
                if nranks > 2 and chunk == chunks - 1
                else ()
            )
            steps.append(
                GpuStep(
                    id=f"rank{rank}.ag.first.chunk{chunk}",
                    consume=(first_ids[(first_peer, chunk)],),
                    publish=publish,
                )
            )
        owned = 2
        while owned < nranks:
            peer = rank ^ owned
            next_owned = owned * 2
            publish = (
                (stage_ids[(rank, next_owned)],)
                if next_owned < nranks
                else ()
            )
            steps.append(
                GpuStep(
                    id=f"rank{rank}.ag.owned{owned}.complete",
                    consume=(stage_ids[(peer, owned)],),
                    publish=publish,
                )
            )
            owned = next_owned
        control_steps[rank] = tuple(steps)
        later = []
        owned = 2
        while owned < nranks:
            later.append(stage_ids[(rank, owned)])
            owned *= 2
        proxy_transfers[rank] = tuple(
            first_ids[(rank, chunk)] for chunk in range(chunks)
        ) + tuple(later)

    return RecursiveDoublingAllGatherPhase(
        transfers=tuple(transfers),
        producer_publications=producer_publications,
        control_steps=control_steps,
        proxy_transfers=proxy_transfers,
    )
