"""Explicit chunk-major Pairwise ReduceScatter exchange phase."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from ....pipeline import (
    NormalizedRange,
    Transfer,
    input_range,
    recv_fifo,
)


@dataclass(frozen=True, slots=True)
class PairwiseReduceScatterPhase:
    transfers: tuple[Transfer, ...]
    outgoing: Mapping[int, tuple[str, ...]]
    incoming: Mapping[tuple[int, int], tuple[str, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "outgoing", MappingProxyType(dict(self.outgoing))
        )
        object.__setattr__(
            self, "incoming", MappingProxyType(dict(self.incoming))
        )


def build_pairwise_reduce_scatter_phase(
    *,
    nranks: int,
    chunk_count: int,
) -> PairwiseReduceScatterPhase:
    """Build chunk-major direct-input exchanges for owned output shards."""

    if nranks < 2:
        raise ValueError("pairwise ReduceScatter requires at least two ranks")
    if chunk_count <= 0:
        raise ValueError("chunk count must be positive")

    chunks = chunk_count
    total_units = nranks * chunks
    transfers: list[Transfer] = []
    outgoing: dict[int, list[str]] = {
        rank: [] for rank in range(nranks)
    }
    incoming: dict[tuple[int, int], list[str]] = {
        (rank, chunk): []
        for rank in range(nranks)
        for chunk in range(chunks)
    }
    for chunk in range(chunks):
        for distance in range(1, nranks):
            for sender in range(nranks):
                receiver = (sender + distance) % nranks
                transfer_id = (
                    f"pairwise.rs.c{chunk}.p{distance}."
                    f"r{sender}_to_r{receiver}"
                )
                region = NormalizedRange(
                    receiver * chunks + chunk, 1, total_units
                )
                transfers.append(
                    Transfer(
                        id=transfer_id,
                        sender=sender,
                        receiver=receiver,
                        extent=region,
                        source=input_range(
                            receiver * chunks + chunk,
                            1,
                            total_units,
                        ),
                        destination=recv_fifo(transfer_id),
                    )
                )
                outgoing[sender].append(transfer_id)
                incoming[(receiver, chunk)].append(transfer_id)

    return PairwiseReduceScatterPhase(
        transfers=tuple(transfers),
        outgoing={
            rank: tuple(ids) for rank, ids in outgoing.items()
        },
        incoming={
            key: tuple(ids) for key, ids in incoming.items()
        },
    )
