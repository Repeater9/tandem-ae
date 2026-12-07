"""Explicit stage-major Ring ReduceScatter phase."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from ....pipeline import (
    NormalizedRange,
    Transfer,
    input_range,
    recv_fifo,
    send_fifo,
)


@dataclass(frozen=True, slots=True)
class RingReduceScatterPhase:
    transfers: tuple[Transfer, ...]
    transfer_ids: Mapping[tuple[int, int, int], str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "transfer_ids",
            MappingProxyType(dict(self.transfer_ids)),
        )


def build_ring_reduce_scatter_phase(
    *,
    nranks: int,
    chunk_count: int,
) -> RingReduceScatterPhase:
    """Build transfer identities for a stage-major Ring ReduceScatter."""

    if nranks < 2:
        raise ValueError("ring ReduceScatter requires at least two ranks")
    if chunk_count <= 0:
        raise ValueError("chunk count must be positive")
    if chunk_count > 4:
        raise ValueError(
            "stage-major ring requires chunks <= connection depth"
        )

    chunks = chunk_count
    total_units = nranks * chunks
    transfer_ids: dict[tuple[int, int, int], str] = {}
    transfers: list[Transfer] = []
    for wave in range(nranks - 1):
        for chunk in range(chunks):
            for sender in range(nranks):
                receiver = (sender + 1) % nranks
                owner = (sender - wave - 1) % nranks
                transfer_id = (
                    f"ring.rs.wave{wave}.owner{owner}.c{chunk}."
                    f"r{sender}_to_r{receiver}"
                )
                transfer_ids[(wave, chunk, sender)] = transfer_id
                region = NormalizedRange(
                    owner * chunks + chunk, 1, total_units
                )
                transfers.append(
                    Transfer(
                        id=transfer_id,
                        sender=sender,
                        receiver=receiver,
                        extent=region,
                        source=(
                            input_range(
                                owner * chunks + chunk,
                                1,
                                total_units,
                            )
                            if wave == 0
                            else send_fifo(transfer_id)
                        ),
                        destination=recv_fifo(transfer_id),
                    )
                )
    return RingReduceScatterPhase(
        transfers=tuple(transfers),
        transfer_ids=transfer_ids,
    )
