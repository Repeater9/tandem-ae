"""Authoritative size-parameterized CE collective pipeline.

Templates produce this rank-explicit GPU/proxy program.  The simulator expands
it into its timing DAG and the v2 writer serializes it directly; neither path
is allowed to reconstruct an algorithm from template configuration fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Iterable, Mapping


class PipelineError(ValueError):
    """Raised when an executable pipeline violates the v2 contract."""


class BufferKind(str, Enum):
    INPUT = "input"
    OUTPUT = "output"
    SCRATCH = "scratch"
    SEND_FIFO = "send_fifo"
    RECV_FIFO = "recv_fifo"


class Aliasing(str, Enum):
    DISJOINT = "disjoint"
    EXACT = "exact"


@dataclass(frozen=True, slots=True)
class MessageSizeConstraints:
    min_bytes: int
    max_bytes: int
    multiple_of: int

    def __post_init__(self) -> None:
        if self.min_bytes <= 0:
            raise PipelineError("minimum message size must be positive")
        if self.max_bytes < self.min_bytes:
            raise PipelineError(
                "maximum message size must not precede minimum"
            )
        if self.multiple_of <= 0:
            raise PipelineError("message-size multiple must be positive")

    def validate(self, message_bytes: int) -> None:
        if not self.min_bytes <= message_bytes <= self.max_bytes:
            raise PipelineError(
                f"message size {message_bytes} is outside "
                f"[{self.min_bytes}, {self.max_bytes}]"
            )
        if message_bytes % self.multiple_of:
            raise PipelineError(
                f"message size {message_bytes} is not divisible by "
                f"{self.multiple_of}"
            )


@dataclass(frozen=True, slots=True)
class NormalizedRange:
    """One contiguous range expressed as fractions of a logical buffer."""

    offset_units: int
    length_units: int
    total_units: int

    def __post_init__(self) -> None:
        if self.offset_units < 0:
            raise PipelineError("range offset must be non-negative")
        if self.length_units <= 0:
            raise PipelineError("range length must be positive")
        if self.total_units <= 0:
            raise PipelineError("range denominator must be positive")
        if self.offset_units + self.length_units > self.total_units:
            raise PipelineError("normalized range exceeds its buffer")

    def bind(self, buffer_bytes: int, *, alignment: int) -> "BoundRange":
        if buffer_bytes <= 0:
            raise PipelineError("bound buffer size must be positive")
        if alignment <= 0:
            raise PipelineError("buffer alignment must be positive")
        if buffer_bytes % self.total_units:
            raise PipelineError(
                f"{buffer_bytes} bytes cannot be divided into "
                f"{self.total_units} normalized units"
            )
        unit_bytes = buffer_bytes // self.total_units
        offset_bytes = self.offset_units * unit_bytes
        length_bytes = self.length_units * unit_bytes
        if offset_bytes % alignment or length_bytes % alignment:
            raise PipelineError(
                f"bound range [{offset_bytes}, {offset_bytes + length_bytes}) "
                f"is not {alignment}-byte aligned"
            )
        return BoundRange(offset_bytes, length_bytes)


@dataclass(frozen=True, slots=True)
class BoundRange:
    offset_bytes: int
    length_bytes: int


@dataclass(frozen=True, slots=True)
class BufferRef:
    kind: BufferKind
    region: NormalizedRange | None = None
    transfer_id: str | None = None

    def __post_init__(self) -> None:
        fifo = self.kind in (BufferKind.SEND_FIFO, BufferKind.RECV_FIFO)
        if fifo:
            if self.region is not None:
                raise PipelineError(
                    f"{self.kind.value} references cannot contain a range"
                )
            if not self.transfer_id:
                raise PipelineError(
                    f"{self.kind.value} references require a transfer identity"
                )
        elif self.region is None or self.transfer_id is not None:
            raise PipelineError(
                f"{self.kind.value} references require a range and no transfer identity"
            )


@dataclass(frozen=True, slots=True)
class PayloadOperation:
    """One ordered GPU payload operation inside a GPU step."""

    id: str
    primitive: str
    sources: tuple[BufferRef, ...]
    destinations: tuple[BufferRef, ...]

    def __post_init__(self) -> None:
        if not self.id:
            raise PipelineError("payload operation ID must not be empty")
        if self.primitive not in ("copy", "reduce"):
            raise PipelineError(
                f"operation {self.id}: unsupported primitive {self.primitive!r}"
            )
        if not self.sources or not self.destinations:
            raise PipelineError(
                f"operation {self.id}: sources and destinations must be non-empty"
            )
        if self.primitive == "copy" and len(self.sources) != 1:
            raise PipelineError(
                f"operation {self.id}: copy requires exactly one source"
            )
        if self.primitive == "reduce" and len(self.sources) < 2:
            raise PipelineError(
                f"operation {self.id}: reduction requires at least two sources"
            )
        object.__setattr__(self, "sources", tuple(self.sources))
        object.__setattr__(self, "destinations", tuple(self.destinations))


@dataclass(frozen=True, slots=True)
class GpuStep:
    id: str
    consume: tuple[str, ...] = ()
    wait_send_completed: tuple[str, ...] = ()
    operations: tuple[PayloadOperation, ...] = ()
    publish: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.id:
            raise PipelineError("GPU step ID must not be empty")
        for field_name in ("consume", "wait_send_completed", "publish"):
            values = tuple(getattr(self, field_name))
            if any(not value for value in values):
                raise PipelineError(
                    f"GPU step {self.id}: {field_name} contains an empty transfer ID"
                )
            if len(values) != len(set(values)):
                raise PipelineError(
                    f"GPU step {self.id}: {field_name} contains duplicates"
                )
            object.__setattr__(self, field_name, values)
        object.__setattr__(self, "operations", tuple(self.operations))


@dataclass(frozen=True, slots=True)
class Transfer:
    id: str
    sender: int
    receiver: int
    extent: NormalizedRange
    source: BufferRef
    destination: BufferRef

    def __post_init__(self) -> None:
        if not self.id:
            raise PipelineError("transfer ID must not be empty")
        if self.sender < 0 or self.receiver < 0 or self.sender == self.receiver:
            raise PipelineError(
                f"transfer {self.id}: sender and receiver must be distinct ranks"
            )
        if self.source.kind is BufferKind.RECV_FIFO:
            raise PipelineError(
                f"transfer {self.id}: RecvFifo cannot be a CE source"
            )
        if self.destination.kind is BufferKind.SEND_FIFO:
            raise PipelineError(
                f"transfer {self.id}: SendFifo cannot be a CE destination"
            )
        if self.source.kind is BufferKind.SEND_FIFO:
            if self.source.transfer_id != self.id:
                raise PipelineError(
                    f"transfer {self.id}: SendFifo identity must match the transfer"
                )
        if self.destination.kind is BufferKind.RECV_FIFO:
            if self.destination.transfer_id != self.id:
                raise PipelineError(
                    f"transfer {self.id}: RecvFifo identity must match the transfer"
                )


@dataclass(frozen=True, slots=True)
class RankProgram:
    rank: int
    gpu_steps: tuple[GpuStep, ...]
    proxy_transfers: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.rank < 0:
            raise PipelineError("rank must be non-negative")
        if not self.gpu_steps:
            raise PipelineError(
                f"rank {self.rank}: GPU program must not be empty"
            )
        if len(self.proxy_transfers) != len(set(self.proxy_transfers)):
            raise PipelineError(
                f"rank {self.rank}: proxy transfer order contains duplicates"
            )
        object.__setattr__(self, "gpu_steps", tuple(self.gpu_steps))
        object.__setattr__(self, "proxy_transfers", tuple(self.proxy_transfers))


@dataclass(frozen=True, slots=True)
class Pipeline:
    name: str
    collective: str
    aliasing: Aliasing
    nranks: int
    num_blocks: int
    num_threads_per_block: int
    buffer_alignment: int
    message_sizes: MessageSizeConstraints
    transfers: tuple[Transfer, ...]
    rank_programs: tuple[RankProgram, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    _transfers_by_id: Mapping[str, Transfer] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "transfers", tuple(self.transfers))
        object.__setattr__(self, "rank_programs", tuple(self.rank_programs))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        self.validate()
        object.__setattr__(self, "_transfers_by_id", MappingProxyType(
            {transfer.id: transfer for transfer in self.transfers}
        ))

    @property
    def transfer_map(self) -> Mapping[str, Transfer]:
        return self._transfers_by_id

    @property
    def rank_map(self) -> Mapping[int, RankProgram]:
        return MappingProxyType(
            {program.rank: program for program in self.rank_programs}
        )

    def validate(self) -> None:
        if not self.name:
            raise PipelineError("pipeline name must not be empty")
        if self.collective not in ("allreduce", "reducescatter", "allgather"):
            raise PipelineError(
                f"unsupported collective {self.collective!r}"
            )
        if self.nranks < 1 or self.nranks > 32:
            raise PipelineError("rank count must be in [1, 32]")
        if not 1 <= self.num_blocks <= 64:
            raise PipelineError("block count must be in [1, 64]")
        if (
            not 32 <= self.num_threads_per_block <= 512
            or self.num_threads_per_block % 32
        ):
            raise PipelineError(
                "threads per block must be a warp multiple in [32, 512]"
            )
        if self.buffer_alignment < 16 or self.buffer_alignment % 16:
            raise PipelineError(
                "buffer alignment must be a multiple of 16"
            )

        transfer_map: dict[str, Transfer] = {}
        for transfer in self.transfers:
            if transfer.id in transfer_map:
                raise PipelineError(
                    f"duplicate transfer identity {transfer.id}"
                )
            if transfer.sender >= self.nranks or transfer.receiver >= self.nranks:
                raise PipelineError(
                    f"transfer {transfer.id}: endpoint exceeds rank count"
                )
            transfer_map[transfer.id] = transfer

        rank_map: dict[int, RankProgram] = {}
        step_ids: set[str] = set()
        operation_ids: set[str] = set()
        publishers: dict[str, list[tuple[int, str]]] = {
            transfer_id: [] for transfer_id in transfer_map
        }
        consumers: dict[str, list[tuple[int, str]]] = {
            transfer_id: [] for transfer_id in transfer_map
        }
        proxy_owners: dict[str, list[int]] = {
            transfer_id: [] for transfer_id in transfer_map
        }
        publish_steps: dict[str, tuple[int, int]] = {}
        consume_steps: dict[str, tuple[int, int]] = {}

        for program in self.rank_programs:
            if program.rank >= self.nranks or program.rank in rank_map:
                raise PipelineError(
                    "rank programs must have unique dense rank IDs"
                )
            rank_map[program.rank] = program
            for transfer_id in program.proxy_transfers:
                transfer = transfer_map.get(transfer_id)
                if transfer is None:
                    raise PipelineError(
                        f"rank {program.rank}: unknown proxy transfer {transfer_id}"
                    )
                if transfer.sender != program.rank:
                    raise PipelineError(
                        f"rank {program.rank}: proxy transfer {transfer_id} belongs "
                        f"to sender rank {transfer.sender}"
                    )
                proxy_owners[transfer_id].append(program.rank)

            for step_index, step in enumerate(program.gpu_steps):
                if step.id in step_ids:
                    raise PipelineError(
                        f"duplicate global GPU step identity {step.id}"
                    )
                step_ids.add(step.id)
                for transfer_id in step.publish:
                    transfer = transfer_map.get(transfer_id)
                    if transfer is None:
                        raise PipelineError(
                            f"GPU step {step.id}: unknown published transfer "
                            f"{transfer_id}"
                        )
                    if transfer.sender != program.rank:
                        raise PipelineError(
                            f"GPU step {step.id}: transfer {transfer_id} is sent by "
                            f"rank {transfer.sender}"
                        )
                    publishers[transfer_id].append((program.rank, step.id))
                    publish_steps[transfer_id] = (program.rank, step_index)
                for transfer_id in step.consume:
                    transfer = transfer_map.get(transfer_id)
                    if transfer is None:
                        raise PipelineError(
                            f"GPU step {step.id}: unknown consumed transfer "
                            f"{transfer_id}"
                        )
                    if transfer.receiver != program.rank:
                        raise PipelineError(
                            f"GPU step {step.id}: transfer {transfer_id} is received "
                            f"by rank {transfer.receiver}"
                        )
                    consumers[transfer_id].append((program.rank, step.id))
                    consume_steps[transfer_id] = (program.rank, step_index)
                for transfer_id in step.wait_send_completed:
                    transfer = transfer_map.get(transfer_id)
                    if transfer is None:
                        raise PipelineError(
                            f"GPU step {step.id}: unknown send-completion transfer "
                            f"{transfer_id}"
                        )
                    if transfer.sender != program.rank:
                        raise PipelineError(
                            f"GPU step {step.id}: send-completion transfer "
                            f"{transfer_id} belongs to rank {transfer.sender}"
                        )
                    published_at = publish_steps.get(transfer_id)
                    if (
                        published_at is None
                        or published_at[0] != program.rank
                        or published_at[1] >= step_index
                    ):
                        raise PipelineError(
                            f"GPU step {step.id}: send-completion transfer "
                            f"{transfer_id} must be published by an earlier step"
                        )
                for operation in step.operations:
                    if operation.id in operation_ids:
                        raise PipelineError(
                            f"duplicate payload operation identity {operation.id}"
                        )
                    operation_ids.add(operation.id)
                    self._validate_operation_refs(
                        program.rank, step, operation, transfer_map
                    )

        if set(rank_map) != set(range(self.nranks)):
            raise PipelineError(
                "rank programs must contain every dense rank ID"
            )

        for transfer_id in transfer_map:
            if len(publishers[transfer_id]) != 1:
                raise PipelineError(
                    f"transfer {transfer_id}: expected exactly one publication, "
                    f"found {len(publishers[transfer_id])}"
                )
            if len(consumers[transfer_id]) != 1:
                raise PipelineError(
                    f"transfer {transfer_id}: expected exactly one consumption, "
                    f"found {len(consumers[transfer_id])}"
                )
            if len(proxy_owners[transfer_id]) != 1:
                raise PipelineError(
                    f"transfer {transfer_id}: expected exactly one proxy command, "
                    f"found {len(proxy_owners[transfer_id])}"
                )

        for sender in range(self.nranks):
            proxy_by_peer: dict[int, list[str]] = {}
            for transfer_id in rank_map[sender].proxy_transfers:
                receiver = transfer_map[transfer_id].receiver
                proxy_by_peer.setdefault(receiver, []).append(transfer_id)

            published_by_peer: dict[int, list[str]] = {}
            for step in rank_map[sender].gpu_steps:
                for transfer_id in step.publish:
                    receiver = transfer_map[transfer_id].receiver
                    published_by_peer.setdefault(receiver, []).append(transfer_id)
            if published_by_peer != proxy_by_peer:
                raise PipelineError(
                    f"rank {sender}: per-peer publication order must match "
                    "proxy transfer order"
                )

            for receiver, expected in proxy_by_peer.items():
                consumed = [
                    transfer_id
                    for step in rank_map[receiver].gpu_steps
                    for transfer_id in step.consume
                    if transfer_map[transfer_id].sender == sender
                ]
                if consumed != expected:
                    raise PipelineError(
                        f"connection {sender}->{receiver}: receive consumption "
                        "order must match proxy transfer order"
                    )

    @staticmethod
    def _validate_operation_refs(
        rank: int,
        step: GpuStep,
        operation: PayloadOperation,
        transfers: Mapping[str, Transfer],
    ) -> None:
        consumed = set(step.consume)
        published = set(step.publish)
        for reference in operation.sources:
            if reference.kind is BufferKind.RECV_FIFO:
                assert reference.transfer_id is not None
                transfer = transfers.get(reference.transfer_id)
                if transfer is None or transfer.receiver != rank:
                    raise PipelineError(
                        f"operation {operation.id}: invalid RecvFifo transfer "
                        f"{reference.transfer_id}"
                    )
                if reference.transfer_id not in consumed:
                    raise PipelineError(
                        f"operation {operation.id}: RecvFifo transfer "
                        f"{reference.transfer_id} is not consumed by GPU step {step.id}"
                    )
            if reference.kind is BufferKind.SEND_FIFO:
                raise PipelineError(
                    f"operation {operation.id}: SendFifo cannot be read by the GPU"
                )
        for reference in operation.destinations:
            if reference.kind is BufferKind.SEND_FIFO:
                assert reference.transfer_id is not None
                transfer = transfers.get(reference.transfer_id)
                if transfer is None or transfer.sender != rank:
                    raise PipelineError(
                        f"operation {operation.id}: invalid SendFifo transfer "
                        f"{reference.transfer_id}"
                    )
                if reference.transfer_id not in published:
                    raise PipelineError(
                        f"operation {operation.id}: SendFifo transfer "
                        f"{reference.transfer_id} is not published by GPU step {step.id}"
                    )
            if reference.kind is BufferKind.RECV_FIFO:
                raise PipelineError(
                    f"operation {operation.id}: RecvFifo cannot be written by the GPU"
                )

    def validate_binding(self, message_bytes: int) -> None:
        self.message_sizes.validate(message_bytes)
        for transfer in self.transfers:
            extent = transfer.extent.bind(
                message_bytes, alignment=self.buffer_alignment
            )
            for reference in (transfer.source, transfer.destination):
                if reference.region is not None:
                    bound = reference.region.bind(
                        self.logical_buffer_bytes(
                            reference.kind, message_bytes
                        ),
                        alignment=self.buffer_alignment,
                    )
                    if bound.length_bytes != extent.length_bytes:
                        raise PipelineError(
                            f"transfer {transfer.id}: payload extent and "
                            f"{reference.kind.value} range have different sizes"
                        )
        for program in self.rank_programs:
            for step in program.gpu_steps:
                for operation in step.operations:
                    lengths: list[int] = []
                    for reference in (*operation.sources, *operation.destinations):
                        if reference.region is not None:
                            bound = reference.region.bind(
                                self.logical_buffer_bytes(
                                    reference.kind, message_bytes
                                ),
                                alignment=self.buffer_alignment,
                            )
                            lengths.append(bound.length_bytes)
                        else:
                            assert reference.transfer_id is not None
                            transfer = self.transfer_map[
                                reference.transfer_id
                            ]
                            lengths.append(
                                transfer.extent.bind(
                                    message_bytes,
                                    alignment=self.buffer_alignment,
                                ).length_bytes
                            )
                    if len(set(lengths)) != 1:
                        raise PipelineError(
                            f"operation {operation.id}: all source and "
                            "destination ranges must have equal sizes"
                        )

    def logical_buffer_bytes(
        self, kind: BufferKind, message_bytes: int
    ) -> int:
        """Return the concrete extent of one rank-local logical buffer."""

        if kind in (BufferKind.SEND_FIFO, BufferKind.RECV_FIFO):
            raise PipelineError(
                "FIFO values derive their extent from their transfer"
            )
        if kind is BufferKind.OUTPUT and self.collective == "reducescatter":
            if message_bytes % self.nranks:
                raise PipelineError(
                    "ReduceScatter input bytes must divide by rank count"
                )
            return message_bytes // self.nranks
        return message_bytes


def input_range(
    offset_units: int, length_units: int, total_units: int
) -> BufferRef:
    return BufferRef(
        BufferKind.INPUT,
        NormalizedRange(offset_units, length_units, total_units),
    )


def output_range(
    offset_units: int, length_units: int, total_units: int
) -> BufferRef:
    return BufferRef(
        BufferKind.OUTPUT,
        NormalizedRange(offset_units, length_units, total_units),
    )


def scratch_range(
    offset_units: int, length_units: int, total_units: int
) -> BufferRef:
    return BufferRef(
        BufferKind.SCRATCH,
        NormalizedRange(offset_units, length_units, total_units),
    )


def send_fifo(transfer_id: str) -> BufferRef:
    return BufferRef(BufferKind.SEND_FIFO, transfer_id=transfer_id)


def recv_fifo(transfer_id: str) -> BufferRef:
    return BufferRef(BufferKind.RECV_FIFO, transfer_id=transfer_id)


def unique(values: Iterable[str]) -> tuple[str, ...]:
    """Return stable unique transfer identities."""

    return tuple(dict.fromkeys(values))
