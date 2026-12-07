"""Mechanical execution-plan serialization and resource binding."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..pipeline import (
    BufferKind,
    BufferRef,
    Pipeline,
    GpuStep,
    NormalizedRange,
    PayloadOperation,
    Transfer,
)


@dataclass(frozen=True, slots=True)
class BoundResourceRequirements:
    fifo_slot_bytes: int
    scratch_bytes: int


def _range_to_dict(region: NormalizedRange) -> dict[str, int]:
    return {
        "offset_units": region.offset_units,
        "length_units": region.length_units,
        "total_units": region.total_units,
    }


def _buffer_to_dict(reference: BufferRef) -> dict[str, Any]:
    result: dict[str, Any] = {"buffer": reference.kind.value}
    if reference.region is not None:
        result["range"] = _range_to_dict(reference.region)
    if reference.transfer_id is not None:
        result["transfer"] = reference.transfer_id
    return result


def _operation_to_dict(operation: PayloadOperation) -> dict[str, Any]:
    return {
        "id": operation.id,
        "primitive": operation.primitive,
        "sources": [_buffer_to_dict(source) for source in operation.sources],
        "destinations": [
            _buffer_to_dict(destination)
            for destination in operation.destinations
        ],
    }


def _step_to_dict(step: GpuStep) -> dict[str, Any]:
    return {
        "id": step.id,
        "consume": list(step.consume),
        "wait_send_completed": list(step.wait_send_completed),
        "operations": [
            _operation_to_dict(operation) for operation in step.operations
        ],
        "publish": list(step.publish),
    }


def _transfer_to_dict(transfer: Transfer) -> dict[str, Any]:
    return {
        "id": transfer.id,
        "sender": transfer.sender,
        "receiver": transfer.receiver,
        "extent": _range_to_dict(transfer.extent),
        "source": _buffer_to_dict(transfer.source),
        "destination": _buffer_to_dict(transfer.destination),
    }


def pipeline_to_plan_dict(
    pipeline: Pipeline,
) -> dict[str, Any]:
    """Serialize executable semantics without adding simulator lifecycle nodes."""

    return {
        "format": "ce-connection-v2",
        "name": pipeline.name,
        "collective": pipeline.collective,
        "buffer_aliasing": pipeline.aliasing.value,
        "num_blocks": pipeline.num_blocks,
        "num_threads_per_block": pipeline.num_threads_per_block,
        "buffer_alignment": pipeline.buffer_alignment,
        "message_size_constraints": {
            "min_bytes": pipeline.message_sizes.min_bytes,
            "max_bytes": pipeline.message_sizes.max_bytes,
            "multiple_of": pipeline.message_sizes.multiple_of,
        },
        "metadata": dict(pipeline.metadata),
        "transfers": [
            _transfer_to_dict(transfer) for transfer in pipeline.transfers
        ],
        "rank_programs": [
            {
                "rank": program.rank,
                "gpu_steps": [
                    _step_to_dict(step) for step in program.gpu_steps
                ],
                "proxy_transfers": list(program.proxy_transfers),
            }
            for program in pipeline.rank_programs
        ],
    }


def pipeline_to_plan_json(
    pipeline: Pipeline,
    *,
    indent: int = 2,
) -> str:
    return json.dumps(
        pipeline_to_plan_dict(pipeline), indent=indent
    ) + "\n"


def write_plan(
    pipeline: Pipeline,
    path: str | Path,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        pipeline_to_plan_json(pipeline), encoding="utf-8"
    )
    return output


def bind_resource_requirements(
    pipeline: Pipeline,
    message_bytes: int,
) -> BoundResourceRequirements:
    """Return plan requirements for one concrete size, not allocation policy."""

    pipeline.validate_binding(message_bytes)
    fifo_slot_bytes = 0
    scratch_bytes = 0
    transfer_map = pipeline.transfer_map

    for transfer in pipeline.transfers:
        extent = transfer.extent.bind(
            message_bytes, alignment=pipeline.buffer_alignment
        )
        if (
            transfer.source.kind is BufferKind.SEND_FIFO
            or transfer.destination.kind is BufferKind.RECV_FIFO
        ):
            fifo_slot_bytes = max(fifo_slot_bytes, extent.length_bytes)

    def account(reference: BufferRef) -> None:
        nonlocal scratch_bytes
        if reference.kind is not BufferKind.SCRATCH:
            return
        assert reference.region is not None
        bound = reference.region.bind(
            pipeline.logical_buffer_bytes(
                reference.kind, message_bytes
            ),
            alignment=pipeline.buffer_alignment,
        )
        scratch_bytes = max(
            scratch_bytes, bound.offset_bytes + bound.length_bytes
        )

    for transfer in pipeline.transfers:
        account(transfer.source)
        account(transfer.destination)
    for program in pipeline.rank_programs:
        for step in program.gpu_steps:
            for operation in step.operations:
                for reference in (*operation.sources, *operation.destinations):
                    account(reference)

    # Touch the map so malformed FIFO identities cannot be accidentally
    # accepted if this function is later used with a deserialized pipeline.
    for transfer in pipeline.transfers:
        for reference in (transfer.source, transfer.destination):
            if reference.transfer_id is not None:
                assert reference.transfer_id in transfer_map

    return BoundResourceRequirements(fifo_slot_bytes, scratch_bytes)
