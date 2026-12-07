"""Compile legal group expansions from one authoritative template skeleton."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

from ..artifacts.plan import BoundResourceRequirements
from ..costs import CostOutOfRange
from ..pipeline import Aliasing, Pipeline
from ..schema import OpKind, Operation, ScheduleGraph
from .events import EventSimulator
from . import simulator as timing


@dataclass(frozen=True, slots=True)
class ChunkGroup:
    prefix: str
    received: tuple[str, ...]
    final_dependencies: tuple[str, ...]
    scratch_bytes: int

    def step(self, ordinal: int) -> str:
        return f"{self.prefix}{ordinal}"


class GroupProgram:
    """Split one blocked remainder into a chosen group and a new remainder.

    Transfers and their issue order are fixed by the executable template. A
    split preserves the old group's identity for the chosen prefix. Consumers
    of the chunk's final result move to the new remainder's exit; receive-credit
    notifications for consumed inputs remain attached to the chosen group.
    """

    def __init__(self, schedule: Pipeline, graph: ScheduleGraph,
                 chunk_count: int, remote: int,
                 resource_limits: BoundResourceRequirements | None = None):
        template = schedule.metadata.get("template", "")
        if template not in {"direct_replicate_reduce", "pairwise_reduce_scatter",
                            "pairwise_rs_ring_ag", "pairwise_rs_pairwise_ag",
                            "pairwise_rs_recursive_doubling_ag"}:
            raise ValueError("incremental grouping requires a maintained grouped template")
        self.remote = remote
        self.resource_limits = resource_limits
        self.groups: list[tuple[ChunkGroup, ...]] = []
        self.priorities = {operation.id: (index, 0)
                           for index, operation in enumerate(graph.operations)}
        for program in schedule.rank_programs:
            steps = [step for step in program.gpu_steps if step.operations]
            if len(steps) != chunk_count:
                raise ValueError("grouping skeleton must have one reduction per chunk")
            row = []
            for step in steps:
                if (len(step.operations) != 1 or step.operations[0].primitive != "reduce"
                        or len(step.consume) != remote or not step.id.endswith(".group0")):
                    raise ValueError("unsupported grouping skeleton")
                entry = graph.operation_map[f"{step.id}.entry"]
                reduction = graph.operation_map[step.operations[0].id]
                receives = {f"{transfer}.recv_completed" for transfer in step.consume}
                # The SM predecessor is the final entry dependency; the other
                # non-receive dependencies belong only to the final group.
                final = tuple(dep for dep in entry.deps[:-1] if dep not in receives)
                scratch = (reduction.size_bytes if template == "direct_replicate_reduce"
                           and schedule.aliasing is Aliasing.EXACT else 0)
                group = ChunkGroup(step.id[:-1], step.consume, final, scratch)
                row.append(group)
                base = self.priorities[entry.id][0]
                for ordinal in range(remote):
                    for phase, suffix in enumerate(("entry", "reduce", "exit")):
                        self.priorities[f"{group.step(ordinal)}.{suffix}"] = (base, 3 * ordinal + phase)
            self.groups.append(tuple(row))

        self.credit_releases = {}
        incoming = defaultdict(list)
        for transfer in schedule.transfers:
            incoming[(transfer.receiver, transfer.sender)].append(transfer.id)
        for transfers in incoming.values():
            for index in range(timing.CONNECTION_DEPTH, len(transfers)):
                credit = f"{transfers[index]}.receiver_credit"
                if credit in graph.operation_map:
                    self.credit_releases[credit] = transfers[index - timing.CONNECTION_DEPTH]

    def blocked(self, chunk: int, ordinal: int) -> frozenset[str]:
        if chunk == len(self.groups[0]):
            return frozenset()
        return frozenset(f"{row[chunk].step(ordinal)}.entry" for row in self.groups)

    def select(self, state: EventSimulator, *, chunk: int, consumed: int,
               ordinal: int, size: int) -> tuple[EventSimulator, tuple[str, ...], frozenset[str]]:
        if not 1 <= size <= self.remote - consumed:
            raise ValueError("group selection exceeds remaining contributions")
        final = consumed + size == self.remote
        if not final and self.resource_limits is not None:
            if any(row[chunk].scratch_bytes > self.resource_limits.scratch_bytes for row in self.groups):
                raise CostOutOfRange("grouping exceeds executor Scratch limit")
        result = state.fork()
        targets = tuple(f"{row[chunk].step(ordinal)}.exit" for row in self.groups)
        if not final:
            changes = []
            for row in self.groups:
                group = row[chunk]
                chosen, remaining = group.step(ordinal), group.step(ordinal + 1)
                entry = state.operations[f"{chosen}.entry"]
                reduce = state.operations[f"{chosen}.reduce"]
                exit = state.operations[f"{chosen}.exit"]
                selected = group.received[consumed:consumed + size]
                rest = group.received[consumed + size:]
                changes.extend((
                    replace(entry, deps=(*(f"{item}.recv_completed" for item in selected), entry.deps[-1])),
                    replace(reduce, sources=size + 1),
                    Operation(f"{remaining}.entry", OpKind.CONTROL, resource=entry.resource,
                              deps=(*(f"{item}.recv_completed" for item in rest),
                                    *group.final_dependencies, exit.id),
                              metadata={**entry.metadata, "gpu_step": remaining}),
                    replace(reduce, id=f"{remaining}.reduce", sources=len(rest) + 1,
                            deps=(f"{remaining}.entry",),
                            metadata={**reduce.metadata, "gpu_step": remaining}),
                    replace(exit, id=f"{remaining}.exit", deps=(f"{remaining}.reduce",),
                            metadata={**exit.metadata, "gpu_step": remaining}),
                ))
                for dependent in state.complete_dependents.get(exit.id, ()):
                    if self.credit_releases.get(dependent) in selected:
                        continue
                    operation = state.operations[dependent]
                    changes.append(replace(operation, deps=tuple(
                        f"{remaining}.exit" if dep == exit.id else dep for dep in operation.deps)))
            result.patch_pending(tuple(changes))
        blocked = self.blocked(chunk + 1, 0) if final else self.blocked(chunk, ordinal + 1)
        return result, targets, blocked
