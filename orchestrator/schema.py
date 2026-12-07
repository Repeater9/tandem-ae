"""Schedule intermediate representation used by the Tandem explorer."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
import heapq
from types import MappingProxyType
from typing import Any, Iterable, Mapping


class ScheduleError(ValueError):
    """Raised when a schedule is malformed or contains a dependency cycle."""


class OpKind(str, Enum):
    TRANSFER = "transfer"
    REDUCTION = "reduction"
    CONTROL = "control"


@dataclass(frozen=True, slots=True)
class Operation:
    """One modeled operation.

    Resource serialization is represented by ordinary dependency edges.  The
    schedule also retains each resource's declared order for validation and
    diagnostics; the evaluator never invents an order from insertion order.
    """

    id: str
    kind: OpKind
    resource: str | None = None
    size_bytes: int = 0
    sources: int = 1
    deps: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ScheduleError("operation id must not be empty")
        if self.size_bytes < 0:
            raise ScheduleError(f"operation {self.id}: size_bytes must be non-negative")
        if self.sources < 1:
            raise ScheduleError(f"operation {self.id}: sources must be positive")
        if self.id in self.deps:
            raise ScheduleError(f"operation {self.id}: self dependency")
        object.__setattr__(self, "deps", tuple(dict.fromkeys(self.deps)))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class ScheduleGraph:
    """Concrete dependency and resource-order graph for one candidate."""

    name: str
    operations: tuple[Operation, ...]
    resource_orders: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    _operations_by_id: Mapping[str, Operation] = field(init=False, repr=False, compare=False)
    _order: tuple[str, ...] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "operations", tuple(self.operations))
        object.__setattr__(
            self,
            "resource_orders",
            MappingProxyType({name: tuple(order) for name, order in self.resource_orders.items()}),
        )
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        self.validate()
        object.__setattr__(self, "_operations_by_id", MappingProxyType(
            {op.id: op for op in self.operations}
        ))

    @property
    def operation_map(self) -> Mapping[str, Operation]:
        return self._operations_by_id

    def validate(self) -> None:
        op_map: dict[str, Operation] = {}
        for op in self.operations:
            if op.id in op_map:
                raise ScheduleError(f"duplicate operation id: {op.id}")
            op_map[op.id] = op

        for op in self.operations:
            unknown = [dep for dep in op.deps if dep not in op_map]
            if unknown:
                raise ScheduleError(f"operation {op.id}: unknown dependencies {unknown}")

        ordered_ids: set[str] = set()
        for resource, order in self.resource_orders.items():
            for index, op_id in enumerate(order):
                if op_id not in op_map:
                    raise ScheduleError(f"resource {resource}: unknown operation {op_id}")
                op = op_map[op_id]
                if op.resource != resource:
                    raise ScheduleError(
                        f"resource {resource}: operation {op_id} declares resource {op.resource}"
                    )
                if op_id in ordered_ids:
                    raise ScheduleError(f"operation {op_id} appears in multiple resource orders")
                ordered_ids.add(op_id)
                if index and order[index - 1] not in op.deps:
                    raise ScheduleError(
                        f"resource {resource}: {op_id} does not depend on preceding "
                        f"operation {order[index - 1]}"
                    )

        resource_ops = {op.id for op in self.operations if op.resource is not None}
        missing = resource_ops - ordered_ids
        if missing:
            raise ScheduleError(f"resource operations missing explicit order: {sorted(missing)}")

        self.topological_order()

    def topological_order(self) -> tuple[str, ...]:
        if self._order is not None:
            return self._order
        index = {op.id: i for i, op in enumerate(self.operations)}
        indegree = {op.id: len(op.deps) for op in self.operations}
        successors: dict[str, list[str]] = defaultdict(list)
        for op in self.operations:
            for dep in op.deps:
                successors[dep].append(op.id)

        ready = [(index[op_id], op_id) for op_id, degree in indegree.items() if degree == 0]
        heapq.heapify(ready)
        result: list[str] = []
        while ready:
            _, op_id = heapq.heappop(ready)
            result.append(op_id)
            for successor in successors[op_id]:
                indegree[successor] -= 1
                if indegree[successor] == 0:
                    heapq.heappush(ready, (index[successor], successor))

        if len(result) != len(self.operations):
            cyclic = sorted(op_id for op_id, degree in indegree.items() if degree)
            raise ScheduleError(f"schedule contains a dependency cycle involving {cyclic}")
        order = tuple(result)
        object.__setattr__(self, "_order", order)
        return order


def schedule_graph_to_dict(schedule: ScheduleGraph) -> dict[str, Any]:
    """Return a stable JSON-compatible representation of a concrete graph."""

    return {
        "name": schedule.name,
        "metadata": dict(schedule.metadata),
        "operations": [
            {
                "id": operation.id,
                "kind": operation.kind.value,
                "resource": operation.resource,
                "size_bytes": operation.size_bytes,
                "sources": operation.sources,
                "deps": list(operation.deps),
                "metadata": dict(operation.metadata),
            }
            for operation in schedule.operations
        ],
        "resource_orders": {
            resource: list(order)
            for resource, order in schedule.resource_orders.items()
        },
    }


class ScheduleBuilder:
    """Build a schedule while making every resource order explicit."""

    def __init__(self, name: str, metadata: Mapping[str, Any] | None = None, *,
                 operation_cache: dict[str, Operation] | None = None) -> None:
        self.name = name
        self.metadata = dict(metadata or {})
        self._operations: list[Operation] = []
        self._ids: set[str] = set()
        self._resource_orders: dict[str, list[str]] = defaultdict(list)
        # A caller may share immutable nodes across related graphs. Keep only
        # the last version per identity, bounding the cache by graph identities.
        self._operation_cache = operation_cache

    @classmethod
    def from_schedule(
        cls, schedule: ScheduleGraph, name: str | None = None
    ) -> "ScheduleBuilder":
        builder = cls(name or schedule.name, schedule.metadata)
        builder._operations = list(schedule.operations)
        builder._ids = {op.id for op in schedule.operations}
        builder._resource_orders = defaultdict(
            list, {resource: list(order) for resource, order in schedule.resource_orders.items()}
        )
        return builder

    def last_on(self, resource: str) -> str | None:
        order = self._resource_orders.get(resource)
        return order[-1] if order else None

    def add(
        self,
        op_id: str,
        kind: OpKind | str,
        *,
        resource: str | None = None,
        size_bytes: int = 0,
        sources: int = 1,
        deps: Iterable[str] = (),
        metadata: Mapping[str, Any] | None = None,
        serialize: bool = True,
    ) -> Operation:
        if op_id in self._ids:
            raise ScheduleError(f"duplicate operation id: {op_id}")
        dep_list = list(deps)
        if resource is not None:
            if not serialize:
                raise ScheduleError(
                    "resource operations must declare a serialized order; use a distinct "
                    "resource name to model independent capacity"
                )
            previous = self.last_on(resource)
            if previous is not None:
                dep_list.append(previous)

        normalized_deps = tuple(dict.fromkeys(dep_list))
        kind = OpKind(kind)
        operation = self._operation_cache.get(op_id) if self._operation_cache is not None else None
        if (operation is None or operation.kind != kind or operation.resource != resource
                or operation.size_bytes != size_bytes or operation.sources != sources
                or operation.deps != normalized_deps or operation.metadata != (metadata or {})):
            operation = Operation(
                id=op_id, kind=kind, resource=resource, size_bytes=size_bytes,
                sources=sources, deps=normalized_deps, metadata=metadata or {},
            )
            if self._operation_cache is not None:
                self._operation_cache[op_id] = operation
        self._operations.append(operation)
        self._ids.add(op_id)
        if resource is not None:
            self._resource_orders[resource].append(op_id)
        return operation

    def build(self, metadata: Mapping[str, Any] | None = None) -> ScheduleGraph:
        combined_metadata = dict(self.metadata)
        if metadata:
            combined_metadata.update(metadata)
        return ScheduleGraph(
            name=self.name,
            operations=tuple(self._operations),
            resource_orders={key: tuple(value) for key, value in self._resource_orders.items()},
            metadata=combined_metadata,
        )
