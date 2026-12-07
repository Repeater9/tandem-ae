"""Resumable event simulation shared by complete schedules and grouping DP."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import math
import re

from ..evaluator import EvaluationResult, TraceEntry, _optional_cost_term
from ..schema import OpKind, Operation, ScheduleGraph


@dataclass(slots=True)
class ActiveOperation:
    start_us: float
    remaining: float
    solo_us: float
    predecessor: str | None
    busy: bool = False
    dispatch_delay_us: float = 0.0
    service_penalty_us: float = 0.0
    overlap_us: float = 0.0


class EventSimulator:
    """Advance normalized work between starts, completions and notifications.

    Operations on distinct ranks advance together. Overlap is modeled between
    one outgoing CE copy and one local reduction per rank, using the symmetric
    bidirectional profile. Control delays retain fixed elapsed durations.
    """

    def __init__(self, graph: ScheduleGraph, cost_model: object, sm_allocation: int):
        if sm_allocation <= 0:
            raise ValueError("sm_allocation must be positive")
        self.model = cost_model
        self.sm_allocation = sm_allocation
        self.time = 0.0
        self.active: dict[str, ActiveOperation] = {}
        self.trace: dict[str, TraceEntry] = {}
        self.starts: dict[str, float] = {}
        self.durations: dict[str, float] = {}
        self.key_parts: dict[str, tuple] = {}
        self.events = 0
        self._bind(graph)

    def _bind(self, graph: ScheduleGraph) -> None:
        self.graph = graph
        self.operations = graph.operation_map
        self.order = graph.topological_order()
        self.order_index = {op_id: index for index, op_id in enumerate(self.order)}
        self.pending = {op_id for op_id in self.order if op_id not in self.starts}
        self.waiting: dict[str, int] = {}
        self.complete_dependents: dict[str, list[str]] = defaultdict(list)
        self.issue_dependents: dict[str, list[str]] = defaultdict(list)
        self.ready: set[str] = set()
        for op_id in self.pending:
            operation = self.operations[op_id]
            issue = operation.metadata.get("issue_op") if operation.kind is OpKind.TRANSFER else None
            remaining = [dep for dep in operation.deps if dep != issue and dep not in self.trace]
            self.waiting[op_id] = len(remaining)
            for dep in remaining:
                self.complete_dependents[dep].append(op_id)
            if issue is not None and issue not in self.starts:
                self.waiting[op_id] += 1
                self.issue_dependents[issue].append(op_id)
            if self.waiting[op_id] == 0:
                self.ready.add(op_id)
        self.ce_orders = {
            resource: tuple(op_id for op_id in order
                            if self.operations[op_id].kind is OpKind.TRANSFER)
            for resource, order in graph.resource_orders.items()
        }

    def fork(self, graph: ScheduleGraph | None = None) -> EventSimulator:
        """Copy a partial pipeline, optionally replacing its unstarted suffix."""
        other = object.__new__(EventSimulator)
        other.model = self.model
        other.sm_allocation = self.sm_allocation
        other.time = self.time
        other.active = {key: replace(value) for key, value in self.active.items()}
        other.trace = self.trace.copy()
        other.starts = self.starts.copy()
        other.durations = self.durations.copy()
        other.key_parts = self.key_parts
        other.events = self.events
        if graph is None or graph is self.graph:
            # Only remaining dependency counts and ready/pending sets change
            # during a run. The graph and successor indexes are immutable.
            for name in ("graph", "operations", "order", "order_index", "ce_orders",
                         "complete_dependents", "issue_dependents"):
                setattr(other, name, getattr(self, name))
            other.pending = self.pending.copy()
            other.waiting = self.waiting.copy()
            other.ready = self.ready.copy()
        else:
            operations = graph.operation_map
            for op_id in self.starts:
                if operations.get(op_id) != self.operations[op_id]:
                    raise RuntimeError(f"cannot replace already-started operation {op_id}")
            other.durations = {key: value for key, value in other.durations.items()
                               if operations.get(key) == self.operations[key]}
            other._bind(graph)
        return other

    def patch_pending(self, changes: tuple[Operation, ...]) -> None:
        """Apply a compiler-proven acyclic edit to unstarted operations.

        Group expansion preserves all started nodes and the CE resource order.
        Only edited nodes' dependency counts and successor lists need updating.
        Copy shared indexes before editing so sibling continuations stay intact.
        Priority indexes for new nodes must have been prepared by the compiler.
        """
        replacements = {operation.id: operation for operation in changes}
        if len(replacements) != len(changes):
            raise ValueError("duplicate operation in pending graph edit")
        for operation in changes:
            if operation.id in self.starts:
                raise RuntimeError(f"cannot replace already-started operation {operation.id}")
            if operation.id not in self.order_index:
                raise RuntimeError(f"missing priority for new operation {operation.id}")
            if any(dep not in self.operations and dep not in replacements for dep in operation.deps):
                raise RuntimeError(f"unknown dependency in pending graph edit: {operation.id}")
        operations = dict(self.operations)
        completed = dict(self.complete_dependents)
        issued = dict(self.issue_dependents)
        added = []

        def edges(operation):
            issue = operation.metadata.get("issue_op") if operation.kind is OpKind.TRANSFER else None
            return ((dep, issued if dep == issue else completed) for dep in operation.deps)

        for operation in changes:
            previous = operations.get(operation.id)
            if previous is not None:
                for dep, index in edges(previous):
                    index[dep] = tuple(item for item in index.get(dep, ()) if item != operation.id)
            else:
                added.append(operation.id)
                self.pending.add(operation.id)
            self.durations.pop(operation.id, None)
            operations[operation.id] = operation
            waiting = 0
            for dep, index in edges(operation):
                satisfied = dep in (self.starts if index is issued else self.trace)
                if not satisfied:
                    index[dep] = (*index.get(dep, ()), operation.id)
                    waiting += 1
            self.waiting[operation.id] = waiting
            if waiting:
                self.ready.discard(operation.id)
            else:
                self.ready.add(operation.id)
        self.operations = operations
        self.complete_dependents = completed
        self.issue_dependents = issued
        self.order = (*self.order, *added)

    def _duration(self, operation: Operation) -> float:
        cached = self.durations.get(operation.id)
        if cached is not None:
            return cached
        method = getattr(self.model, "cost_us", None)
        if method is not None:
            value = float(method(operation, self.sm_allocation))
        elif operation.kind is OpKind.REDUCTION:
            value = float(self.model.reduction_us(
                operation.size_bytes, sources=operation.sources,
                sm_allocation=self.sm_allocation,
            ))
        elif operation.kind is OpKind.TRANSFER:
            value = self._transfer_duration(operation, "idle")
        else:
            # Older template-specific analytic models expose these methods
            # without a generic cost_us adapter.
            kind = operation.metadata.get("control_kind")
            names = {
                "transfer_sender_ready": "transfer_sender_ready_us",
                "transfer_receiver_credit": "transfer_receiver_credit_us",
                "transfer_issue": "transfer_issue_cost_us",
                "transfer_event": "transfer_event_cost_us",
                "transfer_sender_published": "transfer_sender_publish_us",
                "transfer_send_completed": "transfer_sender_observation_after_publish_us",
                "transfer_recv_completed": "transfer_recv_completion_us",
                "reduction_setup": "reduction_setup_us",
            }
            value = _optional_cost_term(
                self.model, names[kind],
                self.sm_allocation if kind == "reduction_setup" else operation.size_bytes,
            ) if kind in names else 0.0
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid duration for {operation.id}: {value}")
        self.durations[operation.id] = value
        return value

    def _transfer_duration(self, operation: Operation, state: str) -> float:
        if not hasattr(self.model, "transfer_us"):
            if not hasattr(self.model, "cost_us"):
                raise TypeError("cost model must provide cost_us or transfer_us")
            return self._duration(operation)
        metadata = operation.metadata
        return _optional_cost_term(
            self.model, "transfer_us", operation.size_bytes,
            state=state,
            pattern=str(metadata.get("pattern", "generic")),
            nranks=int(metadata.get("nranks", 0)),
            transfer_round=metadata.get("transfer_round"),
        )

    def _issue_times(self, operation: Operation) -> tuple[float, float] | None:
        issue_id = operation.metadata.get("issue_op")
        if not isinstance(issue_id, str) or issue_id not in self.starts:
            return None
        start = self.starts[issue_id]
        end = start + self._duration(self.operations[issue_id])
        offset = _optional_cost_term(self.model, "transfer_dispatch_delay_us", operation.size_bytes)
        if not math.isfinite(offset):
            raise ValueError("nonfinite CE submission offset")
        return end, max(start, end + offset)

    def _ready_at(self, operation: Operation) -> float | None:
        issue_id = operation.metadata.get("issue_op") if operation.kind is OpKind.TRANSFER else None
        if any(dep not in self.trace for dep in operation.deps if dep != issue_id):
            return None
        if issue_id is not None:
            times = self._issue_times(operation)
            return times[1] if times is not None else None
        return self.time

    def _busy_at_return(self, operation: Operation) -> bool:
        times = self._issue_times(operation)
        if times is None:
            return False
        end, _ = times
        for prior in self.ce_orders.get(operation.resource, ()):
            if prior == operation.id:
                break
            completed = self.trace.get(prior)
            if completed is not None and completed.start_us <= end < completed.finish_us:
                return True
            active = self.active.get(prior)
            if active is not None and active.start_us <= end <= self.time:
                return True
        return False

    def _start(self, operation: Operation) -> None:
        predecessor = max(
            (dep for dep in operation.deps if dep in self.trace),
            key=lambda dep: (self.trace[dep].finish_us, dep), default=None,
        )
        solo = self._duration(operation)
        busy = False
        dispatch = penalty = 0.0
        if operation.kind is OpKind.TRANSFER:
            busy = self._busy_at_return(operation)
            idle = self._transfer_duration(operation, "idle")
            solo = self._transfer_duration(operation, "busy" if busy else "idle")
            penalty = solo - idle
            times = self._issue_times(operation)
            if times is not None:
                previous_end = max((self.trace[dep].finish_us for dep in operation.deps
                                    if dep in self.trace and dep != operation.metadata.get("issue_op")), default=0.0)
                dispatch = self.time - max(times[0], previous_end)
        if not math.isfinite(solo) or solo < 0:
            raise ValueError(f"invalid service duration for {operation.id}: {solo}")
        self.pending.remove(operation.id)
        self.ready.remove(operation.id)
        self.starts[operation.id] = self.time
        self._release(self.issue_dependents.get(operation.id, ()))
        self.active[operation.id] = ActiveOperation(
            self.time, 1.0, solo, predecessor, busy, dispatch, penalty,
        )
        if solo == 0:
            self._complete(operation.id)

    def _complete(self, op_id: str) -> None:
        active = self.active.pop(op_id)
        operation = self.operations[op_id]
        self.trace[op_id] = TraceEntry(
            op_id, operation.kind, operation.resource, active.start_us, self.time,
            self.time - active.start_us, active.predecessor, active.busy,
            active.dispatch_delay_us, active.service_penalty_us,
            active.overlap_us, active.solo_us,
        )
        self._release(self.complete_dependents.get(op_id, ()))

    def _release(self, dependents) -> None:
        for op_id in dependents:
            self.waiting[op_id] -= 1
            if self.waiting[op_id] == 0:
                self.ready.add(op_id)

    def _settle(self, blocked: frozenset[str]) -> None:
        while True:
            started = False
            for op_id in sorted(self.ready - blocked, key=self.order_index.__getitem__):
                operation = self.operations[op_id]
                ready = self._ready_at(operation)
                if ready is not None and ready <= self.time:
                    self._start(operation)
                    started = True
            if not started:
                return

    def _rates(self) -> tuple[dict[str, float], set[str]]:
        rates = {op_id: 1.0 / active.solo_us for op_id, active in self.active.items()}
        method = getattr(self.model, "overlap_rates", None)
        if method is None:
            return rates, set()
        pairs: dict[object, dict[OpKind, str]] = defaultdict(dict)
        for op_id in self.active:
            operation = self.operations[op_id]
            if operation.kind not in {OpKind.TRANSFER, OpKind.REDUCTION}:
                continue
            rank = operation.metadata.get("owner_rank", operation.metadata.get("rank", 0))
            if operation.kind in pairs[rank]:
                raise ValueError("overlap model supports one CE and one reduction per rank")
            pairs[rank][operation.kind] = op_id
        overlapping = set()
        for pair in pairs.values():
            if len(pair) != 2:
                continue
            ce_id, reduction_id = pair[OpKind.TRANSFER], pair[OpKind.REDUCTION]
            ce, reduction = self.operations[ce_id], self.operations[reduction_id]
            pair_rates = method(
                ce.size_bytes, reduction.size_bytes, sources=reduction.sources,
                sm_allocation=self.sm_allocation,
                state="busy" if self.active[ce_id].busy else "idle",
            )
            if pair_rates is not None:
                rates[ce_id] = pair_rates.ce_per_us
                rates[reduction_id] = pair_rates.reduction_per_us
                overlapping.update((ce_id, reduction_id))
        if any(not math.isfinite(value) or value <= 0 for value in rates.values()):
            raise ValueError("progress rates must be finite and positive")
        return rates, overlapping

    def run(self, *, until: tuple[str, ...] = (), blocked: frozenset[str] = frozenset()) -> None:
        """Resume through a decision boundary, or through complete execution."""
        while True:
            self._settle(blocked)
            if until and all(op_id in self.trace for op_id in until):
                return
            if not self.pending and not self.active:
                return
            rates, overlapping = self._rates()
            intervals = {op_id: active.remaining / rates[op_id]
                         for op_id, active in self.active.items()}
            delta = min(intervals.values(), default=math.inf)
            for op_id in self.ready - blocked:
                ready = self._ready_at(self.operations[op_id])
                if ready is not None and ready > self.time:
                    delta = min(delta, ready - self.time)
            if not math.isfinite(delta) or delta <= 0:
                raise RuntimeError("simulation cannot progress: blocked or unsatisfied dependencies")
            self.time += delta
            self.events += 1
            completed = []
            for op_id, active in self.active.items():
                active.remaining = max(0.0, active.remaining - rates[op_id] * delta)
                if op_id in overlapping:
                    active.overlap_us += delta
                if intervals[op_id] <= delta or active.remaining <= 1e-14:
                    completed.append(op_id)
            for op_id in completed:
                self._complete(op_id)

    def continuation_key(self) -> tuple:
        """Exact future-state equivalence up to translation in time.

        At a grouping boundary each unfinished chunk has a single placeholder
        group. Its ordinal is historical, so canonicalize that ordinal. Keep
        every unfinished dependency, residual work, pending notification, and
        issued-copy state. No rounded progress or epsilon dominance is used.
        """
        def canonical(op_id: str) -> str:
            return re.sub(r"\.group\d+", ".remaining_group", op_id)

        entries = []
        for op_id in self.pending | self.active.keys():
            operation = self.operations[op_id]
            active = self.active.get(op_id)
            cached = self.key_parts.get(op_id)
            if cached is None or cached[0] is not operation:
                # Keep one version per operation ID. Siblings can share these
                # immutable parts; identity detects changed group semantics.
                semantic = (operation.kind.value, operation.resource, operation.size_bytes,
                            operation.sources, self._duration(operation))
                cached = (operation, canonical(op_id), semantic,
                          tuple((dep, canonical(dep)) for dep in operation.deps))
                self.key_parts[op_id] = cached
            _, identity, semantic, dependencies = cached
            if active is not None:
                # Elapsed service is already represented by residual progress.
                # Prior starts matter only for queued copies' API-return state,
                # which is retained explicitly in their dispatch tuple below.
                state = ("active", active.remaining, active.solo_us, active.busy)
            else:
                deps = tuple(sorted(name for dep, name in dependencies if dep not in self.trace))
                issue = self._issue_times(operation) if operation.kind is OpKind.TRANSFER else None
                dispatch = None if issue is None else (
                    max(0.0, issue[0] - self.time), max(0.0, issue[1] - self.time),
                    self._busy_at_return(operation),
                )
                state = ("pending", deps, dispatch)
            entries.append((identity, semantic, state))
        return tuple(sorted(entries))

    def result(self) -> EvaluationResult:
        if self.pending or self.active:
            raise ValueError("execution has not completed")
        order = self.order
        if self.operations is not self.graph.operation_map:
            # Diagnostic callers can materialize an edited graph after it
            # completes. DP itself uses only the clock and continuation key.
            operations = tuple(sorted(self.operations.values(), key=lambda op: self.order_index[op.id]))
            resources: dict[str, list[str]] = defaultdict(list)
            for operation in operations:
                if operation.resource is not None:
                    resources[operation.resource].append(operation.id)
            order = ScheduleGraph(self.graph.name, operations, resources).topological_order()
        busy: dict[str, float] = defaultdict(float)
        for entry in self.trace.values():
            if entry.resource is not None:
                busy[entry.resource] += entry.duration_us
        reverse_path = []
        cursor = max(self.trace, key=lambda key: (self.trace[key].finish_us, key), default=None)
        while cursor is not None:
            reverse_path.append(cursor)
            cursor = self.trace[cursor].critical_predecessor
        return EvaluationResult(
            self.graph.name, self.sm_allocation, self.time, self.trace, order,
            tuple(reversed(reverse_path)),
            {resource: value / self.time if self.time else 0.0 for resource, value in sorted(busy.items())},
        )
