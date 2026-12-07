"""Event-driven evaluation of dependency graphs with partial CE-reduction overlap."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import inspect
from types import MappingProxyType
from typing import Mapping, Protocol

from .schema import OpKind, Operation, ScheduleGraph


class CostModel(Protocol):
    def cost_us(self, operation: Operation, sm_allocation: int) -> float:
        """Return the modeled duration of ``operation`` in microseconds."""


@lru_cache(maxsize=128)
def _cost_keywords(function: object) -> frozenset[str] | None:
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return None
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return None
    return frozenset(parameters)


def _optional_cost_term(
    cost_model: CostModel,
    method_name: str,
    size_bytes: int,
    **kwargs: object,
) -> float:
    method = getattr(cost_model, method_name, None)
    if method is None:
        return 0.0
    function = getattr(method, "__func__", method)
    try:
        keywords = _cost_keywords(function)
    except TypeError:  # Unhashable callable objects still work without caching.
        keywords = _cost_keywords.__wrapped__(function)
    if keywords is not None:
        kwargs = {key: value for key, value in kwargs.items() if key in keywords}
    return float(method(size_bytes, **kwargs))


@dataclass(frozen=True, slots=True)
class TraceEntry:
    operation_id: str
    kind: OpKind
    resource: str | None
    start_us: float
    finish_us: float
    duration_us: float
    critical_predecessor: str | None
    issued_while_busy: bool = False
    dispatch_delay_us: float = 0.0
    service_penalty_us: float = 0.0
    overlap_us: float = 0.0
    solo_duration_us: float = 0.0


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    schedule_name: str
    sm_allocation: int
    makespan_us: float
    trace: Mapping[str, TraceEntry]
    topological_order: tuple[str, ...]
    critical_path: tuple[str, ...]
    utilization: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "trace", MappingProxyType(dict(self.trace)))
        object.__setattr__(self, "utilization", MappingProxyType(dict(self.utilization)))


def evaluate(
    schedule: ScheduleGraph,
    cost_model: CostModel,
    *,
    sm_allocation: int | None = None,
) -> EvaluationResult:
    """Evaluate a complete graph with the resumable overlap-aware engine."""
    from .simulation.events import EventSimulator

    allocation = sm_allocation
    if allocation is None:
        allocation = schedule.metadata.get("sm_allocation")
    if allocation is None:
        raise ValueError("sm_allocation must be supplied or stored in schedule metadata")
    simulator = EventSimulator(schedule, cost_model, int(allocation))
    simulator.run()
    return simulator.result()
