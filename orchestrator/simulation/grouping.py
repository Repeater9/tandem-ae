"""Ordered grouping decisions evaluated inside the shared event simulator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from ..costs import ComponentControlModel, ConstantCurve, CostOutOfRange, ProfileCostModel
from ..artifacts.plan import BoundResourceRequirements, bind_resource_requirements
from ..pipeline import Pipeline
from ..reduction_grouping import GroupingPruned, optimize_ordered_grouping
from .events import EventSimulator
from .group_program import GroupProgram
from .simulator import _derive_timing_graph
from .symmetry import project
from .completion_bound import BusyCompletionBound as CompletionBound


@dataclass(slots=True)
class GroupingState:
    simulator: EventSimulator
    groups: tuple[tuple[int, ...], ...]
    key: tuple = ()
    latency_us: float | None = None


@dataclass(frozen=True, slots=True)
class GroupingSearchResult:
    groups: tuple[tuple[int, ...], ...]
    latency_us: float
    statistics: dict[str, int]


class SlowerThanIncumbent(Exception):
    """All supported groupings exceed an already feasible candidate latency."""


def optimize_simulated_grouping(
    *, chunk_count: int, contributions_per_chunk: int, message_bytes: int,
    cost_model: object, build: Callable[[tuple[tuple[int, ...], ...]], Pipeline],
    resource_limits: BoundResourceRequirements | None = None,
    latency_limit_us: float | None = None,
) -> GroupingSearchResult:
    """Search symmetric grouped templates without fixing arrivals in advance.

    Unchosen groups are blocked placeholders in one compiled template skeleton.
    A transition edits only affected unstarted operations and resumes the saved
    pipeline. AllGather and completion tails are simulated before selection.
    Pruning uses exact continuation-state equivalence and earlier elapsed time;
    it does not assume that overlap always slows either operation down.
    """
    remote = contributions_per_chunk
    groups = tuple(() for _ in range(chunk_count))
    schedule = build(tuple((remote,) for _ in groups))
    if resource_limits is not None:
        requirements = bind_resource_requirements(schedule, message_bytes)
        if (requirements.fifo_slot_bytes > resource_limits.fifo_slot_bytes
                or requirements.scratch_bytes > resource_limits.scratch_bytes):
            raise CostOutOfRange("grouping exceeds executor FIFO or Scratch limit")
    graph = _derive_timing_graph(
        schedule, message_bytes,
        component_control=isinstance(getattr(cost_model, "control", None), ComponentControlModel),
    )
    program = GroupProgram(schedule, graph, chunk_count, remote, resource_limits)
    representative = isinstance(getattr(cost_model, "control", None), ComponentControlModel)
    if representative:
        projection = project(schedule, graph, program, cost_model)
        graph, program = projection.graph, projection.program
    initial = EventSimulator(graph, cost_model, schedule.num_blocks)
    initial.order_index = program.priorities
    blocked = program.blocked(0, 0)
    ranks = schedule.rank_programs[:1] if representative else schedule.rank_programs
    targets = tuple(f"{rank.gpu_steps[0].id}.exit" for rank in ranks)
    initial.run(until=targets, blocked=blocked)
    statistics: dict[str, int] = {}
    simulated_events = initial.events
    rejected_tail = ""
    incumbent = math.inf
    bound = None
    warm_start_candidates = 0
    if (type(cost_model) is ProfileCostModel and cost_model.overlap is not None
            and isinstance(cost_model.control, ComponentControlModel)
            and isinstance(cost_model.control.ce_api, ConstantCurve)):
        bound = CompletionBound(schedule, initial, chunk_count, remote)
        if latency_limit_us is not None:
            incumbent = latency_limit_us
            if bound(GroupingState(initial, groups)) > incumbent + max(1e-9, abs(incumbent) * 1e-12):
                raise SlowerThanIncumbent(f"completion bound exceeds {incumbent} us")
        # A small deterministic set of uniform group sizes supplies feasible
        # upper bounds, never fixed arrivals or a restriction on DP choices.
        warm_rows = set()
        for width in range(1, remote + 1):
            row = (width,) * (remote // width)
            if remote % width:
                row += (remote % width,)
            warm_rows.update((row, tuple(reversed(row))))
        for row in sorted(warm_rows):
            warm_start_candidates += 1
            warm_start = initial
            try:
                for chunk in range(chunk_count):
                    consumed = 0
                    for ordinal, group in enumerate(row):
                        warm_start, targets, blocked = program.select(
                            warm_start, chunk=chunk, consumed=consumed, ordinal=ordinal, size=group)
                        warm_start.run(until=targets, blocked=blocked)
                        consumed += group
                warm_start.run()
            except CostOutOfRange:
                pass
            else:
                incumbent = min(incumbent, warm_start.time)
            simulated_events += warm_start.events - initial.events

    def transition(state: GroupingState, *, chunk: int, consumed: int,
                   group_size: int, final_group: bool) -> GroupingState:
        nonlocal simulated_events, incumbent
        assert sum(state.groups[chunk]) == consumed
        rows = list(state.groups)
        rows[chunk] += (group_size,)
        groups = tuple(rows)
        simulator, targets, blocked = program.select(
            state.simulator, chunk=chunk, consumed=consumed,
            ordinal=len(state.groups[chunk]), size=group_size,
        )
        try:
            simulator.run(until=targets, blocked=blocked)
        finally:
            simulated_events += simulator.events - state.simulator.events
        finishes = [simulator.trace[target].finish_us for target in targets]
        if max(finishes) - min(finishes) > 1e-9:
            raise ValueError("grouping DP requires symmetric rank decision boundaries")
        following = GroupingState(simulator, groups)
        if bound is not None:
            optimistic = bound(following)
            # A conservative margin protects admissibility from floating-point
            # summation differences. It never merges or rounds simulator states.
            if optimistic > incumbent + max(1e-9, abs(incumbent) * 1e-12):
                raise GroupingPruned()
            if final_group and chunk == chunk_count - 1:
                actual = objective(following)
                incumbent = min(incumbent, actual)
                if actual > incumbent + max(1e-9, abs(incumbent) * 1e-12):
                    raise GroupingPruned()
        following.key = simulator.continuation_key()
        return following

    def objective(state: GroupingState) -> float:
        nonlocal simulated_events, rejected_tail
        if state.latency_us is None:
            tail = state.simulator.fork()
            try:
                tail.run()
            except CostOutOfRange as error:
                rejected_tail = str(error)
                state.latency_us = math.inf
            else:
                state.latency_us = tail.time
            simulated_events += tail.events - state.simulator.events
        return state.latency_us

    try:
        optimal = optimize_ordered_grouping(
            chunk_count=chunk_count, contributions_per_chunk=remote,
            initial_state=GroupingState(initial, groups), transition=transition,
            dominates=lambda left, right: left.simulator.time <= right.simulator.time,
            equivalence_key=lambda state: state.key,
            objective=objective, statistics=statistics,
        )
    except CostOutOfRange as error:
        if latency_limit_us is not None and statistics.get("bound_pruned_labels") and incumbent == latency_limit_us:
            raise SlowerThanIncumbent(f"no supported grouping within {latency_limit_us} us") from error
        raise
    latency = objective(optimal.final_state)
    if not math.isfinite(latency):
        raise CostOutOfRange(f"no supported full-execution grouping: {rejected_tail}")
    statistics["simulated_events"] = simulated_events
    statistics["warm_start_candidates"] = warm_start_candidates
    return GroupingSearchResult(optimal.groups, latency, statistics)
