"""Dynamic programming for ordered reduction grouping.

Grouping is an internal optimization performed once for a concrete message
size.  It is not an outer explorer dimension and the normal API returns one
optimal grouping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, Hashable, Protocol, TypeVar

from .costs import CostOutOfRange


StateT = TypeVar("StateT")


class GroupingPruned(Exception):
    """An admissible completion bound exceeds an already feasible solution."""


class GroupTransition(Protocol[StateT]):
    def __call__(
        self,
        state: StateT,
        *,
        chunk: int,
        consumed: int,
        group_size: int,
        final_group: bool,
    ) -> StateT: ...


@dataclass(frozen=True, slots=True)
class OptimalGrouping(Generic[StateT]):
    groups: tuple[tuple[int, ...], ...]
    final_state: StateT


@dataclass(frozen=True, slots=True)
class _Label(Generic[StateT]):
    state: StateT
    completed: tuple[tuple[int, ...], ...]
    current: tuple[int, ...]

    @property
    def tie_key(self) -> tuple[tuple[int, ...], ...]:
        return self.completed + ((self.current,) if self.current else ())


def _insert_nondominated(
    labels: list[_Label[StateT]],
    candidate: _Label[StateT],
    *,
    dominates: Callable[[StateT, StateT], bool],
) -> None:
    """Maintain a deterministic Pareto frontier at one discrete DP state."""

    retained: list[_Label[StateT]] = []
    for existing in labels:
        existing_dominates = dominates(existing.state, candidate.state)
        candidate_dominates = dominates(candidate.state, existing.state)
        if existing_dominates and candidate_dominates:
            if existing.tie_key <= candidate.tie_key:
                return
            continue
        if existing_dominates:
            return
        if candidate_dominates:
            continue
        retained.append(existing)
    retained.append(candidate)
    retained.sort(key=lambda label: label.tie_key)
    labels[:] = retained


def optimize_ordered_grouping(
    *,
    chunk_count: int,
    contributions_per_chunk: int,
    initial_state: StateT,
    transition: GroupTransition[StateT],
    dominates: Callable[[StateT, StateT], bool],
    objective: Callable[[StateT], float],
    equivalence_key: Callable[[StateT], Hashable] | None = None,
    statistics: dict[str, int] | None = None,
    observe_layer: Callable[[dict[str, int]], None] | None = None,
) -> OptimalGrouping[StateT]:
    """Return one optimal ordered grouping without enumerating compositions.

    The discrete state is ``(chunk, contributions_consumed)``.  A timing model
    may retain multiple non-dominated labels at that state when GPU, proxy, CE,
    and event-ring timestamps trade off.  Only one deterministic optimal
    terminal path is returned. An optional equivalence_key establishes identical
    future state; within each such bucket, dominates must totally order labels.
    observe_layer reports counts after each consumed-prefix expansion without
    changing decisions. Its live-label count covers current and queued buckets;
    process memory also includes simulator histories and temporary references.
    """

    if chunk_count <= 0:
        raise ValueError("chunk_count must be positive")
    if contributions_per_chunk <= 0:
        raise ValueError("contributions_per_chunk must be positive")
    stats = statistics if statistics is not None else {}
    stats.update(transitions=0, rejected_transitions=0, pruned_labels=0,
                 bound_pruned_labels=0, peak_labels=1, terminal_labels=0)
    last_rejection = ""

    chunk_inputs = [_Label(initial_state, (), ())]
    for chunk in range(chunk_count):
        states: dict[int, list[_Label[StateT]]] = {0: chunk_inputs}
        chunk_inputs = []
        keyed: dict[int, dict[Hashable, _Label[StateT]]] = {}
        for consumed in range(contributions_per_chunk):
            current = (tuple(keyed.pop(consumed, {}).values())
                       if equivalence_key is not None and consumed else states.pop(consumed, ()))
            if not current:
                continue
            before_layer = dict(stats) if observe_layer is not None else None
            peak_live = (len(current) + sum(len(bucket) for bucket in keyed.values())
                         + sum(len(bucket) for bucket in states.values())
                         if observe_layer is not None else 0)
            remaining = contributions_per_chunk - consumed
            for label in tuple(current):
                for group_size in range(1, remaining + 1):
                    next_consumed = consumed + group_size
                    stats["transitions"] += 1
                    try:
                        next_state = transition(
                            label.state, chunk=chunk, consumed=consumed,
                            group_size=group_size,
                            final_group=next_consumed == contributions_per_chunk,
                        )
                    except GroupingPruned:
                        stats["bound_pruned_labels"] += 1
                        continue
                    except CostOutOfRange as error:
                        stats["rejected_transitions"] += 1
                        last_rejection = str(error)
                        continue
                    candidate = _Label(
                        state=next_state,
                        completed=label.completed,
                        current=label.current + (group_size,),
                    )
                    if equivalence_key is None:
                        frontier = states.setdefault(next_consumed, [])
                        before = len(frontier)
                        _insert_nondominated(frontier, candidate, dominates=dominates)
                        stats["pruned_labels"] += before + 1 - len(frontier)
                        retained_count = len(frontier)
                    else:
                        by_key = keyed.setdefault(next_consumed, {})
                        key = equivalence_key(next_state)
                        existing = by_key.get(key)
                        if existing is None:
                            by_key[key] = candidate
                        else:
                            # The key establishes identical future behavior;
                            # dominates decides which translated state is earlier.
                            candidate_dominates = dominates(candidate.state, existing.state)
                            existing_dominates = dominates(existing.state, candidate.state)
                            if not candidate_dominates and not existing_dominates:
                                raise ValueError("equivalent labels must have comparable dominance")
                            stats["pruned_labels"] += 1
                            if candidate_dominates and (
                                not existing_dominates
                                or candidate.tie_key < existing.tie_key
                            ):
                                by_key[key] = candidate
                        retained_count = len(by_key)
                    stats["peak_labels"] = max(stats["peak_labels"], retained_count)
                    if observe_layer is not None:
                        # Expanded labels in current remain referenced until
                        # this layer ends, as do all future frontier buckets.
                        live = len(current) + (sum(len(bucket) for bucket in keyed.values())
                                              if equivalence_key is not None else
                                              sum(len(bucket) for bucket in states.values()))
                        peak_live = max(peak_live, live)

            if observe_layer is not None:
                observe_layer({
                    "chunk": chunk, "consumed": consumed,
                    "incoming_labels": len(current), "peak_live_labels": peak_live,
                    "future_labels": (sum(len(bucket) for bucket in keyed.values())
                                      if equivalence_key is not None else
                                      sum(len(bucket) for bucket in states.values())),
                    **{name: stats[name] - before_layer[name] for name in
                       ("transitions", "rejected_transitions", "pruned_labels", "bound_pruned_labels")},
                })

        terminal = (tuple(keyed.get(contributions_per_chunk, {}).values())
                    if equivalence_key is not None else states.get(contributions_per_chunk))
        if not terminal:
            raise CostOutOfRange(f"chunk {chunk}: grouping DP has no supported terminal state; {last_rejection}")
        chunk_inputs = [
            _Label(
                state=label.state,
                completed=label.completed + (label.current,),
                current=(),
            )
            for label in terminal
        ]

    stats["terminal_labels"] = len(chunk_inputs)
    best = min(
        chunk_inputs,
        key=lambda label: (objective(label.state), label.completed),
    )
    return OptimalGrouping(best.completed, best.state)


def optimize_scalar_finish_grouping(
    *,
    chunk_count: int,
    contributions_per_chunk: int,
    initial_finish_us: float,
    transition: Callable[..., float],
) -> OptimalGrouping[float]:
    """Convenience form when one finish timestamp fully summarizes a state."""

    return optimize_ordered_grouping(
        chunk_count=chunk_count,
        contributions_per_chunk=contributions_per_chunk,
        initial_state=float(initial_finish_us),
        transition=transition,
        dominates=lambda left, right: left <= right,
        objective=float,
    )
