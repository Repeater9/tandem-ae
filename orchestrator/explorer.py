"""Exploration from structural configuration to executable plan."""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Mapping

from .pipeline import Pipeline
from .artifacts.plan import BoundResourceRequirements, pipeline_to_plan_dict
from .simulation import SimulationResult, simulate
from .templates.executable import (
    DirectReplicateCostModel,
    DirectReplicateReduceStructuralConfig,
    PairwiseRsStructuralConfig,
    RecursiveExchangeConfig,
    RingRsPairwiseAgConfig,
    RingRsRecursiveDoublingAgConfig,
    RingRsRingAgConfig,
    RingReduceScatterConfig,
    build_direct_replicate_reduce,
    build_pairwise_reduce_scatter,
    build_pairwise_rs_pairwise_ag,
    build_pairwise_rs_recursive_doubling_ag,
    build_pairwise_rs_ring_ag,
    build_recursive_exchange,
    build_ring_rs_pairwise_ag,
    build_ring_rs_recursive_doubling_ag,
    build_ring_rs_ring_ag,
    build_ring_reduce_scatter,
    optimize_direct_replicate_reduce,
    optimize_pairwise_rs_grouping,
)


@dataclass(frozen=True, slots=True)
class ExploredCandidate:
    pipeline: Pipeline
    simulation: SimulationResult
    plan: Mapping[str, object]

    def __post_init__(self) -> None:
        selected = self.pipeline.metadata.get("grouping_latency_us")
        if selected is not None and not math.isclose(
            float(selected), self.simulation.latency_us, rel_tol=1e-10, abs_tol=1e-9
        ):
            raise RuntimeError("selected grouping replay disagrees with DP completion time")
        object.__setattr__(
            self, "plan", MappingProxyType(dict(self.plan))
        )

    @property
    def latency_us(self) -> float:
        return self.simulation.latency_us


def build_direct_replicate_candidate(
    *,
    nranks: int,
    representative_message_bytes: int,
    min_valid_message_bytes: int,
    max_valid_message_bytes: int,
    chunk_count: int,
    sm_allocation: int,
    cost_model: DirectReplicateCostModel,
    inplace: bool = False,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
    resource_limits: BoundResourceRequirements | None = None,
    latency_limit_us: float | None = None,
) -> ExploredCandidate:
    """Optimize grouping, evaluate, and serialize from one pipeline source."""

    structural = DirectReplicateReduceStructuralConfig(
        chunk_count=chunk_count,
        sm_allocation=sm_allocation,
        inplace=inplace,
    )
    optimized = optimize_direct_replicate_reduce(
        nranks=nranks,
        representative_message_bytes=representative_message_bytes,
        structural=structural,
        cost_model=cost_model,
        resource_limits=resource_limits, latency_limit_us=latency_limit_us,
    )
    pipeline = build_direct_replicate_reduce(
        nranks=nranks,
        config=optimized,
        min_message_bytes=min_valid_message_bytes,
        max_message_bytes=max_valid_message_bytes,
        threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
    )
    simulation = simulate(
        pipeline,
        representative_message_bytes,
        cost_model,
        sm_allocation=sm_allocation,
    )
    return ExploredCandidate(
        pipeline=pipeline,
        simulation=simulation,
        plan=pipeline_to_plan_dict(pipeline),
    )


def build_recursive_exchange_candidate(
    *,
    nranks: int,
    representative_message_bytes: int,
    min_valid_message_bytes: int,
    max_valid_message_bytes: int,
    chunk_count: int,
    sm_allocation: int,
    cost_model: object,
    inplace: bool = False,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> ExploredCandidate:
    """Build, evaluate, and serialize one recursive-exchange candidate."""

    pipeline = build_recursive_exchange(
        nranks=nranks,
        config=RecursiveExchangeConfig(
            chunk_count=chunk_count,
            sm_allocation=sm_allocation,
            inplace=inplace,
        ),
        min_message_bytes=min_valid_message_bytes,
        max_message_bytes=max_valid_message_bytes,
        threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
    )
    simulation = simulate(
        pipeline,
        representative_message_bytes,
        cost_model,
        sm_allocation=sm_allocation,
    )
    return ExploredCandidate(
        pipeline=pipeline,
        simulation=simulation,
        plan=pipeline_to_plan_dict(pipeline),
    )


def build_ring_rs_ring_ag_candidate(
    *,
    nranks: int,
    representative_message_bytes: int,
    min_valid_message_bytes: int,
    max_valid_message_bytes: int,
    chunk_count: int,
    sm_allocation: int,
    cost_model: object,
    inplace: bool = False,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> ExploredCandidate:
    """Build, simulate, and serialize one Ring-RS plus Ring-AG candidate."""

    pipeline = build_ring_rs_ring_ag(
        nranks=nranks,
        config=RingRsRingAgConfig(
            chunk_count=chunk_count,
            sm_allocation=sm_allocation,
            inplace=inplace,
        ),
        min_message_bytes=min_valid_message_bytes,
        max_message_bytes=max_valid_message_bytes,
        threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
    )
    simulation = simulate(
        pipeline,
        representative_message_bytes,
        cost_model,
        sm_allocation=sm_allocation,
    )
    return ExploredCandidate(
        pipeline=pipeline,
        simulation=simulation,
        plan=pipeline_to_plan_dict(pipeline),
    )


def build_ring_rs_pairwise_ag_candidate(
    *,
    nranks: int,
    representative_message_bytes: int,
    min_valid_message_bytes: int,
    max_valid_message_bytes: int,
    chunk_count: int,
    sm_allocation: int,
    cost_model: object,
    inplace: bool = False,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> ExploredCandidate:
    """Build, evaluate, and serialize one Ring-RS plus Pairwise-AG candidate."""

    pipeline = build_ring_rs_pairwise_ag(
        nranks=nranks,
        config=RingRsPairwiseAgConfig(
            chunk_count=chunk_count,
            sm_allocation=sm_allocation,
            inplace=inplace,
        ),
        min_message_bytes=min_valid_message_bytes,
        max_message_bytes=max_valid_message_bytes,
        threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
    )
    simulation = simulate(
        pipeline,
        representative_message_bytes,
        cost_model,
        sm_allocation=sm_allocation,
    )
    return ExploredCandidate(
        pipeline=pipeline,
        simulation=simulation,
        plan=pipeline_to_plan_dict(pipeline),
    )


def build_ring_rs_recursive_doubling_ag_candidate(
    *,
    nranks: int,
    representative_message_bytes: int,
    min_valid_message_bytes: int,
    max_valid_message_bytes: int,
    chunk_count: int,
    sm_allocation: int,
    cost_model: object,
    inplace: bool = False,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> ExploredCandidate:
    """Build, evaluate, and serialize one Ring-RS plus doubling-AG candidate."""

    pipeline = build_ring_rs_recursive_doubling_ag(
        nranks=nranks,
        config=RingRsRecursiveDoublingAgConfig(
            chunk_count=chunk_count,
            sm_allocation=sm_allocation,
            inplace=inplace,
        ),
        min_message_bytes=min_valid_message_bytes,
        max_message_bytes=max_valid_message_bytes,
        threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
    )
    simulation = simulate(
        pipeline,
        representative_message_bytes,
        cost_model,
        sm_allocation=sm_allocation,
    )
    return ExploredCandidate(
        pipeline=pipeline,
        simulation=simulation,
        plan=pipeline_to_plan_dict(pipeline),
    )


def build_pairwise_rs_candidate(
    *,
    nranks: int,
    representative_message_bytes: int,
    min_valid_message_bytes: int,
    max_valid_message_bytes: int,
    chunk_count: int,
    sm_allocation: int,
    allgather_topology: str | None,
    cost_model: object,
    inplace: bool = False,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
    resource_limits: BoundResourceRequirements | None = None,
    latency_limit_us: float | None = None,
) -> ExploredCandidate:
    """DP-optimize, evaluate, and serialize one specific Pairwise-RS template."""

    builders = {
        None: build_pairwise_reduce_scatter,
        "ring": build_pairwise_rs_ring_ag,
        "pairwise": build_pairwise_rs_pairwise_ag,
        "recursive_doubling": build_pairwise_rs_recursive_doubling_ag,
    }
    if allgather_topology not in builders:
        raise ValueError("unsupported AllGather topology")
    optimized = optimize_pairwise_rs_grouping(
        nranks=nranks,
        representative_message_bytes=representative_message_bytes,
        structural=PairwiseRsStructuralConfig(
            chunk_count=chunk_count,
            sm_allocation=sm_allocation,
            inplace=inplace,
        ),
        allgather_topology=allgather_topology,
        cost_model=cost_model,
        resource_limits=resource_limits, latency_limit_us=latency_limit_us,
    )
    pipeline = builders[allgather_topology](
        nranks=nranks,
        config=optimized,
        min_message_bytes=min_valid_message_bytes,
        max_message_bytes=max_valid_message_bytes,
        threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
    )
    simulation = simulate(
        pipeline,
        representative_message_bytes,
        cost_model,
        sm_allocation=sm_allocation,
    )
    return ExploredCandidate(
        pipeline=pipeline,
        simulation=simulation,
        plan=pipeline_to_plan_dict(pipeline),
    )


def build_ring_reduce_scatter_candidate(
    *,
    nranks: int,
    representative_message_bytes: int,
    min_valid_message_bytes: int,
    max_valid_message_bytes: int,
    chunk_count: int,
    sm_allocation: int,
    cost_model: object,
    threads_per_block: int = 512,
    buffer_alignment: int = 16,
) -> ExploredCandidate:
    """Build, evaluate, and serialize standalone Ring ReduceScatter."""

    pipeline = build_ring_reduce_scatter(
        nranks=nranks,
        config=RingReduceScatterConfig(
            chunk_count=chunk_count,
            sm_allocation=sm_allocation,
        ),
        min_message_bytes=min_valid_message_bytes,
        max_message_bytes=max_valid_message_bytes,
        threads_per_block=threads_per_block,
        buffer_alignment=buffer_alignment,
    )
    simulation = simulate(
        pipeline,
        representative_message_bytes,
        cost_model,
        sm_allocation=sm_allocation,
    )
    return ExploredCandidate(
        pipeline=pipeline,
        simulation=simulation,
        plan=pipeline_to_plan_dict(pipeline),
    )
