"""Authoritative executable collective schedule templates."""

from .direct_replicate_reduce import (
    DirectReplicateCostModel,
    DirectReplicateReduceConfig,
    DirectReplicateReduceStructuralConfig,
    build_direct_replicate_reduce,
    optimize_direct_replicate_reduce,
)
from .recursive_exchange import (
    RecursiveExchangeConfig,
    build_recursive_exchange,
)
from .pairwise_reduce_scatter import (
    PairwiseRsConfig,
    PairwiseRsStructuralConfig,
    build_pairwise_reduce_scatter,
    build_pairwise_rs_pairwise_ag,
    build_pairwise_rs_recursive_doubling_ag,
    build_pairwise_rs_ring_ag,
    optimize_pairwise_rs_grouping,
)
from .ring_reduce_scatter import (
    RingRsPairwiseAgConfig,
    RingRsRecursiveDoublingAgConfig,
    RingRsRingAgConfig,
    RingReduceScatterConfig,
    build_ring_reduce_scatter,
    build_ring_rs_pairwise_ag,
    build_ring_rs_recursive_doubling_ag,
    build_ring_rs_ring_ag,
)

__all__ = (
    "DirectReplicateCostModel",
    "DirectReplicateReduceConfig",
    "DirectReplicateReduceStructuralConfig",
    "PairwiseRsConfig",
    "PairwiseRsStructuralConfig",
    "RecursiveExchangeConfig",
    "RingRsPairwiseAgConfig",
    "RingRsRecursiveDoublingAgConfig",
    "RingRsRingAgConfig",
    "RingReduceScatterConfig",
    "build_direct_replicate_reduce",
    "build_pairwise_rs_pairwise_ag",
    "build_pairwise_rs_recursive_doubling_ag",
    "build_pairwise_rs_ring_ag",
    "build_pairwise_reduce_scatter",
    "build_recursive_exchange",
    "build_ring_rs_pairwise_ag",
    "build_ring_rs_recursive_doubling_ag",
    "build_ring_rs_ring_ag",
    "build_ring_reduce_scatter",
    "optimize_direct_replicate_reduce",
    "optimize_pairwise_rs_grouping",
)
