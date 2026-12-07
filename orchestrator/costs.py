"""Physical operation-cost models for the schedule evaluator."""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
import math
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping

from .schema import OpKind, Operation


class CostModelError(ValueError):
    """Base class for invalid or unsupported physical cost queries."""


class CostOutOfRange(CostModelError):
    """Raised when a physical profile is queried outside measured support."""


@dataclass(frozen=True, slots=True)
class ConstantCurve:
    """A size-independent coordination component, in microseconds."""

    value: float

    @property
    def points(self) -> tuple[tuple[int, float], ...]:
        return ((0, self.value),)

    def __call__(self, size_bytes: int) -> float:
        if size_bytes < 0:
            raise CostModelError("size_bytes must be non-negative")
        return self.value


@dataclass(frozen=True, slots=True)
class OverlapRates:
    ce_per_us: float
    reduction_per_us: float
    valid_gpu_rows: int = 0
    usable_samples: int = 0

    def __post_init__(self) -> None:
        if any(not math.isfinite(rate) or rate <= 0
               for rate in (self.ce_per_us, self.reduction_per_us)):
            raise CostModelError("overlap rates must be finite and positive")


# Block allocation, sources, CE bytes, reduction bytes, CE queue state.
OverlapKey = tuple[int, int, int, int, str]


@dataclass(frozen=True, slots=True)
class OverlapServiceModel:
    """Measured symmetric pair rates; GPU identity is provenance only."""

    rates: Mapping[OverlapKey, OverlapRates]
    threads: int = 512

    def __post_init__(self) -> None:
        object.__setattr__(self, "rates", MappingProxyType(dict(self.rates)))

    def query(self, ce_bytes: int, reduction_bytes: int, *, sources: int,
              sm_allocation: int, state: str) -> OverlapRates:
        key = (sm_allocation, sources, ce_bytes, reduction_bytes, state)
        try:
            return self.rates[key]
        except KeyError as error:
            raise CostOutOfRange(
                "no valid measured overlap rates for "
                f"blocks={sm_allocation}, sources={sources}, CE={ce_bytes} bytes "
                f"({state}), reduction={reduction_bytes} bytes"
            ) from error


@dataclass(frozen=True, slots=True)
class PiecewiseLinearCurve:
    """One measured curve with interpolation and strict boundaries."""

    points: tuple[tuple[int, float], ...]
    allow_negative: bool = False
    _xs: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        normalized = tuple(sorted((int(x), float(y)) for x, y in self.points))
        if not normalized:
            raise CostModelError("curve must contain at least one point")
        if any(x < 0 for x, _ in normalized):
            raise CostModelError("curve coordinates must be non-negative")
        if any(not math.isfinite(y) or (y < 0 and not self.allow_negative) for _, y in normalized):
            raise CostModelError("curve costs must be finite and non-negative")
        xs = tuple(x for x, _ in normalized)
        if len(set(xs)) != len(xs):
            raise CostModelError("curve coordinates must be unique")
        object.__setattr__(self, "points", normalized)
        object.__setattr__(self, "_xs", xs)

    @property
    def minimum_x(self) -> int:
        return self.points[0][0]

    @property
    def maximum_x(self) -> int:
        return self.points[-1][0]

    def __call__(self, x: int) -> float:
        query = int(x)
        position = bisect.bisect_left(self._xs, query)
        if position < len(self.points) and self.points[position][0] == query:
            return self.points[position][1]
        if position == 0:
            raise CostOutOfRange(
                f"query {query} is below measured range "
                f"[{self.minimum_x}, {self.maximum_x}]"
            )
        if position == len(self.points):
            raise CostOutOfRange(
                f"query {query} is above measured range "
                f"[{self.minimum_x}, {self.maximum_x}]"
            )
        x0, y0 = self.points[position - 1]
        x1, y1 = self.points[position]
        fraction = (query - x0) / (x1 - x0)
        return y0 + fraction * (y1 - y0)


@dataclass(frozen=True, slots=True)
class CeServiceModel:
    """Idle/busy CE activity duration by payload size."""

    curves: Mapping[str, PiecewiseLinearCurve]

    def __post_init__(self) -> None:
        normalized = dict(self.curves)
        if not normalized:
            raise CostModelError("CE service profile is empty")
        for state, curve in normalized.items():
            if state not in {"idle", "busy"}:
                raise CostModelError("CE state must be idle or busy")
            if not isinstance(curve, PiecewiseLinearCurve):
                raise CostModelError("invalid CE service curve")
        object.__setattr__(self, "curves", MappingProxyType(normalized))

    def service_us(self, size_bytes: int, *, state: str) -> float:
        if state not in self.curves:
            raise CostModelError(f"missing CE service curve for state {state!r}")
        return self.curves[state](size_bytes)


@dataclass(frozen=True, slots=True)
class ControlModel:
    """Directly measured CE-end completion milestones.

    These curves are intentionally not reconstructed from isolated event-query,
    publication, relay, or GPU-observation measurements. The integrated
    profiler captures their correlations and overlap directly.
    """

    backend: str
    sender_publish: PiecewiseLinearCurve
    sender_visible: PiecewiseLinearCurve
    receiver_visible: PiecewiseLinearCurve

    def sender_publish_us(self, size_bytes: int) -> float:
        """CE end until the proxy publishes send.head and retires the event slot."""

        return self.sender_publish(size_bytes)

    def sender_completion_us(self, size_bytes: int) -> float:
        """CE end until the sender GPU observes send.head."""

        return self.sender_visible(size_bytes)

    def sender_observation_after_publish_us(self, size_bytes: int) -> float:
        """Sender publication until the GPU observes send.head."""

        return max(
            0.0,
            self.sender_completion_us(size_bytes)
            - self.sender_publish_us(size_bytes),
        )

    def receiver_completion_us(self, size_bytes: int) -> float:
        """CE end until the receiver GPU observes recv.tail."""

        return self.receiver_visible(size_bytes)


@dataclass(frozen=True, slots=True)
class ComponentControlModel:
    """Mean component costs composed along the selected executor backend.

    Sender/receiver refer to the measured pair's roles. One profile represents
    one NUMA placement, applied to each modeled connection.
    """

    backend: str
    ce_api: PiecewiseLinearCurve | ConstantCurve
    ce_submit_to_start: PiecewiseLinearCurve | ConstantCurve
    ce_completion_to_host: PiecewiseLinearCurve | ConstantCurve
    sender_gpu_to_host: float
    sender_host_to_gpu: float
    receiver_gpu_to_host: float
    receiver_host_to_gpu: float
    proxy_to_proxy: float
    receiver_gpu_to_sender_host: float
    sender_numa: int
    receiver_numa: int
    sender_host_to_receiver_gpu: float | None = None
    path_curves: Mapping[str, PiecewiseLinearCurve | ConstantCurve] | None = None

    def __post_init__(self) -> None:
        if self.path_curves is not None:
            object.__setattr__(self, "path_curves", MappingProxyType(dict(self.path_curves)))
        if self.backend not in {"gdr", "host"}:
            raise CostModelError("unknown coordination backend")
        if self.backend == "host" and (self.sender_host_to_receiver_gpu is None
                or not math.isfinite(self.sender_host_to_receiver_gpu)
                or self.sender_host_to_receiver_gpu < 0):
            raise CostModelError("mapped-host coordination requires the direct sender CPU to receiver GPU measurement")
        for name in ("sender_gpu_to_host", "sender_host_to_gpu", "receiver_gpu_to_host",
                     "receiver_host_to_gpu", "proxy_to_proxy", "receiver_gpu_to_sender_host"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise CostModelError(f"invalid coordination cost {name}")
        sizes = tuple(x for x, _ in self.ce_api.points)
        if any(tuple(x for x, _ in curve.points) != sizes
               for curve in (self.ce_submit_to_start, self.ce_completion_to_host)):
            raise CostModelError("CE components must cover the same sizes")
        if any(self.ce_api(size) + self.ce_submit_to_start(size) < 0 for size in sizes):
            raise CostModelError("CE start cannot precede API entry")

    def sender_publish_us(self, size_bytes: int) -> float:
        if self.path_curves is not None:
            return self.path_curves["ce_completion_to_sender_cpu"](size_bytes)
        return self.ce_completion_to_host(size_bytes)

    def sender_completion_us(self, size_bytes: int) -> float:
        if self.path_curves is not None:
            return self.path_curves["ce_completion_to_sender_gpu"](size_bytes)
        return self.sender_publish_us(size_bytes) + self.sender_host_to_gpu

    def sender_observation_after_publish_us(self, size_bytes: int) -> float:
        if self.path_curves is not None:
            return self.path_curves["sender_cpu_to_sender_gpu"](size_bytes)
        return self.sender_host_to_gpu

    def receiver_completion_us(self, size_bytes: int) -> float:
        if self.path_curves is not None:
            return self.path_curves["ce_completion_to_receiver_gpu"](size_bytes)
        return self.ce_completion_to_host(size_bytes) + self.receiver_notification_us()

    def sender_ready_us(self, size_bytes: int) -> float:
        if self.path_curves is not None:
            return self.path_curves["sender_gpu_to_sender_cpu"](size_bytes)
        return self.sender_gpu_to_host

    def receiver_credit_us(self, size_bytes: int) -> float:
        if self.path_curves is not None:
            return self.path_curves["receiver_gpu_to_sender_cpu"](size_bytes)
        return self.receiver_gpu_to_sender_host

    def receiver_notification_us(self) -> float:
        if self.backend == "host":
            assert self.sender_host_to_receiver_gpu is not None
            return self.sender_host_to_receiver_gpu
        return self.proxy_to_proxy + self.receiver_host_to_gpu

    def paths_us(self, size_bytes: int) -> dict[str, float]:
        """Named endpoints for reports and offline-search cost queries."""
        if self.path_curves is not None:
            return {name: curve(size_bytes) for name, curve in self.path_curves.items()}
        return {
            "sender_gpu_to_sender_cpu": self.sender_gpu_to_host,
            "sender_cpu_to_sender_gpu": self.sender_host_to_gpu,
            "sender_cpu_to_receiver_cpu": self.proxy_to_proxy,
            "receiver_cpu_to_receiver_gpu": self.receiver_host_to_gpu,
            "receiver_gpu_to_sender_cpu": self.receiver_gpu_to_sender_host,
            "sender_cpu_to_receiver_gpu": self.receiver_notification_us(),
            "sender_gpu_to_ce_start": (self.sender_gpu_to_host + self.ce_api(size_bytes)
                                       + self.ce_submit_to_start(size_bytes)),
            "ce_completion_to_sender_cpu": self.sender_publish_us(size_bytes),
            "ce_completion_to_sender_gpu": self.sender_completion_us(size_bytes),
            "ce_completion_to_receiver_gpu": self.receiver_completion_us(size_bytes),
        }


ReductionCurveKey = tuple[int, int]


@dataclass(frozen=True, slots=True)
class ReductionServiceModel:
    """One-step contiguous reduction duration keyed by SMs and total sources."""

    curves: Mapping[ReductionCurveKey, PiecewiseLinearCurve]

    def __post_init__(self) -> None:
        normalized = dict(self.curves)
        if not normalized:
            raise CostModelError("reduction service profile is empty")
        if any(sm <= 0 or nsrcs < 2 for sm, nsrcs in normalized):
            raise CostModelError("invalid reduction service key")
        object.__setattr__(self, "curves", MappingProxyType(normalized))

    def service_us(self, size_bytes: int, *, sm: int, nsrcs: int) -> float:
        try:
            curve = self.curves[(sm, nsrcs)]
        except KeyError as error:
            raise CostModelError(
                f"no reduction service curve for sm={sm}, nsrcs={nsrcs}"
            ) from error
        return curve(size_bytes)


@dataclass(slots=True)
class ProfileCostModel:
    """Direct physical model loaded from one offline-profile directory."""

    ce: CeServiceModel
    reduction: ReductionServiceModel
    control: ControlModel | ComponentControlModel
    assumptions: tuple[str, ...] = ()
    overlap: OverlapServiceModel | None = None
    profile_hashes: Mapping[str, str] = field(default_factory=dict)
    missing_overlap_queries: set[tuple[int, int, int, int, str]] = field(default_factory=set, repr=False)

    def overlap_rates(self, ce_bytes: int, reduction_bytes: int, *, sources: int,
                      sm_allocation: int, state: str) -> OverlapRates | None:
        if self.overlap is None:
            return None
        try:
            return self.overlap.query(ce_bytes, reduction_bytes, sources=sources,
                                      sm_allocation=sm_allocation, state=state)
        except CostOutOfRange:
            self.missing_overlap_queries.add((ce_bytes, reduction_bytes, sources, sm_allocation, state))
            raise

    def transfer_us(
        self,
        size_bytes: int,
        *,
        state: str = "idle",
        pattern: str | None = None,
        nranks: int | None = None,
        transfer_round: int | None = None,
    ) -> float:
        del pattern, nranks, transfer_round
        return self.ce.service_us(size_bytes, state=state)

    def reduction_us(
        self,
        size_bytes: int,
        *,
        sources: int,
        sm_allocation: int,
        primitive: str = "generic",
        rows: int = 1,
        max_recv: int | None = None,
    ) -> float:
        del primitive, rows, max_recv
        return self.reduction.service_us(
            size_bytes, sm=sm_allocation, nsrcs=sources
        )

    def transfer_issue_cost_us(
        self, size_bytes: int, **_: object
    ) -> float:
        if isinstance(self.control, ComponentControlModel):
            return self.control.ce_api(size_bytes)
        return 0.0

    def transfer_dispatch_delay_us(self, size_bytes: int) -> float:
        if isinstance(self.control, ComponentControlModel):
            return self.control.ce_submit_to_start(size_bytes)
        return 0.0

    def transfer_sender_ready_us(self, size_bytes: int) -> float:
        if isinstance(self.control, ComponentControlModel):
            return self.control.sender_ready_us(size_bytes)
        return 0.0

    def transfer_receiver_credit_us(self, size_bytes: int) -> float:
        if isinstance(self.control, ComponentControlModel):
            return self.control.receiver_credit_us(size_bytes)
        return 0.0

    def transfer_event_cost_us(
        self, size_bytes: int, **_: object
    ) -> float:
        del size_bytes
        return 0.0

    def transfer_query_cpu_us(self, size_bytes: int) -> float:
        return self.control.sender_publish_us(size_bytes)

    def transfer_sender_publish_us(self, size_bytes: int) -> float:
        return self.control.sender_publish_us(size_bytes)

    def transfer_sender_completion_us(self, size_bytes: int) -> float:
        return self.control.sender_completion_us(size_bytes)

    def transfer_sender_observation_after_publish_us(
        self, size_bytes: int
    ) -> float:
        return self.control.sender_observation_after_publish_us(size_bytes)

    def transfer_recv_completion_us(
        self,
        size_bytes: int,
        **_: object,
    ) -> float:
        return self.control.receiver_completion_us(size_bytes)

    def reduction_setup_us(
        self, sm_allocation: int, max_recv: int | None = None
    ) -> float:
        del sm_allocation, max_recv
        return 0.0

    def cost_us(self, operation: Operation, sm_allocation: int) -> float:
        fixed = operation.metadata.get("fixed_duration_us")
        if fixed is not None:
            return float(fixed)
        if operation.kind is OpKind.TRANSFER:
            return self.transfer_us(
                operation.size_bytes,
                state="idle",
            )
        if operation.kind is OpKind.REDUCTION:
            return self.reduction_us(
                operation.size_bytes,
                sources=operation.sources,
                sm_allocation=sm_allocation,
            )
        if operation.kind is OpKind.CONTROL:
            kind = operation.metadata.get("control_kind")
            if kind == "transfer_sender_ready":
                return self.transfer_sender_ready_us(operation.size_bytes)
            if kind == "transfer_receiver_credit":
                return self.transfer_receiver_credit_us(operation.size_bytes)
            if kind == "transfer_issue":
                return self.transfer_issue_cost_us(operation.size_bytes)
            if kind == "transfer_event":
                return self.transfer_event_cost_us(operation.size_bytes)
            if kind == "transfer_sender_published":
                return self.transfer_sender_publish_us(operation.size_bytes)
            if kind == "transfer_send_completed":
                return self.transfer_sender_observation_after_publish_us(
                    operation.size_bytes
                )
            if kind == "transfer_recv_completed":
                return self.transfer_recv_completion_us(operation.size_bytes)
            return 0.0
        raise CostModelError(f"unsupported operation kind: {operation.kind}")

    @classmethod
    def from_directory(
        cls, root: str | Path, *, datatype: str = "float16", backend: str | None = None
    ) -> "ProfileCostModel":
        from .profile_loader import load_profile_cost_model

        return load_profile_cost_model(root, datatype=datatype, backend=backend)


@dataclass(frozen=True, slots=True)
class SyntheticCostModel:
    """Simple analytic model used by unit tests and search experiments."""

    transfer_startup_us: float = 2.0
    transfer_bandwidth_gbps: float = 200.0
    reduction_startup_us: float = 1.0
    reduction_bandwidth_gbps_per_sm: float = 4.0
    transfer_issue_latency_us: float = 0.0
    transfer_event_latency_us: float = 0.0
    transfer_busy_penalty_latency_us: float = 0.0
    reduction_kernel_setup_us: float = 0.0
    control_us: float = 0.0
    transfer_recv_completion_latency_us: float = 0.0
    transfer_sender_publish_latency_us: float = 0.0
    transfer_sender_completion_latency_us: float = 0.0

    def __post_init__(self) -> None:
        non_negative = {
            "transfer_startup_us": self.transfer_startup_us,
            "reduction_startup_us": self.reduction_startup_us,
            "transfer_issue_latency_us": self.transfer_issue_latency_us,
            "transfer_event_latency_us": self.transfer_event_latency_us,
            "transfer_busy_penalty_latency_us": self.transfer_busy_penalty_latency_us,
            "transfer_recv_completion_latency_us": self.transfer_recv_completion_latency_us,
            "transfer_sender_publish_latency_us": self.transfer_sender_publish_latency_us,
            "transfer_sender_completion_latency_us": self.transfer_sender_completion_latency_us,
            "reduction_kernel_setup_us": self.reduction_kernel_setup_us,
            "control_us": self.control_us,
        }
        positive = {
            "transfer_bandwidth_gbps": self.transfer_bandwidth_gbps,
            "reduction_bandwidth_gbps_per_sm": self.reduction_bandwidth_gbps_per_sm,
        }
        for name, value in non_negative.items():
            if not math.isfinite(value) or value < 0:
                raise CostModelError(f"{name} must be finite and non-negative")
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0:
                raise CostModelError(f"{name} must be finite and positive")

    def transfer_us(
        self,
        size_bytes: int,
        *,
        state: str = "idle",
        **_: object,
    ) -> float:
        base = self.transfer_startup_us + size_bytes / (
            self.transfer_bandwidth_gbps * 1_000.0
        )
        return base + (
            self.transfer_busy_penalty_latency_us if state == "busy" else 0.0
        )

    def reduction_us(
        self,
        size_bytes: int,
        *,
        sources: int,
        sm_allocation: int,
        **_: object,
    ) -> float:
        if sm_allocation <= 0:
            raise CostModelError("sm_allocation must be positive")
        transferred = size_bytes * sources
        bandwidth = self.reduction_bandwidth_gbps_per_sm * sm_allocation
        return self.reduction_startup_us + transferred / (bandwidth * 1_000.0)

    def transfer_issue_cost_us(self, size_bytes: int, **_: object) -> float:
        del size_bytes
        return self.transfer_issue_latency_us

    def transfer_event_cost_us(self, size_bytes: int, **_: object) -> float:
        del size_bytes
        return self.transfer_event_latency_us

    def transfer_recv_completion_us(
        self, size_bytes: int, **_: object
    ) -> float:
        del size_bytes
        return self.transfer_recv_completion_latency_us

    def transfer_sender_publish_us(self, size_bytes: int, **_: object) -> float:
        del size_bytes
        return self.transfer_sender_publish_latency_us

    def transfer_sender_completion_us(self, size_bytes: int, **_: object) -> float:
        del size_bytes
        return self.transfer_sender_completion_latency_us

    def transfer_sender_observation_after_publish_us(
        self, size_bytes: int, **_: object
    ) -> float:
        del size_bytes
        return max(
            0.0,
            self.transfer_sender_completion_latency_us
            - self.transfer_sender_publish_latency_us,
        )

    def reduction_setup_us(
        self, sm_allocation: int, max_recv: int | None = None
    ) -> float:
        del sm_allocation, max_recv
        return self.reduction_kernel_setup_us

    def cost_us(self, operation: Operation, sm_allocation: int) -> float:
        fixed = operation.metadata.get("fixed_duration_us")
        if fixed is not None:
            return float(fixed)
        if operation.kind is OpKind.TRANSFER:
            return self.transfer_us(
                operation.size_bytes,
                state="idle",
                pattern=str(operation.metadata.get("pattern", "generic")),
                nranks=int(operation.metadata.get("nranks", 0)),
                transfer_round=(
                    int(operation.metadata["transfer_round"])
                    if "transfer_round" in operation.metadata
                    else None
                ),
            )
        if operation.kind is OpKind.REDUCTION:
            return self.reduction_us(
                operation.size_bytes,
                sources=operation.sources,
                sm_allocation=sm_allocation,
                primitive=str(operation.metadata.get("primitive", "generic")),
                rows=int(operation.metadata.get("rows", 1)),
                max_recv=(
                    int(operation.metadata["max_recv"])
                    if "max_recv" in operation.metadata
                    else None
                ),
            )
        if operation.kind is OpKind.CONTROL:
            kind = operation.metadata.get("control_kind")
            if kind == "transfer_issue":
                return self.transfer_issue_cost_us(
                    operation.size_bytes,
                )
            if kind == "transfer_event":
                return self.transfer_event_cost_us(
                    operation.size_bytes,
                )
            if kind == "transfer_sender_published":
                return self.transfer_sender_publish_us(operation.size_bytes)
            if kind == "transfer_send_completed":
                return self.transfer_sender_observation_after_publish_us(
                    operation.size_bytes
                )
            if kind == "transfer_recv_completed":
                return self.transfer_recv_completion_us(operation.size_bytes)
            if kind == "kernel_epilogue":
                return 0.0
            if kind == "reduction_setup":
                return self.reduction_setup_us(
                    sm_allocation,
                    max_recv=(
                        int(operation.metadata["max_recv"])
                        if "max_recv" in operation.metadata
                        else None
                    ),
                )
            return self.control_us
        raise CostModelError(f"unsupported operation kind: {operation.kind}")


__all__ = (
    "CeServiceModel",
    "ControlModel",
    "ConstantCurve",
    "CostModelError",
    "CostOutOfRange",
    "PiecewiseLinearCurve",
    "OverlapRates",
    "OverlapServiceModel",
    "ProfileCostModel",
    "ReductionServiceModel",
    "SyntheticCostModel",
)
