"""Runtime selection from a measured CE v2 plan catalog."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Optional


_SM_ALLOCATION_ENV = "DMA_CE_SM_ALLOCATION"
_SUPPORTED_DATATYPES = frozenset(
    ("float16", "bfloat16", "float32", "int32")
)


@dataclass(frozen=True, slots=True)
class ExecutorResources:
    fifo_slot_bytes: int
    scratch_bytes: int


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    collective: str
    nranks: int
    profiled_datatype: str
    buffer_aliasing: str
    sm_allocation: int
    max_message_bytes: int
    plan_path: Path
    min_message_bytes: int
    message_multiple: int
    measured_latency_us: Optional[float]

    def matches(self, message_bytes: int) -> bool:
        return (
            self.min_message_bytes <= message_bytes
            <= self.max_message_bytes
            and message_bytes % self.message_multiple == 0
        )


class CePlanCatalog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        document = json.loads(self.path.read_text(encoding="utf-8"))
        if document.get("format") != "ce-plan-catalog-v2":
            raise ValueError("unsupported CE plan catalog format")

        raw_resources = document.get("executor_resources")
        if not isinstance(raw_resources, dict):
            raise ValueError("CE plan catalog has no executor resources")
        fifo_slot_bytes = int(raw_resources.get("fifo_slot_bytes", 0))
        scratch_bytes = int(raw_resources.get("scratch_bytes", -1))
        if fifo_slot_bytes <= 0 or fifo_slot_bytes % 16 != 0:
            raise ValueError(
                "catalog FIFO slot bytes must be a positive multiple of 16"
            )
        if scratch_bytes < 0 or scratch_bytes % 16 != 0:
            raise ValueError(
                "catalog scratch bytes must be a non-negative multiple of 16"
            )
        self.resources = ExecutorResources(
            fifo_slot_bytes=fifo_slot_bytes,
            scratch_bytes=scratch_bytes,
        )

        entries: dict[
            tuple[str, int, str, str, int],
            tuple[CatalogEntry, ...],
        ] = {}
        for raw in document.get("entries", ()):
            collective = str(raw["collective"])
            nranks = int(raw["nranks"])
            datatype = str(raw["datatype"])
            aliasing = str(raw["buffer_aliasing"])
            sm_allocation = int(raw["sm_allocation"])
            if (
                collective not in ("allreduce", "reducescatter")
                or nranks < 2
                or datatype not in _SUPPORTED_DATATYPES
                or aliasing not in ("exact", "disjoint")
                or sm_allocation <= 0
            ):
                raise ValueError(f"invalid CE catalog entry: {raw}")

            key = (
                collective,
                nranks,
                datatype,
                aliasing,
                sm_allocation,
            )
            if key in entries:
                raise ValueError(f"duplicate CE catalog entry: {key}")

            buckets: list[CatalogEntry] = []
            previous_maximum = 0
            for bucket in raw.get("buckets", ()):
                maximum = int(bucket["max_message_bytes"])
                if maximum <= previous_maximum:
                    raise ValueError(
                        f"CE catalog buckets are not increasing: {raw}"
                    )
                plan_path = Path(str(bucket["plan"]))
                if not plan_path.is_absolute():
                    plan_path = self.path.parent / plan_path
                plan_path = plan_path.resolve()
                if not plan_path.is_file():
                    raise ValueError(
                        f"CE catalog plan does not exist: {plan_path}"
                    )
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                constraints = plan.get("message_size_constraints", {})
                minimum = int(constraints.get("min_bytes", -1))
                plan_maximum = int(constraints.get("max_bytes", -1))
                multiple = int(constraints.get("multiple_of", 0))
                raw_latency = bucket.get("measured_latency_us")
                measured_latency_us = (
                    float(raw_latency) if raw_latency is not None else None
                )
                if (
                    plan.get("format") != "ce-connection-v2"
                    or plan.get("collective") != collective
                    or plan.get("buffer_aliasing") != aliasing
                    or int(plan.get("num_blocks", -1)) != sm_allocation
                    or minimum <= 0
                    or plan_maximum < maximum
                    or maximum < minimum
                    or multiple <= 0
                    or (
                        measured_latency_us is not None
                        and measured_latency_us <= 0
                    )
                ):
                    raise ValueError(
                        f"catalog metadata disagrees with plan {plan_path}"
                    )
                buckets.append(
                    CatalogEntry(
                        collective=collective,
                        nranks=nranks,
                        profiled_datatype=datatype,
                        buffer_aliasing=aliasing,
                        sm_allocation=sm_allocation,
                        max_message_bytes=maximum,
                        plan_path=plan_path,
                        min_message_bytes=minimum,
                        message_multiple=multiple,
                        measured_latency_us=measured_latency_us,
                    )
                )
                previous_maximum = maximum
            if not buckets:
                raise ValueError(f"CE catalog entry has no buckets: {raw}")
            entries[key] = tuple(buckets)
        if not entries:
            raise ValueError("CE plan catalog contains no entries")
        self.entries = entries

    def lookup(
        self,
        collective: str,
        nranks: int,
        input_bytes: int,
        datatype: str,
        buffer_aliasing: str,
        sm_allocation: int,
    ) -> CatalogEntry:
        if datatype not in _SUPPORTED_DATATYPES:
            raise KeyError(f"unsupported CE datatype: {datatype}")
        attempted: list[str] = []
        datatypes = (
            (datatype,)
            if datatype == "bfloat16"
            else (datatype, "bfloat16")
        )
        for profiled_datatype in datatypes:
            key = (
                collective,
                nranks,
                profiled_datatype,
                buffer_aliasing,
                sm_allocation,
            )
            attempted.append(profiled_datatype)
            for entry in self.entries.get(key, ()):
                if input_bytes <= entry.max_message_bytes:
                    if entry.matches(input_bytes):
                        return entry
                    break
        raise KeyError(
            f"no CE plan for {collective}, NP{nranks}, "
            f"input_bytes={input_bytes}, datatype={datatype}, "
            f"aliasing={buffer_aliasing}, sm={sm_allocation}; "
            f"profiled datatypes attempted: {attempted}"
        )

    def lookup_lowest_latency(
        self,
        collective: str,
        nranks: int,
        input_bytes: int,
        datatype: str,
        buffer_aliasing: str,
    ) -> CatalogEntry:
        """Select the measured standalone-latency winner across SM allocations."""

        datatypes = (
            (datatype,)
            if datatype == "bfloat16"
            else (datatype, "bfloat16")
        )
        for profiled_datatype in datatypes:
            candidates: list[CatalogEntry] = []
            for key in self.entries:
                if key[:4] != (
                    collective,
                    nranks,
                    profiled_datatype,
                    buffer_aliasing,
                ):
                    continue
                sm_allocation = key[4]
                try:
                    entry = self.lookup(
                        collective,
                        nranks,
                        input_bytes,
                        profiled_datatype,
                        buffer_aliasing,
                        sm_allocation,
                    )
                except KeyError:
                    continue
                if entry.measured_latency_us is not None:
                    candidates.append(entry)
            if candidates:
                return min(
                    candidates,
                    key=lambda entry: (
                        entry.measured_latency_us,
                        entry.sm_allocation,
                    ),
                )
        raise KeyError(
            f"no measured-latency CE plan for {collective}, NP{nranks}, "
            f"input_bytes={input_bytes}, datatype={datatype}, "
            f"aliasing={buffer_aliasing}"
        )


def configured_sm_allocation() -> int:
    raw = os.environ.get(_SM_ALLOCATION_ENV, "").strip()
    if not raw:
        raise ValueError(f"{_SM_ALLOCATION_ENV} must be explicitly set")
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(
            f"{_SM_ALLOCATION_ENV} must be a positive integer"
        ) from error
    if value <= 0:
        raise ValueError(
            f"{_SM_ALLOCATION_ENV} must be a positive integer"
        )
    return value


_CATALOG_PATH: Optional[Path] = None
_CATALOG: Optional[CePlanCatalog] = None


def configured_catalog() -> Optional[CePlanCatalog]:
    global _CATALOG_PATH, _CATALOG
    raw = os.environ.get("DMA_CE_PLAN_CATALOG", "").strip()
    if not raw:
        return None
    path = Path(raw).resolve()
    if _CATALOG is None or _CATALOG_PATH != path:
        _CATALOG = CePlanCatalog(path)
        _CATALOG_PATH = path
    return _CATALOG
