#!/usr/bin/env python3
"""Validate and summarize samples from one control-profiler run."""

from __future__ import annotations

import csv
from collections import defaultdict
from decimal import Decimal
import math
from pathlib import Path
from statistics import fmean


COMPONENTS = {
    "ce_api": ("CE", "API latency", "API entry -> API return"),
    "ce_submit_to_start": ("CE", "Submission-to-start latency", "API return -> device transfer start"),
    "ce_completion_to_host": ("CE", "Completion-observation latency", "Device completion -> host observation"),
    "gpu_to_host": ("Counter", "GPU -> host", "GPU publication -> host observation"),
    "host_to_gpu": ("Counter", "Host -> GPU", "Host write -> GPU observation"),
    "host_to_host": ("Between proxies", "Host -> host", "Shared-memory write -> peer observation"),
}
COMPONENT_KEY = ("backend", "component", "rank", "peer", "size_bytes", "batch", "sample")
PLACEMENT_FIELDS = ("case", "writer_kind", "reader_kind", "memory_owner", "memory_kind",
                    "writer_numa", "reader_numa", "memory_numa")


def validate_placement(row: dict[str, str], path: Path) -> None:
    component, rank, peer = row["component"], int(row["rank"]), int(row["peer"])
    ce = component.startswith("ce_")
    gpu_host = component == "gpu_to_host"
    host_host = component == "host_to_host"
    remote_host_gpu = component == "host_to_gpu" and rank != peer
    case = "ce" if ce else "completion" if host_host else "recv_tail" if remote_host_gpu else "recv_head" if gpu_host and rank != peer else "local"
    owner = -1 if ce else peer if host_host or remote_host_gpu else rank
    gpu_memory = component == "host_to_gpu" and row["backend"] == "gdr"
    expected = {
        "case": case, "memory_owner": str(owner),
        "writer_kind": "none" if ce else "gpu" if gpu_host else "host",
        "reader_kind": "none" if ce else "gpu" if component == "host_to_gpu" else "host",
        "memory_kind": "none" if ce else "gpu" if gpu_memory else "host",
    }
    if any(row[field] != value for field, value in expected.items()):
        raise ValueError(f"{path}: invalid counter ownership or endpoint placement")
    if case == "recv_head" and (rank, peer) != (1, 0):
        raise ValueError(f"{path}: recv.head must be GPU B -> host A")
    if case == "completion" and (rank, peer) != (0, 1):
        raise ValueError(f"{path}: completion must be host A -> host B")
    if case == "recv_tail" and ((rank, peer) != (0, 1) or row["backend"] != "host"):
        raise ValueError(f"{path}: mapped-host recv.tail must be host A -> GPU B")
    writer_node, reader_node, memory_node = (int(row[f"{endpoint}_numa"]) for endpoint in ("writer", "reader", "memory"))
    expected_memory_node = -1 if ce or gpu_memory else reader_node if host_host or remote_host_gpu else writer_node
    if (memory_node != expected_memory_node or
            (ce and (writer_node, reader_node) != (-1, -1)) or
            (not ce and min(writer_node, reader_node) < 0) or
            (case == "local" and (rank != peer or writer_node != reader_node))):
        raise ValueError(f"{path}: invalid NUMA placement")


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def load_components(path: Path, *, counters_only: bool = False) -> list[dict[str, str]]:
    required = {*COMPONENT_KEY, "start_cpu_ns", "end_cpu_ns", "latency_us",
                "start_globaltimer_ns", "end_globaltimer_ns"}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        rows = list(reader)
    if not rows or not required <= fields:
        raise ValueError(f"{path}: missing component samples or columns")
    placement_fields = set(PLACEMENT_FIELDS) & fields
    if placement_fields and placement_fields != set(PLACEMENT_FIELDS):
        raise ValueError(f"{path}: incomplete placement metadata")
    coordinates = set()
    for row in rows:
        if row["component"] not in COMPONENTS or row["backend"] not in {"host", "gdr"}:
            raise ValueError(f"{path}: unknown component or backend")
        for field in ("rank", "peer", "batch", "sample"):
            if int(row[field]) < 0:
                raise ValueError(f"{path}: negative {field}")
        if int(row["size_bytes"]) <= 0:
            raise ValueError(f"{path}: nonpositive size")
        if placement_fields:
            validate_placement(row, path)
        duration = float(row["latency_us"])
        if not math.isfinite(duration):
            raise ValueError(f"{path}: nonfinite component latency")
        # Decimal preserves absolute timestamps above double's integer precision.
        measured = (Decimal(row["end_cpu_ns"]) - Decimal(row["start_cpu_ns"])) / 1000
        if not measured.is_finite() or abs(measured - Decimal(row["latency_us"])) > Decimal("0.000002"):
            raise ValueError(f"{path}: latency disagrees with timestamp endpoints")
        key_fields = COMPONENT_KEY + (PLACEMENT_FIELDS if placement_fields else ())
        key = tuple(row[field] for field in key_fields)
        if key in coordinates:
            raise ValueError(f"{path}: duplicate component coordinate {key}")
        coordinates.add(key)
    required_components = {"gpu_to_host", "host_to_gpu", "host_to_host"} if counters_only else set(COMPONENTS)
    if {row["component"] for row in rows} != required_components:
        requirement = "all three counter components" if counters_only else "all six components"
        raise ValueError(f"{path}: {requirement} are required")
    if placement_fields and not any(row["case"] == "recv_head" for row in rows):
        raise ValueError(f"{path}: recv.head measurement is required")
    if len({row["backend"] for row in rows}) != 1:
        raise ValueError(f"{path}: mixed backends")
    return rows


def summarize_components(rows: list[dict[str, str]], *, by_rank: bool = False) -> list[dict[str, object]]:
    fields = ("backend", "component", "size_bytes")
    if "case" in rows[0]:
        fields += ("case", "memory_kind", "writer_numa", "reader_numa", "memory_numa")
    if by_rank:
        fields += ("rank", "peer") + (("memory_owner",) if "case" in rows[0] else ())
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[field] for field in fields)].append(row)
    order = {name: i for i, name in enumerate(COMPONENTS)}
    summary = []
    for key, samples in sorted(grouped.items(), key=lambda entry: (entry[0][0], order[entry[0][1]], int(entry[0][2]), entry[0][3:])):
        values = [float(sample["latency_us"]) for sample in samples]
        category, label, interval = COMPONENTS[key[1]]
        record = dict(zip(fields, key))
        record.update(category=category, label=label, interval=interval,
                      count=len(values),
                      mean_us=fmean(values), p50_us=percentile(values, .5),
                      p95_us=percentile(values, .95), p99_us=percentile(values, .99),
                      min_us=min(values), max_us=max(values), negative_count=sum(v < 0 for v in values))
        summary.append(record)
    return summary


CONTROL_FIELDS = (
    'record_type', 'backend', 'name', 'case', 'size_bytes', 'sender_numa', 'receiver_numa',
    'rank', 'peer', 'memory_owner', 'memory_kind', 'writer_numa', 'reader_numa', 'memory_numa',
    'count', 'mean_us', 'p50_us', 'p95_us', 'p99_us',
)
def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _control_metadata(directory: Path) -> dict:
    """Retain outcomes of the checks already performed by the benchmark."""
    result = {}
    residuals = []
    placements = []
    kernel_checks = 0
    for path in directory.glob('clock_checks_rank*.csv'):
        for row in read_rows(path):
            if not (int(row['kernel_gpu_before_ns']) <= int(row['driver_gpu_ns']) <= int(row['kernel_gpu_after_ns'])):
                raise ValueError(f'{path}: clock order check failed')
            kernel_checks += 1
    for path in directory.glob('counter_checks_rank*.csv'):
        residuals.extend(abs(float(row['residual_ns'])) for row in read_rows(path))
    for path in directory.glob('numa_placement_rank*.csv'):
        for row in read_rows(path):
            if row['kind'] in {'cpu', 'memory'} and row['target_node'] != row['observed_node']:
                raise ValueError(f'{path}: NUMA placement check failed')
            if row not in placements:
                placements.append(row)
    if kernel_checks:
        result['clock_order_checks'] = {'count': kernel_checks, 'passed': True}
    if residuals:
        result['max_clock_interpolation_residual_ns'] = max(residuals)
    if placements:
        result['placement'] = placements
    return result



def write_costs(directory: Path, output: Path) -> tuple[str, dict]:
    """Turn native component samples into the measured and derived search costs."""
    rows = summarize_components(load_components(directory / "components.csv"), by_rank=True)
    backend = write_control_table(output, rows)
    return backend, _control_metadata(directory)


def write_control_table(output: Path, rows: list[dict]) -> str:
    from orchestrator.profile_loader import component_control_from_rows

    model = component_control_from_rows(rows, source=output)
    placement = dict(sender_numa=model.sender_numa, receiver_numa=model.receiver_numa)
    costs = [dict(row, record_type="component", name=row["component"], **placement) for row in rows]
    for size, _ in model.ce_api.points:
        for name, value in model.paths_us(size).items():
            costs.append(dict(record_type="path", backend=model.backend, name=name,
                              size_bytes=size, mean_us=value, **placement))
    write_rows(output, CONTROL_FIELDS, costs)
    return model.backend
