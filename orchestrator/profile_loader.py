"""Load the fixed offline-profiler directory contract directly."""

from __future__ import annotations

import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from typing import Iterable, Mapping

from .costs import (
    CeServiceModel,
    ControlModel,
    ComponentControlModel,
    ConstantCurve,
    CostModelError,
    PiecewiseLinearCurve,
    ProfileCostModel,
    OverlapRates,
    OverlapServiceModel,
    ReductionServiceModel,
)


class ProfileError(CostModelError):
    """Raised when an offline-profile directory violates its fixed contract."""


DEFAULT_PROFILE_ROOT = Path(__file__).resolve().parents[1] / "artifacts/cost_profile"


_FILES = {
    "ce": Path("ce_transfer/physical.csv"),
    "reduction": Path("reduction/executor_reduce.csv"),
    "control": Path("control/integrated.csv"),
}
_CONTEXTUAL_VALIDATION = Path("ce_transfer/contextual_validation.csv")
_COMPONENT_CONTROL = Path("control/component_summary_by_rank.csv")


def _paths(root: str | Path, backend: str | None = None) -> tuple[Path, dict[str, Path]]:
    if backend not in {None, "gdr", "host"}:
        raise ProfileError("backend must be gdr or host")
    profile_root = Path(root).resolve()
    paths = {name: profile_root / relative for name, relative in _FILES.items()}
    for name, folder in (("ce", "ce_transfer"), ("reduction", "reduction")):
        if (profile_root / folder / "costs.csv").is_file():
            paths[name] = profile_root / folder / "costs.csv"
    control_root = profile_root / "control"
    separate_backends = any((control_root / mode).is_dir() for mode in ("gdr", "host"))
    if separate_backends:
        control_root /= backend or "gdr"
    paths["control"] = control_root / "integrated.csv"
    component_path = control_root / _COMPONENT_CONTROL.name
    if component_path.is_file():
        rows = _read(component_path, ("backend",))
        backends = {row["backend"] for row in rows}
        # Older host datasets predate the direct recv.tail component.
        if separate_backends or backends != {"host"} or any(row.get("case") == "recv_tail" for row in rows):
            paths["control"] = component_path
    if (profile_root / "control/costs.csv").is_file():
        paths["control"] = profile_root / "control/costs.csv"
    missing = [path for path in paths.values() if not path.is_file()]
    if missing:
        raise ProfileError(
            "offline profile is incomplete; missing "
            + ", ".join(str(path) for path in missing)
        )
    return profile_root, paths


def _read(path: Path, required: Iterable[str]) -> list[dict[str, str]]:
    try:
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            columns = set(reader.fieldnames or ())
            missing = sorted(set(required) - columns)
            if missing:
                raise ProfileError(f"{path}: missing columns {missing}")
            rows = list(reader)
    except OSError as error:
        raise ProfileError(f"cannot read {path}: {error}") from error
    if not rows:
        raise ProfileError(f"profile CSV is empty: {path}")
    return rows


def _integer(row: Mapping[str, str], field: str, *, minimum: int = 0) -> int:
    try:
        value = int(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ProfileError(f"field {field!r} must be an integer") from error
    if value < minimum:
        raise ProfileError(f"field {field!r} must be >= {minimum}")
    return value


def _number(row: Mapping[str, str], field: str, *, minimum: float = 0.0) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ProfileError(f"field {field!r} must be numeric") from error
    if not math.isfinite(value) or value < minimum:
        raise ProfileError(f"field {field!r} must be finite and >= {minimum}")
    return value


def _curve(points: Iterable[tuple[int, float]]) -> PiecewiseLinearCurve:
    return PiecewiseLinearCurve(tuple(points))


def _load_ce(path: Path) -> CeServiceModel:
    rows = _read(path, ("size_bytes", "state", "ce_duration_us"))
    grouped: dict[str, list[tuple[int, float]]] = {}
    seen: set[tuple[str, int]] = set()
    for line, row in enumerate(rows, start=2):
        try:
            size = _integer(row, "size_bytes", minimum=1)
            key = row["state"]
            coordinate = (key, size)
            if coordinate in seen:
                raise ProfileError(f"duplicate CE coordinate {coordinate}")
            seen.add(coordinate)
            grouped.setdefault(key, []).append(
                (size, _number(row, "ce_duration_us"))
            )
        except ProfileError as error:
            raise ProfileError(f"{path}:{line}: {error}") from error
    return CeServiceModel({key: _curve(points) for key, points in grouped.items()})


def _load_executor_reduction(
    path: Path, *, datatype: str
) -> ReductionServiceModel:
    """Load isolated Reduce timings from the reduction cost table."""

    rows = _read(
        path,
        (
            "blocks",
            "sources",
            "datatype",
            "reduction_bytes",
            "reduction_us",
        ),
    )
    samples: dict[tuple[int, int, int], list[float]] = {}
    for line, row in enumerate(rows, start=2):
        try:
            if row["datatype"] != datatype:
                continue
            key = (
                _integer(row, "blocks", minimum=1),
                _integer(row, "sources", minimum=2),
                _integer(row, "reduction_bytes", minimum=16),
            )
            samples.setdefault(key, []).append(
                _number(row, "reduction_us")
            )
        except ProfileError as error:
            raise ProfileError(f"{path}:{line}: {error}") from error
    if not samples:
        raise ProfileError(
            f"{path}: no {datatype} executor Reduce samples"
        )
    grouped: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for (blocks, sources, size), values in samples.items():
        grouped.setdefault((blocks, sources), []).append(
            (size, median(values))
        )
    return ReductionServiceModel(
        {key: _curve(points) for key, points in grouped.items()}
    )


def _median_curves(
    rows: Iterable[Mapping[str, str]],
    *,
    x_field: str,
    value_fields: Iterable[str],
) -> dict[str, PiecewiseLinearCurve]:
    grouped: dict[str, dict[int, list[float]]] = {
        field: {} for field in value_fields
    }
    for row in rows:
        x = _integer(row, x_field, minimum=1)
        for field in grouped:
            grouped[field].setdefault(x, []).append(_number(row, field))
    return {
        field: _curve(
            (x, median(values)) for x, values in sorted(by_x.items())
        )
        for field, by_x in grouped.items()
    }


def _load_control(path: Path) -> ControlModel:
    fields = (
        "event_detection_us",
        "event_to_send_publish_us",
        "copy_end_to_send_gpu_observe_us",
        "copy_end_to_recv_gpu_observe_us",
    )
    rows = _read(path, ("backend", "size_bytes", "sample", *fields))
    backends = {row["backend"] for row in rows}
    if len(backends) != 1 or not backends <= {"host", "gdr"}:
        raise ProfileError(
            f"{path}: backend must contain exactly one of host or gdr"
        )
    curves = _median_curves(rows, x_field="size_bytes", value_fields=fields)
    publish_samples: dict[int, list[float]] = {}
    for row in rows:
        size = _integer(row, "size_bytes", minimum=1)
        publish_samples.setdefault(size, []).append(
            _number(row, "event_detection_us")
            + _number(row, "event_to_send_publish_us")
        )
    publish_points = tuple(
        (size, median(values))
        for size, values in sorted(publish_samples.items())
    )
    return ControlModel(
        backend=next(iter(backends)),
        sender_publish=_curve(publish_points),
        sender_visible=curves["copy_end_to_send_gpu_observe_us"],
        receiver_visible=curves["copy_end_to_recv_gpu_observe_us"],
    )


def _validate_contextual(path: Path) -> None:
    """Validate the contextual artifact without installing it as a cost key."""

    rows = _read(
        path,
        (
            "pattern",
            "nranks",
            "k",
            "round",
            "copy_size_bytes",
            "state",
            "ce_duration_us",
        ),
    )
    for line, row in enumerate(rows, start=2):
        try:
            if not row["pattern"]:
                raise ProfileError("pattern must be non-empty")
            _integer(row, "nranks", minimum=2)
            _integer(row, "k", minimum=1)
            _integer(row, "round", minimum=0)
            _integer(row, "copy_size_bytes", minimum=1)
            _number(row, "ce_duration_us")
        except ProfileError as error:
            raise ProfileError(f"{path}:{line}: {error}") from error


def load_component_control(path: str | Path) -> ComponentControlModel:
    """Compose one measured sender/receiver placement using component means."""
    path = Path(path)
    rows = _read(path, ("backend", "component", "case", "rank", "peer", "size_bytes",
                        "mean_us", "count", "memory_owner", "memory_kind",
                        "writer_numa", "reader_numa", "memory_numa"))
    return _constant_control(component_control_from_rows(rows, source=path), rows)


def _constant_control(model: ComponentControlModel,
                      rows: list[dict[str, str]]) -> ComponentControlModel:
    """Pool component means across message sizes using measured sample counts."""
    curves = {}
    for name in ("ce_api", "ce_submit_to_start", "ce_completion_to_host"):
        selected = [r for r in rows if r["component"] == name and r["case"] == "ce"
                    and int(r["rank"]) == 0 and int(r["peer"]) == 1]
        count = sum(int(r["count"]) for r in selected)
        curves[name] = ConstantCurve(
            math.fsum(float(r["mean_us"]) * int(r["count"]) for r in selected) / count
        )
    constant = replace(model, **curves, path_curves=None)
    return replace(constant, path_curves={
        name: ConstantCurve(value) for name, value in constant.paths_us(0).items()
    })


def component_control_from_rows(
    rows: list[dict[str, str]], *, source: str | Path = "components",
) -> ComponentControlModel:
    """Build the component model shared by cost-table export and loading."""
    path = Path(source)
    backends = {r["backend"] for r in rows}
    if len(backends) != 1 or not backends <= {"gdr", "host"}:
        raise ProfileError(f"{path}: component composition requires exactly one backend")
    backend = next(iter(backends))
    indexed = {}
    for row in rows:
        key = (row["component"], row["case"], _integer(row, "rank"),
               _integer(row, "peer"), _integer(row, "size_bytes", minimum=1))
        if key in indexed:
            raise ProfileError(f"{path}: duplicate component coordinate or mixed NUMA placements: {key}")
        _integer(row, "count", minimum=1)
        _number(row, "mean_us", minimum=-math.inf if key[0] == "ce_submit_to_start" else 0)
        indexed[key] = row

    def counter(component: str, case: str, rank: int, peer: int) -> Mapping[str, str]:
        key = (component, case, rank, peer, 8)
        if key not in indexed:
            raise ProfileError(f"{path}: missing counter component {key}")
        return indexed[key]

    local = {(component, rank): counter(component, "local", rank, rank)
             for component in ("gpu_to_host", "host_to_gpu") for rank in (0, 1)}
    nodes = [_integer(local[("gpu_to_host", rank)], "writer_numa") for rank in (0, 1)]
    credit = counter("gpu_to_host", "recv_head", 1, 0)
    relay = counter("host_to_host", "completion", 0, 1)
    direct = counter("host_to_gpu", "recv_tail", 0, 1) if backend == "host" else None
    for row in [*local.values(), credit, relay, *([direct] if direct is not None else [])]:
        rank, peer = int(row["rank"]), int(row["peer"])
        owner = peer if row["case"] in {"completion", "recv_tail"} else rank
        gpu_memory = row["component"] == "host_to_gpu" and backend == "gdr"
        expected = {
            "memory_owner": str(owner), "memory_kind": "gpu" if gpu_memory else "host",
            "writer_numa": str(nodes[rank]), "reader_numa": str(nodes[peer]),
            "memory_numa": "-1" if gpu_memory else str(nodes[owner]),
        }
        if any(row[key] != value for key, value in expected.items()):
            raise ProfileError(f"{path}: inconsistent counter ownership or NUMA placement")

    curves = {}
    for component in ("ce_api", "ce_submit_to_start", "ce_completion_to_host"):
        points = [(size, float(row["mean_us"])) for (name, case, rank, peer, size), row in indexed.items()
                  if (name, case, rank, peer) == (component, "ce", 0, 1)]
        if not points:
            raise ProfileError(f"{path}: missing CE component {component}")
        curves[component] = PiecewiseLinearCurve(tuple(points), allow_negative=component == "ce_submit_to_start")
    return ComponentControlModel(
        backend=backend, **curves,
        sender_gpu_to_host=float(local[("gpu_to_host", 0)]["mean_us"]),
        sender_host_to_gpu=float(local[("host_to_gpu", 0)]["mean_us"]),
        receiver_gpu_to_host=float(local[("gpu_to_host", 1)]["mean_us"]),
        receiver_host_to_gpu=float(local[("host_to_gpu", 1)]["mean_us"]),
        proxy_to_proxy=float(relay["mean_us"]),
        receiver_gpu_to_sender_host=float(credit["mean_us"]),
        sender_numa=nodes[0], receiver_numa=nodes[1],
        sender_host_to_receiver_gpu=float(direct["mean_us"]) if direct is not None else None,
    )


def load_control_costs(path: str | Path, *, backend: str | None = None) -> ComponentControlModel:
    """Read components and their saved path costs from one backend-keyed table."""
    path = Path(path)
    rows = _read(path, ("record_type", "backend", "name", "size_bytes", "mean_us",
                        "sender_numa", "receiver_numa", "case", "rank", "peer", "count",
                        "memory_owner", "memory_kind", "writer_numa", "reader_numa", "memory_numa"))
    backends = {r["backend"] for r in rows}
    if not backends <= {"gdr", "host"}:
        raise ProfileError(f"{path}: unknown backend")
    selected = backend or ("gdr" if "gdr" in backends else "host")
    if selected not in backends:
        raise ProfileError(f"{path}: no measurements for backend {selected!r}")
    rows = [r for r in rows if r["backend"] == selected]
    if any(r["record_type"] not in {"component", "path"} for r in rows):
        raise ProfileError(f"{path}: unknown cost record type")
    components = [dict(r, component=r["name"]) for r in rows if r["record_type"] == "component"]
    model = component_control_from_rows(components, source=path)
    for row in rows:
        if (_integer(row, "sender_numa"), _integer(row, "receiver_numa")) != (model.sender_numa, model.receiver_numa):
            raise ProfileError(f"{path}: mixed path NUMA placements")
    expected = {(name, size): value for size, _ in model.ce_api.points
                for name, value in model.paths_us(size).items()}
    saved = {}
    for row in rows:
        if row["record_type"] != "path":
            continue
        key = (row["name"], _integer(row, "size_bytes", minimum=1))
        if key in saved:
            raise ProfileError(f"{path}: duplicate path coordinate {key}")
        saved[key] = _number(row, "mean_us")
    if saved.keys() != expected.keys():
        raise ProfileError(f"{path}: missing or unexpected assembled paths")
    if any(not math.isclose(saved[key], value, rel_tol=1e-10, abs_tol=1e-10)
           for key, value in expected.items()):
        raise ProfileError(f"{path}: saved path costs disagree with component means")
    # Validate the saved size-specific paths before adopting the searcher's
    # size-independent coordination approximation. The profile stays unchanged.
    return _constant_control(model, components)


def _load_overlap(path: Path, *, datatype: str, ce: CeServiceModel,
                  reduction: ReductionServiceModel) -> OverlapServiceModel:
    rows = _read(path, ("datatype", "blocks", "sources", "reduction_bytes", "ce_bytes",
                        "state", "gpu", "status", "usable_samples", "overlap_us",
                        "ce_solo_us", "reduction_solo_us", "ce_rate_per_us",
                        "reduction_rate_per_us"))
    grouped = {}
    seen = set()
    for line, row in enumerate(rows, start=2):
        if row["datatype"] != datatype:
            continue
        try:
            blocks = _integer(row, "blocks", minimum=1)
            sources = _integer(row, "sources", minimum=2)
            ce_bytes = _integer(row, "ce_bytes", minimum=1)
            reduction_bytes = _integer(row, "reduction_bytes", minimum=1)
            state = row["state"]
            if state not in {"idle", "busy"}:
                raise ProfileError("unknown CE state")
            key = (blocks, sources, ce_bytes, reduction_bytes, state)
            coordinate = (key, _integer(row, "gpu"))
            if coordinate in seen:
                raise ProfileError("duplicate overlap coordinate")
            seen.add(coordinate)
            solo_ce = dict(ce.curves[state].points)[ce_bytes]
            solo_reduction = dict(reduction.curves[(blocks, sources)].points)[reduction_bytes]
            if not (math.isclose(solo_ce, _number(row, "ce_solo_us"), rel_tol=1e-9)
                    and math.isclose(solo_reduction, _number(row, "reduction_solo_us"), rel_tol=1e-9)):
                raise ProfileError("overlap standalone baselines disagree with current tables")
            if row["status"] != "ok":
                if row["ce_rate_per_us"] or row["reduction_rate_per_us"]:
                    raise ProfileError("flagged overlap rates must be blank")
                continue
            samples = _integer(row, "usable_samples", minimum=1)
            exposure = samples * _number(row, "overlap_us")
            rates = OverlapRates(_number(row, "ce_rate_per_us"),
                                 _number(row, "reduction_rate_per_us"))
            if exposure <= 0:
                raise ProfileError("valid overlap requires positive exposure")
            grouped.setdefault(key, []).append((exposure, rates, samples))
        except (CostModelError, KeyError) as error:
            raise ProfileError(f"{path}:{line}: {error}") from error
    if not grouped:
        raise ProfileError(f"{path}: no valid {datatype} overlap rates")
    pooled = {}
    for key, measurements in grouped.items():
        exposure = math.fsum(w for w, _, _ in measurements)
        pooled[key] = OverlapRates(
            math.fsum(w * rates.ce_per_us for w, rates, _ in measurements) / exposure,
            math.fsum(w * rates.reduction_per_us for w, rates, _ in measurements) / exposure,
            len(measurements), sum(n for _, _, n in measurements),
        )
    return OverlapServiceModel(pooled)


def load_profile_cost_model(
    root: str | Path = DEFAULT_PROFILE_ROOT, *, datatype: str = "float16", backend: str | None = None
) -> ProfileCostModel:
    """Load all physical costs from one complete offline-profile directory."""

    profile_root, paths = _paths(root, backend)
    contextual_validation = profile_root / _CONTEXTUAL_VALIDATION
    if contextual_validation.is_file():
        _validate_contextual(contextual_validation)
    reduction = _load_executor_reduction(
        paths["reduction"], datatype=datatype
    )
    component_control = paths["control"].name in {_COMPONENT_CONTROL.name, "costs.csv"}
    if paths["control"].name == "costs.csv":
        control = load_control_costs(paths["control"], backend=backend)
    else:
        control = (load_component_control(paths["control"]) if component_control
                   else _load_control(paths["control"]))
    if backend is not None and control.backend != backend:
        raise ProfileError(f"requested backend {backend!r} does not match profile backend {control.backend!r}")
    ce = _load_ce(paths["ce"])
    overlap_path = profile_root / "overlap/costs.csv"
    hashes = {p.relative_to(profile_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in referenced_profile_files(profile_root, backend=backend)}
    manifest_path = profile_root / "manifest.json"
    if overlap_path.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        metadata = manifest.get("measurements", {}).get("overlap", {})
        for relative, expected in metadata.get("baseline_sha256", {}).items():
            if hashes.get(relative) != expected:
                raise ProfileError(f"stale overlap baseline: {relative}")
        if metadata.get("direction", "bidirectional") != "bidirectional":
            raise ProfileError("overlap profile must describe bidirectional CE")
        if metadata.get("threads", 512) != 512:
            raise ProfileError("overlap profile must use 512 reduction threads")
        for relative, info in manifest.get("datasets", {}).items():
            if relative in hashes and hashes[relative] != info["sha256"]:
                raise ProfileError(f"profile hash mismatch: {relative}")
    return ProfileCostModel(
        ce=ce,
        reduction=reduction,
        control=control,
        overlap=(_load_overlap(overlap_path, datatype=datatype, ce=ce, reduction=reduction)
                 if overlap_path.is_file() else None),
        profile_hashes=hashes,
        assumptions=(
            "CE cost depends on bytes and idle/busy state, not collective labels.",
            "Reduction cost depends on total output bytes, source count, and SM allocation.",
            f"Reduction cost uses {datatype} timings from the current GPU executor.",
            *((
                "Valid GPU rows estimate a symmetric profile; rates pool inferred progress over total usable overlap exposure.",
                "Overlap uses exact measured CE/reduction pairs; unsupported pairs are rejected, without clamping or extrapolation.",
                "Each rank's outgoing CE and local reduction use the measured bidirectional-pair rates; ranks share the same profile.",
            ) if overlap_path.is_file() else ("Legacy profile has no CE-reduction overlap rates.",)),
            *((
                "Coordination components use sample-weighted means across sizes, independent of transfer size.",
                "Coordination paths sum measured component means, with CE API and signed submission offsets modeled separately.",
                "GPU publication and receiver credit have explicit observation delays before transfer issue.",
                "One measured sender/receiver NUMA placement represents every modeled connection.",
                ("GDR receive notification uses sender CPU to receiver CPU to receiver GPU."
                 if control.backend == "gdr" else
                 "Mapped-host receive notification uses the measured direct sender CPU to receiver GPU path."),
            ) if component_control else (
                "Legacy control uses integrated CE-end milestones and zero issue/readiness costs.",
            )),
            "Every CE transfer exposes explicit sender-publication, sender-GPU-completion, and receiver-GPU-completion nodes.",
            "The global event ring has eight slots and is independent of connection FIFO depth.",
            "Kernel epilogues wait only for the latest sender completion per peer.",
            "Receiver visibility is identical for RecvFifo, Scratch, and Output destinations.",
        ),
    )


def referenced_profile_files(root: str | Path, *, backend: str | None = None) -> tuple[Path, ...]:
    """Return the authoritative inputs used by an offline profile."""

    profile_root, paths = _paths(root, backend)
    files = [paths[name] for name in _FILES]
    contextual_validation = profile_root / _CONTEXTUAL_VALIDATION
    if contextual_validation.is_file():
        files.append(contextual_validation)
    for relative in ("overlap/costs.csv", "manifest.json"):
        path = profile_root / relative
        if path.is_file():
            files.append(path)
    return tuple(files)


__all__ = (
    "ProfileError",
    "load_profile_cost_model",
    "load_component_control",
    "load_control_costs",
    "component_control_from_rows",
    "referenced_profile_files",
)
