#!/usr/bin/env python3
"""Search collective pipelines and export the predicted latency–SM frontier."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time
from typing import Callable, Sequence

from orchestrator.artifacts import (
    bind_resource_requirements,
)
from orchestrator.artifacts.plan import BoundResourceRequirements
from orchestrator.costs import (
    CostModelError,
    CostOutOfRange,
)
from orchestrator.explorer import (
    ExploredCandidate,
    build_direct_replicate_candidate,
    build_pairwise_rs_candidate,
    build_recursive_exchange_candidate,
    build_ring_reduce_scatter_candidate,
    build_ring_rs_pairwise_ag_candidate,
    build_ring_rs_recursive_doubling_ag_candidate,
    build_ring_rs_ring_ag_candidate,
)
from orchestrator.profile_loader import (
    load_profile_cost_model,
)


from orchestrator.simulation.grouping import SlowerThanIncumbent
from orchestrator import dataset
from orchestrator.simulation.assumptions import ASSUMPTION


MIB = 1 << 20


def _integers(value: str) -> tuple[int, ...]:
    result = tuple(int(item) for item in value.split(",") if item)
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError(
            "expected comma-separated positive integers"
        )
    return result


def _candidate_key(candidate: ExploredCandidate) -> tuple[object, ...]:
    metadata = candidate.pipeline.metadata
    return (
        candidate.latency_us,
        str(metadata.get("template", "")),
        int(metadata.get("chunk_count", 0)),
        tuple(
            tuple(int(value) for value in row)
            for row in metadata.get("reduction_groups", ())
        ),
        candidate.pipeline.name,
    )


def _allreduce_candidate_factories(
    *,
    nranks: int,
    size: int,
    sm: int,
    chunks: int,
    inplace: bool,
    minimum: int,
    maximum: int,
    model: object,
    resource_limits: BoundResourceRequirements | None = None,
    latency_limit_us: float | None = None,
) -> tuple[tuple[str, Callable[[], ExploredCandidate]], ...]:
    common = {
        "nranks": nranks,
        "representative_message_bytes": size,
        "min_valid_message_bytes": minimum,
        "max_valid_message_bytes": maximum,
        "chunk_count": chunks,
        "sm_allocation": sm,
        "cost_model": model,
        "inplace": inplace,
    }
    return (
        ("direct_replicate_reduce",
         lambda: build_direct_replicate_candidate(**common, resource_limits=resource_limits, latency_limit_us=latency_limit_us)),
        ("recursive_exchange",
         lambda: build_recursive_exchange_candidate(**common)),
        ("ring_rs_ring_ag",
         lambda: build_ring_rs_ring_ag_candidate(**common)),
        ("ring_rs_pairwise_ag",
         lambda: build_ring_rs_pairwise_ag_candidate(**common)),
        ("ring_rs_recursive_doubling_ag",
         lambda: build_ring_rs_recursive_doubling_ag_candidate(**common)),
        ("pairwise_rs_ring_ag",
         lambda: build_pairwise_rs_candidate(
             **common, allgather_topology="ring", resource_limits=resource_limits, latency_limit_us=latency_limit_us)),
        ("pairwise_rs_pairwise_ag",
         lambda: build_pairwise_rs_candidate(
             **common, allgather_topology="pairwise", resource_limits=resource_limits, latency_limit_us=latency_limit_us)),
        ("pairwise_rs_recursive_doubling_ag",
         lambda: build_pairwise_rs_candidate(
             **common, allgather_topology="recursive_doubling", resource_limits=resource_limits, latency_limit_us=latency_limit_us)),
    )


def _reduce_scatter_candidate_factories(
    *,
    nranks: int,
    size: int,
    sm: int,
    chunks: int,
    minimum: int,
    maximum: int,
    model: object,
    resource_limits: BoundResourceRequirements | None = None,
    latency_limit_us: float | None = None,
) -> tuple[tuple[str, Callable[[], ExploredCandidate]], ...]:
    common = {
        "nranks": nranks,
        "representative_message_bytes": size,
        "min_valid_message_bytes": minimum,
        "max_valid_message_bytes": maximum,
        "chunk_count": chunks,
        "sm_allocation": sm,
        "cost_model": model,
    }
    return (
        ("ring_reduce_scatter",
         lambda: build_ring_reduce_scatter_candidate(**common)),
        ("pairwise_reduce_scatter",
         lambda: build_pairwise_rs_candidate(
             **common,
             allgather_topology=None,
             inplace=False,
             resource_limits=resource_limits, latency_limit_us=latency_limit_us,
         )),
    )


def mark_frontier(rows: list[dict]) -> None:
    """Mark per-SM winners for Figures 6 and 7. Equal latencies favor fewer SMs."""
    groups = {}
    for row in rows:
        groups.setdefault((row["mode"], row["message_bytes"]), []).append(row)
    for winners in groups.values():
        best_latency = float("inf")
        for row in sorted(winners, key=lambda item: item["sm_allocation"]):
            latency = row["predicted_latency_us"]
            row["on_frontier"] = latency < best_latency
            best_latency = min(latency, best_latency)
            row["figure6_selected"] = False
        best = min(winners, key=lambda item: (item["predicted_latency_us"], item["sm_allocation"]))
        best["figure6_selected"] = True


def main(argv: Sequence[str] | None = None) -> int:
    package = Path(__file__).resolve().parent
    repo = package.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=package / "configs/paper.json",
                        help="search configuration (default: paper grid, two ranks)")
    parser.add_argument("--profile", type=Path, default=repo / "artifacts/cost_profile")
    parser.add_argument("--output", type=Path, help="destination for the selected plans and search report")
    parser.add_argument("--nranks", type=int, choices=(2, 4, 8), help="override the configured rank count")
    parser.add_argument("--datatype", choices=("float16", "bfloat16", "float32", "int32"))
    parser.add_argument("--sizes-mib", type=_integers)
    parser.add_argument("--sms", type=_integers)
    parser.add_argument("--chunks", type=_integers)
    parser.add_argument("--modes", nargs="+", choices=(
        "allreduce_out_of_place", "allreduce_inplace", "reduce_scatter_out_of_place"))
    parser.add_argument("--templates", nargs="+", help="restrict search to the named templates")
    parser.add_argument("--fifo-slot-bytes", type=int)
    parser.add_argument("--scratch-bytes", type=int)
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text())
        names = {"nranks", "datatype", "sizes_mib", "sms", "chunks", "modes", "fifo_slot_bytes", "scratch_bytes"}
        if not isinstance(config, dict) or set(config) != names:
            raise ValueError(f"search configuration must define {', '.join(sorted(names))}")
        for name in names:
            if getattr(args, name) is None:
                setattr(args, name, config[name])
        manifest = json.loads((args.profile / "manifest.json").read_text())
        args.backend, = manifest["backends"]
        if args.backend not in ("gdr", "host"):
            raise ValueError(f"unknown profile backend {args.backend!r}")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    for name in ("sizes_mib", "sms", "chunks"):
        values = getattr(args, name)
        if (not isinstance(values, (tuple, list)) or not values
                or any(type(v) is not int or v <= 0 for v in values) or len(values) != len(set(values))):
            parser.error(f"{name} must contain distinct positive integers")
    if args.nranks not in (2, 4, 8) or args.datatype not in ("float16", "bfloat16", "float32", "int32"):
        parser.error("unsupported rank count or datatype")
    if (not isinstance(args.modes, list) or not args.modes
            or any(mode not in ("allreduce_out_of_place", "allreduce_inplace", "reduce_scatter_out_of_place")
                   for mode in args.modes) or len(set(args.modes)) != len(args.modes)):
        parser.error("invalid collective modes")
    if (type(args.fifo_slot_bytes) is not int or args.fifo_slot_bytes <= 0
            or type(args.scratch_bytes) is not int or args.scratch_bytes < 0):
        parser.error("invalid executor resource sizes")
    if args.output is None:
        args.output = repo / "artifacts/plans" / f"np{args.nranks}"

    sizes = tuple(size * MIB for size in args.sizes_mib)
    minimum = min(sizes)
    maximum = max(sizes)
    model = load_profile_cost_model(
        args.profile, datatype=args.datatype, backend=args.backend
    )
    if model.overlap is None:
        parser.error("search requires measured overlap/costs.csv")
    measured_sms = {sm for sm, _ in model.reduction.curves}
    missing_sms = sorted(set(args.sms) - measured_sms)
    if missing_sms:
        parser.error(f"reduction profile lacks measurements for SM allocations {missing_sms}. "
                     f"Measured allocations are {sorted(measured_sms)}.")
    resource_limits = BoundResourceRequirements(args.fifo_slot_bytes, args.scratch_bytes)
    model.assumptions = tuple(a for a in model.assumptions
        if a != "GPU publication and receiver credit have explicit observation delays before transfer issue.") + (
        "GPU publication and retained receiver-credit dependencies have explicit observation delays before transfer issue.",
        ASSUMPTION,
    )
    with dataset.staging_directory(args.output) as stage:
        rows, cases = [], []
        overall_start = time.perf_counter()
        for mode in args.modes:
            collective = "reducescatter" if mode == "reduce_scatter_out_of_place" else "allreduce"
            for size in sizes:
                for sm in args.sms:
                    candidates = []
                    for chunks in args.chunks:
                        common = dict(nranks=args.nranks, size=size, sm=sm, chunks=chunks,
                                      minimum=minimum, maximum=maximum, model=model,
                                      latency_limit_us=min((c.latency_us for c, _ in candidates), default=None)
                                      if args.nranks == 8 else None,
                                      resource_limits=resource_limits)
                        factories = (_reduce_scatter_candidate_factories(**common) if collective == "reducescatter"
                                     else _allreduce_candidate_factories(**common, inplace=mode == "allreduce_inplace"))
                        for template, factory in factories:
                            if args.templates is not None and template not in args.templates:
                                continue
                            started = time.perf_counter()
                            model.missing_overlap_queries.clear()
                            case = dict(sequence=len(cases), mode=mode, size_mib=size // MIB,
                                        sm=sm, chunks=chunks, template=template)
                            try:
                                candidate = factory()
                                requirements = bind_resource_requirements(candidate.pipeline, size)
                                if (requirements.fifo_slot_bytes > args.fifo_slot_bytes
                                        or requirements.scratch_bytes > args.scratch_bytes):
                                    raise CostOutOfRange("executor resource limit")
                            except SlowerThanIncumbent as error:
                                case.update(status="pruned_latency_bound", reason=str(error))
                            except CostOutOfRange as error:
                                message = str(error)
                                resource = "executor" in message and ("limit" in message or "exceeds" in message)
                                case.update(status="rejected_resource" if resource else "rejected_profile",
                                            reason=message, exception_type=type(error).__name__)
                            except CostModelError as error:
                                raise RuntimeError(f"offline profile cannot evaluate {case}: {error}") from error
                            except ValueError as error:
                                # Invalid candidate configurations are auditable. Unexpected
                                # model/projection failures must not publish a partial grid.
                                if any(word in str(error) for word in ("asymmetric", "folded", "representative")):
                                    raise
                                case.update(status="rejected_configuration", reason=str(error),
                                            exception_type=type(error).__name__)
                            else:
                                metadata = candidate.pipeline.metadata
                                case.update(status="completed", predicted_latency_us=candidate.latency_us,
                                            reduction_groups=metadata.get("reduction_groups", ()),
                                            grouping_search=metadata.get("grouping_search", {}),
                                            fifo_slot_bytes=requirements.fifo_slot_bytes,
                                            scratch_bytes=requirements.scratch_bytes)
                                candidates.append((candidate, case))
                            case.update(seconds=time.perf_counter() - started,
                                        elapsed_seconds=time.perf_counter() - overall_start,
                                        missing_overlap_queries=sorted(model.missing_overlap_queries))
                            if case["status"] == "completed":
                                case["coverage_status"] = ("unsupported_overlap_branches" if case["missing_overlap_queries"]
                                                           else "no_missing_overlap_queries")
                            cases.append(case)
                    if not candidates:
                        raise RuntimeError(f"no feasible candidate for {mode}, {size} bytes, {sm} SMs")
                    candidate, case = min(candidates, key=lambda pair: _candidate_key(pair[0]))
                    content = (json.dumps(dict(candidate.plan), indent=2) + "\n").encode()
                    relative = dataset.store_plan(stage, content)
                    case["plan"] = relative
                    rows.append(dict(mode=mode, collective=collective,
                        buffer_aliasing=candidate.pipeline.aliasing.value, message_bytes=size,
                        sm_allocation=sm, model_rank=1, predicted_latency_us=candidate.latency_us,
                        template=case["template"], chunk_count=case["chunks"],
                        reduction_groups=case["reduction_groups"], grouping_search=case["grouping_search"],
                        fifo_slot_bytes=case["fifo_slot_bytes"], scratch_bytes=case["scratch_bytes"],
                        plan=relative, coverage_status=case["coverage_status"],
                        missing_overlap_queries=case["missing_overlap_queries"]))
        mark_frontier(rows)
        elapsed = time.perf_counter() - overall_start
        report = dict(format="ce-v2-modeled-frontier-v1", nranks=args.nranks, datatype=args.datatype,
                      profile=os.path.relpath(args.profile.resolve(), args.output.resolve()), control_backend=model.control.backend,
                      control_model=type(model.control).__name__, cost_assumptions=model.assumptions,
                      profile_hashes=dict(model.profile_hashes), overlap_configurations=len(model.overlap.rates),
                      grouping_pruning="earlier time at equivalent continuation state, plus admissible completion bounds",
                      sizes_bytes=sizes, sm_allocations=args.sms, chunk_counts=args.chunks,
                      modes=args.modes, templates=args.templates, top_n=1,
                      fifo_slot_bytes=args.fifo_slot_bytes, scratch_bytes=args.scratch_bytes,
                      candidates=rows, cases="cases.csv", complete_grid=True)
        dataset.write_cases(stage, cases)
        validation = dataset.check_frontier(stage, report)
        details = dict(total_cases=len(cases), counts=dict(Counter(c["status"] for c in cases)),
                       search_seconds=elapsed,
                       completed_with_coverage_flags=sum(c["status"] == "completed" and bool(c["missing_overlap_queries"])
                                                         for c in cases),
                       validation=validation, cases_sha256=dataset.sha256(stage / "cases.csv"))
        dataset.publish(stage, args.output, report, details)
    print(f"wrote {len(rows)} candidates from {len(cases)} cases to {args.output}; elapsed={elapsed:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
