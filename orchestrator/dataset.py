"""One current search dataset, with shared plans and transactional replacement."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

CASE_FIELDS = (
    "sequence", "mode", "size_mib", "sm", "chunks", "template", "status",
    "seconds", "elapsed_seconds", "predicted_latency_us", "reduction_groups",
    "grouping_search", "coverage_status", "missing_overlap_queries",
    "fifo_slot_bytes", "scratch_bytes", "plan", "reason", "exception_type", "stage",
)

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def store_plan(directory: Path, content: bytes) -> str:
    """Preserve exact plan bytes and deduplicate by their full SHA-256."""
    name = hashlib.sha256(content).hexdigest()
    relative = Path("plans") / f"{name}.json"
    target = directory / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != content:
            raise ValueError(f"plan hash collision: {target}")
    else:
        target.write_bytes(content)
    return str(relative)


def write_cases(directory: Path, cases: list[dict]) -> None:
    with (directory / "cases.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CASE_FIELDS)
        writer.writeheader()
        for case in cases:
            row = {key: case.get(key, "") for key in CASE_FIELDS}
            for key, value in row.items():
                if isinstance(value, (dict, list, tuple)):
                    row[key] = json.dumps(value, separators=(",", ":"))
            writer.writerow(row)


def check_frontier(directory: Path, report: dict) -> dict:
    """Verify every executable reference and reject unreferenced plan files."""

    keys, files, groups = set(), set(), Counter()
    for candidate in report["candidates"]:
        group = (candidate["mode"], candidate["message_bytes"], candidate["sm_allocation"])
        key = (*group, int(candidate["model_rank"]))
        if key in keys:
            raise ValueError(f"duplicate frontier candidate: {key}")
        keys.add(key)
        groups[group] += 1
        relative = Path(candidate["plan"])
        if relative.is_absolute() or relative.parent != Path("plans"):
            raise ValueError(f"plan must be local to plans/: {relative}")
        path = directory / relative
        if path.is_symlink() or path.stem != sha256(path):
            raise ValueError(f"plan content/hash mismatch: {path}")
        plan = json.loads(path.read_text())
        checks = (
            plan["format"] == "ce-connection-v2",
            len(plan["rank_programs"]) == report["nranks"],
            plan["collective"] == candidate["collective"],
            plan["buffer_aliasing"] == candidate["buffer_aliasing"],
            plan["num_blocks"] == candidate["sm_allocation"],
            plan["num_threads_per_block"] == 512,
            plan["metadata"]["template"] == candidate["template"],
            plan["metadata"]["chunk_count"] == candidate["chunk_count"],
            tuple(map(tuple, plan["metadata"].get("reduction_groups", [])))
            == tuple(map(tuple, candidate["reduction_groups"])),
            candidate["fifo_slot_bytes"] <= report["fifo_slot_bytes"],
            candidate["scratch_bytes"] <= report["scratch_bytes"],
        )
        constraint = plan["message_size_constraints"]
        size = candidate["message_bytes"]
        if not (all(checks) and constraint["min_bytes"] <= size <= constraint["max_bytes"]
                and size % constraint["multiple_of"] == 0):
            raise ValueError(f"frontier and executable plan disagree: {key}")
        files.add(relative)
    if files != {p.relative_to(directory) for p in (directory / "plans").glob("*")}:
        raise ValueError("unreferenced or missing plan files")
    return dict(frontier_candidates=len(keys), frontier_groups=len(groups), unique_plans=len(files),
                selected_candidates_with_coverage_flags=sum(bool(c.get("missing_overlap_queries"))
                                                            for c in report["candidates"]),
                plan_references_valid=True, plans_match_candidates=True)


@contextmanager
def staging_directory(output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-work-", dir=output.parent))
    try:
        yield stage
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def publish(stage: Path, output: Path, report: dict, details: dict) -> None:
    """Replace a completed rank dataset; retain the old copy only during commit."""
    report["search_summary"] = details
    write_json(stage / "modeled_frontier.json", report)
    descriptor = os.open(output.parent, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        if output.exists() and any(output.iterdir()) and not (output / "modeled_frontier.json").is_file():
            raise ValueError(f"output directory already contains unrelated files: {output}")
        backup = stage.with_name(stage.name + "-previous")
        had_old = output.exists()
        if had_old:
            output.rename(backup)
        try:
            stage.rename(output)
        except BaseException:
            if output.exists():
                output.rename(stage)
            if had_old:
                backup.rename(output)
            raise
        if had_old:
            shutil.rmtree(backup)
    finally:
        os.close(descriptor)
