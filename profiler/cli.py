#!/usr/bin/env python3
"""Collect hardware profile stages consumed by schedule search."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
import subprocess
from typing import Sequence


from profiler import control, overlap, reduction
from profiler.profile import collect_platform_metadata, publish, write_profile

PROFILER_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PROFILER_ROOT.parent


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick-check", action="store_true",
                        help="collect the two-GPU cost profile for the bundled 1 MiB search")
    parser.add_argument("--profile-id", help="metadata label; does not change the output directory")
    parser.add_argument(
        "--profile-root",
        type=Path,
        help="destination to replace (default: artifacts/cost_profile)",
    )
    parser.add_argument(
        "--build", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--sm-clock-mhz", type=int)
    parser.add_argument("--cuda-visible-devices")
    return parser


def _run(command: Sequence[str], environment: dict[str, str]) -> None:
    print(f"offline-profiler: {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=REPO_ROOT, env=environment, check=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.sm_clock_mhz is not None and args.sm_clock_mhz <= 0:
        parser.error("--sm-clock-mhz must be positive")

    if args.profile_id is None:
        args.profile_id = "two_gpu" if args.quick_check else "current"
    profile_root = (
        args.profile_root
        if args.profile_root is not None
        else REPO_ROOT / "artifacts/cost_profile"
    ).resolve()
    profile_root.parent.mkdir(parents=True, exist_ok=True)
    if profile_root.exists() and any(profile_root.iterdir()) and not (profile_root / "manifest.json").is_file():
        parser.error(f"output directory contains files outside a cost profile: {profile_root}")
    # Validate all four measurements before replacing a published dataset.
    with tempfile.TemporaryDirectory(prefix=".cost-profiler-", dir=profile_root.parent) as temporary:
        workspace = Path(temporary)
        pending = workspace / "profile"
        pending.mkdir()
        metadata = _collect(args, pending)
        write_profile(pending, metadata, os.environ.get("DATATYPES", "bfloat16").split(","))
        publish(pending, profile_root)
    print(f"offline-profiler: current profile={profile_root}")
    return 0


def _collect(args: argparse.Namespace, root: Path) -> dict:
    env = os.environ.copy()
    preset = "quick_check.json" if args.quick_check else "paper.json"
    grid = json.loads((REPO_ROOT / "orchestrator/configs" / preset).read_text())
    # The smallest ReduceScatter transfer is one rank's shard of one chunk.
    max_ranks = grid["nranks"] if args.quick_check else 8
    smallest = (min(grid["sizes_mib"]) << 20) // (max_ranks * max(grid["chunks"]))
    largest = max(grid["sizes_mib"]) << 20
    ce_sizes = [1 << power for power in range(smallest.bit_length() - 1, largest.bit_length())]
    # Overlap measures equal-size operations and reductions twice the copy size.
    reduction_sizes = sorted(set(ce_sizes) | {2 * size for size in ce_sizes})
    defaults = dict(SM_LIST=",".join(map(str, grid["sms"])),
                    NSRCS_LIST=",".join(map(str, range(2, max_ranks + 1))),
                    OVERLAP_CE_SIZES=",".join(map(str, ce_sizes)),
                    REDUCTION_SIZES=",".join(map(str, reduction_sizes)),
                    MAX_SIZE=str(max(largest, 2 << 20)))
    if args.quick_check:
        env.update(defaults, MIN_SIZE="64KiB")
    else:
        for name, value in defaults.items():
            env.setdefault(name, value)
    if args.cuda_visible_devices:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    binary = REPO_ROOT / "build/tandem_profiler"
    if args.build:
        _run(["cmake", "--build", "build", "--target", "tandem_profiler", "-j"], env)

    def launch(ranks: int) -> list[str]:
        mpi = ["mpirun", "-np", str(ranks)]
        if os.geteuid() == 0:
            mpi.append("--allow-run-as-root")
        return [*mpi, "--bind-to", "none", str(binary)]

    work = root.parent / "samples"
    work.mkdir()
    size_args = ["--min-size", env.get("MIN_SIZE", "1KiB"), "--max-size", env.get("MAX_SIZE", "1GiB")]
    locked = []
    try:
        if args.sm_clock_mhz:
            devices = env.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")[:2]
            for device in devices:
                _run(["nvidia-smi", "-i", device, "-lgc", f"{args.sm_clock_mhz},{args.sm_clock_mhz}"], env)
                locked.append(device)
        transfer = root / "ce_transfer"
        transfer.mkdir()
        _run([*launch(2), "transfer", "--output", str(transfer / "costs.csv"), *size_args,
              "--warmup", env.get("WARMUP", "2"), "--iters", env.get("ITERS", "10")], env)
        reduction_info = reduction.collect(root / "reduction", work, launch(1), env)
        raw = work / "control"
        raw.mkdir()
        _run([*launch(2), "control", "--output-dir", str(raw), *size_args,
              "--warmup", env.get("WARMUP", "10"), "--iters", env.get("ITERS", "100"),
              "--counter-iters", env.get("COUNTER_ITERS", "2048"),
              "--batches", env.get("CONTROL_BATCHES", "8")], env)
        backend, control_info = control.write_costs(raw, root / "control/costs.csv")
        overlap_info = overlap.collect(root, work, launch(2), env)
        pci_ids = sorted({row["pci_bus_id"] for row in control_info["placement"] if row["kind"] == "topology"})
        return {
            "profile_id": args.profile_id,
            "platform": collect_platform_metadata(pci_ids, env),
            "backends": [backend],
            "measurements": {
                "transfer": {"warmups": int(env.get("WARMUP", 2)), "iterations": int(env.get("ITERS", 10)),
                             "predecessor_bytes": 64 << 20},
                "control": {"warmups": int(env.get("WARMUP", 10)), "iterations": int(env.get("ITERS", 100)),
                            "counter_iterations": int(env.get("COUNTER_ITERS", 2048)),
                            "batches": int(env.get("CONTROL_BATCHES", 8))},
                "reduction": reduction_info,
                "overlap": overlap_info,
            },
        }
    finally:
        for device in locked:
            subprocess.run(["nvidia-smi", "-i", device, "-rgc"], env=env, check=False)
