"""Measure the selected Tandem pipelines and their matched NCCL baselines."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ("gpu", "ranks", "mode", "dtype", "input_bytes", "tandem_sms", "warmups",
           "iterations", "nccl_us", "tandem_us", "nccl_busbw_GiB_s", "tandem_busbw_GiB_s")


def measure(command, env, expected):
    process = subprocess.run(command, env=env, stdout=subprocess.PIPE, text=True)
    if process.returncode:
        raise SystemExit(process.stdout or f"benchmark failed with exit code {process.returncode}")
    records = {}
    for line in process.stdout.splitlines():
        if line.startswith("MEASUREMENT\t"):
            _, case, gpu, latency, bandwidth = line.split("\t")
            if case in records:
                raise ValueError(f"duplicate benchmark result for case {case}")
            records[case] = (gpu, latency, bandwidth)
    if records.keys() != expected:
        raise ValueError("benchmark returned an incomplete or unexpected set of cases")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, choices=(2, 4, 8), default=2)
    parser.add_argument("--figure", type=int, choices=(6, 7), default=6)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", type=Path, default=ROOT / "results/comparison.csv")
    args = parser.parse_args()
    if args.warmups < 0 or args.iterations < 1:
        parser.error("warmups must be nonnegative and iterations positive")
    if args.figure == 7 and args.ranks != 8:
        parser.error("Figure 7 measures eight ranks")
    directory = ROOT / "artifacts/plans" / f"np{args.ranks}"
    report = json.loads((directory / "modeled_frontier.json").read_text())
    if report["nranks"] != args.ranks:
        parser.error("rank count differs from the plan report")
    if args.figure == 6:
        cases = [case for case in report["candidates"] if case["figure6_selected"]]
    else:
        cases = [case for case in report["candidates"] if (4 << 20) <= case["message_bytes"] <= (1024 << 20)]
    if not cases:
        parser.error("the plan report contains no cases for this figure")

    env = os.environ.copy()
    env.pop("CE_TEST_SHARED_DEVICE", None)
    env.update(CE_PLAN_PERF_VALIDATE="1", CE_GDRCOPY="auto",
               CE_EXECUTOR_FIFO_SLOT_BYTES=str(max(c["fifo_slot_bytes"] for c in cases)),
               CE_EXECUTOR_SCRATCH_BYTES=str(max(c["scratch_bytes"] for c in cases)))
    mpi = [str(Path(env["MPI_HOME"]) / "bin/mpirun") if env.get("MPI_HOME") else "mpirun"]
    if os.geteuid() == 0:
        mpi.append("--allow-run-as-root")
    mpi.extend(["-np", str(args.ranks), str(ROOT / "build/ce_plan_perf")])
    ids = {str(i) for i in range(len(cases))}
    with tempfile.TemporaryDirectory() as work:
        manifest = Path(work) / "cases.tsv"
        with manifest.open("w") as stream:
            for i, case in enumerate(cases):
                print(i, directory / case["plan"], case["message_bytes"], sep="\t", file=stream)
        flags = ["--manifest", str(manifest), str(args.warmups), str(args.iterations), report["datatype"]]
        baseline = measure(mpi + ["--nccl"] + flags, env, ids)
        tandem = measure(mpi + flags, env, ids)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        pending = Path(work) / "comparison.csv"
        with pending.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            for i, case in enumerate(cases):
                gpu, nccl_us, nccl_bw = baseline[str(i)]
                tandem_gpu, tandem_us, tandem_bw = tandem[str(i)]
                if gpu != tandem_gpu:
                    raise ValueError("the baseline and Tandem ran on different GPU models")
                writer.writerow((gpu, args.ranks, case["mode"], report["datatype"], case["message_bytes"],
                                 case["sm_allocation"], args.warmups, args.iterations,
                                 nccl_us, tandem_us, nccl_bw, tandem_bw))
        pending.replace(args.output)
    print(f"Wrote {len(cases)} comparisons to {args.output}")


if __name__ == "__main__":
    main()
