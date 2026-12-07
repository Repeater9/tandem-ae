import argparse
import csv
import os
from pathlib import Path
import statistics

import torch
import torch.distributed as dist

import torch_collectives
from torch_collectives.ce_policy import configured_policy


def benchmark(
    collective: str,
    input_bytes: int,
    dtype: torch.dtype,
    group,
    call_path: str,
    warmup: int,
    iterations: int,
) -> dict[str, object]:
    nranks = dist.get_world_size(group)
    element_size = torch.empty((), dtype=dtype).element_size()
    if input_bytes % (nranks * element_size):
        raise ValueError("input bytes must be divisible by nranks * element size")
    input_count = input_bytes // element_size
    source = torch.zeros(input_count, dtype=dtype, device="cuda")
    output = torch.empty(input_count // nranks, dtype=dtype, device="cuda")

    native_comm = None
    plan_path = ""
    if call_path == "native-plan":
        if collective != "allreduce":
            raise ValueError("native-plan currently supports only allreduce")
        policy = configured_policy()
        if policy is None:
            raise RuntimeError("native-plan requires DMA_CE_POLICY")
        os.environ["BUFFSIZE"] = str(policy.buffsize_bytes)
        plan_path = str(policy.plan_path(collective, nranks, input_bytes))
        native_comm = torch_collectives.create(group=group, backend="ce")

    def run() -> None:
        if native_comm is not None:
            native_comm.all_reduce_plan(source, source, plan_path)
            return
        if collective == "reduce_scatter":
            torch_collectives.reduce_scatter_tensor(output, source, group=group)
        else:
            torch_collectives.all_reduce(source, group=group)

    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    dist.barrier(group=group)

    elapsed = []
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    stop.record()
    stop.synchronize()
    for _ in range(iterations):
        start.record()
        run()
        stop.record()
        stop.synchronize()
        elapsed.append(start.elapsed_time(stop) * 1000.0)

    rank_times = torch.tensor(elapsed, dtype=torch.float32, device="cuda")
    dist.all_reduce(rank_times, op=dist.ReduceOp.MAX, group=group)
    values = rank_times.cpu().tolist()
    if native_comm is not None:
        native_comm.close()
    median_us = statistics.median(values)
    algbw = input_bytes / (median_us * 1e-6) / (1024**3)
    factor = (nranks - 1) / nranks
    if collective == "allreduce":
        factor *= 2
    return {
        "collective": collective,
        "nranks": nranks,
        "input_bytes": input_bytes,
        "input_size": f"{input_bytes // (1024 * 1024)}MiB",
        "dtype": str(dtype).removeprefix("torch."),
        "warmup": warmup,
        "iterations": iterations,
        "call_path": call_path,
        "min_us": min(values),
        "avg_us": statistics.mean(values),
        "median_us": median_us,
        "busbw_GiB_s": algbw * factor,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-bytes", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--collective",
        choices=("reduce_scatter", "allreduce", "both"),
        default="both",
    )
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "both"), default="both"
    )
    parser.add_argument(
        "--call-path", choices=("dispatch", "native-plan"), default="dispatch"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.call_path == "native-plan" and args.collective != "allreduce":
        parser.error("--call-path=native-plan requires --collective=allreduce")

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    group = dist.group.WORLD

    dtypes = {
        "float16": (torch.float16,),
        "bfloat16": (torch.bfloat16,),
        "both": (torch.float16, torch.bfloat16),
    }[args.dtype]
    collectives = {
        "reduce_scatter": ("reduce_scatter",),
        "allreduce": ("allreduce",),
        "both": ("reduce_scatter", "allreduce"),
    }[args.collective]
    rows = []
    for dtype in dtypes:
        for collective in collectives:
            rows.append(
                benchmark(
                    collective,
                    args.input_bytes,
                    dtype,
                    group,
                    args.call_path,
                    args.warmup,
                    args.iterations,
                )
            )

    if dist.get_rank() == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            print(
                f"{row['collective']} {row['dtype']} "
                f"median_us={row['median_us']:.3f} "
                f"busbw_GiB_s={row['busbw_GiB_s']:.3f}"
            )

    torch_collectives.clear_group_states(group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
