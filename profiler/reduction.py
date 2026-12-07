"""Collect isolated executor reduction costs in one MPI launch."""
import argparse
import csv
from itertools import product
from pathlib import Path
import subprocess
from typing import Iterable, Mapping

DATATYPES = ("float16", "bfloat16", "float32", "int32")
SMS = tuple(range(2, 25, 2))
SOURCES = tuple(range(2, 9))
SIZES = tuple(1 << power for power in range(17, 29))
CSV_FIELDS = (
    "datatype",
    "blocks",
    "sources",
    "threads",
    "reduction_bytes",
    "warmups",
    "iterations",
    "repetitions",
    "t2_min_us",
    "t2_avg_us",
    "t2_median_us",
    "t4_min_us",
    "t4_avg_us",
    "t4_median_us",
    "reduction_us",
    "output_GBps",
    "memory_GBps",
)


def comma_strings(value: str) -> tuple[str, ...]:
    result = tuple(item.strip() for item in value.split(",") if item.strip())
    if not result:
        raise argparse.ArgumentTypeError("list cannot be empty")
    return result


def comma_ints(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in comma_strings(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("integer values must be positive")
    return result


def coordinate(row: Mapping[str, str]) -> tuple[str, int, int, int]:
    return (
        row["datatype"],
        int(row["blocks"]),
        int(row["sources"]),
        int(row["reduction_bytes"]),
    )


def ordered_rows(
    rows: Iterable[Mapping[str, str]],
    datatypes: tuple[str, ...],
) -> list[dict[str, str]]:
    type_index = {datatype: index for index, datatype in enumerate(DATATYPES)}
    selected = set(datatypes)
    normalized = [
        {field: str(row[field]) for field in CSV_FIELDS}
        for row in rows
        if row["datatype"] in selected
    ]
    normalized.sort(
        key=lambda row: (
            type_index[row["datatype"]],
            int(row["blocks"]),
            int(row["sources"]),
            int(row["reduction_bytes"]),
        )
    )
    return normalized


def validate_surface(
    rows: list[dict[str, str]],
    *,
    datatypes: tuple[str, ...],
    sms: tuple[int, ...],
    sources: tuple[int, ...],
    sizes: tuple[int, ...],
    require_complete: bool,
) -> None:
    coordinates = [coordinate(row) for row in rows]
    if len(coordinates) != len(set(coordinates)):
        raise ValueError("surface contains duplicate coordinates")

    expected = {
        (datatype, sm, source, size)
        for datatype in datatypes
        for sm in sms
        for source in sources
        for size in sizes
    }
    actual = set(coordinates)
    unexpected = sorted(actual - expected)
    if unexpected:
        raise ValueError(f"surface contains unexpected coordinates: {unexpected[:4]}")
    missing = sorted(expected - actual)
    if require_complete and missing:
        raise ValueError(f"surface is incomplete; missing {missing[:4]}")

    by_group: dict[tuple[str, int, int], list[int]] = {}
    for datatype, sm, source, size in coordinates:
        by_group.setdefault((datatype, sm, source), []).append(size)
    for group, group_sizes in by_group.items():
        if any(
            left >= right
            for left, right in zip(group_sizes, group_sizes[1:])
        ):
            raise ValueError(
                f"bytes are not strictly increasing for group {group}"
            )


def collect(root: Path, work: Path, command: list[str], env: dict[str, str]) -> dict:
    root.mkdir()
    datatypes = comma_strings(env.get("DATATYPES", "bfloat16"))
    sms = comma_ints(env.get("SM_LIST", "8,10,12,14,16,18,20,22,24"))
    sources = comma_ints(env.get("NSRCS_LIST", "2,3,4,5,6,7,8"))
    sizes = comma_ints(env.get("REDUCTION_SIZES", ",".join(map(str, SIZES))))
    warmups = int(env.get("WARMUPS", 5))
    iterations = int(env.get("ITERATIONS", 15))
    manifest = work / "reduction.tsv"
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("threads", "blocks", "sources", "bytes", "warmups", "iterations", "datatype", "repetitions"))
        for dtype, sm, n, size in product(datatypes, sms, sources, sizes):
            repetitions = max(1, min(1024, ((1 << 20) + size - 1) // size))
            writer.writerow((512, sm, n, size, warmups, iterations, dtype, repetitions))
    result = subprocess.run([*command, "reduction", "--manifest", str(manifest)],
                            env=env, stdout=subprocess.PIPE, text=True, check=True)
    rows = ordered_rows(csv.DictReader(result.stdout.splitlines()), datatypes)
    validate_surface(rows, datatypes=datatypes, sms=sms, sources=sources, sizes=sizes, require_complete=True)
    fields = ("datatype", "blocks", "sources", "reduction_bytes", "reduction_us")
    with (root / "costs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return {"threads": 512, "warmups": warmups, "iterations": iterations,
            "repetitions": sorted({int(row["repetitions"]) for row in rows})}
