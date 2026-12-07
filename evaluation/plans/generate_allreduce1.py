#!/usr/bin/env python3
"""Generate V2 ring AllReduce plans used by runtime tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from orchestrator.artifacts.plan import pipeline_to_plan_dict
from orchestrator.templates.executable import (
    RingRsRingAgConfig,
    build_ring_rs_ring_ag,
)


def generate_plan(
    ranks: int,
    blocks: int,
    threads: int,
    out_of_place: bool,
    chunks_per_rank: int,
    message_bytes: int | None = None,
    reduce_scatter_only: bool = False,
) -> dict:
    if reduce_scatter_only:
        raise ValueError("use generate_local_reduce_scatter.py")
    minimum = message_bytes or ranks * chunks_per_rank * 16
    maximum = message_bytes or 1 << 30
    schedule = build_ring_rs_ring_ag(
        nranks=ranks,
        config=RingRsRingAgConfig(
            chunk_count=chunks_per_rank,
            sm_allocation=blocks,
            inplace=not out_of_place,
        ),
        min_message_bytes=minimum,
        max_message_bytes=maximum,
        threads_per_block=threads,
    )
    return pipeline_to_plan_dict(schedule)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, choices=(2, 4, 8), required=True)
    parser.add_argument("--blocks", type=int, default=24)
    parser.add_argument("--threads", type=int, default=512)
    parser.add_argument("--out-of-place", action="store_true")
    parser.add_argument("--chunks-per-rank", type=int, default=2)
    parser.add_argument("--message-bytes", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = generate_plan(
            args.ranks,
            args.blocks,
            args.threads,
            args.out_of_place,
            args.chunks_per_rank,
            args.message_bytes,
        )
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
