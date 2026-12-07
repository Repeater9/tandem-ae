from __future__ import annotations

import csv
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

from profiler.control import (
    COMPONENTS, load_components, summarize_components,
)
from profiler.cli import _parser


def component_rows(duration: str = "0.7") -> list[dict[str, str]]:
    rows = []
    origin = Decimal("1791290000000000000")
    for name in COMPONENTS:
        value = Decimal("-0.2") if name == "ce_submit_to_start" else Decimal(duration)
        rows.append({
            "backend": "gdr", "component": name, "rank": "0", "peer": "1",
            "size_bytes": "1048576" if name.startswith("ce_") else "8",
            "batch": "0", "sample": "0", "start_cpu_ns": str(origin),
            "end_cpu_ns": str(origin + value * 1000),
            "start_globaltimer_ns": "0", "end_globaltimer_ns": "0",
            "latency_us": str(value),
        })
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def placed_component_rows() -> list[dict[str, str]]:
    rows = component_rows()
    for row in rows:
        component = row["component"]
        ce = component.startswith("ce_")
        if component in {"gpu_to_host", "host_to_gpu"}:
            row["peer"] = "0"
        row.update({
            "case": "ce" if ce else "completion" if component == "host_to_host" else "local",
            "writer_kind": "none" if ce else "gpu" if component == "gpu_to_host" else "host",
            "reader_kind": "none" if ce else "gpu" if component == "host_to_gpu" else "host",
            "memory_owner": "-1" if ce else "1" if component == "host_to_host" else "0",
            "memory_kind": "none" if ce else "gpu" if component == "host_to_gpu" else "host",
            "writer_numa": "-1" if ce else "0", "reader_numa": "-1" if ce else "0",
            "memory_numa": "-1" if ce or component == "host_to_gpu" else "0",
        })
    credit = dict(next(r for r in rows if r["component"] == "gpu_to_host"))
    credit.update(case="recv_head", rank="1", peer="0", memory_owner="1", latency_us="1.4",
                  end_cpu_ns=str(Decimal(credit["start_cpu_ns"]) + 1400))
    return rows + [credit]


class CoordinationProfilerTests(unittest.TestCase):
    def test_backend_is_selected_by_the_measurement(self):
        self.assertNotIn("backend", vars(_parser().parse_args([])))

    def test_counter_only_run_requires_explicit_mode_and_complete_coverage(self):
        rows = [r for r in placed_component_rows() if not r["component"].startswith("ce_")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "components.csv"
            write_csv(path, rows)
            self.assertEqual(len(load_components(path, counters_only=True)), len(rows))
            with self.assertRaisesRegex(ValueError, "all six"):
                load_components(path)
            write_csv(path, [r for r in rows if r["component"] != "host_to_host"])
            with self.assertRaisesRegex(ValueError, "all three counter"):
                load_components(path, counters_only=True)

    def test_preserves_signed_offsets_and_sample_distribution(self):
        rows = []
        for sample, value in enumerate(("0.1", "0.7", "3.4")):
            rows.extend(dict(row, sample=str(sample)) for row in component_rows(value))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "components.csv"
            write_csv(path, rows)
            measured = load_components(path)
        self.assertEqual(len(measured), 18)
        summary = {r["component"]: r for r in summarize_components(measured)}
        self.assertEqual(set(summary), set(COMPONENTS))
        self.assertAlmostEqual(summary["host_to_gpu"]["mean_us"], 1.4)
        self.assertEqual(summary["host_to_gpu"]["count"], 3)
        self.assertEqual(summary["host_to_gpu"]["p50_us"], .7)
        self.assertEqual(summary["ce_submit_to_start"]["negative_count"], 3)
        self.assertEqual(summary["ce_submit_to_start"]["p50_us"], -.2)

    def test_missing_component_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            write_csv(path, component_rows()[:-1])
            with self.assertRaisesRegex(ValueError, "all six"):
                load_components(path)

    def test_duplicate_coordinate_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            rows = component_rows()
            write_csv(path, rows + [rows[0]])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_components(path)

    def test_endpoint_disagreement_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            rows = component_rows()
            rows[0]["latency_us"] = "0.9"
            write_csv(path, rows)
            with self.assertRaisesRegex(ValueError, "timestamp endpoints"):
                load_components(path)

    def test_local_and_peer_gpu_observers_are_summarized_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            write_csv(path, placed_component_rows())
            rows = load_components(path)
        gpu = {r["case"]: r for r in summarize_components(rows) if r["component"] == "gpu_to_host"}
        self.assertEqual(set(gpu), {"local", "recv_head"})
        self.assertEqual(gpu["local"]["p50_us"], .7)
        self.assertEqual(gpu["recv_head"]["p50_us"], 1.4)
        credit = next(r for r in summarize_components(rows, by_rank=True) if r["case"] == "recv_head")
        self.assertEqual((credit["rank"], credit["peer"], credit["memory_owner"]), ("1", "0", "1"))

    def test_completion_counter_must_belong_to_b(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            rows = placed_component_rows()
            next(r for r in rows if r["case"] == "completion")["memory_owner"] = "0"
            write_csv(path, rows)
            with self.assertRaisesRegex(ValueError, "counter ownership"):
                load_components(path)

    def test_new_profiles_require_receive_credit_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            write_csv(path, placed_component_rows()[:-1])
            with self.assertRaisesRegex(ValueError, "recv.head measurement"):
                load_components(path)

    def test_different_numa_placements_are_not_pooled(self):
        local = placed_component_rows()[-1]
        remote = dict(local, writer_numa="1", memory_numa="1")
        summaries = summarize_components([local, remote])
        self.assertEqual(len(summaries), 2)
        self.assertEqual({(r["writer_numa"], r["reader_numa"], r["memory_numa"]) for r in summaries},
                         {("0", "0", "0"), ("1", "0", "1")})


if __name__ == "__main__":
    unittest.main()
