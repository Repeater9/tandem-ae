from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from orchestrator import dataset, search as frontier_search
from orchestrator.artifacts.plan import pipeline_to_plan_dict
from orchestrator.costs import CostModelError
from orchestrator.templates.executable import RecursiveExchangeConfig, build_recursive_exchange


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def bundle(self, path, nranks=2, chunks=1):
        schedule = build_recursive_exchange(nranks=nranks, config=RecursiveExchangeConfig(chunks, 8),
                                             min_message_bytes=128, max_message_bytes=1024)
        content = (json.dumps(pipeline_to_plan_dict(schedule), indent=2) + "\n").encode()
        relative = dataset.store_plan(path, content)
        candidates = [dict(mode="allreduce_out_of_place", collective="allreduce", buffer_aliasing="disjoint",
                           message_bytes=size, sm_allocation=8, model_rank=1, predicted_latency_us=1.,
                           template="recursive_exchange", chunk_count=chunks, reduction_groups=[],
                           fifo_slot_bytes=1024, scratch_bytes=0, plan=relative) for size in (256, 512)]
        report = dict(format="ce-v2-modeled-frontier-v1", nranks=nranks, control_backend="gdr",
                      datatype="bfloat16", profile_hashes={}, cost_assumptions=[],
                      fifo_slot_bytes=1024, scratch_bytes=0, candidates=candidates)
        dataset.write_json(path / "modeled_frontier.json", report)
        dataset.write_cases(path, [])
        return report, content

    def test_identical_plans_are_shared_and_contract_is_checked(self):
        report, content = self.bundle(self.root)
        relative = dataset.store_plan(self.root, content)
        self.assertEqual(len(list((self.root / "plans").iterdir())), 1)
        self.assertEqual(dataset.check_frontier(self.root, report)["unique_plans"], 1)
        (self.root / relative).write_bytes(content + b" ")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            dataset.check_frontier(self.root, report)

    def test_refresh_removes_superseded_plans_and_preserves_other_rank(self):
        for nranks, chunks in ((2, 1), (4, 1), (2, 2)):
            output = self.root / "gdr" / f"np{nranks}"
            with dataset.staging_directory(output) as stage:
                report, _ = self.bundle(stage, nranks, chunks)
                dataset.publish(stage, output, report, {})
        self.assertEqual(len(list((self.root / "gdr/np2/plans").iterdir())), 1)
        self.assertTrue((self.root / "gdr/np4/modeled_frontier.json").exists())
        self.assertFalse((self.root / "manifest.json").exists())
        index = json.loads((output / "modeled_frontier.json").read_text())
        self.assertIn("search_summary", index)
        self.assertEqual({p.name for p in (self.root / "gdr").iterdir()}, {"np2", "np4"})

    def test_failed_publication_preserves_previous_dataset(self):
        output = self.root / "gdr/np2"
        with dataset.staging_directory(output) as stage:
            report, _ = self.bundle(stage)
            dataset.publish(stage, output, report, {})
        previous = (output / "modeled_frontier.json").read_bytes()
        with dataset.staging_directory(output) as stage:
            report, _ = self.bundle(stage, chunks=2)
            with patch.object(dataset, "write_json", side_effect=OSError("write failed")):
                with self.assertRaisesRegex(OSError, "write failed"):
                    dataset.publish(stage, output, report, {})
        self.assertEqual((output / "modeled_frontier.json").read_bytes(), previous)
        self.assertEqual({p.name for p in (self.root / "gdr").iterdir()}, {"np2"})

    def test_failed_search_preserves_current_data(self):
        profile = Path(__file__).resolve().parents[2] / "artifacts/cost_profile"
        backend, = json.loads((profile / "manifest.json").read_text())["backends"]
        output = self.root / backend / "np2"
        arguments = ["--profile", str(profile), "--output", str(output), "--nranks", "2",
                     "--sizes-mib", "1", "--sms", "24", "--chunks", "1",
                     "--modes", "allreduce_out_of_place", "--templates", "recursive_exchange"]
        self.assertEqual(frontier_search.main(arguments), 0)
        self.assertEqual({p.name for p in output.iterdir()}, {"plans", "cases.csv", "modeled_frontier.json"})
        previous = (output / "modeled_frontier.json").read_bytes()
        with patch.object(frontier_search, "build_recursive_exchange_candidate", side_effect=CostModelError("bad profile")):
            with self.assertRaisesRegex(RuntimeError, "bad profile"):
                frontier_search.main(arguments)
        self.assertEqual((output / "modeled_frontier.json").read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
