from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from profiler.control import CONTROL_FIELDS, read_rows, write_control_table, write_rows
from tests.profiler.test_coordination_cost_model import write_components
from tests.profiler.test_schedule_profile_loader import write_profile
from orchestrator.costs import ProfileCostModel
from orchestrator.profile_loader import ProfileError, load_control_costs
from orchestrator.simulation import simulate
from orchestrator.templates.executable import DirectReplicateReduceConfig, build_direct_replicate_reduce


class CompactProfileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        write_profile(self.root)

    def collect_control(self, backend, *, submission=3):
        rows = read_rows(write_components(self.root, backend=backend, submission=submission))
        write_control_table(self.root/'control/costs.csv', rows)

    def test_saved_control_paths_match_both_backend_models(self):
        for backend in ('host', 'gdr'):
            with self.subTest(backend=backend):
                path = self.root/'control/costs.csv'
                path.unlink(missing_ok=True)
                source = write_components(self.root, backend=backend)
                old = ProfileCostModel.from_directory(self.root, backend=backend)
                write_control_table(path, read_rows(source))
                new = ProfileCostModel.from_directory(self.root, backend=backend)
                for size in (100, 160, 200, 300):
                    self.assertEqual(new.control.paths_us(size), old.control.paths_us(size))
                schedule = build_direct_replicate_reduce(
                    nranks=2, config=DirectReplicateReduceConfig(1, ((1,),), 4),
                    min_message_bytes=160, max_message_bytes=160)
                self.assertEqual(simulate(schedule, 160, new).latency_us, simulate(schedule, 160, old).latency_us)
                for row in read_rows(path):
                    if row['record_type'] == 'path':
                        self.assertEqual([row[k] for k in ('count', 'p50_us', 'p95_us', 'p99_us')], ['', '', '', ''])

    def test_missing_duplicate_or_inconsistent_saved_path_is_rejected(self):
        self.collect_control('gdr')
        path = self.root/'control/costs.csv'
        rows = read_rows(path)
        index = next(i for i, r in enumerate(rows) if r['record_type'] == 'path')
        bad = dict(rows[index], mean_us='999')
        for changed, message in ((rows[:index]+rows[index+1:], 'missing or unexpected'),
                                 (rows+[rows[index]], 'duplicate path'),
                                 (rows[:index]+[bad]+rows[index+1:], 'disagree')):
            with self.subTest(message=message):
                write_rows(path, CONTROL_FIELDS, changed)
                with self.assertRaisesRegex(ProfileError, message):
                    load_control_costs(path, backend='gdr')

    def test_signed_submission_offsets_survive_compaction(self):
        self.collect_control('gdr', submission=-1)
        model = load_control_costs(self.root/'control/costs.csv', backend='gdr')
        self.assertEqual(model.ce_submit_to_start(200), -1)
        self.assertEqual(model.paths_us(200)['sender_gpu_to_ce_start'], 2)


if __name__ == '__main__':
    unittest.main()
