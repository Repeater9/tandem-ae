from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest
import shutil

from tests.profiler.test_schedule_profile_loader import write_profile
from orchestrator.costs import CeServiceModel, PiecewiseLinearCurve, ProfileCostModel
from orchestrator.profile_loader import ProfileError, referenced_profile_files
from orchestrator.simulation import simulate
from orchestrator.templates.executable import (
    DirectReplicateReduceConfig, PairwiseRsConfig,
    build_direct_replicate_reduce, build_pairwise_reduce_scatter,
)


def write_components(root: Path, *, submission: float = 3, backend: str = 'gdr') -> Path:
    fields = ('backend', 'component', 'case', 'rank', 'peer', 'size_bytes', 'mean_us',
              'count', 'memory_owner', 'memory_kind', 'writer_numa', 'reader_numa', 'memory_numa', 'p50_us')
    rows = []
    for size in (100, 300):
        for component, mean in [('ce_api', 2), ('ce_submit_to_start', submission), ('ce_completion_to_host', 5)]:
            rows.append(('gdr', component, 'ce', 0, 1, size, mean, 10, -1, 'none', -1, -1, -1, 999))
    rows += [
        ('gdr', 'gpu_to_host', 'local', 0, 0, 8, 1, 10, 0, 'host', 0, 0, 0, 999),
        ('gdr', 'gpu_to_host', 'local', 1, 1, 8, 1.5, 10, 1, 'host', 1, 1, 1, 999),
        ('gdr', 'host_to_gpu', 'local', 0, 0, 8, 2, 10, 0, 'gpu', 0, 0, -1, 999),
        ('gdr', 'host_to_gpu', 'local', 1, 1, 8, 3, 10, 1, 'gpu', 1, 1, -1, 999),
        ('gdr', 'gpu_to_host', 'recv_head', 1, 0, 8, 4, 10, 1, 'host', 1, 0, 1, 999),
        ('gdr', 'host_to_host', 'completion', 0, 1, 8, .5, 10, 1, 'host', 0, 1, 1, 999),
    ]
    if backend == 'host':
        converted = []
        for row in rows:
            row = list(row)
            row[0] = 'host'
            if row[1] == 'host_to_gpu':
                row[9], row[12] = 'host', row[8]
            converted.append(row)
        rows = converted + [('host', 'host_to_gpu', 'recv_tail', 0, 1, 8, .8, 10, 1, 'host', 0, 1, 1, 999)]
    path = root / 'control/component_summary_by_rank.csv'
    with path.open('w') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    return path


class CoordinationCostModelTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        write_profile(self.root)
        self.components = write_components(self.root)

    def model(self):
        return ProfileCostModel.from_directory(self.root)

    def test_components_replace_integrated_costs_and_compose_means(self):
        model = self.model()
        paths = model.control.paths_us(200)
        self.assertEqual(paths['sender_gpu_to_ce_start'], 6)
        self.assertEqual(paths['ce_completion_to_sender_gpu'], 7)
        self.assertEqual(paths['ce_completion_to_receiver_gpu'], 8.5)
        self.assertEqual(paths['receiver_gpu_to_sender_cpu'], 4)
        self.assertEqual(model.transfer_sender_observation_after_publish_us(200), 2)
        files = referenced_profile_files(self.root)
        self.assertIn(self.components, files)
        self.assertNotIn(self.root/'control/integrated.csv', files)
        (self.root/'control/integrated.csv').unlink()
        self.assertEqual(self.model().transfer_recv_completion_us(200), 8.5)
        self.assertEqual(model.control.paths_us(301), paths)
        self.assertEqual(model.control.paths_us(32 << 20), paths)

    def test_missing_or_mixed_placement_is_rejected_without_legacy_fallback(self):
        lines = self.components.read_text().splitlines()
        self.components.write_text('\n'.join(l for l in lines if ',recv_head,' not in l)+'\n')
        with self.assertRaisesRegex(ProfileError, 'missing counter'):
            self.model()

    def test_mapped_host_retains_its_integrated_direct_write_path(self):
        self.components.write_text(self.components.read_text().replace('gdr,', 'host,'))
        model = self.model()
        self.assertEqual(model.control.backend, 'host')
        self.assertEqual(model.transfer_recv_completion_us(100), 10)

    def test_same_profile_selects_distinct_backend_paths(self):
        gdr = self.root/'control/gdr'
        host = self.root/'control/host'
        gdr.mkdir(); host.mkdir()
        shutil.copy2(self.components, gdr/self.components.name)
        write_components(self.root, backend='host')
        shutil.copy2(self.components, host/self.components.name)
        self.components.unlink()
        with_gdr = ProfileCostModel.from_directory(self.root, backend='gdr')
        without_gdr = ProfileCostModel.from_directory(self.root, backend='host')
        self.assertEqual(with_gdr.control.receiver_notification_us(), 3.5)
        self.assertEqual(without_gdr.control.receiver_notification_us(), .8)
        self.assertEqual(with_gdr.transfer_recv_completion_us(200), 8.5)
        self.assertEqual(without_gdr.transfer_recv_completion_us(200), 5.8)
        self.assertEqual(ProfileCostModel.from_directory(self.root).control.backend, 'gdr')
        self.assertIn(host/self.components.name, referenced_profile_files(self.root, backend='host'))
        # The model must change the simulated completion, not just its label.
        schedule = build_direct_replicate_reduce(
            nranks=2, config=DirectReplicateReduceConfig(1, ((1,),), 4),
            min_message_bytes=160, max_message_bytes=160)
        a=simulate(schedule,160,with_gdr).latency_us
        b=simulate(schedule,160,without_gdr).latency_us
        self.assertAlmostEqual(a-b, 2.7)
        # A new host dataset missing its direct path must not use another
        # backend or an integrated fallback silently.
        host_summary = host/self.components.name
        host_summary.write_text('\n'.join(line for line in host_summary.read_text().splitlines()
                                           if ',recv_tail,' not in line)+'\n')
        with self.assertRaisesRegex(ProfileError, 'missing counter'):
            ProfileCostModel.from_directory(self.root, backend='host')

    def test_requested_backend_cannot_use_other_backend_measurements(self):
        with self.assertRaisesRegex(ProfileError, 'does not match'):
            ProfileCostModel.from_directory(self.root, backend='host')

    def test_duplicate_and_inconsistent_placement_are_rejected(self):
        lines = self.components.read_text().splitlines()
        self.components.write_text('\n'.join(lines+[lines[-1]])+'\n')
        with self.assertRaisesRegex(ProfileError, 'mixed NUMA'):
            self.model()
        self.components.write_text('\n'.join(l.replace(',host,1,0,1,', ',host,1,0,0,') for l in lines)+'\n')
        with self.assertRaisesRegex(ProfileError, 'ownership or NUMA'):
            self.model()

    def test_signed_submission_offset_and_completion_paths_enter_trace_once(self):
        write_components(self.root, submission=-1)
        model = self.model()
        schedule = build_direct_replicate_reduce(
            nranks=2, config=DirectReplicateReduceConfig(1, ((1,),), 4),
            min_message_bytes=160, max_message_bytes=160,
        )
        trace = simulate(schedule, 160, model).evaluation.trace
        transfer = 'direct.c0.p1.r0_to_r1'
        self.assertEqual(trace[transfer+'.sender_ready'].finish_us, 1)
        self.assertEqual(trace[transfer+'.issue'].start_us, 1)
        self.assertEqual(trace[transfer+'.issue'].finish_us, 3)
        self.assertEqual(trace[transfer].start_us, 2)
        end = trace[transfer].finish_us
        self.assertAlmostEqual(trace[transfer+'.sender_published'].finish_us, end+5)
        self.assertAlmostEqual(trace[transfer+'.send_completed'].finish_us, end+7)
        self.assertAlmostEqual(trace[transfer+'.recv_completed'].finish_us, end+8.5)

        # A short copy can also finish before API return. CE-end delays must
        # still be added from CE end, without counting the API overlap twice.
        model.ce = CeServiceModel({state: PiecewiseLinearCurve(((100, .1), (300, .1)))
                                   for state in ('idle', 'busy')})
        trace = simulate(schedule, 160, model).evaluation.trace
        self.assertLess(trace[transfer].finish_us, trace[transfer+'.issue'].finish_us)
        self.assertAlmostEqual(trace[transfer+'.sender_published'].finish_us, 7.1)
        self.assertAlmostEqual(trace[transfer+'.recv_completed'].finish_us, 10.6)

    def test_receive_credit_gates_fifo_reuse_after_gpu_consumption(self):
        schedule = build_pairwise_reduce_scatter(
            nranks=2, config=PairwiseRsConfig(5, ((1,),)*5, 4),
            min_message_bytes=1600, max_message_bytes=1600,
        )
        result = simulate(schedule, 1600, self.model())
        credits = [op for op in result.graph.operations if op.metadata.get('control_kind') == 'transfer_receiver_credit']
        self.assertTrue(credits)
        for op in credits:
            credit = result.evaluation.trace[op.id]
            consumed = result.evaluation.trace[op.deps[0]]
            issued = result.evaluation.trace[op.metadata['transfer_op']+'.issue']
            self.assertAlmostEqual(credit.finish_us, consumed.finish_us+4)
            self.assertGreaterEqual(issued.start_us, credit.finish_us)


if __name__ == '__main__':
    unittest.main()
