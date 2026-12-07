from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from profiler.overlap import (
    KEYS, baseline_hashes, check_coverage, grid, infer_rates, interval_metrics, summarize,
)


def timeline(c0=0, c1=12, r0=0, r1=24, *, state='idle'):
    base = 10**17  # Keep nanosecond differences exact beyond float's integer range.
    return dict(state=state, ce_start_ns=base+c0*1000, ce_end_ns=base+c1*1000,
                reduction_start_ns=base+r0*1000, reduction_end_ns=base+r1*1000,
                peer_ce_start_ns=base+c0*1000, peer_ce_end_ns=base+c1*1000,
                predecessor_start_ns=base-20000, predecessor_end_ns=base-1000,
                peer_predecessor_end_ns=base-1000, target_api_end_ns=base-10000)


class OverlapRatesTests(unittest.TestCase):
    def test_ce_finishes_first(self):
        m = interval_metrics(timeline())
        ce, reduction = infer_rates(m['overlap_us'], m['ce_outside_us'], m['reduction_outside_us'], 10, 20)
        self.assertAlmostEqual(ce, 1/12)
        self.assertAlmostEqual(reduction, 1/30)

    def test_reduction_finishes_first(self):
        m = interval_metrics(timeline(c1=24, r1=12))
        ce, reduction = infer_rates(m['overlap_us'], m['ce_outside_us'], m['reduction_outside_us'], 20, 10)
        self.assertAlmostEqual(ce, 1/30)
        self.assertAlmostEqual(reduction, 1/12)

    def test_different_starts_subtract_prefix_and_tail(self):
        m = interval_metrics(timeline(r0=4))
        self.assertEqual(m['overlap_us'], 8)
        self.assertEqual(m['ce_outside_us'], 4)
        self.assertEqual(m['reduction_outside_us'], 12)
        ce, reduction = infer_rates(8, 4, 12, 10, 20)
        self.assertAlmostEqual(ce, .075)
        self.assertAlmostEqual(reduction, .05)

    def test_contained_interval_has_both_solo_segments(self):
        m = interval_metrics(timeline(c1=30, r0=10, r1=20))
        self.assertEqual(m['ce_outside_us'], 20)
        self.assertEqual(m['reduction_outside_us'], 0)

    def test_disjoint_intervals_cannot_identify_concurrent_rates(self):
        self.assertEqual(interval_metrics(timeline(c1=4, r0=5))['reason'], 'no_overlap')
        with self.assertRaises(ValueError):
            infer_rates(0, 4, 19, 10, 20)

    def test_negative_progress_is_not_clamped(self):
        self.assertLess(infer_rates(2, 0, 21, 10, 20)[1], 0)

    def test_busy_predecessor_must_overlap_submission_but_not_reduction(self):
        row = timeline(state='busy')
        self.assertEqual(interval_metrics(row)['reason'], 'usable')
        row['peer_predecessor_end_ns'] = row['reduction_start_ns']+1
        self.assertEqual(interval_metrics(row)['reason'], 'invalid_state')
        row = timeline(state='busy')
        row['target_api_end_ns'] = row['predecessor_end_ns']+1
        self.assertEqual(interval_metrics(row)['reason'], 'invalid_state')

    def test_requested_grid_and_missing_baselines(self):
        coordinates = grid()
        self.assertEqual(len(coordinates), 2772)
        self.assertEqual({c['ce_bytes'] for c in coordinates}, {1 << p for p in range(17, 28)})
        self.assertEqual({c['reduction_bytes'] for c in coordinates}, {1 << p for p in range(17, 29)})
        self.assertEqual({c['reduction_bytes']//c['ce_bytes'] for c in coordinates}, {1, 2})
        with self.assertRaisesRegex(ValueError, 'missing standalone'):
            check_coverage(coordinates, {}, {})

    def test_busy_cupti_intervals_may_overlap_in_stream_order(self):
        row = timeline(r0=2, state='busy')
        row['predecessor_end_ns'] = row['ce_start_ns']+1000
        self.assertEqual(interval_metrics(row)['reason'], 'usable')


class OverlapOutputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root/'ce_transfer').mkdir()
        (self.root/'reduction').mkdir()
        (self.root/'overlap').mkdir()
        (self.root/'ce_transfer/costs.csv').write_text(
            'size_bytes,state,ce_duration_us\n'
            '131072,idle,10\n')
        (self.root/'reduction/costs.csv').write_text(
            'datatype,blocks,sources,reduction_bytes,reduction_us\n'
            'bfloat16,8,2,131072,20\n')
        self.coordinates = [dict(datatype='bfloat16', blocks=8, sources=2,
                                 ce_bytes=131072, reduction_bytes=131072, state='idle')]
        self.rows = [dict(**self.coordinates[0], gpu=gpu, sample=i, clock_residual_ns=20,
                         **{k:v for k,v in timeline().items() if k != 'state'})
                     for gpu in (0, 1) for i in range(4)]
        self.path = self.root/'overlap/samples.csv'

    def write_samples(self, rows):
        with self.path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_full_per_gpu_coverage_and_rates(self):
        self.write_samples(self.rows)
        result, checks = summarize(self.path, self.coordinates, 4, self.root)
        self.assertEqual(checks['samples'], 8)
        self.assertEqual(len(result), 2)
        for row in result:
            self.assertEqual(row['usable_samples'], 4)
            self.assertAlmostEqual(row['ce_rate_per_us'], 1/12)
            self.assertAlmostEqual(row['reduction_rate_per_us'], 1/30)

    def test_missing_and_duplicate_samples_fail(self):
        for rows, message in ((self.rows[:-1], 'incomplete'), (self.rows+[self.rows[0]], 'duplicate')):
            self.write_samples(rows)
            with self.assertRaisesRegex(ValueError, message):
                summarize(self.path, self.coordinates, 4, self.root)

    def test_negative_samples_are_retained_in_the_aggregate(self):
        for row in self.rows:
            if row['sample'] == 0:
                row['reduction_end_ns'] += 12000  # Negative individual overlap progress.
        self.write_samples(self.rows)
        result, _ = summarize(self.path, self.coordinates, 4, self.root)
        for row in result:
            self.assertEqual(row['usable_samples'], 4)
            self.assertEqual(row['nonpositive_progress_samples'], 1)
            self.assertAlmostEqual(row['reduction_rate_per_us'], (1-15/20)/12)

    def test_failed_clock_samples_do_not_enter_rate_inference(self):
        for row in self.rows:
            if row['sample'] == 0:
                row['clock_residual_ns'] = 2093
                row['reduction_end_ns'] += 1000000
        self.write_samples(self.rows)
        result, checks = summarize(self.path, self.coordinates, 4, self.root)
        self.assertEqual(checks['invalid_clock_samples'], 2)
        for row in result:
            self.assertEqual(row['usable_samples'], 3)
            self.assertEqual(row['invalid_clock_samples'], 1)
            self.assertAlmostEqual(row['reduction_rate_per_us'], 1/30)

    def test_changed_baseline_has_a_different_fingerprint(self):
        before = baseline_hashes(self.root)
        with (self.root/'reduction/costs.csv').open('a') as handle:
            handle.write('bfloat16,8,2,262144,30\n')
        after = baseline_hashes(self.root)
        self.assertNotEqual(before["reduction/costs.csv"], after["reduction/costs.csv"])
        self.assertEqual(before["ce_transfer/costs.csv"], after["ce_transfer/costs.csv"])


if __name__ == '__main__':
    unittest.main()
