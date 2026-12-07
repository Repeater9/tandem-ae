from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from torch_collectives.online_tuning import _Tuner


class OnlineTuningTest(unittest.TestCase):
    def test_coordinate_descent_tunes_three_shared_overlap_classes(self) -> None:
        tuner = _Tuner(
            default_sm=24,
            candidates=(8, 10),
            initial_warmups=0,
            candidate_warmups=0,
            timed_iterations=1,
            max_passes=1,
            output_path=None,
        )
        preferred = {
            "attention_qkv_dgrad": 10,
            "mlp_fc1_dgrad": 8,
            "output_layer_dgrad": 10,
        }
        while not tuner.complete:
            coordinate = tuner.coordinate
            candidate = tuner.candidates[tuner.candidate_index]
            tuner.candidate_samples = [
                1.0 if candidate == preferred[coordinate] else 2.0
            ]
            tuner._finish_candidate()

        self.assertEqual(tuner.committed_policy, preferred)
        self.assertEqual(len(tuner.trials), 6)
        self.assertEqual(tuner.active_policy, preferred)

    def test_output_records_tuning_and_search_latency(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "tuning.json"
            tuner = _Tuner(
                default_sm=8,
                candidates=(8,),
                initial_warmups=1,
                candidate_warmups=0,
                timed_iterations=1,
                max_passes=1,
                output_path=output_path,
            )
            clock = iter(1.0 + index * 0.1 for index in range(13))
            with (
                mock.patch(
                    "torch_collectives.online_tuning.time.perf_counter",
                    side_effect=lambda: next(clock),
                ),
                mock.patch("torch_collectives.online_tuning.torch.cuda.synchronize"),
                mock.patch.object(
                    tuner, "_maximum_rank_time", side_effect=lambda value: value
                ),
            ):
                tuner.begin_iteration(5)
                tuner.end_iteration(5)
                for iteration in range(6, 9):
                    tuner.begin_iteration(iteration)
                    tuner.end_iteration(iteration)

            document = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(document["status"], "complete")
            self.assertEqual(document["tuning_start_iteration"], 5)
            self.assertEqual(document["search_start_iteration"], 6)
            self.assertEqual(document["tuning_complete_iteration"], 8)
            self.assertEqual(document["tuning_iterations"], 4)
            self.assertEqual(document["search_iterations"], 3)
            self.assertAlmostEqual(
                document["tuning_iteration_latency_ms"], 400.0
            )
            self.assertAlmostEqual(
                document["search_iteration_latency_ms"], 300.0
            )
            self.assertAlmostEqual(document["tuning_wall_time_ms"], 1200.0)
            self.assertAlmostEqual(document["search_wall_time_ms"], 900.0)


if __name__ == "__main__":
    unittest.main()
