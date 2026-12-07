from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from orchestrator.costs import CostOutOfRange, ProfileCostModel
from orchestrator.profile_loader import ProfileError, referenced_profile_files


def write_profile(root: Path) -> None:
    (root / "ce_transfer").mkdir(parents=True)
    (root / "reduction").mkdir()
    (root / "control").mkdir()
    (root / "ce_transfer" / "physical.csv").write_text(
        "size_bytes,state,ce_duration_us\n"
        "100,idle,2\n"
        "300,idle,6\n"
        "100,busy,5\n"
        "300,busy,9\n"
    )
    (root / "ce_transfer" / "contextual_validation.csv").write_text(
        "pattern,nranks,k,round,copy_size_bytes,state,ce_duration_us\n"
        "ring,4,2,0,100,idle,2\n"
    )
    (root / "reduction" / "executor_reduce.csv").write_text(
        "blocks,sources,datatype,reduction_bytes,reduction_us\n"
        "4,2,float16,100,10\n"
        "4,2,float16,300,30\n"
    )
    (root / "control" / "integrated.csv").write_text(
        "backend,size_bytes,sample,event_detection_us,event_to_send_publish_us,"
        "copy_end_to_send_gpu_observe_us,copy_end_to_recv_gpu_observe_us\n"
        "host,100,0,4,0.2,8,9\n"
        "host,100,1,6,0.4,10,11\n"
        "host,300,0,8,0.6,12,13\n"
        "host,300,1,10,0.8,14,15\n"
    )


class ProfileDirectoryTests(unittest.TestCase):
    def test_direct_directory_loads_all_physical_models(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_profile(root)
            model = ProfileCostModel.from_directory(root)

            self.assertEqual(model.control.backend, "host")
            self.assertEqual(model.transfer_us(200, pattern="ring", nranks=4), 4.0)
            self.assertEqual(
                model.transfer_us(200, pattern="pairwise", nranks=8, state="busy"),
                7.0,
            )
            self.assertEqual(
                model.reduction_us(200, sources=2, sm_allocation=4), 20.0
            )
            self.assertEqual(model.transfer_issue_cost_us(100), 0.0)
            self.assertEqual(model.transfer_event_cost_us(100), 0.0)
            self.assertAlmostEqual(model.transfer_sender_publish_us(100), 5.3)
            self.assertEqual(model.transfer_sender_completion_us(100), 9.0)
            self.assertEqual(model.transfer_recv_completion_us(100), 10.0)

    def test_referenced_files_include_optional_contextual_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_profile(root)
            relative = {
                path.relative_to(root.resolve()).as_posix()
                for path in referenced_profile_files(root)
            }
            self.assertEqual(
                relative,
                {
                    "ce_transfer/physical.csv",
                    "ce_transfer/contextual_validation.csv",
                    "reduction/executor_reduce.csv",
                    "control/integrated.csv",
                },
            )

    def test_contextual_validation_is_not_required(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_profile(root)
            validation = root / "ce_transfer" / "contextual_validation.csv"
            validation.unlink()

            model = ProfileCostModel.from_directory(root)

            self.assertEqual(
                model.transfer_us(200, pattern="ring", nranks=8), 4.0
            )
            self.assertNotIn(
                validation.resolve(),
                referenced_profile_files(root),
            )

    def test_executor_reduce_profile_uses_median_samples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_profile(root)
            (root / "reduction" / "executor_reduce.csv").write_text(
                "blocks,sources,datatype,reduction_bytes,reduction_us\n"
                "4,2,float16,100,12\n"
                "4,2,float16,100,16\n"
                "4,2,float16,300,36\n"
                "4,2,int32,100,999\n"
            )
            model = ProfileCostModel.from_directory(root)

            self.assertEqual(
                model.reduction_us(100, sources=2, sm_allocation=4),
                14.0,
            )
            self.assertEqual(
                model.reduction_us(200, sources=2, sm_allocation=4),
                25.0,
            )
            self.assertIn(root.resolve() / "reduction" / "executor_reduce.csv",
                          referenced_profile_files(root))
            self.assertIn(
                "current GPU executor",
                " ".join(model.assumptions),
            )

    def test_executor_reduce_profile_selects_requested_datatype(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_profile(root)
            (root / "reduction" / "executor_reduce.csv").write_text(
                "blocks,sources,datatype,reduction_bytes,reduction_us\n"
                "4,2,float16,100,12\n"
                "4,2,bfloat16,100,18\n"
                "4,2,bfloat16,300,54\n"
            )
            model = ProfileCostModel.from_directory(
                root, datatype="bfloat16"
            )

            self.assertEqual(
                model.reduction_us(200, sources=2, sm_allocation=4),
                36.0,
            )
            self.assertIn("bfloat16", " ".join(model.assumptions))

    def test_queries_outside_measured_sizes_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_profile(root)
            model = ProfileCostModel.from_directory(root)
            with self.assertRaises(CostOutOfRange):
                model.transfer_us(99)
            with self.assertRaises(CostOutOfRange):
                model.reduction_us(301, sources=2, sm_allocation=4)

    def test_missing_fixed_input_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_profile(root)
            (root / "control" / "integrated.csv").unlink()
            with self.assertRaisesRegex(ProfileError, "integrated.csv"):
                ProfileCostModel.from_directory(root)

    def test_mixed_control_backends_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_profile(root)
            integrated = root / "control" / "integrated.csv"
            integrated.write_text(
                integrated.read_text().replace("host,300", "gdr,300")
            )
            with self.assertRaisesRegex(ProfileError, "exactly one"):
                ProfileCostModel.from_directory(root)

    def test_contextual_validation_is_checked_but_not_a_cost_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_profile(root)
            validation = root / "ce_transfer" / "contextual_validation.csv"
            validation.write_text(
                "pattern,nranks,k,round,copy_size_bytes,state,ce_duration_us\n"
                ",4,2,0,100,idle,2\n"
            )
            with self.assertRaisesRegex(ProfileError, "pattern must be non-empty"):
                ProfileCostModel.from_directory(root)

    def test_executor_reduction_profile_is_required(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_profile(root)
            (root / "reduction" / "executor_reduce.csv").unlink()
            with self.assertRaisesRegex(ProfileError, "executor_reduce.csv"):
                ProfileCostModel.from_directory(root)


if __name__ == "__main__":
    unittest.main()
