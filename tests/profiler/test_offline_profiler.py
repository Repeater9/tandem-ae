import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from profiler.cli import main


class FullProfileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "profile"
        self.fixture = Path(__file__).resolve().parents[2] / "artifacts/cost_profile"

    def run_profile(self, collect):
        with patch("profiler.cli._collect", side_effect=collect):
            return main(["--profile-root", str(self.root)])

    def test_full_profile_replaces_previous_profile(self):
        def collect(args, pending):
            for table in self.fixture.glob("*/costs.csv"):
                target = pending / table.parent.name
                target.mkdir()
                shutil.copy2(table, target)
            return json.loads((self.fixture / "manifest.json").read_text())
        self.assertEqual(self.run_profile(collect), 0)
        self.assertEqual(self.run_profile(collect), 0)
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.assertEqual(len(manifest["datasets"]), 4)
        self.assertEqual(manifest["backends"], ["host"])

    def test_incomplete_refresh_preserves_the_published_dataset(self):
        shutil.copytree(self.fixture, self.root)
        original = (self.root / "manifest.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "missing ce_transfer costs"):
            self.run_profile(lambda args, pending: None)
        self.assertEqual((self.root / "manifest.json").read_bytes(), original)
        self.assertFalse(list(self.root.parent.glob(".cost-profiler-*")))
