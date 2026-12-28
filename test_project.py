"""Offline tests for CLI scoring and the synthetic evaluation data."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = {"active inference", "generative modeling", "computer vision", "reinforcement learning"}

class ProjectTests(unittest.TestCase):
    def test_self_test(self):
        p = subprocess.run([sys.executable, str(ROOT / "triage.py"), "--self-test"], capture_output=True, text=True, check=True)
        result = json.loads(p.stdout)
        self.assertEqual(result["mode"], "synthetic self-test")
        self.assertFalse(result["scores_are_calibrated"])
        self.assertEqual(len(result["topics"]), 4)
        self.assertEqual(result["topics"][0]["label"], "active inference")
    def test_empty_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.txt"
            path.write_text("", encoding="utf-8")
            p = subprocess.run([sys.executable, str(ROOT / "triage.py"), str(path), "--self-test"], capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("Input is empty", p.stderr)
    def test_synthetic_dataset(self):
        with (ROOT / "evaluation.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 12)
        self.assertEqual({row["label"] for row in rows}, LABELS)
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertTrue(all(row["text"].strip() for row in rows))
if __name__ == "__main__":
    unittest.main()
    