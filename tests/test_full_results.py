"""Check continuous evaluation independently of the short-clip study."""
import importlib.util
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("full_results", ROOT/"scripts/full_results.py")
full=importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)


class FullResults(unittest.TestCase):
    def test_metrics_and_page(self):
        self.assertEqual(full.build(),full.VIEW.read_text())

    def test_testset(self):
        rows = [r for r in full.read("sequences") if r["split"]=="test" and r["seed"]=="17"]
        scores={(r["name"],r["model"]):float(r["abs_mm"]) for r in rows}
        ids={r["name"] for r in rows}
        self.assertEqual(len(ids),93)
        self.assertEqual(sum(scores[q,"F3"]<scores[q,"F0"] for q in ids),67)
        for r in rows:
            self.assertEqual(r["rig"]=="mean",r["person"]=="S1")
        for row in full.read("summary"):
            if row["split"]=="test" and row["seed"]=="17":
                self.assertEqual(round(float(row["abs_mm"]),2),{"F3":58.79,"F0":60.29}[row["model"]])
