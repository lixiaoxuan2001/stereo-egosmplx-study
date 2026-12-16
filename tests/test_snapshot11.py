"""Regression checks for the single-image checkpoint on the complete RW split."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import snapshot11_results


class Snapshot11(unittest.TestCase):
    def test_unadapted_baseline(self):
        table, baselines = snapshot11_results.check()
        self.assertEqual(table["L", "all"][0], 133800)
        self.assertEqual(table["R", "test"][0], 5232)
        frames, frame_avg, person_avg = table["L", "test"]
        self.assertEqual(frames, 24012)
        self.assertEqual((round(frame_avg, 2), round(person_avg, 2)), (78.35, 78.55))
        self.assertEqual([round(baselines[k], 2) for k in ("F0", "F3")], [60.29, 58.79])
