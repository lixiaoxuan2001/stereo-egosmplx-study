import hashlib
import json
import unittest
from pathlib import Path
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import recompute as check
from explain_metrics import clips, errors_mm


class TestRelease(unittest.TestCase):
    def test_statistics(self):
        self.assertEqual(len(check.check()), 18)
        self.assertEqual(len(check.read("changes.csv")), 450)
        for r in check.read("summary.csv"):
            for field in check.FIELDS:
                for source in ("persons.csv", "seeds.csv"):
                    items = [
                        float(x[field])
                        for x in check.read(source)
                        if (x["model"], x["split"]) == (r["model"], r["split"])
                    ]
                    self.assertAlmostEqual(np.mean(items), float(r[field]), places=6)

    def test_selection(self):
        scores = {(r["split"], r["model"]): r for r in check.read("summary.csv")}
        decision = json.loads((ROOT / "results/decision.json").read_text())
        for s in ("val", "new", "old"):
            a, b = scores[s, "F2"], scores[s, "F3"]
            ok = all(
                float(b[k]) < float(a[k]) for k in ("absolute", "relative")
            ) and float(b["accel"]) <= 1.02 * float(a["accel"])
            self.assertEqual(ok, decision["F3_pass"][s])
        self.assertEqual(decision["selected"], "F3")
        for row in json.loads((ROOT / "results/best_epochs.json").read_text()):
            items = [
                r for r in check.read("train.csv") if int(r["seed"]) == row["seed"]
            ]
            self.assertEqual(
                int(min(items, key=lambda r: float(r["criterion"]))["epoch"]),
                row["epoch"],
            )

    def test_prediction_files(self):
        metadata = json.loads(
            (ROOT / "docs/data/study.js")
            .read_text()
            .removeprefix("const study=")
            .strip()
            .removesuffix(";")
        )
        for demo in json.loads((ROOT / "results/demo.json").read_text()):
            name = demo["segment"]
            clip = metadata["clips"][name]
            self.assertAlmostEqual(np.mean(clip["error"]), demo["abs_mm"], delta=0.005)
            with np.load(ROOT / "docs/motion" / f"{name}.npz", allow_pickle=False) as f:
                self.assertEqual(f["model"].item(), "F3")
                self.assertEqual(f["seed"].item(), 17)
                self.assertEqual(f["body_pose"].shape, (100, 63))
                self.assertEqual(f["body13"].shape, (100, 13, 3))
                self.assertNotIn("faces", f.files)
                self.assertNotIn("vertices", f.files)
                self.assertTrue(np.isfinite(f["rotations"]).all())
                np.testing.assert_allclose(np.linalg.det(f["rotations"]), 1, atol=1e-5)
                p = f["body13"]
                np.testing.assert_allclose(
                    p - p[:, :2].mean(1, keepdims=True), clip["j"], atol=0.000006
                )

    def test_metric_definitions(self):
        # Two clips with opposite constant bias must never be concatenated for scoring.
        ref = np.zeros((3, 1, 3))
        for z, expected in [
            ([10, 10, 10], 0),
            ([-10, -10, -10], 0),
            ([10, -10, 10], 40),
        ]:
            x = ref.copy()
            x[:, 0, 2] = np.asarray(z) / 1000
            depth, acc = errors_mm(x, ref)
            self.assertAlmostEqual(depth.mean(), 10.0)
            self.assertEqual(acc.shape, (1, 1))
            self.assertAlmostEqual(acc.item(), expected)
        # Even with exactly zero Z error, a planar error contributes to acceleration.
        x = ref.copy()
        x[-1, 0] = [0.003, 0.004, 0]
        d, a = errors_mm(x, ref)
        self.assertEqual(d.sum(), 0)
        self.assertAlmostEqual(a.item(), 5)
        with self.assertRaises(ValueError):
            errors_mm(x[:2], ref[:2])

    def test_worked_example(self):
        for key, data in clips().items():
            z, acc = errors_mm(data["j"], data["gt"])
            self.assertEqual((z.size, acc.size), (1300, 1274))
            if key == "S9":
                self.assertEqual(round(float(z[:3, 11].mean()), 2), 31.89)
                self.assertEqual(round(float(acc[0, 11]), 2), 49.15)
            expected = {"S9": (27.62, 26.07), "S11": (52.03, 17.97)}[key]
            self.assertEqual(
                tuple(round(float(x.mean()), 2) for x in (z, acc)), expected
            )
        self.assertEqual(
            (ROOT / "figures/pipeline.png").read_bytes(),
            (ROOT / "docs/assets/pipeline.png").read_bytes(),
        )

    def test_links_and_hashes(self):
        for base in (ROOT, ROOT / "study", ROOT / "implementation"):
            for f in base.glob("*.md"):
                for path in re.findall(r"\]\(([^)]+)\)", f.read_text()):
                    if not path.startswith(("https://", "#")):
                        self.assertTrue((f.parent / path.split("#")[0]).exists(), path)
        for line in (ROOT / "provenance/SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            self.assertEqual(
                hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest, name
            )


if __name__ == "__main__":
    unittest.main()
