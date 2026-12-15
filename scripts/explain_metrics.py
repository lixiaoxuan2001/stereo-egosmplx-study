"""Use the two public demo clips to illustrate the two camera-space error metrics."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def errors_mm(pred_m, gt_m):
    """Return per-joint absolute Z error and vector second-difference error for ONE clip."""
    pred = np.asarray(pred_m, dtype=float)
    ref = np.asarray(gt_m, dtype=float)
    if pred.shape != ref.shape or pred.ndim != 3 or pred.shape[-1] != 3:
        raise ValueError("Expected matched [frames, joints, XYZ] coordinates")
    if len(pred) < 3:
        raise ValueError(
            "Acceleration error requires at least three consecutive frames"
        )
    e = (pred - ref) * 1000
    second = e[2:] - 2 * e[1:-1] + e[:-2]
    return np.abs(e[..., 2]), np.linalg.norm(second, axis=-1)


def clips():
    src = (ROOT / "docs/data/study.js").read_text(encoding="utf8")
    return json.loads(src.removeprefix("const study=").strip().removesuffix(";"))[
        "clips"
    ]


def main():
    # Both arrays in a clip have the SAME display translation removed at each frame.
    for subject, clip in clips().items():
        pred, ref = np.array(clip["j"]), np.array(clip["gt"])
        z, acc = errors_mm(pred, ref)
        print(f"{subject} / {len(pred)} frames / 3D body joints")
        print(f"  mean absolute Z error {z.mean():.2f} mm ({z.size} points)")
        print(
            f"  mean acceleration error {acc.mean():.2f} mm/frame^2 ({acc.size} triples)"
        )
        if subject == "S9":
            wrist = (pred[:3, 11] - ref[:3, 11]) * 1000
            print("  left wrist XYZ errors (mm)", np.round(wrist, 2))
            print("  left wrist depth MAE (mm)", round(float(z[:3, 11].mean()), 2))
            print(
                "  left wrist second difference",
                (wrist[2] - 2 * wrist[1] + wrist[0]).round(2),
            )
            print(
                "  left wrist acceleration error (mm/frame^2)",
                round(float(acc[0, 11]), 2),
            )

    with (ROOT / "results/seeds.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "new"]
    print("Matched 960-frame study / mean of the three published seed scores")
    for model in ("F0", "F3"):
        for metric in ("depth", "accel"):
            vals = [float(r[metric]) for r in rows if r["model"] == model]
            print(
                model, metric, np.round(vals, 6), "->", round(float(np.mean(vals)), 6)
            )


if __name__ == "__main__":
    main()
