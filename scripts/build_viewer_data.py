"""从两段预测和对应参考片段导出离线查看器数据。输入不随代码分发。"""

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"


def encode(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def export_shape(name, xyz, hip):
    offsets = np.rint((xyz - hip[:, None]) * 10000)
    assert offsets.shape == (100, 10475, 3)
    assert np.isfinite(offsets).all() and abs(offsets).max() < 32767
    q = offsets.astype("<i2")
    # First frame absolute, then temporal differences. Lossless after 0.1 mm quantization.
    q[1:] = q[1:] - q[:-1]
    payload = encode(q)
    (SITE / "data" / (name + ".js")).write_text(f'meshData("{name}","{payload}");\n')

    return encode(q[0])


def rows(name):
    with (ROOT / "results" / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main(folder):
    previews = {}
    clips = {}
    faces = None
    for name in ("S9", "S11"):
        src = folder / name
        with np.load(src / "motion.npz") as p, np.load(src / "reference.npz") as gt:
            assert p["model"].item() == "F3" and p["seed"].item() == 17
            j = p["body13"]
            hip = j[:, :2].mean(1)
            if faces is None:
                faces = p["faces"]
            assert np.array_equal(faces, p["faces"]) and faces.max() < 10475
            previews[name] = export_shape(name, p["vertices"], hip)
            clips[name] = dict(
                start=int(p["frame"][0]),
                j=(j - hip[:, None]).round(5).tolist(),
                gt=(gt["j"] - hip[:, None]).round(5).tolist(),
                error=(1000 * np.linalg.norm(j - gt["j"], axis=-1).mean(1))
                .round(2)
                .tolist(),
            )
            keys = (
                "body13",
                "rotations",
                "global_orient",
                "body_pose",
                "betas",
                "transl",
                "frame",
                "fps",
                "model",
                "seed",
                "units",
                "camera",
                "joints",
            )
            np.savez_compressed(
                SITE / "motion" / (name + ".npz"), **{k: p[k] for k in keys}
            )
            if name == "S9":
                with np.load(src / "neutral.npz") as alt:
                    assert np.array_equal(alt["rotations"], p["rotations"])
                    previews["neutral"] = export_shape("neutral", alt["vertices"], hip)
    data = dict(
        clips=clips,
        previews=previews,
        faces=encode(faces.astype("<u2")),
        scores=rows("summary"),
        seeds=rows("seeds"),
        runs=rows("benchmark"),
    )
    (SITE / "data" / "study.js").write_text(
        "const study=" + json.dumps(data, separators=(",", ":")) + ";\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("examples", type=Path)
    main(parser.parse_args().examples)
