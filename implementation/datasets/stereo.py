"""Paired inputs, no trimming, resampling or implicit temporal offsets."""

import csv
import itertools

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def manifest(path, rig):
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield (
                row["segment"],
                int(row["frame"]),
                row.get("rig") or rig,
                rgb(path.parent / row["left"]),
                rgb(path.parent / row["right"]),
            )


def video(left, right):
    def reader(path):
        return ff.read_frames(
            str(path),
            pix_fmt="rgb24",
            input_params=["-threads", "2"],
            output_params=["-vsync", "0"],
        )

    a, b = reader(left), reader(right)
    ma, mb = next(a), next(b)
    if ma["size"] != (872, 872) or mb["size"] != (872, 872):
        raise ValueError("Expected two 872x872 RW RGB videos")
    if not ma["fps"] or abs(ma["fps"] - mb["fps"]) > 0.001:
        raise ValueError("Input frame rates must match")

    def frames():
        try:
            for i, (u, v) in enumerate(itertools.zip_longest(a, b)):
                if u is None or v is None:
                    raise ValueError("Stereo frame count mismatch")
                yield (
                    i,
                    np.frombuffer(u, np.uint8).reshape(872, 872, 3),
                    np.frombuffer(v, np.uint8).reshape(872, 872, 3),
                )
        finally:
            a.close()
            b.close()

    return float(ma["fps"]), frames()


def writer(path, width, height, fps, lossless=False):
    proc = ff.write_frames(
        str(path),
        (width, height),
        fps=fps,
        macro_block_size=1,
        codec="libx264rgb" if lossless else "libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="rgb24" if lossless else "yuv420p",
        quality=None,
        output_params=[
            "-crf",
            "0" if lossless else "17",
            "-preset",
            "veryfast",
            "-threads",
            "3",
            "-movflags",
            "+faststart",
        ],
    )
    proc.send(None)
    return proc
