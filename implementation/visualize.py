"""Render camera overlays and SMPL-X motion. No fitted shape is substituted silently."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from common import CK, ROOT, asset, read
from datasets.stereo import video, writer
from models.smplx_decoder import IDS, Mesh

BG = "#0a1521"
FG = "#e7f2f8"
DIM = "#93aebe"
PRED = "#ffb362"
GT = "#42e2c5"
EDGE = [
    (0, 1),
    (0, 2),
    (2, 4),
    (1, 3),
    (3, 5),
    (6, 7),
    (7, 9),
    (9, 11),
    (6, 8),
    (8, 10),
    (10, 12),
    (7, 0),
    (8, 1),
]
W, H = 1600, 660


@lru_cache(None)
def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for f in (
        "/usr/share/fonts/truetype/dejavu/" + name,
        name,
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def text(d, x, y, s, n=17, color=FG, b=False):
    d.text((x, y), s, font=font(n, b), fill=color)


def project(p, c):
    length = np.linalg.norm(p[..., :2], axis=-1)
    rho = np.polynomial.polynomial.polyval(
        np.arctan2(-p[..., 2], length), c["polynomialW2C"]
    )
    a, b, d = c["affine"]
    return (p[..., :2] * (rho / np.maximum(length, 1.0e-10))[..., None]) @ np.array(
        [[a, d], [b, 1.0]]
    ) + c["image_center"]


def bones(d, j, color, radius=3):
    for i, k in EDGE:
        d.line([tuple(j[i]), tuple(j[k])], fill=color, width=2)
    for x, y in j:
        d.ellipse(
            (x - radius, y - radius, x + radius, y + radius), fill=color, outline=BG
        )


def mesh_panel(v, faces, center, scale, tone):
    # Orthographic XZ, common framing across both meshes and the entire clip.
    panel = Image.new("RGB", (520, 848), BG)
    xyz = v[faces]
    n = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1.0e-9)
    shade = np.clip(abs(n @ np.array([-0.39, 0.79, -0.47])), 0, 1)
    c = np.asarray(tone) * (0.40 + 0.60 * shade[:, None])
    order = xyz[:, :, 1].mean(1).argsort()
    uv = (v[:, [0, 2]] - center) * scale + np.array([130, 212])
    pts = (2 * uv[faces[order]]).round().astype(int).reshape(-1, 6).tolist()
    d = ImageDraw.Draw(panel)
    for face, col in zip(pts, c[order].astype(np.uint8).tolist(), strict=True):
        d.polygon(face, fill=tuple(col))
    return panel.resize((260, 424), Image.Resampling.LANCZOS)


@torch.inference_mode()
def meshes(motion, compare, smpl):
    include = "vertices" in motion
    engine = Mesh(asset("SMPLX", smpl)) if compare or not include else None
    first = motion["vertices"] if include else None
    faces = motion["faces"] if include else engine.faces
    if engine is None:
        return first, None, faces
    acc = []
    alt = []
    r, b, t = [motion[k] for k in ("rotations", "betas", "transl")]
    for i in range(0, len(t), 64):
        rot, beta, trans = [
            torch.tensor(v[i : i + 64], device="cuda") for v in (r, b, t)
        ]
        if not include:
            acc.append(engine(rot, beta, trans)[0].cpu().numpy())
        if compare:
            vertices, j = engine(rot, beta * 0, trans)
            shift = (
                motion["body13"][i : i + 64, :2].mean(1)
                - j[:, IDS[:2]].mean(1).cpu().numpy()
            )
            alt.append(vertices.cpu().numpy() + shift[:, None])
    return (
        first if include else np.concatenate(acc),
        np.concatenate(alt) if alt else None,
        faces,
    )


def draw_clip(paths, out, compare, smpl, preview=None):
    left, right, src, ref = paths
    m = np.load(src, allow_pickle=False)
    actual = m["body13"]
    truth = np.load(ref, allow_pickle=False)["j"] if ref else None
    vertices, other, faces = meshes(m, compare, smpl)
    rigs = m["rig"]
    frames = m["frame"]
    label = str(m["model"])
    calibration = read(CK / "rw.pt")
    cameras = calibration["intrinsics"]
    rig = calibration["rig"]
    dates = list(calibration["cal"]) + ["mean"]
    allpoints = [vertices]
    if compare:
        allpoints.append(other)
    lo = np.min([q.min((0, 1)) for q in allpoints], 0)[[0, 2]]
    hi = np.max([q.max((0, 1)) for q in allpoints], 0)[[0, 2]]
    center = (lo + hi) * 0.5
    scale = min(246 / (hi[0] - lo[0]), 400 / (hi[1] - lo[1]))
    fps, feed = video(left, right)
    if abs(float(m["fps"]) - fps) > 0.01:
        raise ValueError("Frame rates differ")
    count = 0
    for i, l, r in feed:
        if i >= len(actual):
            raise ValueError("More video than motion frames")
        image = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(image)
        date = dates.index(rigs[i])
        pose = actual[i]
        y = truth[i] if truth is not None else None
        text(d, 26, 17, "STEREO  /  EgoSMPL-X", 28, FG, True)
        text(
            d,
            428,
            24,
            f"{label}    |    {src.parent.name}    |    frame {frames[i]}    |    {rigs[i]}",
            18,
            DIM,
        )
        if y is not None:
            text(d, 1146, 24, "Reference", 17, GT, True)
        text(d, 1301, 24, "Prediction", 17, PRED, True)
        text(d, 1460, 24, f"{fps:g} fps", 17, DIM)
        for side, x in enumerate((l, r)):
            panel = Image.fromarray(x).resize((388, 388), Image.Resampling.LANCZOS)
            local = ImageDraw.Draw(panel)

            def uv(z, side=side, date=date):
                if side:
                    z = z @ rig["rot"][date].numpy().T + rig["trans"][date].numpy()
                return project(z, cameras[side]) * (387 / 871)

            if y is not None:
                bones(local, uv(y), GT, 4)
            bones(local, uv(pose), PRED, 3)
            image.paste(panel, (22 + side * 402, 124))
            text(
                d,
                24 + side * 402,
                79,
                ["01   Left fisheye", "02   Right fisheye"][side],
                17,
                FG,
                True,
            )

        def view(z, center=center, scale=scale):
            return (z[:, [0, 2]] - center) * scale + np.array([948, 318])

        for h in (166, 242, 318, 394, 470):
            d.line([831, h, 1062, h], fill="#23394b")
        if y is not None:
            bones(d, view(y), GT, 5)
        bones(d, view(pose), PRED, 4)
        text(d, 842, 79, "03   Joints / XZ", 17, FG, True)
        text(d, 1090, 79, "04   SMPL-X", 17, FG, True)
        image.paste(
            mesh_panel(vertices[i], faces, center, scale, [175, 220, 248]), (1075, 106)
        )
        if compare:
            text(d, 1342, 79, "05   Neutral shape", 17, FG, True)
            image.paste(
                mesh_panel(other[i], faces, center, scale, [172, 187, 204]), (1336, 106)
            )
        else:
            text(d, 1350, 168, "Shape coefficients", 17, DIM)
            for k, v in enumerate(m["betas"][i]):
                text(d, 1350, 203 + 26 * k, f"beta {k + 1:02d}      {v:+.2f}", 16)
        d.line([22, 546, 1576, 546], fill="#294357", width=2)
        if y is not None:
            e = (pose - y) * 1000
            err = np.linalg.norm(e, axis=1).mean()
            rel = np.linalg.norm(e - e[:2].mean(0), axis=1).mean()
            text(
                d,
                24,
                565,
                f"MPJPE   {err:.1f} mm     /     Hip-relative   {rel:.1f} mm",
                20,
                FG,
                True,
            )
        else:
            text(d, 24, 565, "Body motion   /   Left camera coordinates", 20, FG, True)
        text(
            d,
            844,
            565,
            "Matched pose, hip centre and scale" if compare else "Full body mesh",
            17,
            DIM,
        )
        text(
            d,
            24,
            602,
            "UnrealEgo-RW     /     Body 13     /     Neutral hands and face",
            16,
            DIM,
        )
        text(
            d,
            844,
            602,
            f"Max |beta|   {abs(m['betas'][i]).max():.2f}      /      {i + 1:03d} of {len(actual):03d}",
            16,
            DIM,
        )
        d.rectangle([0, H - 5, int(W * (i + 1) / len(actual)), H], fill=GT)
        if i == 0 and preview:
            image.save(preview)
        out.send(np.asarray(image).tobytes())
        count += 1
    assert count == len(actual)
    print(src, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo", action="store_true")
    for key in ("left", "right", "motion", "reference", "smplx", "output"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--compare-neutral", action="store_true")
    args = p.parse_args()
    if args.demo:
        paths = [
            tuple(
                ROOT / "examples" / d / f
                for f in ("left.mp4", "right.mp4", "motion.npz", "reference.npz")
            )
            for d in ("S9", "S11")
        ]
    else:
        if not (args.left and args.right and args.motion):
            p.error("Provide --left --right --motion or --demo")
        paths = [(args.left, args.right, args.motion, args.reference)]
    output = args.output or ROOT / "results" / "motion.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    out = writer(output, W, H, float(np.load(paths[0][2])["fps"]))
    try:
        for left, right, src, ref in paths:
            draw_clip(
                (left, right, src, ref),
                out,
                args.demo or args.compare_neutral,
                args.smplx,
                ROOT / "results" / f"{src.parent.name}.jpg" if args.demo else None,
            )
    finally:
        out.close()
    if not output.is_file() or not output.stat().st_size:
        raise RuntimeError("Video encoding failed")
    print(output)
