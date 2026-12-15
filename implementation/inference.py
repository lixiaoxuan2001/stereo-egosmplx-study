"""Raw stereo video or image manifest -> camera-space SMPL-X body motion."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from common import CFG, CK, MODES, RES, asset, network, read
from datasets.stereo import manifest, video
from models.backbone import Encoder, image_tensor, snapshot
from models.smplx_decoder import IDS, JOINTS, Mesh, axis_angle, hips
from models.stereo_egosmplx import Stream


def selected():
    path = RES / "decision.json"
    return json.loads(path.read_text())["selected"] if path.is_file() else "F3"


def load_encoder(path=None):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a CUDA device with BF16 support for the frozen ViT.")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    try:
        return Encoder(snapshot(asset("SNAPSHOT", path)))
    finally:
        torch.set_float32_matmul_precision("highest")


class Tracker:
    def __init__(
        self,
        mode=None,
        seed=17,
        encoder=None,
        snapshot_path=None,
        align=False,
        shape=None,
    ):
        self.mode = mode or selected()
        self.seed = seed
        self.align = align
        self.encoder = encoder if encoder is not None else load_encoder(snapshot_path)
        self.net = network(self.mode, seed)
        self.stream = Stream(self.net)
        rw = read(CK / "rw.pt")
        self.dates = list(rw["cal"]) + ["mean"]
        self.grids = torch.stack([rw["grids"][k] for k in ("E1", "E1_right")]).cuda()
        self.shape = None
        if shape is not None:
            b = (
                np.zeros(10)
                if str(shape) == "neutral"
                else np.load(shape, allow_pickle=False)
            )
            if b.shape != (10,) or not np.isfinite(b).all():
                raise ValueError(
                    "Expected a finite vector of ten SMPL-X shape coefficients"
                )
            self.shape = torch.tensor(b, dtype=torch.float32, device="cuda").reshape(
                1, 10
            )

    def reset(self):
        self.stream.reset()

    def calibration(self, rig):
        if rig in self.dates:
            return self.dates.index(rig)
        if self.mode != "F3" and not rig:
            return len(self.dates) - 1
        raise ValueError(
            f"Choose an RW calibration in {self.dates}. Use mean explicitly for a missing RW date."
        )

    @torch.inference_mode()
    def encode(self, left, right):
        frames = [image_tensor(left)]
        if self.mode != "F0":
            frames.append(image_tensor(right))
        x = torch.stack(frames).cuda()
        return self.encoder(x, self.grids[: len(x)])[None]

    @torch.inference_mode()
    def step(self, left, right, frame, segment="video", rig=None):
        dt = self.calibration(rig)
        f = self.encode(left, right)
        p = self.stream.step(f, segment, frame, dt, self.align)
        if self.shape is not None:
            joints = self.net.body.fk(p["r"], self.shape, p["t"])[:, IDS]
            correction = hips(p["j"]) - hips(joints)
            p.update(
                b=self.shape, j=joints + correction[:, None], t=p["t"] + correction
            )
        return {k: p[k] for k in ("j", "r", "b", "t")}


@torch.inference_mode()
def save(path, pred, fps, mode, seed, mesh=None, shape="predicted"):
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("Use a .npz output file")
    path.parent.mkdir(parents=True, exist_ok=True)
    seg = []
    ids = []
    rigs = []
    rows = []
    # Spool vertices to project-local temporary storage to bound GPU and host RAM.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        scratch = Path(tmp) / "vertices"
        handle = scratch.open("wb") if mesh else None
        try:
            for segment, frame, rig, x in pred:
                seg.append(segment)
                ids.append(frame)
                rigs.append(rig or "mean")
                if mesh:
                    v, j = mesh(x["r"], x["b"], x["t"])
                    if (j[:, IDS] - x["j"]).abs().max() > 0.00001:
                        raise ValueError("Mesh and joint decoder disagree")
                    v.float().cpu().numpy().tofile(handle)
                rows.append(
                    torch.cat([x[k].reshape(-1) for k in ("j", "r", "b", "t")])
                    .cpu()
                    .numpy()
                )
        finally:
            if handle:
                handle.close()
        if not rows:
            raise ValueError("Empty input")
        n = len(rows)
        j, r, b, t = np.split(np.stack(rows), [39, 237, 247], axis=1)
        extra = {}
        if mesh:
            extra = {
                "vertices": np.memmap(
                    scratch, dtype=np.float32, mode="r", shape=(n, 10475, 3)
                ),
                "faces": mesh.faces,
            }
        angles = axis_angle(r.reshape(n, 22, 3, 3))
        out = Path(tmp) / "output.npz"
        np.savez(
            out,
            body13=j.reshape(n, 13, 3),
            rotations=r.reshape(n, 22, 3, 3),
            global_orient=angles[:, 0],
            body_pose=angles[:, 1:].reshape(n, 63),
            betas=b,
            transl=t,
            segment=seg,
            frame=ids,
            rig=rigs,
            fps=fps,
            model=mode,
            seed=seed,
            units="m",
            camera="left",
            joints=JOINTS,
            shape_mode=shape,
            **extra,
        )
        out.replace(path)
    print("saved", path, mode, n, "frames", flush=True)


def arguments():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--left", type=Path)
    source.add_argument("--manifest", type=Path)
    ap.add_argument("--right", type=Path)
    ap.add_argument("--rig", help="RW acquisition date or mean")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--fps", type=float, default=25.0, help="Display rate for a manifest"
    )
    ap.add_argument("--model", choices=MODES, default=selected())
    ap.add_argument(
        "--seed", type=int, choices=CFG["seeds"], default=CFG["deploy_seed"]
    )
    ap.add_argument("--match-batch", action="store_true")
    ap.add_argument("--mesh", action="store_true")
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--smplx", type=Path)
    ap.add_argument(
        "--shape", help="neutral or path to calibrated .npy vector of 10 betas"
    )
    args = ap.parse_args()
    if bool(args.left) != bool(args.right):
        ap.error("Use both --left and --right for paired videos")
    if args.fps <= 0:
        ap.error("Positive fps required")
    return args


def main():
    args = arguments()
    tracker = Tracker(
        args.model,
        args.seed,
        snapshot_path=args.snapshot,
        align=args.match_batch,
        shape=args.shape,
    )
    if args.manifest:
        fps, frames = args.fps, manifest(args.manifest, args.rig)
    else:
        fps, feed = video(args.left, args.right)
        frames = (("video", i, args.rig, l, r) for i, l, r in feed)
    preds = ((s, i, rig, tracker.step(l, r, i, s, rig)) for s, i, rig, l, r in frames)
    mesh = Mesh(asset("SMPLX", args.smplx)) if args.mesh else None
    save(
        args.output, preds, fps, args.model, args.seed, mesh, args.shape or "predicted"
    )


if __name__ == "__main__":
    main()
