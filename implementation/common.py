import csv
import json
import os
from pathlib import Path

import torch

from models.stereo_egosmplx import StereoEgoSMPLX

ROOT = Path(__file__).resolve().parent
CK = ROOT / "checkpoints"
RES = ROOT / "results"
CACHE = ROOT / "cache"
CFG = json.loads((ROOT / "configs/rw.json").read_text())
MODES = ("F0", "F1", "F2", "F3")


def read(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True, mmap=True)


def savejson(name, record):
    RES.mkdir(exist_ok=True)
    (RES / (name + ".json")).write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    )


def savecsv(name, rows):
    RES.mkdir(exist_ok=True)
    with (RES / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def asset(key, path=None):
    paths = [path, os.getenv("STEREO_" + key)]
    if key == "SNAPSHOT":
        paths.extend(
            [
                ROOT / "assets/snapshot_11.pth.tar",
            ]
        )
    else:
        paths.extend(
            [
                ROOT / "assets/SMPLX_NEUTRAL.npz",
            ]
        )
    for value in paths:
        if value and Path(value).is_file():
            return Path(value)
        if value and (value == path or value == os.getenv("STEREO_" + key)):
            raise FileNotFoundError(value)
    raise FileNotFoundError(f"Set STEREO_{key} or put the model asset in assets/.")


def network(mode, seed, initial=False, device="cuda"):
    w = read(CK / f"base_{seed}.pt")
    if mode == "F3" and not initial:
        w.update(read(CK / f"fusion_{seed}.pt"))
    return StereoEgoSMPLX(w, read(CK / "rw.pt"), mode).to(device)
