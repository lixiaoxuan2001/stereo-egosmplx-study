"""Causal evaluation and whole-clip sampling from portable frozen feature packs."""

import torch

from common import CACHE, read
from models.temporal_memory import descriptor, windows


class Clips:
    def __init__(self, split, seed, device="cuda"):
        m = read(CACHE / f"{split}.pt")
        self.n = m["n"]
        self.rows = m["rows"]
        self.people = m["people"]
        self.y = m["y"].numpy()
        self.target = m["y"].to(device, dtype=torch.float32)
        self.dt = m["dt"].to(device)
        self.patch = m["patch"].to(device)
        p = read(CACHE / f"{split}_{seed}.pt")
        self.mono = p.pop("mono", None)
        self.reference = p.pop("reference", None)
        self.bank = p.pop("bank").to(device)
        self.p = {k: v.to(device) for k, v in p.items()}
        self.p["desc"] = descriptor(self.p["z"], self.p["quality"])
        self.idx = torch.arange(len(self.y), device=device)
        assert len(self.y) % self.n == 0 and len(self.p["j"]) == len(self.y)
        self.precomputed = None

    def sample(self, ids):
        if self.precomputed is None:
            a = windows(self.p, ids, self.n)
        else:
            a = {k: v[ids] for k, v in self.precomputed.items()}
        return dict(**a, patch=self.patch[ids], dt=self.dt[ids])

    @torch.no_grad()
    def precompute(self):
        # Cached statistics are fully causal. No predictions are written back.
        batches = [windows(self.p, i, self.n) for i in self.idx.split(400)]
        self.precomputed = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}

    @torch.inference_mode()
    def infer(self, net):
        blocks = [net(self.sample(i), self.bank) for i in self.idx.split(400)]
        return {k: torch.cat([o[k] for o in blocks]) for k in ("j", "b", "r", "t")}
