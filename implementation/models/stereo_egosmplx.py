"""One sequence model, shared by batch training and bounded-history streaming."""

from collections import deque

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import Body, HipHead, decoder, tokens
from .smplx_decoder import IDS, hips, rot6
from .stereo_attention import StereoAttention
from .temporal_memory import KEYS, Gated, HipMemory, descriptor, windows


class StereoEgoSMPLX(nn.Module):
    def __init__(self, weights, geo, mode):
        super().__init__()
        if mode not in ("F0", "F1", "F2", "F3"):
            raise ValueError(mode)
        self.mode = mode
        self.body = Body(weights["body"])
        if mode != "F0":
            self.hip = HipHead(geo["rig"])
            self.hip.load_state_dict(weights["hip"])
        if mode in ("F2", "F3"):
            self.memory = Gated("B23")
            self.memory.load_state_dict(weights["memory"])
            self.center = HipMemory("C3")
            self.center.load_state_dict(weights["center"])
            self.register_buffer(
                "bank", decoder(self.body).detach()[None], persistent=False
            )
        if mode == "F3":
            self.geometry = StereoAttention(geo["rig"])
            for k, v in geo["pca"].items():
                self.register_buffer(k, v, persistent=False)
            result = self.geometry.load_state_dict(weights["attention"], strict=False)
            assert not result.unexpected_keys and set(result.missing_keys) <= {
                "mod.weight",
                "mod.bias",
                "motion.weight",
            }
        self.requires_grad_(False)
        self.eval()

    def observe(self, x, aligned=False):
        # x: batch, eyes, 31+192, 1280. Only F0 is allowed to skip the right image.
        assert x.shape[1] == 2 or self.mode == "F0"
        n = len(x)
        repeat = aligned and n == 1
        xb = x.expand(128, -1, -1, -1).contiguous() if repeat else x
        base = self.body(xb)
        if self.mode != "F0":
            shift = 0.5 * self.hip(xb, hips(base["j"]))
            base["j"] = base["j"] + shift[:, None]
            base["t"] = base["t"] + shift
        base = {k: v[:n] for k, v in base.items()}
        if self.mode in ("F2", "F3"):
            obs = tokens(self.body, x)
            base.update(
                obs,
                desc=descriptor(obs["z"], obs["quality"]),
                fold=torch.zeros(n, dtype=torch.long, device=x.device),
            )
        if self.mode == "F3":
            u = F.layer_norm(x[:, :, 31:].float(), (1280,))
            base["patch"] = ((u - self.mean) @ self.projection).half()
        return base

    def forward(self, a, bank=None):
        if self.mode in ("F0", "F1"):
            return {k: a[k] for k in KEYS}
        modulation = None
        if self.mode == "F3":
            ctx, modulation = self.geometry(a["patch"], a["j"], a["dt"])
        read = self.memory(a, modulation)
        bank = self.bank if bank is None else bank
        update = F.linear(read, bank.flatten(0, 1)).reshape(len(read), -1, 132)[
            torch.arange(len(read), device=read.device), a["fold"]
        ]
        r = rot6((a["raw"] + update).reshape(-1, 22, 6))
        r = torch.where(a["mask"][:, 0, None, None, None], r, a["r"])
        extra = {}
        if self.mode == "F3":
            r, extra["omega"] = self.geometry.fuse(ctx, update, r)
        j = self.body.fk(r, a["b"], a["t"])[:, IDS]
        shift = hips(a["j"]) - hips(j) + self.center(a)["delta"]
        return dict(j=j + shift[:, None], r=r, b=a["b"], t=a["t"] + shift, **extra)


class Stream:
    """Single camera rig and person. Only uncorrected observations enter the cache."""

    def __init__(self, net):
        self.net = net
        self.reset()

    def reset(self):
        self.history = deque(maxlen=8)
        self.last = None

    @torch.inference_mode()
    def step(self, x, segment, frame, dt=0, aligned=False):
        if x.shape[0] != 1:
            raise ValueError("Stream requires one observation")
        if self.last != (segment, frame - 1, dt):
            self.reset()
        p = self.net.observe(x, aligned)
        if self.net.mode in ("F0", "F1"):
            return self.net(p)
        self.last = (segment, frame, dt)
        self.history.append({k: v.clone() for k, v in p.items() if k != "patch"})
        h = {k: torch.cat([r[k] for r in self.history]) for k in self.history[0]}
        n = len(self.history)
        a = windows(h, torch.tensor([n - 1], device=x.device), n)
        if self.net.mode == "F3":
            a.update(patch=p["patch"], dt=torch.tensor([dt], device=x.device))
        return self.net(a)
