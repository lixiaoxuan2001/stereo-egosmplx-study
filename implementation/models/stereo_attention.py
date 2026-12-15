"""Projection-guided attention interacts with temporal readout before SMPL-X FK."""

import torch
from torch import nn
from torch.nn import functional as F

DIM = 128
WIDTH = 64
SIGMA = 0.12
MATE = [2, 3, 0, 1, 6, 7, 4, 5]
TARGET = [2, 3, 4, 5, 9, 10, 11, 12]
PARENT = [0, 1, 2, 3, 7, 8, 9, 10]
LOCAL = [1, 2, 4, 5, 16, 17, 18, 19]


def rotation(x):
    # Bounded rotation vector in the left camera frame. Rodrigues formula at zero is exact.
    a, b, c = x.unbind(-1)
    z = torch.zeros_like(a)
    m = torch.stack([z, -c, b, c, z, -a, -b, a, z], -1).unflatten(-1, (3, 3))
    angle = x.norm(dim=-1)[..., None, None]
    return (
        torch.eye(3, device=x.device)
        + torch.sinc(angle / torch.pi) * m
        + 0.5 * torch.sinc(angle / (2 * torch.pi)).square() * (m @ m)
    )


def parent_frames(r):
    # Global orientations of the parent of each corrected SMPL-X local rotation.
    pelvis = r[:, 0]
    upper = pelvis @ r[:, 3] @ r[:, 6] @ r[:, 9]
    shoulders = upper[:, None] @ r[:, [13, 14]]
    return torch.cat(
        [
            pelvis[:, None].expand(-1, 2, -1, -1),
            pelvis[:, None] @ r[:, [1, 2]],
            shoulders,
            shoulders @ r[:, [16, 17]],
        ],
        1,
    )


class StereoAttention(nn.Module):
    def __init__(self, rig):
        super().__init__()
        for k, v in rig.items():
            self.register_buffer(k, v, persistent=False)
        self.query = nn.Linear(DIM + 14, WIDTH)
        self.kv = nn.Linear(DIM, 2 * WIDTH)
        self.merge = nn.Sequential(
            nn.Linear(2 * WIDTH + 14, 64), nn.SiLU(), nn.LayerNorm(64)
        )
        self.delta = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 3))

        # New two-way connections start at zero, leaving the trained P3 and B23 priors intact.
        self.mod = nn.Linear(64, 50)
        self.motion = nn.Linear(6, 64, bias=False)
        for p in [self.mod.weight, self.mod.bias, self.motion.weight]:
            nn.init.zeros_(p)

    def forward(self, patch, j, dt):
        pos = j[:, TARGET]
        bone = F.normalize(pos - j[:, PARENT], dim=-1)
        sl = (F.normalize(pos, dim=-1) @ self.L.T - 1) / SIGMA**2
        left = sl.masked_fill(~self.lv, -torch.inf).softmax(-1) @ patch[:, 0].float()
        typ = torch.eye(8, device=j.device).expand(len(j), -1, -1)
        info = torch.cat([pos, bone, typ], dim=-1)
        q = self.query(torch.cat([left, info], -1))
        k, v = self.kv(patch[:, 1].float()).chunk(2, -1)
        xr = pos @ self.rot[dt].transpose(1, 2) + self.trans[dt, None]
        bias = (F.normalize(xr, dim=-1) @ self.R.T - 1) / SIGMA**2

        def heads(x):
            return x.reshape(len(x), -1, 4, 16).transpose(1, 2)

        scores = heads(q) @ heads(k).transpose(-1, -2) / 4 + bias[:, None]
        weights = scores.masked_fill(~self.rv, -torch.inf).softmax(-1)
        r = (weights @ heads(v)).transpose(1, 2).reshape(len(q), 8, 64)
        ctx = self.merge(torch.cat([q, r, info], -1))
        return ctx, 1 + 0.5 * self.mod(ctx.mean(1)).tanh().reshape(-1, 2, 25)

    def fuse(self, ctx, update, rot):
        motion = update.reshape(-1, 22, 6)[:, LOCAL]
        z = ctx + self.motion(motion)
        omega = 0.05 * torch.tanh(self.delta(torch.cat([z, z[:, MATE]], 2)))
        p = parent_frames(rot)
        out = rot.clone()
        out[:, LOCAL] = p.transpose(-1, -2) @ rotation(omega) @ p @ rot[:, LOCAL]
        return out, omega
