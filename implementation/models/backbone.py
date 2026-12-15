"""Frozen EgoSMPLX UndistortViT-H/16 inference, snapshot_11. No MMCV dependency."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .smplx_decoder import IDS, Skeleton, rot6


def snapshot(path):
    net = torch.load(path, mmap=True, weights_only=True, map_location="cpu")["network"]
    return {k.removeprefix("module."): v for k, v in net.items()}


class Encoder:
    def __init__(self, net, dtype=torch.bfloat16):
        self.dtype = dtype
        self.w = {
            k[8:]: v.cuda().float() for k, v in net.items() if k.startswith("encoder.")
        }
        self.w.pop("fisheye2sphere.patches_2d")
        # loralib MergedLinear: Q,V rank 8, alpha=1, weights stored unmerged.
        for i in range(32):
            p = f"blocks.{i}.attn.qkv."
            a = self.w.pop(p + "lora_A").view(2, 8, 1280)
            b = self.w.pop(p + "lora_B").view(2, 1280, 8)
            dq, dv = (b @ a / 8).unbind()
            self.w[p + "weight"] += torch.cat([dq, torch.zeros_like(dq), dv])
        assert len(self.w) == 32 * 12 + 6
        self.w = {k: v.to(dtype) for k, v in self.w.items()}

    def __call__(self, img, grids):
        w = self.w

        def norm(x, k):
            return F.layer_norm(x, (1280,), w[k + ".weight"], w[k + ".bias"], 1e-6)

        def lin(x, k):
            return F.linear(x, w[k + ".weight"], w[k + ".bias"])

        n = img.size(0)
        grid = grids.reshape(n, -1, 16, 2)
        patches = F.grid_sample(img, grid, align_corners=True).reshape(
            n, 3, 192, 16, 16
        )
        x = F.linear(
            patches.transpose(1, 2).reshape(n, 192, -1).to(self.dtype),
            w["patch_embed.proj.weight"].flatten(1),
            w["patch_embed.proj.bias"],
        )
        x = x + w["pos_embed"][:, 1:] + w["pos_embed"][:, :1]
        x = torch.cat((w["task_tokens"].expand(n, -1, -1), x), dim=1)
        for i in range(32):
            k = f"blocks.{i}."
            q, k1, v = (
                lin(norm(x, k + "norm1"), k + "attn.qkv")
                .view(n, 223, 3, 16, 80)
                .permute(2, 0, 3, 1, 4)
                .unbind()
            )
            a = (
                F.scaled_dot_product_attention(q, k1, v)
                .transpose(1, 2)
                .reshape(n, 223, 1280)
            )
            x = x + lin(a, k + "attn.proj")
            x = x + lin(F.gelu(lin(norm(x, k + "norm2"), k + "mlp.fc1")), k + "mlp.fc2")
        return norm(x, "last_norm")


class Body(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.position = nn.Linear(1280, 400)
        self.body_conv = nn.Linear(1280, 512)
        self.root_pose_out = nn.Linear(12875, 6)
        self.body_pose_out = nn.Linear(12875, 126)
        self.shape_out = nn.Linear(1280, 10)
        self.cam_out = nn.Linear(1280, 3)
        self.fk = Skeleton(state)
        self.register_buffer("coords", state["coords"].clone())
        self.load_state_dict(state)

    def forward(self, f):
        x = f[:, 0, 31:].float()
        t = torch.cat((f[:, 0, :2], f[:, 0, 6:31]), 1).float()
        hm = self.position(x).transpose(1, 2).reshape(-1, 25, 3072)
        pts = hm.softmax(-1) @ self.coords
        joint = torch.cat([self.body_conv(t[:, 2:]), pts], -1).flatten(1)
        pose = torch.cat([self.root_pose_out(joint), self.body_pose_out(joint)], 1)
        rot = rot6(pose.reshape(-1, 22, 6))
        beta = self.shape_out(t[:, 0])
        trans = self.cam_out(t[:, 1])
        j = self.fk(rot, beta, trans)
        return {"j": j[:, IDS], "r": rot, "b": beta, "t": trans}


def decoder(m):
    return torch.cat([m.root_pose_out.weight, m.body_pose_out.weight])


def tokens(m, x):
    # Mirror Body.forward through the last 25 x (512 + 3) tensor. Both eyes use the same weights.
    batch = len(x)
    y = x.flatten(0, 1).float()
    pr = m.position(y[:, 31:]).transpose(1, 2).reshape(-1, 25, 3072).softmax(-1)
    points = pr @ m.coords
    z = torch.cat([m.body_conv(y[:, 6:31]), points], -1).reshape(batch, 2, 25, 515)
    joint = z[:, 0].flatten(1)
    raw = torch.cat([m.root_pose_out(joint), m.body_pose_out(joint)], 1)
    quality = torch.stack(
        [pr.amax(-1), -(pr * pr.clamp_min(1e-20).log()).sum(-1) / 8], -1
    )
    return {"z": z, "raw": raw, "quality": quality.reshape(batch, 2, 25, 2)}


class HipHead(nn.Module):
    def __init__(self, rig):
        super().__init__()
        for k in ("lv", "rv"):
            self.register_buffer(k, rig[k], persistent=False)
        self.q = nn.Linear(1280, 128)
        self.kv = nn.Linear(1280, 256)
        self.cam = nn.Linear(1280, 128)
        self.combine = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.LayerNorm(128))
        self.decode = nn.Sequential(
            nn.Linear(128 + 128 + 3, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, 3),
        )
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, x, hip):
        def heads(z):
            return z.reshape(len(z), -1, 4, 32).transpose(1, 2)

        def norm(z):
            return F.layer_norm(z.float(), (1280,))

        left = norm(x[:, 0, 31:])
        right = norm(x[:, 1, 31:])
        bias = x.new_zeros((1, 192, 192), dtype=torch.float32)
        bias = bias.masked_fill(~self.rv, -torch.inf)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            q = self.q(left)
            k, v = self.kv(right).chunk(2, -1)
            matched = F.scaled_dot_product_attention(
                heads(q), heads(k), heads(v), bias[:, None]
            )
            tokens = self.combine(
                torch.cat([q, matched.transpose(1, 2).reshape(len(x), 192, 128)], -1)
            )
            cam = self.cam(norm(x[:, 0, 1:2]))
            pooled = F.scaled_dot_product_attention(
                heads(cam), heads(q), heads(tokens), self.lv
            )
        inp = torch.cat(
            [pooled.reshape(len(x), 128).float(), cam[:, 0].float(), hip.float()], 1
        )
        return 0.03 * self.decode(inp)


def image_tensor(frame):
    """RGB uint8 in native fisheye coordinates."""
    if frame.shape != (872, 872, 3) or frame.dtype != np.uint8:
        raise ValueError("Expected native 872x872 RGB uint8 images.")
    x = torch.from_numpy(np.array(frame, copy=True)).permute(2, 0, 1).float() / 255.0
    return F.interpolate(x[None], size=(256, 256), mode="bilinear", align_corners=True)[
        0
    ]
