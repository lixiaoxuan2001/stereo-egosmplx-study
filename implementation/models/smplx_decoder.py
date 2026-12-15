"""SMPL-X body forward kinematics, plus optional full LBS mesh."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

IDS = [1, 2, 4, 5, 7, 8, 12, 16, 17, 18, 19, 20, 21]
JOINTS = [
    "LeftUpLeg",
    "RightUpLeg",
    "LeftLeg",
    "RightLeg",
    "LeftFoot",
    "RightFoot",
    "Neck",
    "LeftArm",
    "RightArm",
    "LeftForeArm",
    "RightForeArm",
    "LeftHand",
    "RightHand",
]


def rot6(x):
    a, b = x.reshape(*x.shape[:-1], 3, 2).unbind(-1)
    a = F.normalize(a, dim=-1)
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)


class Skeleton(nn.Module):
    def __init__(self, state):
        super().__init__()
        parents = state["fk.parents"].cpu().numpy()
        for key in ("parents", "rest", "dirs"):
            self.register_buffer(key, state["fk." + key].clone())
        # Parallel prefix multiplication across the kinematic tree.
        self.steps = []
        parent = np.r_[0, 0, parents[1:] + 1]
        while parent.max() > 0:
            self.steps.append(parent[1:].tolist())
            parent = parent[parent]

    def forward(self, rot, beta, trans):
        j = self.rest + (beta @ self.dirs).reshape(-1, 22, 3)
        offsets = j - j[:, self.parents]
        offsets[:, 0] = j[:, 0]
        transforms = F.pad(torch.cat([rot, offsets.unsqueeze(-1)], -1), (0, 0, 0, 1))
        transforms[:, :, 3, 3] = 1
        # Extra identity at index zero stops propagation beyond the root.
        base = torch.eye(4, device=j.device).expand(len(j), 1, 4, 4)
        for idx in self.steps:
            transforms = torch.cat([base, transforms], 1)[:, idx] @ transforms
        return transforms[:, :, :3, 3] + trans[:, None]


def hips(j):
    return j[:, :2].mean(1)


class Mesh:
    def __init__(self, path, device="cuda"):
        import smplx
        from smplx.lbs import lbs

        self.lbs = lbs
        self.body = (
            smplx.SMPLX(str(path), use_pca=False, gender="neutral", num_betas=10)
            .eval()
            .to(device)
            .requires_grad_(False)
        )
        self.faces = np.asarray(self.body.faces, dtype=np.int32)

    @torch.inference_mode()
    def __call__(self, r, b, t):
        m = self.body
        neutral = torch.eye(3, device=b.device).expand(len(b), 33, 3, 3)
        v, j = self.lbs(
            b,
            torch.cat([r, neutral], 1),
            m.v_template,
            m.shapedirs,
            m.posedirs,
            m.J_regressor,
            m.parents,
            m.lbs_weights,
            pose2rot=False,
        )
        return v + t[:, None], j[:, :22] + t[:, None]


def axis_angle(rot):
    """Stable logarithm through the best-conditioned quaternion component near pi."""
    r = np.asarray(rot, dtype=np.float64)
    m = r.reshape(-1, 3, 3)
    a, b, c, d, e, f, g, h, i = m.reshape(-1, 9).T
    candidates = np.stack(
        [
            1 + a + e + i,
            h - f,
            c - g,
            d - b,
            h - f,
            1 + a - e - i,
            b + d,
            c + g,
            c - g,
            b + d,
            1 - a + e - i,
            f + h,
            d - b,
            c + g,
            f + h,
            1 - a - e + i,
        ],
        1,
    ).reshape(-1, 4, 4)
    ix = np.argmax(np.diagonal(candidates, axis1=1, axis2=2), axis=1)
    q = candidates[np.arange(len(m)), ix]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    norm = np.linalg.norm(q[:, 1:], axis=1)
    factor = 2 * np.arctan2(norm, q[:, 0]) / np.maximum(norm, 1e-15)
    return (q[:, 1:] * factor[:, None]).reshape(*r.shape[:-2], 3).astype(np.float32)
