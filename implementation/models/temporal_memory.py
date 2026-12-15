"""Eight-frame causal B23 token attention with D1 translation memory."""

import torch
from torch import nn
from torch.nn import functional as F

from .smplx_decoder import hips

KEYS = ("j", "r", "b", "t")


def window(p, ix, n):
    # Precompute sufficient statistics and differences of the frozen 515-D task tokens.
    lag = torch.arange(1, 8, device=ix.device)[None]
    mask = lag <= ix[:, None] % n
    idx = torch.where(mask, ix[:, None] - lag, ix[:, None])
    z = p["z"]
    query = z[ix, None]
    past = z[idx]
    delta = past - query
    x = delta[..., :512]
    a = x[:, :1].expand_as(x)
    b = x - torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
    age = lag.float().sqrt()[:, :, None, None]

    def length(v):
        return v.norm(dim=-1)

    def cos(u, v):
        return F.cosine_similarity(u, v, dim=-1, eps=1e-6)

    def diff(u):
        return torch.log1p(10 * length(u) / length(query[..., :512]).clamp_min(0.01))

    # Current-to-past correspondence and motion confidence are computed separately for each eye.
    stats = torch.stack(
        [
            diff(x) / age,
            diff(a),
            diff(b),
            cos(x, a),
            cos(b, a),
            (1 - cos(query[..., :512], past[..., :512])) * 10,
            length(delta[..., 512:]) / age,
            length(delta[:, :1, ..., 512:]).expand(x.shape[:-1]),
        ],
        -1,
    )
    qa = p["quality"]
    feat = torch.cat(
        [stats, qa[ix, None].expand(-1, 7, -1, -1, -1), qa[idx]], dim=-1
    ).clamp(-5, 5)
    return dict(
        **{k: p[k][ix] for k in (*KEYS, "fold", "raw")},
        feat=feat,
        mask=mask,
        delta=delta,
    )


class VisualMemory(nn.Module):
    """Corresponding visual tokens attend along the time axis, conditioned on both cameras."""

    def __init__(self, kind):
        super().__init__()
        assert kind == "A8"
        self.kind = kind
        self.id = nn.Parameter(torch.randn(25, 8) * 0.1)
        self.net = nn.Sequential(
            nn.Linear(36, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 4)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        k = torch.arange(1, 8).float()
        self.register_buffer(
            "lags", torch.stack([1 / k, k.log(), k / 7, (k == 1).float()], dim=-1)
        )
        self.register_buffer(
            "eyes", torch.tensor([1.0, 0.0 if kind in ("L8", "A8L") else 1.0])
        )

    def forward(self, feat, mask):
        if self.kind in ("S8", "A8S"):
            feat = torch.zeros_like(feat)
        zd = (feat * self.eyes[None, None, :, None, None]).transpose(2, 3).flatten(3)
        age = self.lags[None, :, None].expand(len(feat), -1, 25, -1)
        idcode = self.id[None, None].expand(len(feat), 7, -1, -1)
        v = self.net(torch.cat([zd, age, idcode], dim=-1))
        score, gate = v.chunk(2, -1)
        use = mask.clone()
        if not self.kind.startswith("A8"):
            use[:, 0] = False
        score = score - self.lags[:, 1][None, :, None, None]
        att = (
            score.masked_fill(~use[:, :, None, None], -1e4).softmax(1)
            * use[:, :, None, None]
        )
        w = att * torch.tanh(gate) * self.eyes
        if not self.kind.startswith("A8"):
            # z(t-1)-z(t) - [z(t-k)-z(t)]/k. A linear feature trajectory receives no update.
            w = torch.cat(
                [
                    w.sum(1, keepdim=True),
                    -w[:, 1:] * self.lags[1:, 0][None, :, None, None],
                ],
                dim=1,
            )
        return w.transpose(2, 3)


def descriptor(z, quality):
    # Single-frame binocular appearance, confidence and inter-eye agreement.
    x = z[..., :512]
    appearance = F.layer_norm(x.mean((1, 2)).reshape(-1, 64, 8).mean(-1), (64,))
    diff = (1 - F.cosine_similarity(x[:, 0], x[:, 1], dim=-1)) * 5
    return torch.cat([appearance, quality.flatten(1), diff], 1)


class Gain(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(189, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        # A neutral initial gain of one gives the same function as B1.
        return 2 * torch.sigmoid(self.mlp(x).squeeze(-1))


class Gated(nn.Module):
    def __init__(self, kind):
        super().__init__()
        assert kind == "B23"
        self.kind = kind
        self.core = VisualMemory("A8")
        self.write = Gain() if kind in ("B2", "B23") else None
        self.read = Gain() if kind in ("B3", "B23") else None

    def forward(self, a, modulation=None):
        write = self.write(a["desc"][:, 1:])
        read = self.read(a["desc"][:, 0])
        weights = self.core(a["feat"], a["mask"]) * write[:, :, None, None]
        if modulation is not None:
            weights = weights * modulation[:, None]
        return (weights[..., None] * a["delta"]).sum((1, 2)).flatten(1) * read[:, None]


def gate(width, bias):
    net = nn.Sequential(nn.Linear(189, 24), nn.SiLU(), nn.Linear(24, width))
    nn.init.zeros_(net[-1].weight)
    nn.init.constant_(net[-1].bias, bias)
    return net


class HipMemory(nn.Module):
    """Same two independent visual reliability networks in both ablations."""

    def __init__(self, kind):
        super().__init__()
        assert kind == "C3"
        self.kind = kind
        self.write = gate(1, 1.5)
        self.read = gate(3, -2.0)
        self.register_buffer("lag", torch.arange(1, 8, dtype=torch.float))
        self.time_logits = nn.Parameter(-0.55 * (self.lag - 1))

    def forward(self, a, bypass=""):
        # Lag is positive into the past. Only raw single-frame hips enter the fit.
        dx = a["h"][:, 1:] - a["h"][:, :1]
        write = (
            a["stored"]
            if "stored" in a
            else self.write(a["desc"][:, 1:]).squeeze(-1).sigmoid()
        )
        read = self.read(a["desc"][:, 0]).sigmoid()
        if bypass == "write":
            write = torch.ones_like(write)
        if bypass == "read":
            read = torch.ones_like(read)
        weights = write * a["mask"] * torch.exp(self.time_logits - self.time_logits[0])
        mass = weights.sum(1, keepdim=True)
        w = weights / mass.clamp_min(1.0e-7)
        lag = (w * self.lag).sum(1, keepdim=True)
        mean = (w[:, :, None] * dx).sum(1)
        centered = self.lag - lag
        var = (w * centered.square()).sum(1, keepdim=True)
        cov = ((w * centered)[:, :, None] * (dx - mean[:, None])).sum(1)
        # Weighted local linear fit with ridge shrinkage and a smooth per-axis speed cap.
        speed = 0.06 * torch.tanh(-cov / (var + 0.35) / 0.06)
        trend = (
            lag * speed
            if self.kind == "C3" and bypass != "trend"
            else torch.zeros_like(mean)
        )
        # If all retained rows have negligible confidence, trust the current frame.
        confidence = mass / (mass + 0.01)
        delta = confidence * read * (mean + trend)
        return {
            "delta": delta,
            "read": read,
            "write": write,
            "age": lag,
            "trend": trend,
            "confidence": confidence,
        }


def windows(p, idx, n):
    a = window(p, idx, n)
    age = torch.arange(8, device=idx.device)[None]
    rows = torch.where(age <= idx[:, None] % n, idx[:, None] - age, idx[:, None])
    a.update(h=hips(p["j"])[rows], desc=p["desc"][rows])
    return a
