"""Jointly fit projection attention, the two cross-connections and temporal pose readout."""

import time

import numpy as np
import torch

from common import CFG, CK, network, savecsv, savejson
from datasets.clips import Clips
from models.smplx_decoder import hips


def loss(p, y, n):
    e = p["j"] - y
    seq = e.reshape(-1, n, 13, 3)

    def mm(d):
        return d.norm(dim=-1).mean() * 1000

    return (
        CFG["absolute_weight"] * mm(e)
        + CFG["relative_weight"] * mm(e - hips(e)[:, None])
        + CFG["velocity_weight"] * mm(seq.diff(dim=1))
        + CFG["acceleration_weight"] * mm(seq.diff(n=2, dim=1))
        + CFG["rotation_weight"] * p["omega"].square().sum(-1).mean()
    )


@torch.no_grad()
def validate(net, data):
    p = data.infer(net)
    e = (p["j"] - data.target) * 1000
    acc = e.reshape(-1, data.n, 13, 3).diff(n=2, dim=1)

    def mean(x, people):
        who = np.array(people)
        return float(
            np.mean([float(x[who == k].norm(dim=-1).mean()) for k in sorted(set(who))])
        )

    return {
        "absolute": mean(e, data.people),
        "relative": mean(e - hips(e)[:, None], data.people),
        "accel": mean(acc, data.people[:: data.n]),
    }


def fit(seed, logs):
    torch.manual_seed(seed)
    data = Clips("train", seed)
    val = Clips("val", seed)
    assert not set(data.people) & set(val.people) and data.n == 100
    data.precompute()
    net = network("F3", seed, initial=True)
    geom = net.geometry
    params = list(geom.mod.parameters()) + list(geom.motion.parameters())
    warm = [
        v for k, v in geom.named_parameters() if not k.startswith(("mod.", "motion."))
    ] + list(net.memory.parameters())
    for p in params + warm:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(
        [
            {"params": params, "lr": CFG["lr"]},
            {"params": warm, "lr": CFG["pretrained_lr"]},
        ],
        weight_decay=0.01,
        fused=True,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CFG["epochs"], eta_min=3e-6)
    best = float("inf")
    print(seed, "trainable", sum(p.numel() for p in params + warm), flush=True)
    for ep in range(CFG["epochs"]):
        start = time.time()
        net.train()
        order = torch.randperm(
            len(data.y) // data.n,
            generator=torch.Generator().manual_seed(seed * 100 + ep),
        ).cuda()
        values = []
        for ix in order.split(CFG["batch_clips"]):
            ids = (
                ix[:, None] * data.n + torch.arange(data.n, device="cuda")[None]
            ).flatten()
            opt.zero_grad(set_to_none=True)
            p = net(data.sample(ids), data.bank)
            cost = loss(p, data.target[ids], data.n)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(params + warm, 5, error_if_nonfinite=True)
            opt.step()
            values.append(cost.detach())
        sched.step()
        r = validate(net.eval(), val)
        criterion = r["absolute"] + 0.5 * r["relative"] + 0.1 * r["accel"]
        row = dict(
            seed=seed,
            epoch=ep + 1,
            objective=float(torch.stack(values).mean()),
            criterion=criterion,
            **r,
            seconds=round(time.time() - start, 2),
        )
        logs.append(row)
        print(row, flush=True)
        if criterion < best:
            best = criterion
            win = row
            torch.save(
                {"attention": geom.state_dict(), "memory": net.memory.state_dict()},
                CK / f"fusion_{seed}.pt",
            )
        savecsv("train", logs)
    assert all(torch.isfinite(x).all() for x in net.parameters())
    return win


if __name__ == "__main__":
    torch.set_num_threads(2)
    savejson("plan", CFG)
    logs = []
    winners = [fit(s, logs) for s in CFG["seeds"]]
    savejson("best_epochs", winners)
