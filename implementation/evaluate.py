"""F0-F3 on matched clips; all distances mm, temporal differences per frame."""

from collections import defaultdict

import numpy as np
import torch

from common import CACHE, CFG, MODES, network, savecsv, savejson
from datasets.clips import Clips

LIMBS = [2, 3, 4, 5, 9, 10, 11, 12]
PAIRS = (("F1", "F0"), ("F2", "F1"), ("F3", "F2"), ("F2", "F0"), ("F3", "F0"))
FIELDS = (
    "absolute",
    "relative",
    "pa",
    "depth",
    "root",
    "velocity",
    "accel",
    "limbs",
    "knee",
    "ankle",
    "elbow",
    "wrist",
    "beta_out_pct",
    "beta_std",
    "bone_std",
)


def metrics(x, y, b, n):
    x = x.astype(float)
    e = x - y
    hip = e[:, :2].mean(1)
    rel = e - hip[:, None]
    a = x - x.mean(1, keepdims=True)
    c = y - y.mean(1, keepdims=True)
    u, s, v = np.linalg.svd(a.transpose(0, 2, 1) @ c)
    sign = np.linalg.det(u @ v)
    u[:, :, 2] *= sign[:, None]
    s[:, 2] *= sign
    pa = (a @ (u @ v)) * (s.sum(1) / np.maximum(1.0e-10, (a * a).sum((1, 2))))[
        :, None, None
    ] - c

    def mm(z):
        return np.linalg.norm(z, axis=-1) * 1000

    def avg(t):
        return t.reshape(len(x) // n, -1).mean(1)

    seq = e.reshape(-1, n, 13, 3)
    limbs = mm(rel[:, LIMBS])
    bones = mm(x[:, LIMBS] - x[:, [0, 1, 2, 3, 7, 8, 9, 10]])
    result = [
        avg(mm(e)),
        avg(mm(rel)),
        avg(mm(pa)),
        avg(abs(e[..., 2]) * 1000),
        avg(mm(hip)),
        avg(mm(np.diff(seq, axis=1))),
        avg(mm(np.diff(seq, n=2, axis=1))),
        avg(limbs),
        *[avg(limbs[:, i : i + 2]) for i in (0, 2, 4, 6)],
        100 * avg((np.abs(b) > 3).any(1)),
        b.reshape(-1, n, 10).std(1).mean(1),
        bones.reshape(-1, n, 8).std(1).mean(1),
    ]
    return np.stack(result, axis=1)


def aggregate(split, table, seq, people, logs):
    rng = np.random.default_rng(20261215)
    W = np.zeros((10000, len(seq)))
    ids = []
    for person in sorted(set(people)):
        ix = np.flatnonzero(people == person)
        ids.append(ix)
        s, inv = np.unique(seq[ix], return_inverse=True)
        draws = rng.integers(0, len(s), (10000, len(s)))
        counts = np.zeros_like(draws, dtype=float)
        np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
        W[:, ix] = (
            counts[:, inv] / counts[:, inv].sum(1, keepdims=True) / len(set(people))
        )
    assert np.allclose(W.sum(1), 1)
    macro = {}

    def entry(k, val, **kw):
        return dict(split=split, model=k, **kw, **dict(zip(FIELDS, val, strict=True)))

    for k, d in table.items():
        assert np.isfinite(d).all()
        per = np.stack([d[:, ix].mean(1) for ix in ids])
        macro[k] = per.mean((0, 1))
        logs["summary"].append(entry(k, macro[k]))
        for i, ix in enumerate(ids):
            logs["persons"].append(entry(k, per[i].mean(0), person=people[ix[0]]))
        for i, seed in enumerate(CFG["seeds"]):
            logs["seeds"].append(entry(k, per[:, i].mean(0), seed=seed))
        for i, source in enumerate(seq):
            logs["clips"].append(entry(k, d[:, i].mean(0), clip=i, source=source))
    for k, c in PAIRS:
        delta = table[k] - table[c]
        low, high = np.quantile(W @ delta.mean(0), [0.025, 0.975], axis=0)
        for i, f in enumerate(FIELDS):
            logs["changes"].append(
                {
                    "split": split,
                    "model": k,
                    "control": c,
                    "metric": f,
                    "delta": macro[k][i] - macro[c][i],
                    "low": low[i],
                    "high": high[i],
                }
            )
    return {k: dict(zip(FIELDS, v, strict=True)) for k, v in macro.items()}


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    logs = defaultdict(list)
    results = {}
    prior = 0.0
    visited = set()
    for split in ("val", "new", "old", "fresh"):
        items = defaultdict(list)
        for seed in CFG["seeds"]:
            d = Clips(split, seed)
            preds = {"F0": d.mono.numpy(), "F1": d.p["j"].cpu().numpy()}
            for k in ("F2", "F3"):
                p = d.infer(network(k, seed))
                assert torch.equal(p["b"], d.p["b"])
                preds[k] = p["j"].cpu().numpy()
                if k == "F2":
                    prior = max(
                        prior,
                        float((p["j"].cpu() - d.reference).norm(dim=-1).max()) * 1000,
                    )
            for k, x in preds.items():
                items[k].append(metrics(x, d.y, d.p["b"].cpu().numpy(), d.n))
            if seed == CFG["deploy_seed"]:
                np.savez(CACHE / f"{split}_outputs.npz", **preds)
        seq = np.asarray([q for q, t in d.rows[:: d.n]])
        assert not visited & set(seq)
        visited.update(seq)
        people = np.asarray(d.people[:: d.n])
        for label, mask in ((split, people != "S1"), (split + "_S1", people == "S1")):
            if not mask.any():
                continue
            logs["sets"].append(
                {
                    "split": label,
                    "frames": int(mask.sum()) * d.n,
                    "clips": int(mask.sum()),
                    "sources": len(set(seq[mask])),
                    "people": "+".join(sorted(set(people[mask]))),
                }
            )
            results[label] = aggregate(
                label,
                {k: np.stack(items[k])[:, mask] for k in MODES},
                seq[mask],
                people[mask],
                logs,
            )
            print(
                label,
                {
                    k: tuple(
                        round(results[label][k][f], 3)
                        for f in ("absolute", "relative", "accel")
                    )
                    for k in MODES
                },
                flush=True,
            )
    assert prior < 0.005, prior
    for name, rows in logs.items():
        savecsv(name, rows)
    tests = {}
    for split in ("val", "new", "old"):
        a, b = results[split]["F2"], results[split]["F3"]
        tests[split] = bool(
            b["absolute"] < a["absolute"]
            and b["relative"] < a["relative"]
            and b["accel"] <= 1.02 * a["accel"]
        )
    best = "F3" if all(tests.values()) else "F2"
    decision = {
        "selected": best,
        "seed": CFG["deploy_seed"],
        "F3_pass": tests,
        "rule": CFG["selection"],
        "max_F2_vs_B23D1_mm": prior,
    }
    savejson("decision", decision)
    print(decision)


if __name__ == "__main__":
    main()
