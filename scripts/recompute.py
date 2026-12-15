"""Recreate comparable monocular baselines and check the reported paired intervals."""

import csv
import math
import statistics
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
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


def read(name):
    with (RES / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def monocular():
    rows = read("baseline/mono_per_person.csv")
    for split in ("new", "old"):
        for model in ("U0", "U1", "U2", "E0", "E1", "E2", "E3", "E4", "E5"):
            keep = [
                x
                for x in rows
                if x["split"] == split
                and x["subject"] in ("S9", "S11")
                and x["model"] == model
            ]
            expected = 2 if model.startswith("U") else 6
            assert (
                len(keep) == expected
                and len(set((r["subject"], r["seed"]) for r in keep)) == expected
            )
            yield dict(
                split=split,
                model=model,
                frames=960 if split == "new" else 3000,
                **{
                    k: statistics.mean(float(r[k]) for r in keep)
                    for k in ("abs", "rel", "pa", "depth", "root", "accel", "over3_pct")
                },
            )


def close(a, b):
    if not math.isclose(float(a), float(b), rel_tol=0, abs_tol=1.0e-6):
        raise AssertionError(f"{a} vs {b}")


def check():
    summary = {(r["split"], r["model"]): r for r in read("summary.csv")}
    mono = list(monocular())
    for r in mono:
        if r["model"] == "E4":
            for a, b in [
                ("abs", "absolute"),
                ("rel", "relative"),
                ("pa", "pa"),
                ("accel", "accel"),
            ]:
                close(r[a], summary[r["split"], "F0"][b])
    rows = read("clips.csv")
    changes = read("changes.csv")
    for info in read("sets.csv"):
        split = info["split"]
        rng = np.random.default_rng(20261215)
        tables = {}
        for k in ("F0", "F1", "F2", "F3"):
            selected = sorted(
                [r for r in rows if r["split"] == split and r["model"] == k],
                key=lambda r: int(r["clip"]),
            )
            names = [(r["person"], r["source"]) for r in selected]
            if k == "F0":
                base = names
            assert names == base and len(names) == int(info["clips"])
            tables[k] = np.asarray(
                [[float(r[key]) for key in FIELDS] for r in selected]
            )
        person, seq = np.asarray(base).T
        assert len(set(seq)) == int(info["sources"])
        groups = sorted(set(person))
        weights = np.zeros((10000, len(seq)))
        for subject in groups:
            ix = np.flatnonzero(person == subject)
            labels, inv = np.unique(seq[ix], return_inverse=True)
            draws = rng.integers(len(labels), size=(len(weights), len(labels)))
            counts = np.stack([(draws == i).sum(1) for i in range(len(labels))], 1)[
                :, inv
            ]
            weights[:, ix] = counts / counts.sum(1, keepdims=True) / len(groups)
        for k, values in tables.items():
            macro = np.mean(
                [values[person == subject].mean(0) for subject in groups], 0
            )
            for j, key in enumerate(FIELDS):
                close(macro[j], summary[split, k][key])
        for a, b in (
            ("F1", "F0"),
            ("F2", "F1"),
            ("F3", "F2"),
            ("F2", "F0"),
            ("F3", "F0"),
        ):
            refs = [
                r
                for r in changes
                if (r["split"], r["model"], r["control"]) == (split, a, b)
            ]
            assert len(refs) == len(FIELDS)
            lo, hi = np.quantile(
                weights @ (tables[a] - tables[b]), [0.025, 0.975], axis=0
            )
            for r in refs:
                name = r["metric"]
                j = FIELDS.index(name)
                close(
                    r["delta"],
                    float(summary[split, a][name]) - float(summary[split, b][name]),
                )
                close(r["low"], lo[j])
                close(r["high"], hi[j])
    return mono


if __name__ == "__main__":
    values = check()
    with (RES / "baseline/matched.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(values)
    print(
        "Verified 24 aggregate rows and 450 paired intervals. Wrote results/baseline/matched.csv."
    )
