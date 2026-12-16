"""Recompute the unadapted snapshot_11 baseline from the public error arrays."""
import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATA = RESULTS / "snapshot11"
FIELDS = ["absolute_mm", "relative_mm", "pa_mm", "depth_mae_mm", "hip_mm"]


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def compare(row, measured, prefix=""):
    expected = [float(row[prefix + field]) for field in FIELDS]
    # Per-frame errors use FP32. The original summaries use FP64.
    np.testing.assert_allclose(measured, expected, rtol=0, atol=5e-5)


def check():
    coverage = read("full/coverage.csv")
    counts = np.array([int(r["frames"]) for r in coverage])
    starts = counts.cumsum() - counts
    frame = np.arange(counts.sum()) - np.repeat(starts, counts)
    split = np.repeat([r["split"] for r in coverage], counts)
    person = np.repeat([r["person"] for r in coverage], counts)
    assert len(coverage) == 591 and len(frame) == 133800
    assert len(set(person)) == 16
    test = split == "test"
    assert test.sum() == 24012

    seq = read("snapshot11/sequences.csv")
    by_seq = {(r["eye"], r["name"]): r for r in seq}
    people = read("snapshot11/people.csv")
    by_person = {(r["eye"], r["split"], r["subject"]): r for r in people}
    summary = read("snapshot11/summary.csv")
    totals = {(r["eye"], r["split"]): r for r in summary}
    assert len(by_seq) == len(seq) == 2 * len(coverage)
    assert len(by_person) == len(people) == 32
    assert len(totals) == len(summary) == 8
    result = {}
    with np.load(DATA / "frames.npz", allow_pickle=False) as raw, np.load(
        RESULTS / "full/frames.npz", allow_pickle=False
    ) as other:
        assert set(raw.files) == {"frame", "metric_names"} | {
            eye + suffix for eye in "LR" for suffix in ("_mm", "_labeled", "_beta_out")
        }
        assert list(raw["metric_names"]) == FIELDS
        assert np.array_equal(frame, raw["frame"]) and np.array_equal(frame, other["frame"])
        for eye in "LR":
            errors = raw[eye + "_mm"].astype(float)
            valid = raw[eye + "_labeled"]
            beta = raw[eye + "_beta_out"]
            assert errors.shape == (len(frame), len(FIELDS))
            assert valid.dtype == beta.dtype == np.bool_
            assert valid.shape == beta.shape == frame.shape
            assert np.isfinite(errors[valid]).all() and np.isnan(errors[~valid]).all()
            if eye == "L":
                assert valid.all()
            else:
                assert valid[~test].all() and valid[test].sum() == 5232
                assert np.array_equal(valid[test], other["old"][test])
            for ref, i, n in zip(coverage, starts, counts):
                row = by_seq[eye, ref["name"]]
                assert (row["split"], row["subject"]) == (ref["split"], ref["person"])
                region = slice(i, i + n)
                ok = valid[region]
                assert int(row["total"]) == n and int(row["labeled"]) == ok.sum()
                if ok.any():
                    compare(row, errors[region][ok].mean(0))
                else:
                    assert all(row[k] == "" for k in FIELDS)
                np.testing.assert_allclose(float(row["beta_out_pct"]), 100 * beta[region].mean())
            for group in ("train", "validation", "test", "all"):
                keep = (split == group) if group != "all" else np.ones_like(valid)
                ok = keep & valid
                row = totals[eye, group]
                assert int(row["total"]) == keep.sum() and int(row["labeled"]) == ok.sum()
                micro = errors[ok].mean(0)
                compare(row, micro)
                np.testing.assert_allclose(float(row["beta_out_pct"]), 100 * beta[keep].mean())
                subject_means = []
                for pid in np.unique(person[keep]):
                    who = person == pid
                    values = errors[ok & who].mean(0)
                    subject_means.append(values)
                    if group != "all":
                        item = by_person[eye, group, pid]
                        assert int(item["total"]) == (keep & who).sum()
                        assert int(item["labeled"]) == (ok & who).sum()
                        compare(item, values)
                macro = np.mean(subject_means, axis=0)
                compare(row, macro, "macro_")
                result[eye, group] = (int(ok.sum()), micro[0], macro[0])
        same_frames = {
            name: other[name + "_abs_mm"][test].astype(float).mean()
            for name in ("F0", "F3")
        }
    return result, same_frames


if __name__ == "__main__":
    table, baselines = check()
    print("eye split labeled_frames frame_mean_mm person_mean_mm")
    for (camera, part), (n, by_frame, by_subject) in table.items():
        print(camera, part, n, f"{by_frame:.4f}", f"{by_subject:.4f}")
    for model, score in baselines.items():
        print(model, "test left, frame mean (mm)", f"{score:.4f}")
