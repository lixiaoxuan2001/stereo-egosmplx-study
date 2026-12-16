"""Verify the continuous RW evaluation and build a public metrics-only reader."""
import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/full"
VIEW = ROOT / "docs/full/data.js"
SPLITS = {"test": (93, 24012), "validation": (96, 30083), "train": (402, 79705)}
FIELDS = ("abs_mm", "rel_mm", "pa_mm", "depth_mm", "hip_mm", "velocity", "accel")
LAGS = {"velocity": 1, "accel": 2}


def read(file):
    with (DATA / (file + ".csv")).open() as f:
        return list(csv.DictReader(f))


def check():
    coverage = read("coverage")
    seqs = read("sequences")
    scores = {(x["name"], x["model"], int(x["seed"])): x for x in seqs}
    assert len(scores) == len(seqs) == len(coverage) * 6 == 3546
    assert len({r["name"] for r in coverage}) == 591
    assert len({r["person"] for r in coverage}) == 16
    for split, (seq_count, frame_count) in SPLITS.items():
        rows = [r for r in coverage if r["split"] == split]
        assert len(rows) == seq_count and sum(int(r["frames"]) for r in rows) == frame_count
    lengths = np.array([int(r["frames"]) for r in coverage])
    starts = np.cumsum(lengths) - lengths
    frame = np.arange(lengths.sum()) - np.repeat(starts, lengths)
    with np.load(DATA / "frames.npz", allow_pickle=False) as z:
        assert set(z.files) == {"frame", "beta_out", "old"} | {
            m+"_"+k for m in ("F0","F3") for k in FIELDS
        }
        assert np.array_equal(z["frame"], frame)
        assert z["old"][:24012].sum() == 5232
        np.testing.assert_allclose(
            np.add.reduceat(z["beta_out"].astype(int), starts)*100/lengths,
            [float(r["beta_out_pct"]) for r in coverage], atol=1e-8,
        )
        for m in ("F0", "F3"):
            for k in FIELDS:
                a = z[m+"_"+k].astype(float)
                lag = LAGS.get(k, 0)
                assert np.array_equal(np.isnan(a), frame < lag)
                actual = np.add.reduceat(np.nan_to_num(a), starts)/(lengths-lag)
                expected = [float(scores[r["name"],m,17][k]) for r in coverage]
                np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-7)
        trace = np.stack([z["F0_abs_mm"], z["F3_abs_mm"]], axis=1).astype("<f4")
    for row in read("summary") + read("people"):
        key = row["split"]
        def selected(r):
            if "person" in row and r["person"] != row["person"]:
                return False
            if key in ("test_mean_rig","test_matched_rig"):
                return r["split"]=="test" and r["rig"]==key.split("_")[1]
            return key == "all" or r["split"]==key

        rows = [r for r in coverage if selected(r)]
        count = np.array([int(r["frames"]) for r in rows])
        assert len(rows)==int(row["sequences"]) and count.sum()==int(row["frames"])
        for k in FIELDS:
            values=[float(scores[r["name"],row["model"],int(row["seed"])][k]) for r in rows]
            avg=np.average(values, weights=count-LAGS.get(k,0))
            np.testing.assert_allclose(avg,float(row[k]),rtol=0,atol=1e-8)
    return coverage, scores, trace


def build():
    coverage, scores, trace = check()
    rows=[]
    for r in coverage:
        def values(record):
            return [round(float(record[k]),7) for k in FIELDS]
        rows.append([r["name"],r["split"],r["person"],int(r["frames"]),
                     values(scores[r["name"],"F0",17]),values(scores[r["name"],"F3",17])])
    data={"sequences":rows,"errors":base64.b64encode(trace.tobytes()).decode("ascii")}
    return "const fullRW="+json.dumps(data,separators=(",",":"))+";\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true",help="Regenerate the metrics page data")
    payload=build()
    if parser.parse_args().build:
        VIEW.write_text(payload)
    else:
        assert VIEW.read_text()==payload
    print("Verified 591 sequences, 133,800 frames and F0/F3 across three seeds.")
