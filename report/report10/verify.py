"""Independent recomputation of the primary table, matched concordance, branch selection and permutation controls."""

import csv, io, zipfile
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(D / (name + ".csv"))


loc = (
    read("localization").query("source=='all' & branch=='all'").set_index(["model", "subset", "metric"])
)
risk = (
    read("matched").query("source=='all' & branch=='all' & subset=='all'").set_index(["model", "metric"])
)
sw = (
    read("paired_B")
    .query("source=='all' & branch=='all' & subset=='all'")
    .set_index(["model", "metric"])
)


def calc(z):
    c = z["cos"].astype(float)
    assert np.all(np.diff(c, axis=1) <= 0) and np.all(np.diff(np.sort(z["index"], axis=1), axis=1) > 0)
    assert np.array_equal(z["same"].sum(1) <= z["freqB"].ravel(), np.ones(1024, bool))
    assert np.isfinite(c).all()
    np.testing.assert_allclose(c[:, 0], z["prefix"].ravel(), atol=2e-5, rtol=0)
    k = z["shared3"].astype(float).reshape(64, 16)
    v = (c.sum(1) - (c * z["same"]).sum(1)) / 8
    return {
        "prefix": z["prefix"],
        "A8": z["crowd"],
        "conflict8": v.reshape(64, 16),
        "FFN_last": k / (128 - k),
    }


B = 49999
rng = np.random.default_rng(20261224)
from collections import defaultdict

stats = defaultdict(lambda: np.zeros(4))
null = defaultdict(lambda: np.zeros(B, int))
match = defaultdict(lambda: np.zeros(2))
swap = defaultdict(lambda: np.zeros(2))
with zipfile.ZipFile(D / "probes.zip") as f:
    assert f.testzip() is None and len(f.namelist()) == 198
    for fn in sorted(f.namelist()):
        with np.load(io.BytesIO(f.read(fn))) as r:
            z = dict(r)
        model = fn.split("_")[0]
        e = np.array([next((i for i, correct in enumerate(y) if not correct), 16) for y in z["after"]])
        e[~np.logical_and.reduce(z["pre"], axis=1)] = -1
        scores = calc(z)
        if fn.endswith("_own.npz"):
            a, original = e, scores
        for t, group in [(0, "all"), (1, "later")]:
            idx = np.where((e >= t) & (e < 16))[0]
            if not len(idx):
                continue
            y = e[idx]
            if model == "class":
                shuffled = rng.permuted(np.tile(y, (B, 1)), axis=1)
            for label, h in scores.items():
                w = h[idx, t:].argmax(1) + t
                key = model, group, label
                stats[key] += [len(w), (w == t).sum(), (w == y).sum(), (w[:, None] == y).mean(1).sum()]
                if model == "class":
                    null[key] += (w == shuffled).sum(1)
        for label, h in scores.items():
            for j in range(16):
                negatives = np.sort(h[e > j, j])
                true = h[e == j, j]
                match[model, label] += [
                    len(negatives) * len(true),
                    sum(np.searchsorted(negatives, true, side=side).sum() for side in ["left", "right"])
                    / 2,
                ]
            if fn.endswith("_repeat.npz"):
                for i in np.where((e >= 0) & (e != a))[0]:
                    j = min(e[i], a[i])
                    x, y = h[i, j], original[label][i, j]
                    swap[model, label] += [1, 0.5 if x == y else int((x > y) == (e[i] < a[i]))]
for k, (n, start, hits, expected) in stats.items():
    v = loc.loc[k]
    np.testing.assert_allclose(
        [v.n, v.choose_start, v.hits, v.null], [n, start / n, hits, expected / n], rtol=1e-8
    )
for k, (n, w) in match.items():
    assert n == risk.loc[k].pairs and abs(w / n - risk.loc[k].auc) < 1e-8
for k, (n, w) in swap.items():
    assert n == sw.loc[k].n and abs(w / n - sw.loc[k].accuracy) < 1e-8
rows = []
for k, v in null.items():
    m, g, s = k
    h = loc.loc[k].hits
    rows.append(
        dict(
            subset=g,
            metric=s,
            hits=h,
            expected=loc.loc[k].null * loc.loc[k].n,
            p=(1 + np.sum(v >= h)) / (1 + B),
            reassignments=B,
        )
    )
r = pd.DataFrame(rows).sort_values("p")
r["holm"] = (r.p * np.arange(len(r), 0, -1)).cummax().clip(upper=1)
r.to_csv(D / "permutation.csv", index=False, float_format="%.9g")
old = list(csv.reader((D / "report8_original.csv").open()))
new = list(csv.reader((D / "results.csv").open()))
assert len(new) == 24 and [x for x in new if not x[0].startswith("12B")] == old
for idea, metric in [(2, "prefix"), (12, "A8"), (15, "FFN_last")]:
    x = next(row for row in old if f"Idea {idea}," in row[0])
    z = loc.loc["class", "all", metric]
    assert f"{z.top1:.2%}" in x[1]
    np.testing.assert_allclose([float(x[2]), float(x[3])], [z.key, z.nonkey], rtol=6e-5)
print("198 probe blocks verified. All 22 original rows preserved, 12B inserted after 12.")
