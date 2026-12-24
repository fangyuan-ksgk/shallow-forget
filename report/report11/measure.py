"""Derive matched risk, exact localization and B-specific choice from outcome-free probe arrays."""

import io, zipfile, os, sys
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).resolve().parent
modes = ["m160", "p160", "p70"]
sources = ["cnn", "xsum", "dialog", "arxiv"]
geom = [
    "mean_cos",
    "rms_cos",
    "neighbor_cos",
    "target_match",
    "slot_match",
    "previous_match",
    "top10_share",
    "never_selected",
    "negative",
]


def load(f, k):
    with np.load(io.BytesIO(f.read(k + ".npz"))) as z:
        return dict(z)


def compare(a, b):
    return (a > b) + 0.5 * (a == b)


def write(data, name):
    pd.DataFrame(data).to_csv(D / (name + ".csv"), index=False, float_format="%.11g")


def panel(z, v, branch):
    h = v["scores"][:, branch].astype(float).reshape(-1, 64, 16)
    names = list(v["names"])
    n = np.where(z["after"].all(1), 16, (~z["after"]).argmax(1))
    n = np.where(z["pre"].all(1), n, -1)
    c = z["cos"].astype(float)
    match = z["same"]
    orig = (c * ~match).mean(1).reshape(64, 16)
    idx = names.index("final_raw")
    np.testing.assert_allclose(h[idx], orig, rtol=0, atol=1e-7)
    h[idx] = orig
    assert np.array_equal(v["final_same"][branch], match.sum(1))
    for k, x in [
        ("NLL", z["nll"]),
        ("rare_B", -z["freqB"].astype(float)),
        ("count8", 1 - match.mean(1).reshape(64, 16)),
        ("first", np.broadcast_to(-np.arange(16), (64, 16))),
    ]:
        h = np.concatenate([h, x[None, :, :]])
        names.append(k)
    return h, n, names


def metrics(h, n, z, rec, rows):
    x, y = np.where((n[:, None] >= 0) & (n[:, None] < n[None, :]))
    j = n[x]
    left = h[:, x, j]
    right = h[:, y, j]
    wins = compare(left, right)

    def same(v):
        return v[x, j] == v[y, j]

    count = z["same"].sum(1).reshape(64, 16)
    # Every pair is made inside one checkpoint, at the same slot and under the same B.
    for name, mask in [
        ("risk", j >= 0),
        ("first", j == 0),
        ("later", j > 0),
        ("token", same(z["group"])),
        ("freq", same(z["freqB"])),
        ("support", same(count)),
        ("absent", (z["freqB"][x, j] == 0) & (z["freqB"][y, j] == 0)),
        ("present", (z["freqB"][x, j] > 0) & (z["freqB"][y, j] > 0)),
    ]:
        if mask.any():
            rows.append(
                pd.DataFrame(dict(**rec, endpoint=name, total=mask.sum(), wins=wins[:, mask].sum(1)))
            )
    for start in [0, 1]:
        a = np.flatnonzero((n >= start) & (n < 16))
        if not len(a):
            continue
        q = h[:, a, start:]
        label = n[a] - start
        selected = q.argmax(2)
        hist = np.bincount(label, minlength=16 - start)
        null = hist[selected].mean(1)
        raw = (label == selected).sum(1)
        ties = q == q.max(2, keepdims=True)
        fractional = (ties[:, np.arange(len(a)), label] / ties.sum(2)).sum(1)
        for k, s in [
            ("top1", raw),
            ("null", null),
            ("top1_excess", raw - null),
            ("fractional", fractional),
            ("choose_first", (selected == 0).sum(1)),
        ]:
            rows.append(
                pd.DataFrame(dict(**rec, endpoint=("late_" if start else "") + k, total=len(a), wins=s))
            )


def run():
    rows = []
    geos = []
    audit = []
    failure = []
    out = Path(os.environ.get("LAYER_DIR", D.parents[2] / "night/layers11"))
    with zipfile.ZipFile(D.parent / "report10/probes.zip") as labels:
        extra = zipfile.ZipFile(D / "extra.zip")
        for m in modes:
            mid = "L03" if m == "p70" else "L06"
            f = zipfile.ZipFile(D / (m + ".zip"))
            assert len(f.namelist()) == 32
            for seed in range(101, 109):
                for src in sources:
                    tag = f"{m}_{src}_{seed}"
                    v = load(f, tag)
                    if m == "m160":
                        more = load(extra, "extra_" + tag)
                        for k in ["names", "scores"]:
                            v[k] = np.concatenate([v[k], more[k]])
                    info = dict(model=m, seed=seed, source=src)
                    assert np.isfinite(v["scores"]).all() and np.isfinite(v["geometry"]).all()
                    audit.append(
                        dict(**info, max_rotation=float(v["rotation_max"]), methods=len(v["methods"]))
                    )
                    all_h = []
                    all_n = []
                    for i, b in enumerate(["own", "repeat"]):
                        z = load(labels, tag + "_" + b)
                        h, n, names = panel(z, v, i)
                        rec = dict(**info, branch=b, method=names)
                        metrics(h, n, z, rec, rows)
                        g = pd.DataFrame(v["geometry"][:, i], columns=geom)
                        geos.append(g.assign(**info, branch=b, method=v["methods"]))
                        all_h.append(h)
                        all_n.append(n)
                        if m == "m160":
                            # One record for each surviving prediction under the old true prefix.
                            u, j = np.where(n[:, None] >= np.arange(16))
                            detail = dict(
                                **info,
                                branch=b,
                                item=u,
                                slot=j + 1,
                                error=n[u] == j,
                                old_nll=z["nll"][u, j],
                                B_count=z["freqB"][u, j],
                            )
                            for layer in [mid, "final"]:
                                for k in ["slot", "prev", "same", "hub", "max"]:
                                    detail[layer + "_" + k] = v[layer + "_" + k][i].reshape(64, 16)[u, j]
                                detail[layer + "_score"] = h[names.index(layer + "_raw"), u, j]
                            failure.append(pd.DataFrame(detail))
                    a, b = all_n
                    case = np.where((a >= 0) & (a != b))[0]
                    if len(case):
                        slot = np.minimum(a[case], b[case])
                        diff = (all_h[0][:, case, slot] - all_h[1][:, case, slot]) * np.sign(
                            b[case] - a[case]
                        )
                        for endpoint, ix in [
                            ("paired_B", slot >= 0),
                            ("paired_first", slot == 0),
                            ("paired_later", slot > 0),
                        ]:
                            if ix.any():
                                rows.append(
                                    pd.DataFrame(
                                        dict(
                                            **info,
                                            method=names,
                                            branch="paired",
                                            endpoint=endpoint,
                                            total=ix.sum(),
                                            wins=compare(diff[:, ix], 0).sum(1),
                                        )
                                    )
                                )
            f.close()
    for items, title in [(rows, "blocks"), (failure, "survivors")]:
        pd.concat(items, ignore_index=True).to_csv(
            D / (title + ".csv.gz"),
            index=False,
            float_format="%.11g",
            compression={"method": "gzip", "mtime": 0},
        )
    write(pd.concat(geos, ignore_index=True), "geometry")
    write(audit, "audit")


if __name__ == "__main__":
    run()
