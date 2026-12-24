"""Primary scores fixed before B. Evaluate localization, position-matched risk and paired B sensitivity."""

from pathlib import Path
import io, zipfile, itertools, math
import pandas as pd
import numpy as np

D = Path(__file__).resolve().parent
labels = [
    "first",
    "prefix",
    "A8",
    "A8_low",
    "FFN_last",
    "AB8",
    "conflict8",
    "count8",
    "FFN_early",
    "FFN_middle",
    "NLL",
    "no_support8",
    "rare_A",
    "rare_B",
    "rare_slotA",
    "rare_slotB",
]


def first(ok):
    return np.where(ok.all(1), 16, (~ok).argmax(1))


def features(z):
    c = z["cos"].astype(float)
    diff = ~z["same"]
    d = {
        "prefix": z["prefix"],
        "A8": z["crowd"],
        "AB8": c.mean(1),
        "conflict8": (c * diff).mean(1),
        "count8": diff.mean(1),
        "NLL": z["nll"],
    }
    for k, name in enumerate(["early", "middle", "last"], 1):
        n = z[f"shared{k}"].astype(np.float32)
        d["FFN_" + name] = n / (128 - n)
    d["no_support8"] = -(c * z["same"]).mean(1)
    for k in ["freqA", "freqB", "slotA", "slotB"]:
        d["rare_" + k.replace("freq", "")] = -z[k].astype(float)
    d["first"] = np.tile(np.arange(16, 0, -1), (64, 1))
    d["A8_low"] = -d["A8"]
    return np.stack([d[k].reshape(64, 16) for k in labels], axis=0).astype(float)


def win(x):
    ties = x == x.max(-1, keepdims=True)
    return x.argmax(-1), ties / ties.sum(-1, keepdims=True)


def cmp(a, b):
    return (a > b).astype(float) + 0.5 * (a == b)


def stats(x, err, learned, meta, bank):
    # Same-run, same-position comparison conditioned on surviving to position j.
    # A negative survived j, including sequences retained to the end.
    m = len(x)
    risks = np.zeros((m, 16))
    pairs = np.zeros(16, int)
    for j in range(16):
        pos = learned & (err == j)
        neg = learned & (err > j)
        pairs[j] = pos.sum() * neg.sum()
        if pairs[j]:
            risks[:, j] = cmp(x[:, pos, j, None], x[:, neg, j][:, None, :]).sum((1, 2))
    for i, label in enumerate(labels):
        for j in range(16):
            bank["positions"].append(
                dict(
                    **meta,
                    metric=label,
                    slot=j + 1,
                    pairs=pairs[j],
                    wins=risks[i, j],
                    events=(learned & (err == j)).sum(),
                    at_risk=(learned & (err >= j)).sum(),
                )
            )
    for group, start in [("all", 0), ("later", 1)]:
        mask = learned & (err < 16) & (err >= start)
        n = mask.sum()
        if not n:
            continue
        y = err[mask] - start
        h = x[:, mask, start:]
        w, frac = win(h)
        hits = w == y
        # Exact expected hits after assigning first errors to different answers at random within this run.
        hist = np.bincount(y, minlength=16 - start)
        chance = hist[w].sum(1) / n
        k = h[:, np.arange(n), y]
        # Matched slots of all 64 A items, also those not later forgotten. No outcome information in normalization.
        q = x[:, :, start:]
        std = q.std(1, keepdims=True)
        z = (h - q.mean(1, keepdims=True)) / np.where(std > 0, std, 1)
        zw, zfrac = win(z)
        # Ties broken by earliest index for Report 8 comparability. Also show fractional credit.
        zbase = hist[zw].sum(1) / n
        for i, label in enumerate(labels):
            bank["runs"].append(
                dict(
                    **meta,
                    metric=label,
                    subset=group,
                    n=n,
                    base=hist[0],
                    choose_start=(w[i] == 0).sum(),
                    hits=hits[i].sum(),
                    expected=chance[i],
                    fractional=frac[i, np.arange(n), y].sum(),
                    z_hits=(zw[i] == y).sum(),
                    z_expected=zbase[i],
                    ties=(frac[i].max(1) < 1).sum(),
                    key=k[i].sum(),
                    others=(h[i].sum() - k[i].sum()) / (15 - start),
                )
            )


def compare_b(x, y, a, b, learned, meta, bank):
    # First position where only one training branch has failed. The other branch still decodes correctly.
    trial = learned & (a != b)
    idx = np.flatnonzero(trial)
    if not len(idx):
        return
    j = np.minimum(a[idx], b[idx])
    d = x[:, idx, j] - y[:, idx, j]
    sign = np.where(a[idx] < b[idx], 1, -1)
    for name, sel in [("all", j >= 0), ("first", j == 0), ("later", j > 0)]:
        if not sel.any():
            continue
        for k, label in enumerate(labels):
            v = (d[k] * sign)[sel]
            bank["switch"].append(
                dict(
                    **meta,
                    subset=name,
                    metric=label,
                    n=len(v),
                    own_first=(sign[sel] == 1).sum(),
                    wins=(v > 0).sum(),
                    ties=(v == 0).sum(),
                    credit=(v > 0).sum() + 0.5 * (v == 0).sum(),
                )
            )


def run():
    bank = {k: [] for k in ["runs", "positions", "switch"]}
    with zipfile.ZipFile(D / "probes.zip") as arc:
        assert len(arc.namelist()) == 198
        for name in sorted(arc.namelist()):
            fields = name[:-4].split("_")
            with np.load(io.BytesIO(arc.read(name))) as f:
                z = dict(f)
            if fields[0] == "class":
                m, run = fields
                s = "cnn"
                r = int(run[1:3])
                branch = "class"
            else:
                m, s, r, branch = fields
                r = int(r)
                run = s + str(r)
            info = dict(model=m, source=s, seed=r, run=run, branch=branch)
            x = features(z)
            err = first(z["after"])
            learned = z["pre"].all(1)
            if branch == "own":
                prev = x, err, learned, run
            if branch == "repeat":
                old, a, mask, tag = prev
                assert tag == run and np.array_equal(mask, learned)
                compare_b(old, x, a, err, learned, {**info, "branch": "paired"}, bank)
            stats(x, err, learned, info, bank)
    for k, v in bank.items():
        df = pd.DataFrame(v)
        df.to_csv(
            D / (k + ".csv" + (".gz" if k == "positions" else "")),
            index=False,
            float_format="%.13g",
            compression={"method": "gzip", "mtime": 0} if k == "positions" else None,
        )


if __name__ == "__main__":
    run()
