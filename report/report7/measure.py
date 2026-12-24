"""Rank each KL vector within a summary, then average the shares with one vote per summary."""

from pathlib import Path
import sys, io, zipfile, hashlib
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
R = D.parent
sys.path.insert(0, str(R / "report5"))
from analyze import interval, SOURCES, DRAWS

rows = []
dist = []
items = []
example = []


def score(task, m, t, s, seed, kl, learned, lost, ids):
    assert kl.shape == (len(seed), 16) and (kl >= 0).all() and np.isfinite(kl).all()
    total = kl.sum(1)
    assert (total > 0).all()
    ix = np.argsort(-kl, axis=1, kind="stable")
    v = np.take_along_axis(kl, ix, axis=1)
    q = v / total[:, None]
    cum = q.cumsum(axis=1)
    assert np.allclose(cum[:, -1], 1) and (np.diff(q, axis=1) <= 0).all()
    assert np.allclose(np.partition(kl, -3, axis=1)[:, -3:].sum(1) / total, cum[:, 2])
    info = dict(task=task, model=m, steps=t, source=s)
    if s != "all":
        items.append(
            pd.DataFrame(
                dict(
                    **info,
                    seed=seed,
                    item=ids,
                    mastered=learned,
                    lost=lost,
                    total=total,
                    **{f"position{j+1}": ix[:, j] + 1 for j in range(3)},
                    **{f"share{j+1}": q[:, j] for j in range(3)},
                    top2=cum[:, 1],
                    top3=cum[:, 2],
                )
            )
        )
    if task == "class":
        example.extend([dict(position=i + 1, kl=kl[0, i], share=kl[0, i] / total[0]) for i in ix[0]])
    for group, mask in [("all", np.ones(len(q), bool)), ("mastered", learned), ("lost", lost)]:
        if not mask.any():
            continue
        a = q[mask]
        b = cum[mask]
        tag = dict(**info, group=group, n=len(a))
        block = seed[mask]
        seeds = DRAWS if task == "summary" else [41, 42, 43]
        Z = np.array([block == r for r in seeds], float)
        sizes = Z.sum(1)
        for j in range(16):
            x = a[:, j]
            y = b[:, j]
            low = high = np.nan
            if task == "summary" and j < 3 and (sizes > 0).sum() == 8:
                _, low, high = interval(Z @ y, sizes)
            rates = (Z @ y)[sizes > 0] / sizes[sizes > 0]
            q25, median, q75 = np.quantile(y, [0.25, 0.5, 0.75])
            rows.append(
                dict(
                    **tag,
                    rank=j + 1,
                    share=x.mean(),
                    cumulative=y.mean(),
                    q25=q25,
                    median=median,
                    q75=q75,
                    at_least_half=int((y >= 0.5).sum()),
                    seed_min=rates.min(),
                    seed_max=rates.max(),
                    ci_low=low,
                    ci_high=high,
                    pooled=v[mask, : j + 1].sum() / total[mask].sum(),
                )
            )
        counts = np.histogram(b[:, 2], bins=np.linspace(0, 1, 21))[0]
        assert counts.sum() == mask.sum()
        for j, n in enumerate(counts):
            dist.append(dict(**tag, lower=j * 5, upper=(j + 1) * 5, count=n))


def build():
    x = pd.read_csv(R / "report3/data/tokens.csv.gz").sort_values(["run", "item", "position"])
    assert len(x) == 6144 and not x.duplicated(["run", "item", "position"]).any()
    old = []
    for name, g in x.groupby("run"):
        z = np.load(R / "report1/experiments/news" / f"{name}.npz")
        kl = g.KL.to_numpy().reshape(64, 16)
        np.testing.assert_allclose(kl, np.maximum(z["a80_kl"], 0), atol=0.0001, rtol=0)
        assert np.array_equal(kl.argmax(1), g.key.to_numpy().reshape(64, 16).argmax(1))
        ok = z["a0_ok"].all(1)
        old.append(
            (
                np.full(64, int(name[1:3])),
                kl,
                ok,
                ok & ~z["a80_ok"].all(1),
                [name + "-" + str(i) for i in range(64)],
            )
        )
    score("class", "160M", 80, "cnn", *[np.concatenate(u) for u in zip(*old)])
    arc = R / "report4/data/measurements.zip"
    assert (
        hashlib.sha256(arc.read_bytes()).hexdigest()
        == "3715dbe7cb3235485b157afdaf0a1d9434b2fa485719bd1286883243314d107c"
    )
    with zipfile.ZipFile(arc) as f:

        def load(n):
            with np.load(io.BytesIO(f.read(n + ".npz"))) as z:
                return dict(z)

        for m, prefix in [("160M", "p160"), ("70M", "p70"), ("160M + A", "m160")]:
            sets = {t: [] for t in (8, 32, 80)}
            for s in SOURCES:
                for r in DRAWS:
                    name = f"{prefix}_{s}_{r}"
                    ok = load(name + "_initial")["ok"].all(1)
                    b = load(name + "_own")
                    for t in sets:
                        keep = b[f"pred{t}"].all(1)
                        assert np.array_equal(keep, b[f"ok{t}"].all(1))
                        sets[t].append(
                            (s, np.full(64, r), b[f"kl{t}"].astype(float), ok, ok & ~keep, np.arange(64))
                        )
            for t, z in sets.items():
                for s in ["all"] + SOURCES:
                    score(
                        "summary",
                        m,
                        t,
                        s,
                        *[
                            np.concatenate(u)
                            for u in zip(*(a[1:] for a in z if s == "all" or s == a[0]))
                        ],
                    )
    frame = pd.DataFrame(rows)
    ref = pd.read_csv(R / "report4/concentration.csv")
    for name, v in [("all", "all_share"), ("mastered", "initial_share")]:
        a = frame.query("source=='all' & group==@name").merge(
            ref,
            left_on=["model", "steps", "rank"],
            right_on=["model", "dose", "rank"],
            validate="one_to_one",
        )
        assert len(a) == 144 and np.allclose(a.share, a[v], atol=1e-9, rtol=0)
    for n, g in [
        ("ranks", frame),
        ("histogram", pd.DataFrame(dist)),
        ("example", pd.DataFrame(example)),
    ]:
        g.to_csv(D / (n + ".csv"), index=False, float_format="%.12g")
    obs = pd.concat(items, ignore_index=True)
    assert (
        len(obs) == 18816
        and not obs.duplicated(["task", "model", "steps", "source", "seed", "item"]).any()
    )
    obs.to_csv(
        D / "items.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}, float_format="%.12g"
    )
    print(
        frame.query("(task=='class' | (model=='160M' & source=='all' & steps==32)) & rank<=3")
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    build()
