"""Exact continuation, distributional drift, and paired bootstrap by seed."""

from pathlib import Path
import zipfile, io, itertools, math, functools
import numpy as np, pandas as pd

D = Path(__file__).resolve().parent
old = ["cnn", "xsum", "dialog", "arxiv"]
new = ["samsum", "billsum", "pubmed"]


def read(z, tag):
    with np.load(io.BytesIO(z.read(tag + ".npz"))) as a:
        return dict(a)


def suffix(x):
    return np.cumsum(x[:, ::-1], 1)[:, ::-1] / np.arange(16, 0, -1)


def first(ok):
    return np.where(ok.all(1), 0, 1 + (~ok).argmax(1))


def block(study, s, r, b, t, pre, z, sim=None):
    j = np.flatnonzero(pre.all(1))
    ok = z[f"ok{t}"][j]
    f = z[("free" if "free32" in z else "pred") + str(t)][j]
    assert np.array_equal(first(ok), first(f))
    last = ((~ok) * np.arange(1, 17)).max(1)
    tab = dict(
        study=study,
        source=s,
        seed=r,
        donor=b,
        step=t,
        item=j,
        first=first(ok),
        last=last,
        errors=(~ok).sum(1),
        free_acc=f.mean(1),
        sim=sim[j].mean(1) if sim is not None else np.nan,
    )
    if f"kl{t}" in z:
        kl = z[f"kl{t}"][j].astype(float)
        assert np.isfinite(kl).all() and (kl >= 0).all()
        for k, u in enumerate(suffix(kl).T):
            tab[f"kl{k}"] = u
        tab["opening_kl"] = kl[:, 0]
    for k, u in enumerate(suffix(ok).T):
        tab[f"tf{k}"] = u
    return pd.DataFrame(tab)


def build():
    out = []
    for file, kind in [
        ("report12/outcomes", "new"),
        ("report12/format", "format"),
        ("report4/data/measurements", "old"),
    ]:
        with zipfile.ZipFile(D.parent / (file + ".zip")) as z:
            if kind == "old":
                for tag, s, r in itertools.product(["p160", "p70"], old, range(101, 109)):
                    root = f"{tag}_{s}_{r}_"
                    pre = read(z, root + "initial")["ok"]
                    for b in old:
                        d = read(z, root + ("own" if b == s else b))
                        for t in [8, 32, 80]:
                            out.append(block(tag, s, r, b, t, pre, d, d["cos"]))
            else:
                for file in sorted(z.namelist()):
                    d = read(z, file[:-4])
                    s, r, b = file[:-4].split("_")[-3:]
                    if kind == "new":
                        for t in [1, 8, 32]:
                            out.append(
                                block(
                                    "grid" if int(r) <= 208 else "follow",
                                    s,
                                    int(r),
                                    b,
                                    t,
                                    d["pre"],
                                    d,
                                    d["top"][:, 0].reshape(16, 16),
                                )
                            )
                    else:
                        for t in [8, 32]:
                            out.append(block("format", s, int(r), b, t, d["pre"], d))
    x = pd.concat(out, ignore_index=True)
    x.to_csv(
        D / "items.csv.gz", index=False, float_format="%.9g", compression=dict(method="gzip", mtime=0)
    )
    return x


@functools.lru_cache(None)
def weights(n):
    c = np.array(
        [np.bincount(k, minlength=n) for k in itertools.combinations_with_replacement(range(n), n)],
        float,
    )
    w = np.array([math.factorial(n) / math.prod(math.factorial(int(x)) for x in r) / n**n for r in c])
    return c, w


def bounds(z, w):
    ok = np.isfinite(z)
    if not ok.any():
        return np.nan, np.nan
    z = z[ok]
    ix = z.argsort()
    acc = w[ok][ix].cumsum()
    return z[ix[np.searchsorted(acc, [0.025 * acc[-1], 0.975 * acc[-1]])]]


def compare(x, y, study, step, group, ks, results):
    assert np.array_equal(x.seed, y.seed)
    c, w = weights(8)
    H = (x.seed.to_numpy()[None, :] == np.arange(x.seed.min(), x.seed.min() + 8)[:, None]).astype(float)
    assert H.sum() == len(x)

    def record(k, m, a, b, pa=None, pb=None):
        if pa is None:
            pa = pb = np.ones(len(x), bool)
        if not pa.any() or not pb.any():
            return
        am, bm = np.mean(a[pa]), np.mean(b[pb])
        with np.errstate(invalid="ignore", divide="ignore"):
            v = (c @ (H @ (b * pb))) / (c @ (H @ pb)) - (c @ (H @ (a * pa))) / (c @ (H @ pa))
        lo, hi = bounds(v, w)
        results.append(
            dict(
                study=study,
                step=step,
                comparison=group,
                k=k,
                metric=m,
                n_left=pa.sum(),
                n_right=pb.sum(),
                left=am,
                right=bm,
                delta=bm - am,
                low=lo,
                high=hi,
            )
        )

    a, b = x["last"].values, y["last"].values
    la, lb = a > 0, b > 0
    both = la & lb
    record(-1, "last", a, b)
    record(-1, "free_acc", x.free_acc.values, y.free_acc.values)
    record(-1, "at1", x["first"].values == 1, y["first"].values == 1)
    record(-1, "single", x.errors.values == 1, y.errors.values == 1, la, lb)
    if study != "format":
        record(-1, "opening_kl", x.opening_kl.values, y.opening_kl.values)
    for k in ks:
        record(k, "exact", a <= k, b <= k)
        record(k, "rescue", a <= k, b <= k, la, lb)
        record(k, "both_lost", a <= k, b <= k, both, both)
        record(k, "first1", a <= k, b <= k, x["first"].values == 1, y["first"].values == 1)
        record(k, "tf", x[f"tf{k}"].values, y[f"tf{k}"].values)
        if study != "format":
            aa, bb = x[f"kl{k}"].values, y[f"kl{k}"].values
            record(k, "kl", aa, bb)
            for t in [0.01, 0.1, 0.5, 1.0]:
                record(k, f"low_{t}", aa <= t, bb <= t, la, lb)
                record(k, f"joint_{t}", (aa <= t) & (a <= k), (bb <= t) & (b <= k), la, lb)


def report(z):
    stats = []
    cells = []
    dist = []
    ids = ["seed", "source", "item"]
    for (study, t), v in z.groupby(["study", "step"]):
        if study == "format":
            compare(v[v.donor == "back"], v[v.donor == "front"], study, t, "marker", range(16), stats)
        else:
            g = v.set_index(ids)
            y = g[g.donor != g.index.get_level_values("source")].sort_index()
            x = g[g.donor == g.index.get_level_values("source")].loc[y.index]
            compare(x.reset_index(), y.reset_index(), study, t, "source", range(16), stats)
            if t == 32 and study != "follow":
                ordered = v.sort_values("sim")
                left = ordered.drop_duplicates(ids, keep="last").sort_values(ids)
                right = ordered.drop_duplicates(ids).sort_values(ids)
                assert np.array_equal(left[ids], right[ids])
                good = left.sim.values > right.sim.values
                compare(left[good], right[good], study, t, "cosine", range(16), stats)
        if t != 32:
            continue
        for (s, b), u in v.groupby(["source", "donor"]):
            lost = u[u["last"] > 0]
            for k in range(16):
                cells.append(
                    dict(
                        study=study,
                        source=s,
                        donor=b,
                        n=len(u),
                        lost=len(lost),
                        k=k,
                        exact=(u["last"] <= k).mean(),
                        rescue=(lost["last"] <= k).mean(),
                        tf=u[f"tf{k}"].mean(),
                        kl=u[f"kl{k}"].mean(),
                    )
                )
        for arm, u in v.groupby(
            v.donor if study == "format" else np.where(v.source == v.donor, "own", "cross")
        ):
            lost = u[u["last"] > 0]
            for k in range(16):
                l = lost[f"kl{k}"]
                dist.append(
                    dict(
                        study=study,
                        arm=arm,
                        n=len(u),
                        lost=len(lost),
                        k=k,
                        recovered=(lost["last"] <= k).sum(),
                        last_at_k=(u["last"] == k).sum(),
                        first_at_k=(u["first"] == k).sum(),
                        last16=(u["last"] == 16).sum(),
                        median_kl_lost=l.median(),
                        p90_kl_lost=l.quantile(0.9),
                        mean_kl_recovered=l[lost["last"] <= k].mean(),
                    )
                )
    for name, rows in [("cells", cells), ("contrasts", stats), ("distribution", dist)]:
        pd.DataFrame(rows).to_csv(D / (name + ".csv"), index=False, float_format="%.9g")


if __name__ == "__main__":
    report(build())
