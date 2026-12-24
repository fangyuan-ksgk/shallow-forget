"""Exact prefix and greedy effects of fixing the opening, with two positional nulls."""

from pathlib import Path
import io, zipfile, itertools, math, functools
import numpy as np, pandas as pd

D = Path(__file__).resolve().parent
R = D.parent


def read(z, name):
    with np.load(io.BytesIO(z.read(name))) as f:
        return dict(f)


def length(x):
    return np.where(x.all(1), x.shape[1], (~x).argmax(1))


def intervals(ok):
    pos = np.arange(ok.shape[1])
    nearest = np.minimum.accumulate(np.where(~ok, pos, len(pos))[:, ::-1], axis=1)[:, ::-1]
    forward = np.c_[nearest[:, 1:], np.full(len(ok), len(pos))]
    return np.where(~ok, forward - pos, 0)


def score(study, s, r, b, t, pre, ok, free, cue, arm):
    assert np.array_equal(length(ok), length(free))
    gap = intervals(ok)
    lead = length(ok)
    assert np.array_equal(gap.sum(1), 16 - lead)
    first_gap = gap[np.arange(len(ok)), lead.clip(max=15)]
    assert np.array_equal(length(cue) - lead, first_gap)
    sel = pre.all(1) & ~ok.all(1)
    j = np.flatnonzero(sel)
    if not len(j):
        return pd.DataFrame()
    f = lead[j]
    first = (f == 0).astype(int)
    d = (~ok[j]).sum(1)
    g = gap[j, 0]
    e = (~free[j]).sum(1)
    actual = cue[j].sum(1) - free[j].sum(1)
    return pd.DataFrame(
        dict(
            study=study,
            source=s,
            seed=r,
            donor=b,
            arm=arm,
            step=t,
            item=j,
            depth=d,
            first=f + 1,
            opening=first,
            error=e,
            span=16 - f,
            first_gap=first_gap[j],
            oracle_gain=actual,
            contiguous=g,
            gain=actual * first,
            downstream=(actual - 1) * first,
            unprompted=g - first,
            random_open=d / 16,
            random_gap=16 * first / d,
            random_first_gap=(16 - f) / d,
            err_mask=((~ok[j]) * (2 ** np.arange(16))).sum(1),
        )
    )


def build():
    frames = []
    with zipfile.ZipFile(R / "report12/outcomes.zip") as old, zipfile.ZipFile(
        R / "report12/mastery.zip"
    ) as ext:
        for name in sorted(old.namelist()):
            s, r, b = name[:-4].split("_")
            r = int(r)
            study = "grid" if r <= 208 else "follow"
            z = read(old, name)
            for t in [1, 8, 32, "target"]:
                if t == "target":
                    a = read(ext, name)
                    ok, free, cue = a["a_path"][-1], a["free"], a["cue"]
                else:
                    ok, free, cue = [z[h + str(t)] for h in ["ok", "free", "cue"]]
                frames.append(
                    score(study, s, r, b, t, z["pre"], ok, free, cue, "same" if b == s else "cross")
                )
    with zipfile.ZipFile(R / "report12/format.zip") as z:
        for name in sorted(z.namelist()):
            _, s, r, b = name[:-4].split("_")
            a = read(z, name)
            for t in ["8", "32"]:
                frames.append(
                    score(
                        "format", s, int(r), b, t, a["pre"], a["ok" + t], a["free" + t], a["cue" + t], b
                    )
                )
    v = pd.concat(frames, ignore_index=True)
    v.step = v.step.astype(str)
    return components(v)


def components(v):
    v["entry_component"] = v.random_gap - 1
    v["spacing_component"] = v.contiguous - v.random_gap
    v["after_component"] = v.gain - v.contiguous
    return v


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


def interval(g, metric, ref=0):
    a = g.groupby("seed")[metric].agg(["sum", "size"])
    study = g.study.iloc[0]
    start = {"grid": 201, "follow": 209, "news": 41}.get(study, 101)
    a = a.reindex(range(start, start + (3 if study == "news" else 8)), fill_value=0)
    c, w = weights(len(a))
    with np.errstate(invalid="ignore"):
        return bounds((c @ a["sum"].values) / (c @ a["size"].values) - ref, w)


def estimates(v):
    rows = []
    for (study, t, arm), u in v.groupby(["study", "step", "arm"]):
        vals = dict(study=study, step=t, arm=arm, lost=len(u), opening_n=u.opening.sum())
        for key in [
            "depth",
            "opening",
            "error",
            "span",
            "first_gap",
            "oracle_gain",
            "contiguous",
            "gain",
            "downstream",
            "unprompted",
            "random_open",
            "random_gap",
            "random_first_gap",
            "entry_component",
            "spacing_component",
            "after_component",
        ]:
            vals[key] = u[key].mean()
            vals[key + "_lo"], vals[key + "_hi"] = interval(u, key)
        vals["given_open"] = u.contiguous.sum() / u.opening.sum()
        vals["fraction"] = u.gain.sum() / u.error.sum()
        vals["contig_fraction"] = u.contiguous.sum() / u.span.sum()
        vals["mean_abs_error"] = (u.contiguous - u.gain).abs().mean()
        rows.append(vals)
    return pd.DataFrame(rows)


def main():
    v = build()
    out = estimates(v)
    out.to_csv(D / "geometry.csv", index=False, float_format="%.9g")
    v.to_csv(
        D / "geometry_items.csv.gz",
        index=False,
        float_format="%.9g",
        compression=dict(method="gzip", mtime=0),
    )
    print(
        out[
            [
                "study",
                "step",
                "arm",
                "lost",
                "depth",
                "opening",
                "given_open",
                "random_gap",
                "contiguous",
                "gain",
                "downstream",
                "fraction",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
