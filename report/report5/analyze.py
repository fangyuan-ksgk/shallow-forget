"""All peaks use the original 16-way maximum on correct prefixes, with the first tie winning."""

import numpy as np, pandas as pd
from pathlib import Path
import zipfile, hashlib, io, itertools, math

D = Path(__file__).resolve().parent
R = D.parent / "report4"
SOURCES = ["cnn", "xsum", "dialog", "arxiv"]
MODELS = ["160M", "160M+A", "70M"]
DRAWS = list(range(101, 109))
SLOTS = list(range(1, 17))
# Enumerate all distinct eight-block resamples, retaining multinomial weights.
C = np.array([np.bincount(g, minlength=8) for g in itertools.combinations_with_replacement(range(8), 8)])
P = np.array([math.factorial(8) / math.prod(math.factorial(int(x)) for x in r) / 8**8 for r in C])
assert np.isclose(P.sum(), 1)


def interval(n, d, b=None, t=None):
    n = np.asarray(n, float)
    d = np.broadcast_to(d, (8,)).astype(float)
    assert n.shape == d.shape == (8,)
    with np.errstate(invalid="ignore", divide="ignore"):
        val = n.sum() / d.sum()
        v = (C @ n) / (C @ d)
        if b is not None:
            b = np.asarray(b, float)
            t = np.broadcast_to(t, (8,)).astype(float)
            val -= b.sum() / t.sum()
            v -= (C @ b) / (C @ t)
    ok = np.isfinite(v)
    if not ok.any():
        return val, np.nan, np.nan
    idx = np.argsort(v[ok])
    m = P[ok][idx].cumsum()
    lo, hi = v[ok][idx][np.searchsorted(m, [0.025 * m[-1], 0.975 * m[-1]])]
    return val, lo, hi


def distribution(k):
    return np.bincount(np.asarray(k, int), minlength=17)[1:]


def build():
    arc = R / "data/measurements.zip"
    assert (
        hashlib.sha256(arc.read_bytes()).hexdigest()
        == "3715dbe7cb3235485b157afdaf0a1d9434b2fa485719bd1286883243314d107c"
    )
    f = zipfile.ZipFile(arc)
    flags = pd.read_csv(D / "prefix_flags.csv")
    assert len(flags) == 2048 and not flags.duplicated(["source", "seed", "item"]).any()
    assert ((flags.first_token_count == 1) == (flags.unique_at == 1)).all()

    def load(name):
        with np.load(io.BytesIO(f.read(name + ".npz")), allow_pickle=False) as data:
            return dict(data)

    frames = []
    for model, tag in zip(MODELS, ["p160", "m160", "p70"]):
        for c, s in itertools.product(SOURCES, DRAWS):
            base = flags[(flags.source == c) & (flags.seed == s)].copy()
            assert base.item.tolist() == list(range(64))
            stem = f"{tag}_{c}_{s}"
            a = load(stem + "_initial")
            before = a["ok"].all(1)
            cases = ["own", "repeat"] + ([x for x in SOURCES if x != c] if tag != "m160" else [])
            for branch in cases:
                b = load(stem + "_" + branch)
                for step in [8, 32, 80]:
                    kl = b[f"kl{step}"].astype(float)
                    assert (
                        kl.shape == (64, 16)
                        and np.isfinite(kl).all()
                        and (kl >= 0).all()
                        and (kl.sum(1) > 0).all()
                    )
                    k = kl.argmax(1) + 1
                    pred = b[f"pred{step}"]
                    ok = b[f"ok{step}"]
                    err = np.where(pred.all(1), 0, pred.argmin(1) + 1)
                    assert np.array_equal(err, np.where(ok.all(1), 0, ok.argmin(1) + 1))
                    frames.append(
                        base.assign(
                            model=model,
                            branch=branch,
                            step=step,
                            peak=k,
                            first_error=err,
                            initially_exact=before,
                            lost=before & (err > 0),
                            tied_max=(kl == kl.max(1, keepdims=True)).sum(1) > 1,
                            kl_share_first=kl[:, 0] / kl.sum(1),
                            kl_share_max=kl.max(1) / kl.sum(1),
                        )
                    )
    x = pd.concat(frames, ignore_index=True)
    assert (
        len(x) == 73728 and not x.duplicated(["model", "source", "seed", "item", "branch", "step"]).any()
    )
    # The frequency of slot 1 exactly recovers the independent always-first score.
    h = pd.read_csv(R / "effects.csv").query("test=='hit' & rule=='first_slot'")
    own = x[x.branch == "own"]
    for a in h.itertuples():
        sub = own[(own.model == a.model.replace(" ", "")) & (own.step == a.dose)]
        assert len(sub) == 2048 and abs((sub.peak == 1).mean() - a.estimate) < 1e-9
    x.to_csv(
        D / "peaks.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}, float_format="%.8g"
    )
    return x


def stratified(g):
    return [("all", g)] + [(s, g[g.source == s]) for s in SOURCES]


def stats(x):
    positions = []
    metrics = []
    movement = []
    predictions = []
    for (m, step), u in x.groupby(["model", "step"]):
        own = u[u.branch == "own"]
        rep = u[u.branch == "repeat"]
        for kind, frame in [
            ("B1", own),
            ("B2", rep),
            ("lost", own[own.lost]),
            ("mastered", own[own.initially_exact]),
            ("cross", u[u.branch.isin(SOURCES)]),
        ]:
            if not len(frame):
                continue
            for c, g in stratified(frame):
                if not len(g):
                    continue
                info = dict(model=m, step=step, cohort=kind, source=c, n=len(g))
                a = (
                    pd.crosstab(g.seed, g.peak)
                    .reindex(index=DRAWS, columns=SLOTS, fill_value=0)
                    .to_numpy()
                )
                den = a.sum(1)
                assert den.sum() == len(g)
                for i in range(16):
                    rate, lo, hi = interval(a[:, i], den)
                    positions.append(
                        dict(
                            **info,
                            position=i + 1,
                            count=a[:, i].sum(),
                            rate=rate,
                            lo=lo,
                            hi=hi,
                            above_uniform=int((a[:, i] > den / 16).sum()),
                        )
                    )
                for key, val in [
                    ("p1", a[:, 0]),
                    ("p1to4", a[:, :4].sum(1)),
                    ("p13to16", a[:, 12:].sum(1)),
                    ("p9to16", a[:, 8:].sum(1)),
                    ("mean_position", a @ np.arange(1, 17)),
                ]:
                    mid, lo, hi = interval(val, den)
                    metrics.append(dict(**info, metric=key, estimate=mid, lo=lo, hi=hi))
        for c, g in stratified(own):
            # Leave one seed out. Predict a single position from the other seven draws.
            g = g.copy()
            hist = (
                pd.crosstab(g.seed, g.peak).reindex(index=DRAWS, columns=SLOTS, fill_value=0).to_numpy()
            )
            choices = 1 + np.argmax(hist.sum(0) - hist, axis=1)
            for i, s in enumerate(DRAWS):
                z = g[g.seed == s]
                v = choices[i]
                predictions.append(
                    dict(
                        model=m,
                        step=step,
                        source=c,
                        seed=s,
                        position=v,
                        n=len(z),
                        hits=(z.peak == v).sum(),
                    )
                )
            for label, other in [("B2", rep)] + (
                [
                    ("8", x[(x.model == m) & (x.branch == "own") & (x.step == 8)]),
                    ("80", x[(x.model == m) & (x.branch == "own") & (x.step == 80)]),
                ]
                if step == 32
                else []
            ):
                pair = g.merge(
                    other[["source", "seed", "item", "peak"]],
                    on=["source", "seed", "item"],
                    suffixes=("", "_alt"),
                    validate="one_to_one",
                )
                assert len(pair) == len(g)
                for (seed, source), p in pair.groupby(["seed", "source"]):
                    ref = distribution(p.peak) @ distribution(p.peak_alt) / len(p) ** 2
                    delta = p.peak_alt - p.peak
                    if c == "all":
                        continue
                    movement.append(
                        dict(
                            model=m,
                            step=step,
                            source=c,
                            seed=seed,
                            alternative=label,
                            n=len(p),
                            same=(delta == 0).mean(),
                            position_reference=ref,
                            earlier=(delta < 0).mean(),
                            later=(delta > 0).mean(),
                            within_one=(delta.abs() <= 1).mean(),
                        )
                    )
    for fn, rows in [
        ("positions", positions),
        ("summary", metrics),
        ("movement", movement),
        ("held_out", predictions),
    ]:
        pd.DataFrame(rows).to_csv(D / (fn + ".csv"), index=False, float_format="%.10g")


def contrasts(x):
    y = x[x.branch == "own"].copy()
    rows = []

    def record(m, step, c, title, i, j):
        n, d, b, t = [
            w.groupby("seed")[v].agg(fn).reindex(DRAWS, fill_value=0).values
            for w in (i, j)
            for v, fn in [("event", "sum"), ("event", "size")]
        ]
        mid, lo, hi = interval(n, d, b, t)
        rows.append(
            dict(
                model=m,
                step=step,
                source=c,
                comparison=title,
                num=n.sum(),
                den=d.sum(),
                ref_num=b.sum(),
                ref_den=t.sum(),
                delta=mid,
                lo=lo,
                hi=hi,
                positive=int((n * t > b * d).sum()),
            )
        )

    for (m, step), u in y.groupby(["model", "step"]):
        for c, g in stratified(u):
            g = g.assign(event=g.peak.eq(1))
            record(
                m,
                step,
                c,
                "unique_minus_shared",
                g[g.first_token_count == 1],
                g[g.first_token_count > 1],
            )
            if m == "160M":
                b = y[(y.model == "160M+A") & (y.step == step)]
                if c != "all":
                    b = b[b.source == c]
                record(m, step, c, "extraA_minus_fixed_first", b.assign(event=b.peak == 1), g)
            if c == "dialog":
                for pos in (1, 5):
                    a = g.assign(event=g.peak == pos)
                    record(
                        m,
                        step,
                        c,
                        "speaker_minus_other_p" + str(pos),
                        a[a.speaker_tag == 1],
                        a[a.speaker_tag == 0],
                    )
    pd.DataFrame(rows).to_csv(D / "contrasts.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    x = build()
    stats(x)
    contrasts(x)
    v = x.query("model=='160M' & step==32 & branch=='own'")
    print("Records, tied maxima", len(x), x.tied_max.sum())
    print("Primary", distribution(v.peak), "lost only", distribution(v[v.lost].peak))
    print("first errors", distribution(v[v.lost].first_error))
    print("delta counts", np.bincount(v[v.lost].peak - v[v.lost].first_error + 15, minlength=31))
