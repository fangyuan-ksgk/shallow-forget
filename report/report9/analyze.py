"""Read paired checkpoint measurements, with one row per A/arm/step and seed-block inference."""

import hashlib, io, itertools, os, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
from math import factorial, prod
from functools import lru_cache

sources = ["cnn", "xsum", "dialog", "arxiv"]
seeds = range(101, 109)
steps = [1, 8, 32]
arms = {
    "m160": "replay conflict alias fresh rotated keep4 change32 mix0 mix1".split(),
    "p160": "replay conflict alias foreign".split(),
}
names = {"m160": "extended", "p160": "fixed"}
work = Path(os.getenv("TEST_OUT", ROOT.parents[2] / "night/association"))
notes = ROOT / "measurements.zip"


def package():
    files = [
        work / f"{p}_{s}_{r}_{arm}.npz" for p in arms for s in sources for r in seeds for arm in arms[p]
    ]
    assert len(files) == 416 and all(x.is_file() for x in files)
    with zipfile.ZipFile(notes, "w", zipfile.ZIP_STORED) as f:
        for x in files:
            obj = zipfile.ZipInfo(x.name)
            f.writestr(obj, x.read_bytes())


def load(f, stem):
    with np.load(io.BytesIO(f.read(stem + ".npz")), allow_pickle=False) as z:
        return dict(z)


def first_bad(ok):
    return np.where(ok.all(1), 0, (~ok).argmax(1) + 1)


def summarize(z, info, t):
    ok = z["ok" + str(t)]
    old = z["before"].astype(float)
    kl = z["kl" + str(t)].astype(float)
    loss = z[("loss" if "loss" + str(t) in z else "nll") + str(t)].astype(float)
    assert kl.shape == loss.shape == old.shape == ok.shape == (64, 16)
    assert (
        np.isfinite(kl).all() and (kl >= 0).all() and (kl.sum(1) > 0).all() and np.isfinite(loss).all()
    )
    first = first_bad(ok)
    peak = 1 + kl.argmax(1)
    p = np.exp(-old[:, 0])
    now = np.exp(-loss[:, 0])
    v = dict(
        **info,
        item=np.arange(64),
        step=t,
        learned=z["pre"].all(1),
        first=first,
        peak=peak,
        p_before=p,
        p_after=now,
        drop=p - now,
        nll1_change=loss[:, 0] - old[:, 0],
        bad1=~ok[:, 0],
        exact=ok.all(1),
        fail=~ok.all(1),
        peak1=peak == 1,
        kl1=kl[:, 0],
        rest=kl[:, 1:].sum(1),
        total=kl.sum(1),
        share1=kl[:, 0] / kl.sum(1),
        kl5=kl[:, 4],
        share5=kl[:, 4] / kl.sum(1),
        peak5=peak == 5,
        bad5=first == 5,
        target_acc=ok.mean(1),
        target_rest=ok[:, 1:].mean(1),
        loss_change=(loss - old).sum(1),
    )
    if "diff" in z:
        diff = z["diff"]
        d = first_bad(~diff)
        i = np.arange(64)
        j = np.maximum(0, d - 1)
        v.update(
            diverge=d,
            prompt_diff=z["qdiff"],
            peak_at_div=(peak == d),
            error_at_div=(first == d) & (d > 0),
            kl_div=np.where(d, kl[i, j], np.nan),
            adopt_div=np.where(d, z["adopt" + str(t)][i, j], np.nan),
        )
        if t == 32:
            u = z["cue_before"].astype(float)
            w = z["cue_after"].astype(float)
            dq, dw = np.exp(w) - np.exp(u)
            v.update(
                b_learned=z["b_ok"].all(1),
                b_acc=z["b_ok"].mean(1),
                b_right1=z["b_ok"][:, 0],
                q_gain=dq,
                w_gain=dw,
                q_over_w=dq - dw,
                q_hit=z["cue_hit"][0],
                w_hit=z["cue_hit"][1],
                cue_loss=(p - np.exp(u[0])) - (now - np.exp(w[0])),
                cue_unused_loss=(p - np.exp(u[1])) - (now - np.exp(w[1])),
            )
    return pd.DataFrame(v)


def assemble(path=None, preview=False):
    rows = []
    audit = []
    archive = ROOT.parent / "report4/data/measurements.zip"
    assert (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        == "3715dbe7cb3235485b157afdaf0a1d9434b2fa485719bd1286883243314d107c"
    )
    old = zipfile.ZipFile(archive)
    f = zipfile.ZipFile(path) if path else None
    for p in arms:
        for s, r in itertools.product(sources, seeds):
            stem = f"{p}_{s}_{r}"
            if preview and not all((work / f"{stem}_{k}.npz").exists() for k in arms[p]):
                continue
            init = load(old, stem + "_initial")
            base = {"before": init["old"], "pre": init["ok"]}
            donor = load(old, stem + "_own")
            alt = sources[(sources.index(s) + 1) % 4]
            info = dict(model=names[p], source=s, seed=r)
            for k in arms[p]:
                name = stem + "_" + k
                if f:
                    z = load(f, name)
                else:
                    with np.load(work / (name + ".npz")) as tmp:
                        z = dict(tmp)
                np.testing.assert_allclose(z["before"], base["before"], rtol=0, atol=1e-4)
                assert np.array_equal(z["pre"], base["pre"])
                if k in ["replay", "alias", "change32", "foreign"]:
                    assert not z["diff"].any()
                if k in ["conflict", "fresh", "rotated"]:
                    assert z["diff"].any(1).all()
                if k == "keep4":
                    assert not z["diff"][:, :4].any()
                if k in ["replay", "conflict", "keep4"]:
                    assert not z["qdiff"].any()
                else:
                    assert (z["qdiff"] > 0).all()
                if k.startswith("mix"):
                    assert z["mask"].sum() == 32
                    exposed = z["mask"] if k == "mix0" else ~z["mask"]
                    assert np.array_equal(~z["diff"].any(1), exposed)
                discrepancy = abs(z["kl32"][:, 0] - z["check"]).max()
                assert discrepancy < 1e-4
                audit.append(
                    dict(
                        **info,
                        arm=k,
                        max_kl_diff=discrepancy,
                        fresh_max=(
                            max([float(z.get("old_kl_diff" + str(t), 0)) for t in steps])
                            if k == "fresh"
                            else np.nan
                        ),
                        fresh_changed=(
                            sum([int(z.get("old_ok_diff" + str(t), 0)) for t in steps])
                            if k == "fresh"
                            else np.nan
                        ),
                    )
                )
                for t in steps:
                    data = summarize(z, dict(**info, arm=k), t)
                    if k.startswith("mix"):
                        data["arm"] = np.where(exposed, "exposed", "heldout")
                    rows.append(data)
            if p == "p160":
                for k, g in [("fresh", donor), ("crossfresh", load(old, stem + "_" + alt))]:
                    for t in steps:
                        assert (
                            np.array_equal(first_bad(g[f"ok{t}"]), first_bad(g[f"pred{t}"]))
                            if t != 1
                            else True
                        )
                        rows.append(summarize({**base, **g}, dict(**info, arm=k), t))
    old.close()
    if f:
        f.close()
    full = pd.concat(rows, ignore_index=True)
    assert not full.duplicated(["model", "source", "seed", "item", "arm", "step"]).any()
    if not preview:
        assert len(full) == 32 * 64 * 15 * 3 and len(audit) == 416
    return full, pd.DataFrame(audit)


@lru_cache
def bootstrap(n):
    C = np.array(
        [np.bincount(g, minlength=n) for g in itertools.combinations_with_replacement(range(n), n)],
        float,
    )
    prob = np.array([factorial(n) / prod(factorial(int(x)) for x in row) / n**n for row in C])
    assert np.isclose(prob.sum(), 1)
    return C, prob


def interval(v, den):
    C, prob = bootstrap(len(den))
    total = C @ den
    ok = total > 0
    vals = (C[ok] @ v) / total[ok]
    ix = vals.argsort()
    p = prob[ok][ix].cumsum()
    lo, hi = vals[ix][np.searchsorted(p, [0.025 * p[-1], 0.975 * p[-1]])]
    return lo, hi


core = [
    "bad1",
    "drop",
    "p_after",
    "nll1_change",
    "kl1",
    "rest",
    "total",
    "share1",
    "peak1",
    "exact",
    "target_acc",
    "target_rest",
    "kl5",
    "peak5",
    "bad5",
    "fail",
]
cue = [
    "b_learned",
    "b_acc",
    "b_right1",
    "q_gain",
    "w_gain",
    "q_over_w",
    "q_hit",
    "w_hit",
    "cue_loss",
    "cue_unused_loss",
]
pairs = {
    "extended": [
        ("conflict", "replay"),
        ("alias", "replay"),
        ("fresh", "replay"),
        ("conflict", "fresh"),
        ("alias", "fresh"),
        ("alias", "rotated"),
        ("rotated", "fresh"),
        ("change32", "replay"),
        ("alias", "change32"),
        ("keep4", "conflict"),
        ("exposed", "heldout"),
        ("conflict", "alias"),
    ],
    "fixed": [
        ("conflict", "replay"),
        ("alias", "replay"),
        ("alias", "fresh"),
        ("conflict", "fresh"),
        ("foreign", "alias"),
        ("foreign", "crossfresh"),
        ("crossfresh", "fresh"),
    ],
}


def report(df):
    keys = ["model", "step", "source", "seed", "item"]
    # Paired masks are based only on A or on the assigned response scripts.
    a = df.query("model=='extended' and arm=='conflict' and step==32")[
        ["source", "seed", "item", "diverge"]
    ].rename(columns={"diverge": "change_at"})
    b = df.query("model=='extended' and arm=='keep4' and step==32")[
        ["source", "seed", "item", "diverge"]
    ].rename(columns={"diverge": "keep_at"})
    df = df.merge(a, on=["source", "seed", "item"], validate="many_to_one").merge(
        b, on=["source", "seed", "item"], validate="many_to_one"
    )
    summary = []
    contrasts = []
    blocks = []
    for (m, t), data in df.groupby(["model", "step"]):
        for subset, mask in [
            ("all", np.ones(len(data), bool)),
            ("learned", data.learned),
            ("different_first", data.learned & (data.change_at == 1)),
            ("same_first", data.learned & (data.change_at > 1)),
            ("shift", data.learned & (data.change_at == 1) & (data.keep_at == 5)),
        ]:
            if subset in ["different_first", "same_first", "shift"] and (m != "extended" or t != 32):
                continue
            selected = data[mask]
            for s in ["all"] + (sources if t == 32 and subset in ["learned", "all"] else []):
                sample = selected if s == "all" else selected[selected.source == s]
                columns = core + (["p_before"] + cue if t == 32 else [])
                info = dict(model=m, step=t, subset=subset, source=s)
                tab = {
                    k: g.sort_values(["seed", "source", "item"]).reset_index(drop=True)
                    for k, g in sample.groupby("arm")
                }
                den = sample.groupby(["seed", "arm"]).size().unstack().reindex(seeds, fill_value=0)
                assert (den.nunique(axis=1) == 1).all()
                den = den.iloc[:, 0].to_numpy()
                for k, g in tab.items():
                    stats = g[columns].mean()
                    summary.append(dict(**info, arm=k, n=len(g), **stats.to_dict()))
                    for seed, u in g.groupby("seed"):
                        blocks.append(
                            dict(**info, arm=k, seed=seed, n=len(u), **u[columns].mean().to_dict())
                        )
                for a1, a0 in pairs[m] + [("interaction", "none")]:
                    if a1 == "interaction":
                        left, right = tab["conflict"], tab["replay"]
                        change = (
                            left[columns].astype(float)
                            - right[columns].astype(float)
                            - (tab["fresh"][columns].astype(float) - tab["alias"][columns].astype(float))
                        )
                    else:
                        left, right = tab[a1], tab[a0]
                        change = left[columns].astype(float) - right[columns].astype(float)
                    assert left[keys].equals(right[keys])
                    changes = change.groupby(left.seed).sum().reindex(seeds, fill_value=0)
                    for metric in columns:
                        if change[metric].isna().any() or metric == "p_before":
                            continue
                        z = changes[metric].values
                        lo, hi = interval(z, den)
                        contrasts.append(
                            dict(
                                **info,
                                left=a1,
                                right=a0,
                                metric=metric,
                                n=len(left),
                                mean=z.sum() / den.sum(),
                                lo=lo,
                                hi=hi,
                                positive=(z > 1e-9).sum(),
                                negative=(z < -1e-9).sum(),
                            )
                        )
    for fn, x in [("summary", summary), ("paired", contrasts), ("blocks", blocks)]:
        pd.DataFrame(x).to_csv(ROOT / (fn + ".csv"), index=False, float_format="%.11g")
    diverge = df.query("model=='extended' & learned & arm in ['conflict','keep4'] & diverge>0").copy()
    out = []
    for (t, k), g in diverge.groupby(["step", "arm"]):
        for j, h in [("all", g), ("later", g[g.diverge > 1])] + [
            (str(i), g[g.diverge == i]) for i in range(1, 17)
        ]:
            if len(h):
                out.append(
                    dict(
                        step=t,
                        arm=k,
                        divergence=j,
                        n=len(h),
                        **h[
                            [
                                "peak1",
                                "bad1",
                                "kl1",
                                "peak_at_div",
                                "error_at_div",
                                "adopt_div",
                                "kl_div",
                            ]
                        ]
                        .mean()
                        .to_dict(),
                    )
                )
    pd.DataFrame(out).to_csv(ROOT / "divergence.csv", index=False, float_format="%.11g")


if __name__ == "__main__":
    if "--pack" in sys.argv:
        package()
    x, audit = assemble(notes)
    x.to_csv(
        ROOT / "items.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
        float_format="%.9g",
    )
    audit.to_csv(ROOT / "audit.csv", index=False)
    report(x)
