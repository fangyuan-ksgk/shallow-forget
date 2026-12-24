"""Can a pre-B property rank first-position errors above later errors within a run?"""

from analysis import D, R, original, external
import numpy as np, pandas as pd
import sys, io, zipfile

sys.path.insert(0, str(R / "report5"))
from analyze import interval


def construct():
    saved = pd.read_csv(D / "pre_b.csv")
    meta = []
    timing = {}
    for people, x, _, _ in [next(external()), original()]:
        m = people.model.iloc[0]
        k = people[
            ["model", "run", "source", "item", "strict", "failed", "shorter", "err", "before"]
        ].copy()
        k["seed"] = k.run.map(lambda s: int(s[1:3] if m == "class" else s[-3:]))
        k["first"] = k.err.eq(0)
        k["err"] = (k.err + 1) % 17
        k["before"] = (k.before + 1) % 17
        k = k.merge(saved, on=["model", "run", "item"], how="left", validate="one_to_one", sort=False)
        assert k.margin.notna().all()
        assert (k.margin[k.strict] > -1e-5).all()
        for field in ("a_count", "copies", "margin", "without_article", "other_article"):
            timing[field] = "A"
        timing["b_count"] = "A+B"
        k["margin_deficit"] = k.other_min - k.margin
        timing["margin_deficit"] = "A"
        for name, code in [
            ("nll", "old"),
            ("entropy", "entropy"),
            ("cloud", "3B"),
            ("crowd", "12"),
            ("b_surprise", "1"),
            ("prefix_cos", "2"),
            ("icl", "16"),
            ("entropy_jump", "11"),
            ("ppl_jump", "3A"),
        ]:
            v = x[code].astype(float)
            k[name] = v[:, 0]
            k[name + "_relative"] = v[:, 0] - v[:, 1:].max(1)
            timing[name] = timing[name + "_relative"] = (
                "A"
                if code in ["old", "entropy", "3B", "12"]
                else ("one_update" if code in ["11", "3A"] else "A+B")
            )
        k["cue_gain"] = k.without_article - k.nll
        timing["cue_gain"] = "A"
        if m == "160M":
            with zipfile.ZipFile(R / "report4/data/measurements.zip") as arc:
                parts = []
                for source, seed in k[["source", "seed"]].drop_duplicates().values:
                    b = np.load(io.BytesIO(arc.read(f"p160_{source}_{seed}_own.npz")))
                    parts.append(
                        pd.DataFrame({n: b[n][:, 0] for n in ["kl1", "nll1", "icl_nll", "permuted_nll"]})
                    )
                more = pd.concat(parts, ignore_index=True)
                k["step_kl"] = more.kl1
                k["step_nll"] = more.nll1
                k["step_delta_nll"] = more.nll1 - k.nll
                k["icl_nll"] = more.icl_nll
                k["icl_change"] = more.icl_nll - k.nll
                k["shuffled_nll"] = more.permuted_nll
                with np.load(D / "matches.npz") as match:
                    for name in ["soft_match", "collision", "readout_kl", "readout_nll"]:
                        k[name] = np.concatenate(
                            [
                                match[f"{src}_{seed}_own_{name}"][:, 0]
                                for src, seed in k[["source", "seed"]].drop_duplicates().values
                            ]
                        )
                        timing[name] = "A+B"
                for name in ["step_kl", "step_nll", "step_delta_nll"]:
                    timing[name] = "one_update"
                for name in ["icl_nll", "icl_change", "shuffled_nll"]:
                    timing[name] = "A+B"
        else:
            z = (
                pd.read_csv(R / "report3/data/tokens.csv.gz")
                .sort_values(["run", "item", "position"])
                .query("position==1")
                .reset_index(drop=True)
            )
            assert np.all(k.run == z.run)
            k["step_kl"] = z.stepKL
            k["step_delta_nll"] = z.stepLoss
            k["step_nll"] = k.nll + k.step_delta_nll
        meta.append(k)
    df = pd.concat(meta, ignore_index=True)
    df.to_csv(
        D / "predictors.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
        float_format="%.12g",
    )
    return df, timing


def pairs(g, cols):
    records = []
    for name, x in g.groupby("run"):
        p = x["first"].to_numpy()
        n1 = p.sum()
        n0 = len(p) - n1
        if n0 * n1 == 0:
            continue
        v = x[cols].values
        diff = v[p, None, :] - v[None, ~p, :]
        win = (diff > 0).sum((0, 1)) + 0.5 * (diff == 0).sum((0, 1))
        records.append(
            dict(
                seed=x.seed.iloc[0],
                source=x.source.iloc[0],
                run=name,
                pairs=n0 * n1,
                **dict(zip(cols, win)),
            )
        )
    return pd.DataFrame(records)


def auc(w, n):
    return w.sum(axis=0) / n.sum()


def compare(df, tag, timing):
    main = df[(df.model == "160M") & df[tag]]
    cols = list(timing)
    groups = pairs(main, cols)
    other = df[(df.model == "class") & df[tag]]
    news = pairs(other, cols)
    w = groups[cols].to_numpy()
    n = groups.pairs.to_numpy()
    scores = auc(w, n)
    direction = np.where(scores >= 0.5, 1, -1)
    pre = np.array([timing[c] != "one_update" for c in cols])
    fold = []
    test = np.zeros_like(w)
    for seed in range(101, 109):
        exclude = groups.seed.values == seed
        train = auc(w[~exclude], n[~exclude])
        high = train >= 0.5
        test[exclude] = np.where(high, w[exclude], n[exclude, None] - w[exclude])
        chosen = np.argmax(np.where(pre, abs(train - 0.5), -np.inf))
        fold.append(
            dict(
                cohort=tag,
                seed=seed,
                selected=cols[chosen],
                wins=test[exclude, chosen].sum(),
                pairs=n[exclude].sum(),
            )
        )
    frozen = pd.DataFrame(np.where(direction > 0, w, n[:, None] - w), columns=cols)
    y = frozen.groupby(groups.seed).sum().reindex(range(101, 109), fill_value=0)
    den = groups.groupby("seed").pairs.sum().reindex(range(101, 109), fill_value=0)
    out = []
    for j, c in enumerate(cols):
        a, lo, hi = interval(y[c].values, den.values)
        val = np.nan
        if other[c].notna().all():
            val = news[c].sum() / news.pairs.sum()
            if direction[j] < 0:
                val = 1 - val
        srcs = {s: frozen.loc[g.index, c].sum() / g.pairs.sum() for s, g in groups.groupby("source")}
        out.append(
            dict(
                cohort=tag,
                feature=c,
                timing=timing[c],
                n=len(main),
                positives=int(main["first"].sum()),
                runs=len(groups),
                pairs=n.sum(),
                direction=int(direction[j]),
                auc=a,
                lo=lo,
                hi=hi,
                cv_auc=test[:, j].sum() / n.sum(),
                news_auc=val,
                **srcs,
            )
        )
    return out, fold


def run():
    df, times = construct()
    stats = []
    cv = []
    for tag in ["strict", "shorter", "failed"]:
        x, f = compare(df, tag, times)
        stats += x
        cv += f
    result = pd.DataFrame(stats).sort_values(["cohort", "cv_auc"], ascending=[True, False])
    result.to_csv(D / "screen.csv", index=False, float_format="%.10g")
    pd.DataFrame(cv).to_csv(D / "folds.csv", index=False)
    print(
        result.query("cohort=='strict'")[
            ["feature", "timing", "direction", "cv_auc", "news_auc", "cnn", "xsum", "arxiv", "dialog"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
