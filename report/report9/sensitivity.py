"""Bridge from Report 5, separate absolute changes and relative concentration, and locate the first divergent label."""

from analyze import ROOT, sources, seeds, interval, bootstrap, steps, zipfile, load, np, pd, itertools


def source_bridge():
    rows = []
    with zipfile.ZipFile(ROOT.parent / "report4/data/measurements.zip") as f:
        for src, seed in itertools.product(sources, seeds):
            tag = f"p160_{src}_{seed}"
            a = load(f, tag + "_initial")
            for donor in sources:
                b = load(f, tag + "_" + ("own" if donor == src else donor))
                y = b["kl32"].astype(float)
                ok = b["ok32"]
                assert np.array_equal(ok.all(1), b["pred32"].all(1))
                for subset, ix in [("learned", a["ok"].all(1)), ("all", np.ones(64, bool))]:
                    if not ix.any():
                        continue
                    rows.append(
                        dict(
                            source=src,
                            seed=seed,
                            donor=donor,
                            subset=subset,
                            n=ix.sum(),
                            same=src == donor,
                            peak1=(y[ix].argmax(1) == 0).mean(),
                            kl1=y[ix, 0].mean(),
                            rest=y[ix, 1:].sum(1).mean(),
                            share1=(y[ix, 0] / y[ix].sum(1)).mean(),
                            bad1=(~ok[ix, 0]).mean(),
                            exact=ok[ix].all(1).mean(),
                            drop=(np.exp(-a["old"][ix, 0]) - np.exp(-b["nll32"][ix, 0])).mean(),
                        )
                    )
    blocks = pd.DataFrame(rows)
    blocks.to_csv(ROOT / "source_blocks.csv", index=False, float_format="%.10g")
    effect = []
    for subset, h in blocks.groupby("subset"):
        for metric in ["peak1", "kl1", "rest", "share1", "bad1", "exact", "drop"]:
            z = h.assign(mass=h[metric] * h.n).groupby(["seed", "same"])[["mass", "n"]].sum()
            p = z.xs(True, level=1)
            q = z.xs(False, level=1)
            assert (q.n == 3 * p.n).all()
            own = p.mass.sum() / p.n.sum()
            cross = q.mass.sum() / q.n.sum()
            lo, hi = interval((q.mass / 3 - p.mass).values, p.n.values)
            effect.append(
                dict(
                    subset=subset,
                    n=int(p.n.sum()),
                    metric=metric,
                    own=own,
                    cross=cross,
                    gap=cross - own,
                    lo=lo,
                    hi=hi,
                )
            )
    out = pd.DataFrame(effect)
    assert np.isclose(out.iloc[0].own, 172 / 2048) and np.isclose(out.iloc[0].cross, 2058 / 6144)
    out.to_csv(ROOT / "source_bridge.csv", index=False, float_format="%.11g")


def tail(df):
    rows = []
    C, P = bootstrap(8)

    def bounds(values):
        ix = values.argsort()
        s = P[ix].cumsum()
        return values[ix[np.searchsorted(s, [0.025, 0.975])]]

    for (model, t), g in df.groupby(["model", "step"]):
        for subset in ["all", "learned"]:
            w = g[g.learned] if subset == "learned" else g
            m = w.groupby(["arm", "seed"])[["kl1", "rest", "bad1", "target_rest"]].sum()
            n = w[w.arm == "alias"].groupby("seed").size().values
            pairs = [("alias", "fresh"), ("conflict", "fresh")]
            if model == "extended":
                pairs += [
                    ("alias", "rotated"),
                    ("exposed", "heldout"),
                    ("change32", "alias"),
                    ("keep4", "conflict"),
                ]
            else:
                pairs += [("foreign", "crossfresh"), ("foreign", "alias")]
            for l, r in pairs:
                a = m.loc[l]
                b = m.loc[r]
                aa = C @ a.to_numpy()
                bb = C @ b.to_numpy()
                for name, k in [("front", 0), ("tail", 1)]:
                    mid = a.iloc[:, k].sum() / b.iloc[:, k].sum()
                    ratio = aa[:, k] / bb[:, k]
                    lo, hi = bounds(ratio)
                    rows.append(
                        dict(
                            model=model,
                            step=t,
                            subset=subset,
                            left=l,
                            right=r,
                            n=n.sum(),
                            metric=name + "_KL_ratio",
                            estimate=mid,
                            lo=lo,
                            hi=hi,
                        )
                    )
                gap = (a.kl1.sum() / b.kl1.sum()) - (a.rest.sum() / b.rest.sum())
                lo, hi = bounds(aa[:, 0] / bb[:, 0] - aa[:, 1] / bb[:, 1])
                rows.append(
                    dict(
                        model=model,
                        step=t,
                        subset=subset,
                        left=l,
                        right=r,
                        n=n.sum(),
                        metric="front_minus_tail_ratio",
                        estimate=gap,
                        lo=lo,
                        hi=hi,
                    )
                )
                for key, values in [
                    ("first_saving", b.bad1 - a.bad1),
                    ("other_saving", a.target_rest - b.target_rest),
                    ("other_minus_first_saving", a.target_rest - b.target_rest - (b.bad1 - a.bad1)),
                ]:
                    lo, hi = interval(values.to_numpy(), n)
                    rows.append(
                        dict(
                            model=model,
                            step=t,
                            subset=subset,
                            left=l,
                            right=r,
                            n=n.sum(),
                            metric=key,
                            estimate=values.sum() / n.sum(),
                            lo=lo,
                            hi=hi,
                        )
                    )
    pd.DataFrame(rows).to_csv(ROOT / "relative.csv", index=False, float_format="%.11g")


def profiles(df):
    # Every A is evaluated under the correct prefix, including after its first mistake.
    out = []
    with zipfile.ZipFile(ROOT / "measurements.zip") as f:
        for s, seed in itertools.product(sources, seeds):
            stem = f"m160_{s}_{seed}_"
            gate = load(f, stem + "conflict")["diff"][:, 0] & load(f, stem + "keep4")["diff"][:, 4]
            for name in ["replay", "conflict", "alias", "fresh", "rotated", "change32", "keep4"]:
                z = load(f, stem + name)
                ok = z["ok32"]
                kl = z["kl32"].astype(float)
                first = np.where(ok.all(1), -1, (~ok).argmax(1))
                pre = z["pre"].all(1)
                for label, sel in [("learned", pre), ("shift", pre & gate)]:
                    if not sel.any():
                        continue
                    for j in range(16):
                        out.append(
                            dict(
                                source=s,
                                seed=seed,
                                arm=name,
                                subset=label,
                                position=j + 1,
                                n=sel.sum(),
                                kl=kl[sel, j].sum(),
                                share=(kl[sel, j] / kl[sel].sum(1)).sum(),
                                peaks=(kl[sel].argmax(1) == j).sum(),
                                first=(first[sel] == j).sum(),
                                wrong=(~ok[sel, j]).sum(),
                                change_p=(
                                    np.exp(-z["before"][sel, j]) - np.exp(-z["loss32"][sel, j])
                                ).sum(),
                            )
                        )
    g = (
        pd.DataFrame(out)
        .groupby(["subset", "arm", "position"])[
            ["n", "kl", "share", "peaks", "first", "wrong", "change_p"]
        ]
        .sum()
    )
    for k in ["kl", "share", "peaks", "first", "wrong", "change_p"]:
        g[k] = g[k] / g.n
    g.reset_index().to_csv(ROOT / "positions.csv", index=False, float_format="%.11g")


def cue(df):
    rec = []
    for (model, t), g in df[df.learned & df.step.eq(32)].groupby(["model", "step"]):
        for label in (
            "alias",
            "exposed",
            "foreign",
            "replay",
            "conflict",
            "fresh",
            "rotated",
            "change32",
            "heldout",
        ):
            a = g[g.arm == label].dropna(subset=["q_gain"])
            if not len(a):
                continue
            for col in [
                "drop",
                "q_gain",
                "w_gain",
                "q_over_w",
                "cue_loss",
                "cue_unused_loss",
                "q_hit",
                "w_hit",
                "bad1",
                "exact",
                "kl1",
                "share1",
                "peak1",
            ]:
                stat = a.groupby("seed")[col].agg(["sum", "size"])
                lo, hi = interval(stat["sum"].to_numpy(), stat["size"].to_numpy())
                rec.append(
                    dict(
                        model=model,
                        arm=label,
                        n=len(a),
                        metric=col,
                        estimate=a[col].mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(rec).to_csv(ROOT / "cue.csv", index=False, float_format="%.11g")


def source_contrast(df):
    # Same four source edges on both sides. Positive means the cross-source penalty
    # is larger for ordinary new pairs than when both branches train the same Y.
    rows = []
    fixed = df[df.model.eq("fixed")]
    for t, step_data in fixed.groupby("step"):
        for subset, w in [("learned", step_data[step_data.learned]), ("all", step_data)]:
            for src, g in [("all", w)] + list(w.groupby("source")):
                old = g.set_index(["source", "seed", "item", "arm"]).unstack("arm")
                for metric in ("kl1", "rest", "share1", "peak1", "drop", "bad1", "exact"):
                    score = old[metric].astype(float)
                    native = score.crossfresh - score.fresh
                    held = score.foreign - score.alias
                    diff = native - held
                    block = diff.groupby(level="seed").agg(["sum", "size"]).reindex(seeds, fill_value=0)
                    lo, hi = interval(block["sum"].values, block["size"].values)
                    rows.append(
                        dict(
                            step=t,
                            subset=subset,
                            source=src,
                            metric=metric,
                            n=len(diff),
                            natural_gap=native.mean(),
                            fixed_Y_gap=held.mean(),
                            difference=diff.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
    pd.DataFrame(rows).to_csv(ROOT / "source_contrast.csv", index=False, float_format="%.11g")


if __name__ == "__main__":
    source_bridge()
    data = pd.read_csv(ROOT / "items.csv.gz", low_memory=False)
    tail(data)
    profiles(data)
    cue(data)
    source_contrast(data)
