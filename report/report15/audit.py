"""Exact combinatorial checks, short-horizon controls and matched contrasts."""

from geometry import *


def bits(x, L=16):
    return (x[:, None] & (1 << np.arange(L))) == 0


def proof():
    ok = bits(np.arange(1, 2**16))
    lead = length(ok)
    g = intervals(ok)
    assert (g.sum(1) == 16 - lead).all()
    # All 16 cyclic origins. The total prefix gain must be 16.
    total = np.zeros(len(ok), int)
    for j in range(16):
        h = np.roll(ok, j, axis=1)
        before = length(h)
        h[:, 0] = True
        total += length(h) - before
    assert (total == 16).all()
    print("All 65,535 nonempty 16-bit masks passed, including 1,048,560 rotations.")


def paired(a, b, key):
    x = a.groupby("seed")[key].agg(["sum", "size"])
    y = b.groupby("seed")[key].agg(["sum", "size"])
    start = {"grid": 201, "follow": 209}.get(a.study.iloc[0], 101)
    seeds = range(start, start + 8)
    x = x.reindex(seeds, fill_value=0)
    y = y.reindex(seeds, fill_value=0)
    c, w = weights(len(x))

    def agg(x):
        return (c @ x["sum"].values) / (c @ x["size"].values)

    with np.errstate(invalid="ignore"):
        return a[key].mean() - b[key].mean(), *bounds(agg(x) - agg(y), w)


def main():
    proof()
    v = pd.concat(
        [
            pd.read_csv(D / (prefix + "_items.csv.gz"), dtype={"step": str})
            for prefix in ["geometry", "validation"]
        ],
        ignore_index=True,
    )
    assert np.allclose(v.entry_component + v.spacing_component + v.after_component + 1, v.gain)
    assert (v.err_mask > 0).all()
    v["fixed_exact"] = (v.depth == 1) & (v.first == 1)
    v["adaptive_exact"] = v.depth == 1
    v["spacing_error"] = v.contiguous - v.random_gap
    v["abs_error"] = v.spacing_error.abs()
    v["residual"] = v.gain - v.random_gap
    v["raw_downstream"] = v.oracle_gain - 1
    v["simple"] = 16 * v.opening
    rows = []
    curve = []
    cal = []
    comparisons = []
    for (study, arm, t), g in v.groupby(["study", "arm", "step"]):
        common = dict(study=study, arm=arm, step=t)
        for source, a in [("all", g), *g.groupby("source")]:
            b = dict(**common, source=source, n=len(a))
            for k in [
                "opening",
                "depth",
                "random_gap",
                "gain",
                "downstream",
                "random_first_gap",
                "first_gap",
                "oracle_gain",
                "spacing_error",
                "residual",
                "contiguous",
                "fixed_exact",
                "adaptive_exact",
                "abs_error",
            ]:
                b[k] = a[k].mean()
            b["simple"] = a.simple.mean() / a.depth.mean()
            rows.append(b)
        for L in (4, 8, 12, 16):
            ok = bits(g.err_mask.values, L)
            ok = ok[~ok.all(1)]
            d = (~ok).sum(1)
            f = length(ok)
            span = L - f
            gaps = intervals(ok)
            pred = L * (f == 0) / d
            for r in range(1, L + 1):
                added = (gaps * ((~ok).cumsum(1) <= r)).sum(1)
                assert np.all(added <= span)
                curve.append(
                    dict(
                        **common,
                        L=L,
                        budget=r,
                        n=len(d),
                        fixed_pred=pred.mean(),
                        fixed_obs=gaps[:, 0].mean(),
                        adaptive_pred=(span * np.minimum(1, r / d)).mean(),
                        adaptive_obs=added.mean(),
                        exact=(d <= r).mean(),
                    )
                )
        for depth, a in g[g.opening == 1].groupby("depth"):
            b = dict(
                **common,
                depth=depth,
                n=len(a),
                theory=16 / depth,
                observed=a.contiguous.mean(),
                net=a.gain.mean(),
                mae=a.abs_error.mean(),
            )
            b["lo"], b["hi"] = interval(a, "contiguous")
            cal.append(b)
    for (study, t), u in v.groupby(["study", "step"]):
        ra, rb = ("front", "back") if study == "format" else ("cross", "same")
        if ra not in u.arm.values:
            continue
        a = u[u.arm == ra]
        b = u[u.arm == rb]
        for matching in ["all", "common", "common_depth"]:
            keys = ["seed", "source", "item"]
            if matching == "common_depth":
                keys.append("depth")
            if matching != "all":
                x = a.merge(b[keys], on=keys, validate="many_to_one")
                y = a[keys].merge(b, on=keys, validate="many_to_one")
                # merge preserves repeated old examples across B branches
                if not len(x):
                    continue
            else:
                x, y = a, b
            for k in [
                "depth",
                "opening",
                "gain",
                "downstream",
                "random_gap",
                "contiguous",
                "entry_component",
                "spacing_component",
                "after_component",
                "raw_downstream",
                "fixed_exact",
                "adaptive_exact",
            ]:
                est, lo, hi = paired(x, y, k)
                comparisons.append(
                    dict(
                        study=study,
                        step=t,
                        sample=matching,
                        metric=k,
                        arm1=ra,
                        arm0=rb,
                        n1=len(x),
                        n0=len(y),
                        mean1=x[k].mean(),
                        mean0=y[k].mean(),
                        difference=est,
                        lo=lo,
                        hi=hi,
                    )
                )
    for records, name in [
        (rows, "cells"),
        (curve, "budget"),
        (cal, "calibration"),
        (comparisons, "contrasts"),
    ]:
        pd.DataFrame(records).to_csv(D / (name + ".csv"), index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
