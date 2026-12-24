"""Paired comparisons of interference depth, gain and residual damage."""

from build import *
import itertools, math, functools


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


idcols = ["seed", "source", "item"]
metrics = [
    "similarity",
    "lost",
    "at1",
    "free_loss",
    "depth",
    "damage_remaining",
    "deep",
    "one",
    "rescue",
    "post_prefix",
    "extra_prefix",
    "kl",
    "kl1",
    "later_kl",
    "share1",
    "forced_loss",
    "forced_gain",
    "forced_net",
    "param_base",
    "param_loss",
    "param_gain",
    "param_exact",
    "param_net",
    "random_loss",
    "random_exact",
    "dense_loss",
    "dense_exact",
    "key_minus_random",
    "b_acc",
    "b_shift",
    "target_support",
    "lexical_support",
    "conflict",
]
ratios = {
    "single_given_loss": ("one", "lost"),
    "depth_given_loss": ("depth", "lost"),
    "forced_fraction": ("forced_gain", "free_loss"),
    "param_fraction": ("param_gain", "param_base"),
}


def pair(x, method):
    if method == "cosine":
        identical = x.groupby(idcols).similarity.transform("min") == x.groupby(
            idcols
        ).similarity.transform("max")
        a = x[~identical].sort_values("similarity")
        l = a.drop_duplicates(idcols, keep="last")
        r = a.drop_duplicates(idcols)
    elif method.startswith("style"):
        l = x[x.donor == method.split("_")[1]]
        r = x[x.donor == "front"]
    elif method == "selected":
        l = x[(x.source == "samsum") & x.near]
        r = x[(x.source == "samsum") & x.donor.eq("pubmed")]
    elif method == "solo":
        l = x[x.near & x.param_loss.notna()]
        r = x[(~x.near) & x.param_loss.notna()]
    else:
        l = x[x.near]
        r = x[~x.near]
    j = r.merge(l, on=idcols, suffixes=("_far", "_near"), validate="many_to_one")
    return j


def analyze(items, styles):
    contrasts = []
    blocks = []
    curves = []

    def record(j, info):
        if not len(j):
            return
        valid = [
            k
            for k in metrics
            if k + "_far" in j and j[k + "_far"].notna().all() and j[k + "_near"].notna().all()
        ]
        g = j.groupby("seed")
        n = g.size().to_numpy()
        sums = g[[k + "_" + side for side in ["near", "far"] for k in valid]].sum()
        sums["n"] = n
        c, w = weights(len(n))
        for k, den in [(k, "n") for k in valid] + [
            (k, den) for k, (num, den) in ratios.items() if num in valid
        ]:
            num = ratios[k][0] if k in ratios else k
            matrix = sums[
                [num + "_near", num + "_far"]
                + (["n", "n"] if den == "n" else [den + "_near", den + "_far"])
            ].to_numpy(dtype=float)
            totals = matrix.sum(0)
            if min(totals[2:]) <= 0:
                continue
            left, right = totals[:2] / totals[2:]
            sm = c @ matrix
            with np.errstate(divide="ignore", invalid="ignore"):
                dd = sm[:, 1] / sm[:, 3] - sm[:, 0] / sm[:, 2]
                signs = matrix[:, 1] / matrix[:, 3] - matrix[:, 0] / matrix[:, 2]
            lo, hi = bounds(dd, w)
            contrasts.append(
                dict(
                    **info,
                    metric=k,
                    n=len(j.drop_duplicates(idcols)),
                    pairs=len(j),
                    seeds=len(n),
                    near=left,
                    far=right,
                    delta=right - left,
                    lo=lo,
                    hi=hi,
                    positive=(signs > 1e-9).sum(),
                    negative=(signs < -1e-9).sum()
                )
            )
            if info["source"] == "all" and info["cohort"] == "all":
                for seed, (a, b, u, v) in zip(sums.index, matrix):
                    blocks.append(
                        dict(**info, metric=k, seed=seed, near_sum=a, far_sum=b, near_den=u, far_den=v)
                    )
        if info["cohort"] == "all" and info["source"] == "all":
            for budget in range(17):
                curves.append(
                    dict(
                        **info,
                        budget=budget,
                        near=(j.depth_near <= budget).mean(),
                        far=(j.depth_far <= budget).mean()
                    )
                )

    for frame in [items, styles]:
        for (m, t), x in frame[frame.learned].groupby(["model", "step"]):
            x = x.copy()
            if "param_loss" in x:
                x["param_gain"] = x.param_base - x.param_loss
            methods = ["style_back", "style_natural"] if m == "style" else ["source", "cosine"]
            if m == "new160":
                methods += ["selected"]
            if m == "p160" and t == 32:
                methods += ["solo"]
            for met in methods:
                j = pair(x, met)
                same = j.lost_far & j.lost_near
                cohorts = {
                    "all": j,
                    "both_lost": j[same],
                    "same_first": j[same & (j.first_far == j.first_near)],
                    "equal_errors": j[same & (j.free_loss_far == j.free_loss_near)],
                }
                for co, q in cohorts.items():
                    if met in ["cosine", "style_natural"] and co not in ["all", "both_lost"]:
                        continue
                    for src, h in [("all", q)] + (list(q.groupby("source")) if co == "all" else []):
                        record(h, dict(model=m, step=t, contrast=met, source=src, cohort=co))
    for key, rows in [("contrasts", contrasts), ("blocks", blocks), ("curves", curves)]:
        pd.DataFrame(rows).to_csv(D / (key + ".csv"), index=False, float_format="%.10g")


def cells(items):
    cols = [
        "free_loss",
        "depth",
        "one",
        "lost",
        "at1",
        "similarity",
        "param_loss",
        "forced_loss",
        "forced_gain",
    ]
    x = items[items.learned]
    g = x.groupby(["model", "step", "source", "donor"])
    s = g[cols].mean()
    s["n"] = g.size()
    s["single_given_loss"] = s.one / s.lost
    s["forced_fraction"] = s.forced_gain / s.free_loss
    s["param_gain"] = s.free_loss - s.param_loss
    s.reset_index().to_csv(D / "cells.csv", index=False, float_format="%.10g")


def joint(items, styles):
    # Both components of the hypothesis must be present in the same paired cases.
    rows = []
    for frame in [items, styles]:
        for (m, t), x in frame[frame.learned].groupby(["model", "step"]):
            for met in (["style_back", "style_natural"] if m == "style" else ["source", "cosine"]):
                j = pair(x, met)
                for co, g in [("all", j), ("both_lost", j[j.lost_far & j.lost_near])]:
                    large = g.free_loss_far > g.free_loss_near
                    if not len(g):
                        continue
                    rows.append(
                        dict(
                            model=m,
                            step=t,
                            contrast=met,
                            cohort=co,
                            pairs=len(g),
                            far_more=large.mean(),
                            far_more_but_lower_depth=(large & (g.depth_far < g.depth_near)).mean(),
                            far_more_one_vs_multi=(large & g.one_far & g.deep_near).mean(),
                            far_more_and_lower_residual=(
                                (large & (g.forced_loss_far < g.forced_loss_near)).mean()
                                if "forced_loss_far" in g and g.forced_loss_far.notna().all()
                                else np.nan
                            ),
                        )
                    )
    pd.DataFrame(rows).to_csv(D / "joint.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    items = pd.read_csv(D / "items.csv.gz", low_memory=False)
    styles = pd.read_csv(D / "style_items.csv.gz")
    analyze(items, styles)
    cells(items)
    joint(items, styles)
