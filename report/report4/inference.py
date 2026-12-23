"""Paired estimates and exact enumeration of the eight-block bootstrap."""

from summarize import *
from math import factorial
from rank import order

labels = {160: "160M", 70: "70M", 1160: "160M + A"}
names = {
    "1": "B surprise",
    "2": "Prefix similarity",
    "3A": "Perplexity rise · one B step",
    "3B": "Prompt sensitivity · A only",
    "11": "Entropy rise · one B step",
    "12": "Representation crowding · A only",
    "16": "In-context KL",
    "20": "Independent repair gain",
}
counts = np.array(
    [np.bincount(i, minlength=8) for i in itertools.combinations_with_replacement(range(8), 8)], float
)
mass = np.array([factorial(8) / np.prod([factorial(int(k)) for k in row]) / 8**8 for row in counts])
assert np.isclose(mass.sum(), 1)


def ci(a, w=None):
    a = np.asarray(a, float)
    w = np.ones(8) if w is None else np.asarray(w, float)
    assert len(a) == len(w) == 8 and (w >= 0).all() and np.isfinite(a[w != 0]).all()
    ok = w > 0
    if not ok.any():
        return dict(estimate=np.nan, lo=np.nan, hi=np.nan, positive=0, negative=0, draws=0)
    values = np.nan_to_num(a) * w
    denom = (counts * w).sum(1)
    valid = denom > 0
    boot = (counts[valid] * values).sum(1) / denom[valid]
    idx = boot.argsort()
    l, u = boot[idx][np.searchsorted(np.cumsum(mass[valid][idx]) / mass[valid].sum(), [0.025, 0.975])]
    return dict(
        estimate=values.sum() / w.sum(),
        lo=l,
        hi=u,
        positive=((a > 1e-12) & ok).sum(),
        negative=((a < -1e-12) & ok).sum(),
        draws=ok.sum(),
    )


def read(n):
    return pd.read_csv(tables / (n + ".csv"))


def full(d):
    return len(d) == 32 and d.groupby(["seed", "corpus"]).size().eq(1).sum() == 32


def build():
    effects = []
    jointout = []
    overview = []
    ordered = []
    repair = read("repair")
    localize = read("localization")
    joint = read("joint")
    move = read("specificity")
    con = read("contrasts")
    where = read("where")
    ret = read("retention")
    for (model, dose), co in ret[ret.branch == "own"].groupby(["model", "dose"]):
        meta = dict(model=labels[model], dose=dose)

        def choose(df):
            return df[(df.model == model) & (df.dose == dose)]

        def emit(test, rule, g, field, w=None, subset="all", scope="all", method=""):
            if w is None:
                if not full(g):
                    return
                weight = np.repeat(256, 8)
                value = g.groupby("seed")[field].mean().to_numpy()
            else:
                weight = g.groupby("seed")[w].sum().reindex(seeds, fill_value=0).to_numpy()
                numerator = (
                    (g[field] * g[w]).groupby(g.seed).sum().reindex(seeds, fill_value=0).to_numpy()
                )
                value = numerator / np.maximum(1, weight)
            effects.append(
                dict(
                    **meta,
                    test=test,
                    method=method,
                    subset=subset,
                    scope=scope,
                    rule=rule,
                    n=weight.sum(),
                    **ci(value, weight),
                )
            )

        def own(df):
            return choose(df).query("branch=='own'")

        sr = own(repair)
        sj = own(joint)
        sl = own(localize)
        sm = choose(move).query("other=='repeat'")

        def count(d):
            return len(d[["seed", "corpus"]].drop_duplicates())

        cc = choose(repair).query("branch!='own'")
        overview.append(
            dict(
                **meta,
                transfer=len(co),
                repeat=count(sm),
                cross=len(choose(ret).query("branch!='own' and branch!='repeat'")),
                clamp=count(sr.query("method=='clamp'")),
                solo=count(sr.query("method=='solo'")),
                cross_solo=count(cc),
                cross_joint=count(choose(joint).query("branch!='own'")),
                joint=count(sj),
                equal=count(sj[sj.rule == "equal0"]),
                ranked=count(sj[sj.rule.str.startswith("rank")]),
            )
        )
        if not full(co):
            continue
        for k, g in sl.groupby("rule"):
            emit("hit", k, g, "rate")
            emit("hit_minus_position", k, g.assign(diff=g.rate - g.shuffle), "diff")
            emit("first_error_hit", k, g, "first_error", "first_error_n", "failed")
            emit("hit_when_lost", k, g, "lost_rate", "lost_n", "lost")
        for k, g in sm.groupby("rule"):
            emit("paired_B", k, g, "gain")
        for target, ref in [
            ("icl", "shuffled"),
            ("cloud", "old"),
            ("all_peak", "aonly_peak"),
            ("all_peak", "old"),
            ("aonly_first", "first_slot"),
        ]:
            for endpoint in ["rate", "first_error"]:
                x = sl[sl.rule == target].merge(
                    sl[sl.rule == ref], on=["seed", "corpus"], validate="1:1"
                )
                x["diff"] = x[endpoint + "_x"] - x[endpoint + "_y"]
                emit(
                    endpoint + "_difference",
                    target + "-" + ref,
                    x,
                    "diff",
                    "first_error_n_x" if endpoint == "first_error" else None,
                )
        for scope, source in [("all", sr), ("cycle", cc)]:
            for (me, sub, k), g in source[source.subset.isin(["all", "mastered_lost"])].groupby(
                ["method", "subset", "rule"]
            ):
                if not full(g):
                    continue
                for field in (
                    ["gap", "vs_peak", "best", "exact_gain"]
                    if k
                    in (
                        "peak",
                        "error",
                        "first_slot",
                        "old",
                        "aonly_gain",
                        "aonly_first",
                        "cloud",
                        "icl",
                    )
                    else ["gap"]
                ):
                    emit(field, k, g, field, "n", sub, scope, me)
        for me in ["solo", "clamp"]:
            if not full(sr[(sr.method == me) & (sr.subset == "all") & (sr.rule == "peak")]):
                continue
            aux = choose(con)
            for (sub, k), g in aux[
                (aux.method == me)
                & aux.rule.isin(["error", "peak", "aonly_gain", "aonly_first", "first_slot"])
            ].groupby(["subset", "rule"]):
                for field in ["vs_first", "adjusted", "vs_error"]:
                    emit(field, k, g, field, "n", sub, "all", me)
        for p, j in sj.groupby("passes"):
            if not full(j[j.rule == "peak"]):
                continue
            fields = ["a_token", "a_exact", "b_token", "b_exact", "v_token", "v_exact", "paired_others"]
            rand = j[j.rule.str.startswith("rand")]
            assert len(rand) == 96
            mean = rand.groupby(["seed", "corpus"])[fields].mean().reset_index()
            mean["rule"] = "random"
            equal = j[j.rule.str.startswith("equal")]
            combine = [j, mean]
            if len(equal) == 96:
                tmp = equal.groupby(["seed", "corpus"])[fields].mean().reset_index()
                tmp["rule"] = "equal"
                combine.append(tmp)
            for k, g in pd.concat(combine).groupby("rule"):
                if not full(g):
                    continue
                match = g.merge(mean, on=["seed", "corpus"], suffixes=("", "_r"), validate="1:1")
                for metric in fields:
                    if not np.isfinite(match[metric]).all():
                        continue
                    value = match.groupby("seed")[metric].mean()
                    ref = match.groupby("seed")[metric + "_r"].mean()
                    diff = ci(value - ref)
                    row = dict(
                        **meta,
                        passes=p,
                        rule=k,
                        metric=metric,
                        **ci(value),
                        delta_random=diff["estimate"],
                        diff_lo=diff["lo"],
                        diff_hi=diff["hi"],
                    )
                    if metric != "paired_others" and len(equal) == 96:
                        pair = ci(value - equal.groupby("seed")[metric].mean())
                        row.update(
                            delta_equal=pair["estimate"], equal_lo=pair["lo"], equal_hi=pair["hi"]
                        )
                    if k in ("random", "equal"):
                        z = (rand if k == "random" else equal).groupby("rule")[metric].mean()
                        row.update(
                            draw0=z.iloc[0],
                            draw1=z.iloc[1],
                            draw2=z.iloc[2],
                            selection_half=4.303 * z.std() / np.sqrt(3),
                        )
                    jointout.append(row)
        if dose == 32:
            for c in ["all"] + corpora:
                for num, k in list(order.items()) + [("20", "peak")]:
                    if num == "20":
                        g = sr[(sr.rule == k) & (sr.method == "solo") & (sr.subset == "all")]
                        if not full(g):
                            continue
                    else:
                        g = sl[sl.rule == k]
                    if c != "all":
                        g = g[g.corpus == c]
                    metric = "MUST — Idea " + num + ", " + names[num]
                    if num == "20":
                        hit = "N/A"
                        key = g.own15.mean()
                        other = g.other15.mean()
                    else:
                        hit = f"{g.rate.mean():.2%}"
                        key = g.key.mean()
                        other = g.other.mean()
                        if num == "12":
                            low = sl[sl.rule == "sparse"]
                            if c != "all":
                                low = low[low.corpus == c]
                            hit = "High " + hit + f" / low {low.rate.mean():.2%}"
                    ordered.append(
                        dict(model=meta["model"], domain=c, idea=metric, top1=hit, key=key, nonkey=other)
                    )
    for fn, rows in [
        ("effects", effects),
        ("coverage", overview),
        ("joint_effects", jointout),
        ("ordered", ordered),
    ]:
        pd.DataFrame(rows).to_csv(home / (fn + ".csv"), index=False, float_format="%.10g")
    print(pd.DataFrame(overview).to_string(index=False))


if __name__ == "__main__":
    build()
