"""Same-A replication and grouped sensitivity checks."""

from screen import *


def eval_risk():
    people = pd.read_csv(D / "predictors.csv.gz")
    p5 = pd.read_csv(R / "report5/peaks.csv.gz").query("step==32 & model=='160M' & branch=='repeat'")
    p5["run"] = p5.source + p5.seed.astype(str)
    pool = people[people.model == "160M"].merge(
        p5[["run", "item", "lost", "first_error"]], on=["run", "item"], validate="one_to_one"
    )
    bins = []
    rates = []
    byrun = []
    for label, q in [
        ("B1", pool[pool.strict]),
        ("B2", pool[pool.lost].assign(first=pool[pool.lost].first_error.eq(1))),
        ("news", people[people.model.eq("class") & people.strict]),
    ]:
        q = q.copy()
        q["small_margin"] = -q.margin
        cols = ["nll", "small_margin", "entropy", "cloud"]
        pairs_by = pairs(q, cols)
        rates.append(
            dict(
                sample=label,
                n=len(q),
                cases=q["first"].sum(),
                **{c: pairs_by[c].sum() / pairs_by.pairs.sum() for c in cols}
            )
        )
        for bucket, g in q.groupby(pd.qcut(q.nll, 4, labels=False)):
            bins.append(
                dict(
                    sample=label,
                    quartile=bucket + 1,
                    n=len(g),
                    nll_min=g.nll.min(),
                    nll_max=g.nll.max(),
                    hits=g["first"].sum(),
                    rate=g["first"].mean(),
                )
            )
        if label == "B1":
            w = pairs_by.groupby("seed").sum(numeric_only=True)
            for col in cols[1:]:
                mid, lo, hi = interval(w.nll - w[col], w.pairs)
                byrun.append(dict(contrast="nll minus " + col, estimate=mid, lo=lo, hi=hi))
    for file, data in [("confidence_groups", bins), ("replication", rates), ("comparisons", byrun)]:
        pd.DataFrame(data).to_csv(D / (file + ".csv"), index=False)


def delta():
    dialog = pd.read_csv(D / "dialog.csv.gz")
    stats = []
    for branch, g in dialog.groupby("branch"):
        for a, b in [
            ("fit_counts_AB", "fit_counts_A"),
            ("fit_A_countsB", "fit_A"),
            ("fit_joint", "fit_A"),
        ]:
            for score in ["auc5", "top1"]:
                if score == "auc5":
                    q = pairs(g.assign(first=g.peak.eq(5)), [a + "_5", b + "_5"])
                    u = q[a + "_5"] - q[b + "_5"]
                    n = q.pairs
                else:
                    u = (
                        (
                            (g[a + "_guess"] == g.peak).astype(int)
                            - (g[b + "_guess"] == g.peak).astype(int)
                        )
                        .groupby(g.seed)
                        .sum()
                    )
                    n = 64
                m, lo, hi = interval(u, n)
                stats.append(dict(branch=branch, score=score, new=a, old=b, gap=m, lo=lo, hi=hi))
    pd.DataFrame(stats).to_csv(D / "joint_effect.csv", index=False)


if __name__ == "__main__":
    eval_risk()
    delta()
