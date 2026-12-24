"""Pool by denominators and resample seeds jointly across sources and both B draws."""

from score import D, labels, np, pd, math, itertools
import csv

seed = np.arange(101, 109)
C = np.array(
    [np.bincount(t, minlength=8) for t in itertools.combinations_with_replacement(range(8), 8)], float
)
weights = np.array(
    [math.factorial(8) / math.prod(math.factorial(int(x)) for x in row) / 8**8 for row in C]
)


def ci(f, g):
    if f.index.min() < 100:
        return [np.nan, np.nan]
    a = C @ f.reindex(seed, fill_value=0).values
    b = C @ g.reindex(seed, fill_value=0).values
    ok = b > 0
    if not ok.any():
        return [np.nan, np.nan]
    v = a[ok] / b[ok]
    ix = v.argsort()
    cum = weights[ok][ix].cumsum()
    return v[ix[np.searchsorted(cum, np.array([0.025, 0.975]) * cum[-1])]]


def summary():
    d = pd.read_csv(D / "runs.csv")
    p = pd.read_csv(D / "positions.csv.gz")
    b = pd.read_csv(D / "switch.csv")
    rows = []
    risk = []
    pair = []

    def subsets(x):
        for (m, k), u in x.groupby(["model", "metric"]):
            yield dict(model=m, metric=k, source="all", branch="all"), u
            if m != "class":
                for s, g in u.groupby("source"):
                    yield dict(model=m, metric=k, source=s, branch="all"), g
                if m != "class" and "own" in set(u.branch):
                    for s, g in u.groupby("branch"):
                        yield dict(model=m, metric=k, source="all", branch=s), g

    for meta, x in subsets(d):
        for name, t in x.groupby("subset"):
            f = t.groupby("seed").sum(numeric_only=True)
            v = f.sum()
            lo, hi = ci(f.hits - f.expected, f.n)
            rows.append(
                dict(
                    **meta,
                    subset=name,
                    n=v.n,
                    hits=v.hits,
                    top1=v.hits / v.n,
                    choose_start=v.choose_start / v.n,
                    base=v.base / v.n,
                    null=v.expected / v.n,
                    excess=(v.hits - v.expected) / v.n,
                    lo=lo,
                    hi=hi,
                    fractional=v.fractional / v.n,
                    ties=v.ties / v.n,
                    normalized=v.z_hits / v.n,
                    normalized_null=v.z_expected / v.n,
                    key=v.key / v.n,
                    nonkey=v.others / v.n,
                )
            )
    for meta, x in subsets(p):
        for name, t in [("all", x), ("first", x[x.slot == 1]), ("later", x[x.slot > 1])]:
            f = t.groupby("seed").sum(numeric_only=True)
            v = f.sum()
            lo, hi = ci(f.wins, f.pairs)
            if not v.pairs:
                continue
            risk.append(
                dict(
                    **meta,
                    subset=name,
                    events=v.events,
                    pairs=v.pairs,
                    auc=v.wins / v.pairs,
                    lo=lo,
                    hi=hi,
                )
            )
    for meta, x in subsets(b):
        for name, t in x.groupby("subset"):
            f = t.groupby("seed").sum(numeric_only=True)
            v = f.sum()
            lo, hi = ci(f.credit, f.n)
            pair.append(
                dict(
                    **meta,
                    subset=name,
                    n=v.n,
                    choose_own=v.own_first / v.n,
                    wins=v.wins,
                    ties=v.ties,
                    accuracy=v.credit / v.n,
                    lo=lo,
                    hi=hi,
                )
            )
    for fn, t in [("localization", rows), ("matched", risk), ("paired_B", pair)]:
        pd.DataFrame(t).to_csv(D / (fn + ".csv"), index=False, float_format="%.10g")
    loc = pd.DataFrame(rows)
    z = loc.query("model=='class' & subset=='all'").set_index("metric")
    baseline = list(csv.reader((D / "report8_original.csv").open()))
    assert len(baseline) == 23
    new = z.loc["conflict8"]
    with open(D / "results.csv", "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        for row in baseline:
            writer.writerow(row)
            if "Idea 12," in row[0]:
                writer.writerow(
                    [
                        "12B · A–B conflict crowding (new)",
                        f"{new.top1:.2%}",
                        f"{new.key:.5g}",
                        f"{new.nonkey:.5g}",
                    ]
                )


if __name__ == "__main__":
    summary()
