"""Within-item ordering and associations with cue learning, separate from between-arm average effects."""

from analyze import ROOT, interval, np, pd


def write(rows, name):
    pd.DataFrame(rows).to_csv(ROOT / (name + ".csv"), index=False, float_format="%.11g")


def slopes(df):
    # Fixed Y. Vary replacement of the 64 document slots. Do not use P to score learning at Q.
    paired = ["source", "seed", "item"]
    data = df[df.learned & df.model.eq("extended") & df.step.eq(32)]
    table = data.set_index(paired + ["arm"]).unstack("arm")

    def at(col, arm):
        return table[col, arm].astype(float)

    def avg(v):
        stat = v.groupby(level="seed").agg(["sum", "size"])
        lo, hi = interval(stat["sum"].values, stat["size"].values)
        return dict(n=len(v), estimate=v.mean(), lo=lo, hi=hi)

    rows = []
    for col in ["kl1", "drop", "share1", "bad1", "peak1", "rest", "fail"]:
        a, b, c = [at(col, k) for k in ["replay", "change32", "alias"]]
        for event, ix in [
            ("strict_rise", (a < b) & (b < c)),
            ("strict_fall", (a > b) & (b > c)),
            ("weak_rise", (a <= b) & (b <= c) & (c > a)),
            ("weak_fall", (a >= b) & (b >= c) & (a > c)),
            ("flat", (a == b) & (b == c)),
            ("end_above_start", c > a),
            ("end_below_start", c < a),
        ]:
            rows.append(dict(metric=col, pattern=event, **avg(ix)))
    write(rows, "dose")
    # Correlate within-block ranks. Blocks with a constant predictor/outcome cannot be ranked for this test.
    # Center and scale within each source x seed, then pool block correlations by item count.
    rows = []
    for label, l, r in [
        ("alias", "alias", None),
        ("alias_vs_replay", "alias", "replay"),
        ("exposed_vs_heldout", "exposed", "heldout"),
    ]:

        def effect(metric):
            return at(metric, l) - (at(metric, r) if r else 0)

        for metric in ["drop", "kl1", "share1", "bad1", "peak1", "rest"]:
            frame = pd.DataFrame({"cue": effect("q_over_w"), "old": effect(metric)})
            pieces = []
            for _, g in frame.groupby(level=["source", "seed"]):
                if len(g) < 3 or g.nunique().min() < 2:
                    continue
                ranks = g.rank()
                z = (ranks - ranks.mean()) / ranks.std(ddof=0)
                pieces.append(z.cue * z.old)
            values = pd.concat(pieces)
            rows.append(dict(test=label, metric=metric, blocks=len(pieces), **avg(values)))
    write(rows, "specificity")


if __name__ == "__main__":
    slopes(pd.read_csv(ROOT / "items.csv.gz", low_memory=False))
