from analyze import SOURCES, DRAWS, D, interval, stratified
import numpy as np, pandas as pd, itertools


def checks(x):
    out = []
    matrix = []
    by_draw = []
    for m in ["160M", "70M"]:
        for step in [8, 32, 80]:
            z = x[(x.model == m) & (x.step == step) & (x.branch != "repeat")].copy()
            z["p1"] = z.peak == 1
            z["new"] = np.where(z.branch == "own", z.source, z.branch)
            for c, b in itertools.product(SOURCES, repeat=2):
                q = z[(z.source == c) & (z.new == b)]
                assert len(q) == 512
                a = q.groupby("seed").p1.mean()
                val, lo, hi = interval(a, 1)
                matrix.append(
                    dict(
                        model=m,
                        step=step,
                        source=c,
                        incoming=b,
                        n=512,
                        count=q.p1.sum(),
                        rate=val,
                        lo=lo,
                        hi=hi,
                    )
                )
            for c, g in stratified(z):
                for group, f in [
                    ("all", g),
                    ("mastered", g[g.initially_exact]),
                    ("shared", g[g.first_token_count > 1]),
                    ("unique", g[g.first_token_count == 1]),
                ]:
                    key = ["source", "seed", "item"]
                    own = f[f.branch == "own"].set_index(key)
                    other = f[f.branch != "own"]
                    assert other.groupby(key).size().eq(3).all()
                    for metric in ["p1", "kl_share_first"]:
                        pair = pd.concat(
                            [own[metric].astype(float), other.groupby(key)[metric].mean()],
                            axis=1,
                            keys=["same", "cross"],
                        )
                        assert len(pair) == len(own) and not pair.isna().any().any()
                        sums = pair.groupby(level="seed").sum().reindex(DRAWS, fill_value=0)
                        den = pair.groupby(level="seed").size().reindex(DRAWS, fill_value=0)
                        mid, lo, hi = interval(sums.cross - sums.same, den)
                        out.append(
                            dict(
                                model=m,
                                step=step,
                                source=c,
                                group=group,
                                metric=metric,
                                n=len(pair),
                                same=pair.same.mean(),
                                cross=pair.cross.mean(),
                                gap=mid,
                                lo=lo,
                                hi=hi,
                                positive=(sums.cross > sums.same).sum(),
                            )
                        )
                        if group == "all":
                            for s in DRAWS:
                                by_draw.append(
                                    dict(
                                        model=m,
                                        step=step,
                                        source=c,
                                        seed=s,
                                        metric=metric,
                                        n=den[s],
                                        same=sums.same[s] / den[s],
                                        cross=sums.cross[s] / den[s],
                                    )
                                )
    for name, rows in [("direction", matrix), ("paired", out), ("by_draw", by_draw)]:
        pd.DataFrame(rows).to_csv(D / (name + ".csv"), index=False, float_format="%.10g")


if __name__ == "__main__":
    checks(pd.read_csv(D / "peaks.csv.gz"))
