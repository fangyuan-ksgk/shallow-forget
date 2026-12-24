"""Factorial evidence for ordered complementarity, scored after the later slot."""

from geometry import *


def rollouts():
    records = []
    diffs = []
    with zipfile.ZipFile(D / "solo.zip") as one, zipfile.ZipFile(D / "pairs.zip") as two:
        assert len(one.namelist()) == len(two.namelist()) == 102
        for name in sorted(one.namelist()):
            a = read(one, name)
            b = read(two, name)
            for k in ["item", "pre", "ok"]:
                assert np.array_equal(a[k], b[k])
            idx = a["item"]
            x = a["hit"]
            y = b["hit"]
            if len(idx) == 0:
                continue
            ok = a["ok"][idx]
            f = length(ok)
            rid = np.arange(len(idx))
            assert np.array_equal(y[:, 0], x[rid, f + 1])
            assert y[:, 1:].diagonal(axis1=1, axis2=2).all()
            assert y[rid, :, f].all()
            assert not ((y[:, 1:] != y[:, 0:1]) & np.tril(np.ones((16, 16), bool), -1)).any()
            g = intervals(ok)
            rank = (~ok).cumsum(1)
            # Test the prefix formula on every selected slot, including already-correct positions.
            for hits, offset in [(x, 0), (y, 1)]:
                actual = length(hits.reshape(-1, 16)).reshape(-1, 17)
                pred = f + offset * g[rid, f]
                assert (actual[:, 0] == pred).all()
                for i0, j0 in zip(*np.where(actual[:, 1:] != pred[:, None] + g * (rank == 1 + offset))):
                    diffs.append(
                        dict(
                            branch=name,
                            item=idx[i0],
                            slot=j0 + 1,
                            also_first=offset,
                            measured=actual[i0, j0 + 1],
                            predicted=pred[i0] + g[i0, j0] * (rank[i0, j0] == 1 + offset),
                        )
                    )
            if name.startswith("n"):
                study, s, r, b = "news", "cnn", int(name[1:3]), name[3:5]
                arm = "class"
            else:
                study, s, r, b = name[:-4].split("_")
                r = int(r)
                arm = "same" if b == "own" else "cross"
            i, j = np.where((~ok) & (rank >= 2))
            states = [x[i, 0], x[i, j + 1], y[i, 0], y[i, j + 1]]
            d = dict(
                study=study,
                source=s,
                seed=r,
                donor=b,
                arm=arm,
                item=idx[i],
                depth=rank[i, -1],
                first=f[i] + 1,
                rank=rank[i, j],
                slot=j + 1,
                distance=j - f[i],
                remaining=15 - j,
                gap=g[i, j],
                wrong_none=(~states[0][np.arange(len(i)), j]).astype(int),
                wrong_prior=(~states[2][np.arange(len(i)), j]).astype(int),
            )
            for window, tag in [(16, ""), (4, "4"), (1, "1")]:
                delta = np.arange(16) - j[:, None]
                region = (delta > 0) & (delta <= window)
                n, c, p, both = [(v & region).sum(1) for v in states]
                for label, val in zip(
                    ["none", "current", "first_only", "both", "alone", "after_first", "interaction"],
                    [n, c, p, both, c - n, both - p, both - p - c + n],
                ):
                    d[label + tag] = val
            records.append(pd.DataFrame(d))
    pd.DataFrame(diffs).to_csv(D / "exceptions.csv", index=False)
    return pd.concat(records, ignore_index=True)


def summarize(v):
    out = []
    checks = []
    for (study, arm), g in v.groupby(["study", "arm"]):
        for source, u in [("all", g), *g.groupby("source")]:
            for rank in [2, 3, 4]:
                for min_future in [0, 4]:
                    a = u[(u["rank"] == rank) & (u.remaining >= min_future)]
                    if len(a) == 0:
                        continue
                    row = dict(
                        study=study, arm=arm, source=source, rank=rank, min_future=min_future, n=len(a)
                    )
                    for k in [
                        "none",
                        "current",
                        "first_only",
                        "both",
                        "alone",
                        "after_first",
                        "interaction",
                        "wrong_none",
                        "wrong_prior",
                        "distance",
                        "gap",
                        "remaining",
                    ]:
                        row[k] = a[k].mean()
                        if k in ["interaction", "alone", "after_first"]:
                            row[k + "_lo"], row[k + "_hi"] = interval(a, k)
                    row.update(positive=(a.interaction > 0).mean(), negative=(a.interaction < 0).mean())
                    out.append(row)
        # Identical answers, equal window length after both candidates.
        for w in [1, 4]:
            for bothwrong in [False, True]:
                a = g[g.remaining >= w]
                if bothwrong:
                    a = a[(a.wrong_none == 1) & (a.wrong_prior == 1)]
                wide = (
                    a.pivot(
                        index=["source", "seed", "donor", "item"],
                        columns="rank",
                        values="interaction" + str(w),
                    )[[2, 3]]
                    .dropna()
                    .reset_index()
                )
                wide["contrast"] = wide[2] - wide[3]
                wide["study"] = study
                lo, hi = interval(wide, "contrast")
                checks.append(
                    dict(
                        study=study,
                        arm=arm,
                        window=w,
                        bothwrong=bothwrong,
                        n=len(wide),
                        second=wide[2].mean(),
                        third=wide[3].mean(),
                        difference=wide.contrast.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    return pd.DataFrame(out), pd.DataFrame(checks)


if __name__ == "__main__":
    v = rollouts()
    z = v[v["rank"] == 2].reset_index(drop=True)
    q = pd.read_csv(D / "faults.csv.gz").query("rank==2").reset_index(drop=True)
    for k in ["study", "seed", "source", "donor", "item", "slot"]:
        assert np.array_equal(z[k], q[k])
    z["prefilled"] = q.joint
    z[z.both != q.joint].to_csv(D / "prefill_diff.csv", index=False)
    print("Difference from prefilling through second fault:", (z.both != q.joint).sum())
    print("m160 excluding mismatches", z[(z.study == "m160") & (z.both == q.joint)].interaction.mean())
    assert len(v) > 0 and len(z) == 2595
    assert (
        np.all(z.none == q.none)
        and np.all(z.current == q.only_current)
        and np.all(z.first_only == q.only_prior)
    )
    a, b = summarize(v)
    print(
        a.query('source=="all" and min_future==0')[
            [
                "study",
                "arm",
                "rank",
                "n",
                "alone",
                "after_first",
                "interaction",
                "interaction_lo",
                "interaction_hi",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(b.query("window==4").round(3).to_string(index=False))
    v.to_csv(D / "paired_items.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    a.to_csv(D / "factorial.csv", index=False, float_format="%.9g")
    b.to_csv(D / "skip.csv", index=False, float_format="%.9g")


def matched(v):
    rows = []
    for (study, arm), u in v[(v["rank"] <= 3) & (v.remaining >= 4)].groupby(["study", "arm"]):
        for extra in [[], ["source"], ["source", "depth"]]:
            group = ["first", "slot"] + extra
            data = u.groupby(group + ["rank"]).interaction4.agg(["mean", "size"]).unstack().dropna()
            wt = data["size"].min(axis=1)
            if not len(wt):
                continue
            a, b = np.average(data["mean"], axis=0, weights=wt)
            rows.append(
                dict(
                    study=study,
                    arm=arm,
                    match="+".join(group),
                    strata=len(wt),
                    mass=int(wt.sum()),
                    second=a,
                    third=b,
                    contrast=a - b,
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    matched(v).to_csv(D / "matched.csv", index=False, float_format="%.9g")
