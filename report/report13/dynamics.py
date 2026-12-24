"""Track the same memory and donor between B steps 8 and 32."""

from analyze import D, np, pd, weights, bounds

x = pd.read_csv(D / "items.csv.gz")
out = []
for s, g in x[x.study != "format"].groupby("study"):
    a = g.pivot(index=["source", "seed", "item", "donor"], columns="step", values="last").reset_index()
    for arm, df in a.groupby(np.where(a.source == a.donor, "own", "cross")):
        for k in [1, 2, 4, 8]:
            v = df.loc[df[8].between(1, k)]
            out.append(
                dict(
                    study=s,
                    arm=arm,
                    k=k,
                    at8=len(v),
                    intact32=(v[32] == 0).sum(),
                    still32=v[32].between(1, k).sum(),
                    beyond32=(v[32] > k).sum(),
                )
            )
pd.DataFrame(out).to_csv(D / "transitions.csv", index=False)
# Difference of two paired rescue contrasts with the same seed draws at both times.
out = []
for s, g in x[x.study != "format"].groupby("study"):
    c, w = weights(8)
    for k in [1, 2, 4, 8]:
        vals = []
        for t in [8, 32]:
            a = g[g.step == t]
            for own in [True, False]:
                z = a[(a.source == a.donor) == own]
                hit = z["last"].between(1, k).groupby(z.seed).sum().values
                lost = (z["last"] > 0).groupby(z.seed).sum().values
                vals.append(np.r_[hit.sum() / lost.sum(), (c @ hit) / (c @ lost)])
        d = (vals[3] - vals[2]) - (vals[1] - vals[0])
        lo, hi = bounds(d[1:], w)
        out.append(dict(study=s, k=k, change=d[0], low=lo, high=hi))
pd.DataFrame(out).to_csv(D / "interaction.csv", index=False, float_format="%.9g")
