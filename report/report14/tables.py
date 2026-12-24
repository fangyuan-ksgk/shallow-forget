from pack import D, read, zipfile, pd, np
from labels import labels
from analyze import methods

x = pd.read_csv(D / "scores.csv")
c = x.query("study=='class' and M==4 and policy=='eligible'").copy()
c.insert(1, "description", c.idea.map(labels))
c.to_csv(D / "results.csv", index=False, float_format="%.8g")
rows = []
with zipfile.ZipFile(D / "inputs.zip") as z:
    for name in sorted(z.namelist()):
        if not name.startswith("m160_") or not name.endswith("_own.npz"):
            continue
        root = name[:-8]
        _, s, r = root.split("_")
        a, b = [read(z, root + "_" + arm) for arm in ["own", "repeat"]]
        ix = np.flatnonzero(a["pre"].all(1) & ~a["after"].all(1) & ~b["after"].all(1))
        for m in [1, 2, 4, 8]:
            L = 16 - m
            v, w = [
                np.lib.stride_tricks.sliding_window_view(d["after"][ix], m, axis=1)[:, 1:].all(2)
                for d in [a, b]
            ]
            for k in methods:
                if k not in a or k not in b:
                    continue
                i = np.arange(len(ix))
                u, t = [np.nanargmax(d[k][ix, :L], 1) for d in [a, b]]
                own = v[i, u].sum() + w[i, t].sum()
                swap = v[i, t].sum() + w[i, u].sum()
                rows.append(
                    dict(
                        seed=r,
                        M=m,
                        idea=k,
                        n=len(ix),
                        different=(u != t).sum(),
                        correct=own,
                        swapped=swap,
                    )
                )
g = (
    pd.DataFrame(rows)
    .groupby(["M", "idea"])[["n", "different", "correct", "swapped"]]
    .sum()
    .reset_index()
)
g["rate"] = g.correct / (2 * g.n)
g["control"] = g.swapped / (2 * g.n)
g["delta"] = g.rate - g.control
g.to_csv(D / "swap.csv", index=False, float_format="%.9g")
orig = x.query("study=='class' and M==4 and policy=='original'")[
    ["idea", "n", "success", "exact", "null_exact", "net"]
]
summary = c[["idea", "description", "stage", "n", "exact", "null_exact", "net", "net_lift"]].merge(
    orig, on="idea", how="left", suffixes=("_eligible", "_original")
)
summary.to_csv(D / "comparison.csv", index=False, float_format="%.8g")
