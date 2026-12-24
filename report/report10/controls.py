"""Mechanism controls. Compare at the same answer slot and match the exact A target as well."""

from score import D, np, pd, io, zipfile, features, first, labels, cmp
from summarize import ci

names = [
    "prefix",
    "A8",
    "FFN_last",
    "AB8",
    "conflict8",
    "count8",
    "NLL",
    "no_support8",
    "rare_B",
    "rare_slotB",
]


def compute():
    rows = []
    with zipfile.ZipFile(D / "probes.zip") as f:
        for fn in sorted(f.namelist()):
            with np.load(io.BytesIO(f.read(fn))) as v:
                z = dict(v)
            info = fn[:-4].split("_")
            m = info[0]
            seed = int(info[1][1:3]) if m == "class" else int(info[2])
            j = first(z["after"])
            j = np.where(z["pre"].all(1), j, -1)
            h = features(z)[[labels.index(v) for v in names]]
            item, other = np.nonzero((j[:, None] >= 0) & (j[:, None] < j[None, :]))
            slot = j[item]
            y = cmp(h[:, item, slot], h[:, other, slot])

            def eq(v):
                return v[item, slot] == v[other, slot]

            none = ~z["same"].any(1).reshape(64, 16)
            for key, sel in [
                ("all", slot >= 0),
                ("same_token", eq(z["group"])),
                ("same_B_count", eq(z["freqB"])),
                ("no_support", none[item, slot] & none[other, slot]),
                ("same_support_count", eq(z["same"].sum(1).reshape(64, 16))),
            ]:
                for i, name in enumerate(names):
                    rows.append(
                        dict(
                            model=m,
                            file=fn,
                            seed=seed,
                            condition=key,
                            metric=name,
                            pairs=sel.sum(),
                            credit=y[i, sel].sum(),
                        )
                    )
    raw = pd.DataFrame(rows)
    raw.to_csv(D / "control_runs.csv", index=False)
    rows = []
    for (m, cond), v in raw.groupby(["model", "condition"]):
        wide = v.pivot(index=["seed", "file"], columns="metric", values="credit").groupby(level=0).sum()
        den = v[v.metric == "prefix"].groupby("seed").pairs.sum()
        if not den.sum():
            continue
        for name in names:
            score = wide[name]
            diff = wide.conflict8 - score
            lo, hi = ci(score, den)
            l, h = ci(diff, den)
            rows.append(
                dict(
                    model=m,
                    condition=cond,
                    metric=name,
                    pairs=den.sum(),
                    auc=score.sum() / den.sum(),
                    lo=lo,
                    hi=hi,
                    conflict8_minus_metric=diff.sum() / den.sum(),
                    delta_lo=l,
                    delta_hi=h,
                )
            )
    pd.DataFrame(rows).to_csv(D / "controls.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    compute()
