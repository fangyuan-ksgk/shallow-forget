"""Fixed slot 1 vs the first actual greedy error, using identical post-B checkpoints."""

from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np, pandas as pd

D = Path(__file__).resolve().parent
blocks = []
for filename in ["outcomes", "format"]:
    with ZipFile(D / (filename + ".zip")) as z:
        for name in sorted(z.namelist()):
            s, seed, b = name[:-4].split("_")[-3:]
            seed = int(seed)
            study = "format" if filename == "format" else "grid" if seed <= 208 else "follow"
            arm = b if study == "format" else "own" if s == b else "cross"
            with np.load(BytesIO(z.read(name))) as a:
                pre = a["pre"].all(1)
                for t in ([8, 32] if study == "format" else [1, 8, 32]):
                    free = a["free" + str(t)][pre]
                    cue = a["cue" + str(t)][pre]
                    ok = a["ok" + str(t)][pre]
                    fixed = np.where(free[:, 0, None], free, cue)
                    assert fixed[:, 0].all() and np.array_equal(fixed.all(1), ok[:, 1:].all(1))
                    lost = ~free.all(1)
                    j = (~free).argmax(1)
                    common = (np.arange(16)[None, :] > 0) & (np.arange(16)[None, :] != j[:, None])
                    for label, pred in [("none", free), ("first_token", fixed), ("first_error", cue)]:
                        blocks.append(
                            pd.DataFrame(
                                dict(
                                    study=study,
                                    step=t,
                                    seed=seed,
                                    source=s,
                                    donor=b,
                                    item=np.flatnonzero(pre),
                                    arm=arm,
                                    method=label,
                                    lost=lost,
                                    at1=~free[:, 0],
                                    rescued=lost & pred.all(1),
                                    wrong=(~pred).sum(1),
                                    base=(~free).sum(1),
                                    common_wrong=(~pred & common).sum(1),
                                    common_n=common.sum(1),
                                    next4=pred[:, 1:5].all(1),
                                )
                            )
                        )
x = pd.concat(blocks, ignore_index=True)
rows = []
for (study, t, arm, m), a in x.groupby(["study", "step", "arm", "method"]):
    rows.append(
        dict(
            study=study,
            step=t,
            arm=arm,
            method=m,
            n=len(a),
            lost=a.lost.sum(),
            at1=a.at1.sum(),
            saved=a.rescued.sum(),
            rescue=a.rescued.sum() / a.lost.sum(),
            residual=a.wrong.mean() / 16,
            restored=1 - a.wrong.sum() / a.base.sum(),
            common_error=a.common_wrong.sum() / a.common_n.sum(),
            slots2_5_given_loss=a.loc[a.lost, "next4"].mean(),
        )
    )
pd.DataFrame(rows).to_csv(D / "first_token.csv", index=False, float_format="%.9g")

from analyze import weights, bounds

c, w = weights(8)
draws = np.vstack([np.ones(8), c])
rows = []
for (study, t), g in x.groupby(["study", "step"]):
    left, right = ("back", "front") if study == "format" else ("own", "cross")

    def report(metric, l, r):
        lo, hi = bounds((r - l)[1:], w)
        rows.append(
            dict(
                study=study,
                step=t,
                metric=metric,
                left=l[0],
                right=r[0],
                delta=r[0] - l[0],
                low=lo,
                high=hi,
            )
        )

    def stats(q):
        def count(v):
            return draws @ v.groupby(q.seed).sum().reindex(sorted(g.seed.unique()), fill_value=0).values

        base = count(q.base)
        before = count(q.base * q.at1)
        recovered = count(q.base - q.wrong)
        n = count(q.at1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return dict(
                share=before / base,
                conditional=recovered / before,
                restored=recovered / base,
                other=(recovered - n) / (base - n),
                conditional_other=(recovered - n) / (before - n),
                rescued=count(q.rescued) / count(q.lost),
                opening=count(q.at1) / count(q.base * 0 + 1),
            )

    def arm(a, m):
        return g[(g.arm == a) & (g.method == m)].copy()

    u = arm(left, "first_token")
    v = arm(right, "first_token")
    l, r = stats(u), stats(v)
    for f in l:
        report(f, l[f], r[f])
    ll, rr = [stats(arm(armname, "first_error"))["restored"] for armname in (left, right)]
    report("first_error_restored", ll, rr)
    report("fixed_minus_adaptive", l["restored"] - ll, r["restored"] - rr)
    # Symmetric accounting identity for a difference of products.
    rate = (l["conditional"] + r["conditional"]) / 2
    share = (l["share"] + r["share"]) / 2
    report("share_component", l["share"] * rate, r["share"] * rate)
    report("rate_component", l["conditional"] * share, r["conditional"] * share)
    assert np.isclose((r["restored"] - l["restored"])[0], rows[-1]["delta"] + rows[-2]["delta"])
    both = u.merge(v, on=["source", "seed", "item"], suffixes=("_l", "_r"))
    both = both[both.at1_l & both.at1_r]
    if len(both):

        def on_pair(suffix):
            q = both.rename(columns={k: k[:-2] for k in both if k.endswith(suffix)})
            return stats(q)["conditional"]

        report("both_open", on_pair("_l"), on_pair("_r"))
        rows[-1]["pairs"] = len(both)
pd.DataFrame(rows).to_csv(D / "opening.csv", index=False, float_format="%.9g")
