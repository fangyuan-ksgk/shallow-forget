"""Independent rank and endpoint checks. Needs the archived Report 4 measurements."""

from pathlib import Path
import io, zipfile
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
x = pd.read_csv(D / "peaks.csv.gz")
assert len(x) == 73728 and not x.tied_max.any()
keys = ["model", "source", "seed", "item", "branch", "step"]
assert not x.duplicated(keys).any()
tags = {"160M": "p160", "160M+A": "m160", "70M": "p70"}
with zipfile.ZipFile(D.parent / "report4/data/measurements.zip") as raw:
    for (model, src, seed, branch), group in x.groupby(["model", "source", "seed", "branch"]):
        with np.load(io.BytesIO(raw.read(f"{tags[model]}_{src}_{seed}_{branch}.npz"))) as d:
            for step, g in group.groupby("step"):
                g = g.sort_values("item")
                assert g.item.tolist() == list(range(64))
                k = d[f"kl{step}"].astype(float)
                rank = np.argsort(k, axis=1)
                assert (np.diff(np.take_along_axis(k, rank[:, -2:], axis=1), axis=1) > 0).all()
                assert np.array_equal(rank[:, -1] + 1, g.peak)
                assert np.allclose(k[:, 0] / k.sum(1), g.kl_share_first, rtol=1e-6, atol=1e-10)
                err = [next((i + 1 for i, ok in enumerate(z) if not ok), 0) for z in d[f"pred{step}"]]
                assert np.array_equal(err, g.first_error)
assert ((x.first_error > 0) & x.initially_exact == x.lost).all()
slots = pd.read_csv(D / "positions.csv")
for (m, t, c, s), g in slots.groupby(["model", "step", "cohort", "source"]):
    base = x[(x.model == m) & (x.step == t)]
    if s != "all":
        base = base[base.source == s]
    primary = base.query("branch=='own'")
    z = {
        "B1": primary,
        "B2": base.query("branch=='repeat'"),
        "cross": base.query("branch not in ['own','repeat']"),
        "lost": primary[primary.lost],
        "mastered": primary[primary.initially_exact],
    }[c]
    assert (g.n == len(z)).all() and len(g) == 16
    assert np.array_equal(g["count"], np.bincount(z.peak, minlength=17)[1:])
    assert np.allclose(g["count"] / len(z), g.rate)
main = x.query("model=='160M' & step==32")
a = main.query("branch=='own'")
cross = main.query("branch not in ['own','repeat']")
assert (len(a), a.initially_exact.sum(), a.lost.sum()) == (2048, 488, 475)
assert ((a.peak == 1).sum(), (cross.peak == 1).sum(), len(cross)) == (172, 2058, 6144)
lost = a[a.lost]
table = pd.crosstab(lost.first_error, lost.peak).reindex(
    index=range(1, 17), columns=range(1, 17), fill_value=0
)
assert (np.tril(table, -1).sum(), np.trace(table), np.triu(table, 1).sum()) == (7, 155, 313)
chance = sum(
    sum(
        z.first_error.value_counts()
        * z.peak.value_counts().reindex(z.first_error.value_counts().index, fill_value=0)
    )
    / len(z)
    for _, z in lost.groupby(["seed", "source"])
) / len(lost)
assert np.isclose(chance, 0.11401159)
assert len(lost.query("source=='cnn' & seed==102 & item==29 & first_error==1 & peak==12")) == 1
assert len(a.query("speaker_tag==1 & peak==5")) == 50
q = pd.read_csv(D / "paired.csv").query("metric=='p1' & group=='all' & source=='all'")
for row in q.itertuples():
    z = x[(x.model == row.model) & (x.step == row.step)]
    wide = z.assign(p1=(z.peak == 1)).pivot(
        index=["source", "seed", "item"], columns="branch", values="p1"
    )
    dif = wide.drop(columns=["own", "repeat"]).astype(float).mean(axis=1) - wide.own.astype(float)
    assert np.isclose(dif.mean(), row.gap) and row.positive == (dif.groupby("seed").mean() > 0).sum()
print(
    f"PASS | {len(x):,} maxima and first errors | {len(slots):,} cells | lost={len(lost)} | overlap={np.trace(table)/len(lost):.2%} | shuffled expectation={chance:.2%}"
)
