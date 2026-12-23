"""Retrospective KL-rank profile on all initially exact examples including retained answers."""

from inference import ci, labels, home, corpora, seeds, get
import numpy as np, pandas as pd, zipfile


def build():
    archive = zipfile.Path(home / "data" / "measurements.zip")
    rows = []
    for model, label in labels.items():
        for c in corpora:
            for s in seeds:
                key = ("m160" if model == 1160 else "p" + str(model)) + f"_{c}_{s}"
                a = get(archive / (key + "_initial.npz"))
                b = get(archive / (key + "_own.npz"))
                pre = a["ok"].all(1)
                old = a["old"].argmax(1)
                for step in (8, 32, 80):
                    kl = b[f"kl{step}"].astype(float)
                    order = np.argsort(-kl, axis=1, kind="stable")
                    assert np.array_equal(order[:, 0], kl.argmax(1))
                    share = np.take_along_axis(kl, order, axis=1) / kl.sum(1, keepdims=True)
                    assert np.allclose(share.sum(1), 1)
                    wrong = ~b[f"ok{step}"]
                    flip = np.take_along_axis(wrong, order, axis=1)
                    hard = wrong[np.arange(64), old]
                    for j in range(16):
                        rows.append(
                            dict(
                                model=label,
                                corpus=c,
                                seed=s,
                                dose=step,
                                rank=j + 1,
                                initial=int(pre.sum()),
                                all_share=share[:, j].mean(),
                                learned_mass=share[pre, j].sum(),
                                wrong=int(flip[pre, j].sum()),
                                old_hard=int(hard[pre].sum()),
                            )
                        )
    df = pd.DataFrame(rows)
    summary = []
    for (m, d), g in df.groupby(["model", "dose"]):
        n = g[g["rank"] == 1].groupby("seed").initial.sum()
        denom = n.replace(0, np.nan)
        p = g.pivot_table(index="seed", columns="rank", values="wrong", aggfunc="sum")
        old = g[g["rank"] == 1].groupby("seed").old_hard.sum()
        for rank, r in g.groupby("rank"):
            contrast = ci((p[1] - p[rank]) / denom, n)
            old_gap = ci((p[1] - old) / denom, n)
            summary.append(
                dict(
                    model=m,
                    dose=d,
                    rank=rank,
                    initial=n.sum(),
                    all_share=r.all_share.mean(),
                    initial_share=r.learned_mass.sum() / n.sum(),
                    new_errors=r.wrong.sum(),
                    error_rate=r.wrong.sum() / n.sum(),
                    old_hard_rate=old.sum() / n.sum(),
                    peak_gap=contrast["estimate"],
                    lo=contrast["lo"],
                    hi=contrast["hi"],
                    old_gap=old_gap["estimate"],
                    old_lo=old_gap["lo"],
                    old_hi=old_gap["hi"],
                )
            )
    result = pd.DataFrame(summary)
    check = pd.read_csv(home / "tables/where.csv").query('subset=="lost"')
    for code, label in labels.items():
        for d in [8, 32, 80]:
            v = check[(check.model == code) & (check.dose == d)]
            t = result[(result.model == label) & (result.dose == d)]
            assert v.misses.sum() == t.new_errors.sum()
            assert t.new_errors.iloc[0] == v.peak_flip.sum()
    result.to_csv(home / "concentration.csv", index=False, float_format="%.10g")
    print(
        "Verified all 16 ranks against teacher-forced error counts, including initially retained examples."
    )


if __name__ == "__main__":
    build()
