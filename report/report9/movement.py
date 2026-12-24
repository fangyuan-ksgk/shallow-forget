"""Separate literal replacement from first-position error and KL shift."""

from analyze import ROOT, np, pd, interval


def transfer(data):
    x = data[
        data.learned
        & data.step.eq(32)
        & data.arm.isin(
            ["alias", "foreign", "exposed", "heldout", "fresh", "rotated", "conflict", "keep4"]
        )
    ].copy()
    rows = []
    for (m, k), g in x.groupby(["model", "arm"]):
        if g.q_hit.isna().any():
            continue
        for src, sel in [("all", g)] + list(g.groupby("source")):
            bad = sel.bad1.to_numpy()
            q = sel.q_hit.to_numpy().astype(bool)
            w = sel.w_hit.to_numpy().astype(bool)
            rows.append(
                dict(
                    model=m,
                    arm=k,
                    source=src,
                    n=len(sel),
                    p_miss=bad.sum(),
                    p_only=(~bad & ~q).sum(),
                    q_only=(bad & q).sum(),
                    both=(~bad & q).sum(),
                    neither=(bad & ~q).sum(),
                    w_only=(bad & w).sum(),
                    q_given_p_miss=q[bad].mean() if bad.any() else np.nan,
                    missed_at_both_given_p_miss=(~q[bad]).mean() if bad.any() else np.nan,
                )
            )
    pd.DataFrame(rows).to_csv(ROOT / "routing.csv", index=False, float_format="%.10g")


def replacements(data):
    x = data[data.learned & data.arm.isin(["conflict", "keep4"]) & data.diverge.gt(0)].copy()
    rows = []
    for (m, t, k), g in x.groupby(["model", "step", "arm"]):
        for q, h in [("all", g), ("first", g[g.diverge.eq(1)]), ("later", g[g.diverge.gt(1)])]:
            if not len(h):
                continue
            at = h["first"] == h.diverge
            swapped = at & h.adopt_div.eq(1)
            rows.append(
                dict(
                    model=m,
                    step=t,
                    arm=k,
                    subset=q,
                    n=len(h),
                    at_div=at.sum(),
                    adopted=swapped.sum(),
                    other_error=at.sum() - swapped.sum(),
                    adopted_if_error=swapped.sum() / at.sum() if at.sum() else np.nan,
                    preempted=((h["first"] > 0) & (h["first"] < h.diverge)).sum(),
                    peak_at_div=h.peak_at_div.mean(),
                )
            )
    pd.DataFrame(rows).to_csv(ROOT / "replacement.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    raw = pd.read_csv(ROOT / "items.csv.gz", low_memory=False)
    transfer(raw)
    replacements(raw)
