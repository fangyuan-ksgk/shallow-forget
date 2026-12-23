"""Transfer and equal-budget follow-up. Distinct A populations are never pooled."""

from inference import *


def compare_all():
    joint = read("joint")
    transfers = read("localization")
    spec = read("specificity")
    retention = read("retention")
    summaries = []
    detail = []
    transfer = []
    specific = []
    changes = []
    for (model, dose), base in joint.groupby(["model", "dose"]):
        for tag, df in [("own", base[base.branch == "own"]), ("cycle", base[base.branch != "own"])]:
            if not full(df[(df.rule == "peak") & (df.passes == 4)]):
                continue
            info = dict(model=labels[model], dose=dose, branch=tag)
            for passes, rows in df.groupby("passes"):
                arms = {}
                for k, g in rows.groupby("rule"):
                    if not full(g):
                        continue
                    if k.startswith(("rand", "equal")):
                        continue
                    arms[k] = g.set_index(["seed", "corpus"]).sort_index()
                for selector, prefix in [("random", "rand"), ("equal", "equal")]:
                    rr = rows[rows.rule.str.startswith(prefix)]
                    if len(rr) != 96:
                        continue
                    assert rr.groupby(["seed", "corpus"]).size().eq(3).all()
                    arms[selector] = rr.groupby(["seed", "corpus"]).mean(numeric_only=True)
                for k, a in arms.items():
                    vals = dict(**info, passes=passes, rule=k)
                    assert (a.known_lost == arms["peak"].known_lost).all()
                    for c in ["all"] + corpora:
                        q = a if c == "all" else a.xs(c, level="corpus")
                        summaries.append(
                            dict(
                                **vals,
                                domain=c,
                                examples=64 * len(q),
                                labels_per_group=passes * (1024 if k == "full" else 64),
                                **{
                                    m: q[m].mean()
                                    for m in [
                                        "a_exact",
                                        "a_token",
                                        "b_exact",
                                        "b_token",
                                        "v_exact",
                                        "v_token",
                                    ]
                                },
                                lost=q.known_lost.sum(),
                                recovered=q.restored.sum(),
                                recovery=(
                                    q.restored.sum() / q.known_lost.sum()
                                    if q.known_lost.sum()
                                    else np.nan
                                ),
                                newly_correct=q.new_exact.sum(),
                                no_longer_correct=q.cost.sum()
                            )
                        )
                    if k not in (
                        "peak",
                        "error",
                        "post",
                        "adaptive_peak",
                        "adaptive_post",
                        "adaptive_error",
                        "full",
                        "random",
                        "equal",
                        "diverse",
                    ):
                        continue
                    for control in ["random", "equal", "peak", "post", "adaptive_error", "full"]:
                        if control not in arms or k == control:
                            continue
                        for field in ["a_exact", "a_token", "b_token", "recovery"]:
                            if field == "recovery":
                                w = a.known_lost.groupby(level="seed").sum()
                                x = (a.restored - arms[control].restored).groupby(
                                    level="seed"
                                ).sum() / w.replace(0, np.nan)
                            else:
                                w = np.repeat(256, 8)
                                x = (a[field] - arms[control][field]).groupby(level="seed").mean()
                            detail.append(
                                dict(**vals, reference=control, metric=field, n=sum(w), **ci(x, w))
                            )
    for (model, dose), df in transfers[transfers.branch != "repeat"].groupby(["model", "dose"]):
        info = dict(model=labels[model], dose=dose)
        if len(df[df.rule == "icl"]) != 128:
            continue
        for (a, b, k), g in df.groupby(["corpus", "incoming", "rule"]):
            assert len(g) == g.seed.nunique() == 8
            transfer.append(
                dict(
                    **info,
                    old=a,
                    new=b,
                    rule=k,
                    examples=512,
                    hit=g.rate.mean(),
                    permutation=g.shuffle.mean(),
                    key=g.key.mean(),
                    nonkey=g.other.mean(),
                    mae=g.mae.mean()
                )
            )
        for k, g in spec[(spec.model == model) & (spec.dose == dose) & (spec.other != "repeat")].groupby(
            "rule"
        ):
            assert len(g) == 96
            specific.append(
                dict(
                    **info,
                    rule=k,
                    moved=g.moved.mean() / 64,
                    matched=g.matched.mean(),
                    crossed=g.crossed.mean(),
                    **ci(g.groupby("seed").gain.mean())
                )
            )
    archive = zipfile.Path(home / "data" / "measurements.zip")
    for x in archive.iterdir():
        if not x.name.endswith("_equal.npz"):
            continue
        model, c, s, b, dose, _ = x.name.split("_")
        z = get(x)
        for k in ["adaptive_post", "adaptive_peak", "adaptive_error"]:
            plan = z[k + "_plan"]
            uniq = (np.diff(np.sort(plan, axis=0), axis=0) != 0).sum(0) + 1
            changes.append(
                dict(
                    model={"p160": "160M", "m160": "160M + A", "p70": "70M"}[model],
                    dose=int(dose),
                    branch="own" if b == "own" else "cycle",
                    corpus=c,
                    seed=s,
                    rule=k,
                    unique=uniq.mean(),
                    one_slot=(uniq == 1).mean(),
                    changed=(plan[1:] != plan[:-1]).mean(),
                )
            )
    for name, rows in [
        ("replay", summaries),
        ("paired_replay", detail),
        ("matrix", transfer),
        ("domain_specificity", specific),
        ("refresh", changes),
    ]:
        if rows:
            pd.DataFrame(rows).to_csv(home / (name + ".csv"), index=False, float_format="%.10g")
    print(len(summaries), "replay summaries and", len(transfer), "transfer cells")


if __name__ == "__main__":
    compare_all()
