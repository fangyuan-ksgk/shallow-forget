"""Seed holdout, source holdout, selection controls and descriptive failure cases."""

from measure import *
from functools import lru_cache
import itertools, math


@lru_cache(None)
def counts(n):
    g = np.array(
        [np.bincount(i, minlength=n) for i in itertools.combinations_with_replacement(range(n), n)],
        float,
    )
    wt = np.array([math.factorial(n) / math.prod(math.factorial(int(t)) for t in v) / n**n for v in g])
    return g, wt


def ci(a, n):
    w, p = counts(len(n))
    den = w @ n
    idx = den > 0
    z = (w[idx] @ a) / den[idx]
    ii = z.argsort()
    acc = p[idx][ii].cumsum()
    return z[ii[np.searchsorted(acc, acc[-1] * np.array([0.025, 0.975]))]]


def agg(x):
    v = x.groupby(["method", "endpoint"])[["wins", "total"]].sum()
    return (v.wins / v.total).unstack()


def effects(data):
    out = []
    selections = []
    cross = []
    breaks = []
    for m, u in data.groupby("model"):
        dev = agg(u[u.seed <= 104])
        geo = pd.read_csv(D / "geometry.csv").query("model==@m").method.unique()
        last = "L06" if m == "p70" else "L12"
        mid = "L03" if m == "p70" else "L06"
        cand = {
            "raw": [k for k in geo if k.endswith("_raw") and k != "final_raw"],
            "final_projection": [k for k in geo if k.startswith("final_") and k != "final_raw"],
            "grid": list(geo),
            "projected": [k for k in geo if not k.endswith("_raw")],
        }
        if m == "m160":
            cand["followup"] = [
                k
                for k in dev.index
                if k.endswith(("no_input", "no_pos_span", "white_retrieve", "white_weight"))
                or k == "all_blocks"
            ]
        key = {k: dev.loc[c, "risk"].idxmax() for k, c in cand.items()}
        interest = set(
            list(key.values())
            + [
                mid + "_raw",
                last + "_raw",
                "final_raw",
                "final_whiten",
                "final_center",
                "final_slot",
                "final_remove1",
                "final_remove8",
                "final_standard",
                "NLL",
                "rare_B",
                "concat_mid_final",
                "first",
                "count8",
                "final_k32",
                "final_k16",
                "final_k4",
                "final_k1",
                "final_signed",
                "final_similarity",
                "final_support",
            ]
        )
        if m == "m160":
            interest.update(
                [
                    "final_white_retrieve",
                    "final_white_weight",
                    "final_no_input",
                    "final_no_pos_span",
                    "all_blocks",
                ]
            )
        for sample, x in [("dev", u[u.seed <= 104]), ("test", u[u.seed > 104]), ("all", u)]:
            a = agg(x)
            out.append(a.reset_index().assign(model=m, split=sample))
            if sample == "dev":
                continue
            for endpoint, w in x[x.method.isin(interest)].groupby("endpoint"):
                mat = w.pivot_table(index="seed", columns="method", values="wins", aggfunc="sum")
                den = w[w.method.eq("final_raw")].groupby("seed").total.sum().values
                for name in sorted(interest):
                    diff = (mat[name] - mat.final_raw).values
                    lo, hi = ci(diff, den)
                    selections.append(
                        dict(
                            model=m,
                            split=sample,
                            endpoint=endpoint,
                            method=name,
                            selected="+".join(k for k, v in key.items() if v == name) or "fixed",
                            den=den.sum(),
                            dev=dev.at[name, endpoint],
                            score=a.at[name, endpoint],
                            base=a.at["final_raw", endpoint],
                            gap=diff.sum() / den.sum(),
                            lo=lo,
                            hi=hi,
                            positive=(diff > 0).sum(),
                            negative=(diff < 0).sum(),
                        )
                    )
        for s in sources:
            train = agg(u[u.source != s])
            test = agg(u[u.source == s])
            for name, c in cand.items():
                best = train.loc[c, "risk"].idxmax()
                cross.append(
                    dict(
                        model=m,
                        source=s,
                        family=name,
                        method=best,
                        auc=test.at[best, "risk"],
                        baseline=test.at["final_raw", "risk"],
                        gap=test.at[best, "risk"] - test.at["final_raw", "risk"],
                    )
                )
            breaks.append(test.reset_index().assign(model=m, source=s))
    write(pd.concat(out), "scores")
    write(pd.concat(breaks), "sources")
    write(cross, "source_holdout")
    write(selections, "contrasts")


def failures():
    x = pd.read_csv(D / "survivors.csv.gz")
    x["support"] = np.select(
        [x.B_count == 0, x.final_same == 0, x.final_same == 8], ["absent", "outside8", "all8"], "partial"
    )
    x["group"] = np.select([x.final_prev == 0, x.final_prev == 8], ["none", "all"], "some")
    x["bin"] = pd.cut(
        x.final_score,
        [-np.inf, 0, 0.25, 0.5, 0.75, np.inf],
        labels=["zero", "0-.25", ".25-.5", ".5-.75", "above .75"],
    )
    out = []
    for section, g in [("all", x), ("first", x[x.slot == 1]), ("later", x[x.slot > 1])]:
        for field in ["bin", "support", "group"]:
            for k, z in g.groupby(field, observed=True):
                out.append(
                    dict(
                        section=section,
                        group=field,
                        level=str(k),
                        n=len(z),
                        failed=z.error.sum(),
                        rate=z.error.mean(),
                        same=z.final_same.mean(),
                        score=z.final_score.mean(),
                        slot_match=z.final_slot.mean() / 8,
                        previous=z.final_prev.mean() / 8,
                    )
                )
    write(out, "failure")
    # Keep one real error and one false alarm at a common position, matched by branch and target where possible.
    examples = []
    for t, g in x.groupby(["seed", "source", "branch", "slot"]):
        if g.error.nunique() != 2:
            continue
        a = g[g.error].nsmallest(1, "final_score").iloc[0]
        b = g[~g.error].nlargest(1, "final_score").iloc[0]
        examples.append(
            dict(
                seed=t[0],
                source=t[1],
                branch=t[2],
                slot=t[3],
                wrong_item=a["item"],
                correct_item=b["item"],
                wrong_score=a.final_score,
                correct_score=b.final_score,
                wrong_support=a.final_same,
                correct_support=b.final_same,
                inversion=b.final_score - a.final_score,
            )
        )
    write(pd.DataFrame(examples).sort_values("inversion", ascending=False), "examples")


if __name__ == "__main__":
    data = pd.read_csv(D / "blocks.csv.gz", keep_default_na=False)
    effects(data)
    failures()
    g = pd.read_csv(D / "geometry.csv")
    write(g.groupby(["model", "method"])[geom].mean().reset_index(), "geometry_means")
