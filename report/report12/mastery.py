"""Before B, fixed-budget B and threshold B accuracy on identical cohorts."""

from pathlib import Path
import os, sys, zipfile, io
import numpy as np, pandas as pd
from analyze import weights, bounds

D = Path(__file__).resolve().parent
cache = Path(os.environ.get("DEPTH_DIR", D.parents[2] / "night/depth")) / "mastery_v2"


def read(f, name):
    with np.load(io.BytesIO(f.read(name))) as a:
        return dict(a)


def pathrow(a, b):
    return dict(
        A_count=int(a.all(1).sum()),
        B_count=int(b.all(1).sum()),
        n_A=len(a),
        n_B=len(b),
        A_tokens=int(a.sum()),
        B_tokens=int(b.sum()),
    )


def write(x, name):
    x.to_csv(D / name, index=False, float_format="%.10g")


def aggregate(raw, keys):
    cols = ["A_count", "B_count", "n_A", "n_B", "A_tokens", "B_tokens"]
    x = raw.groupby(keys, sort=False)[cols].sum().reset_index()
    for k in ["A", "B"]:
        x["acc_" + k] = x[k + "_count"] / x["n_" + k]
        x["tf_" + k] = x[k + "_tokens"] / (16 * x["n_" + k])
    return x


def pack():
    with zipfile.ZipFile(D / "outcomes.zip") as z:
        files = sorted(z.namelist())
    assert len(files) == 88 and all((cache / name).is_file() for name in files)
    with zipfile.ZipFile(D / "mastery.zip", "w", zipfile.ZIP_DEFLATED) as f:
        for name in files:
            f.write(cache / name, name)


def main(preview=False):
    checkpoints = []
    branches = []
    measures = []
    items = []
    with zipfile.ZipFile(D / "outcomes.zip") as raw, zipfile.ZipFile(
        D / ("outcomes.zip" if preview else "mastery.zip")
    ) as archive:
        if not preview:
            assert set(raw.namelist()) == set(archive.namelist()) and len(archive.namelist()) == 88
        for name in sorted(raw.namelist()):
            if preview and not (cache / name).exists():
                continue
            s, r, d = name[:-4].split("_")
            r = int(r)
            v = read(raw, name)
            u = dict(np.load(cache / name)) if preview else read(archive, name)
            g = dict(
                study="grid" if r <= 208 else "follow",
                source=s,
                seed=r,
                donor=d,
                arm="own" if s == d else "cross",
            )
            steps = u["steps"]
            aa, bb = u["a_path"], u["b_path"]
            assert np.array_equal(steps, np.arange(0, steps[-1] + 1, 8))
            assert (
                len(steps) > 5 and aa.shape == (len(steps), 16, 16) and bb.shape == (len(steps), 64, 16)
            )
            assert np.array_equal(aa[0], v["pre"]) and np.array_equal(u["pre"], v["pre"])
            assert np.array_equal(aa[4], v["ok32"]) and np.array_equal(bb[4], v["before_B"])
            assert np.array_equal(aa[1], v["ok8"])
            bcorrect = bb.all(2).sum(1)
            assert (bcorrect[:-1] < 58).all() and bcorrect[-1] >= 58
            for t, a, b in zip(steps, aa, bb):
                checkpoints.append(dict(**g, step=t, **pathrow(a, b)))
            branches.append(
                dict(
                    **g,
                    steps=steps[-1],
                    A_pre=aa[0].all(1).sum(),
                    B_pre=bcorrect[0],
                    A_32=aa[4].all(1).sum(),
                    B_32=bcorrect[4],
                    A_end=aa[-1].all(1).sum(),
                    B_end=bcorrect[-1],
                    B_previous=bcorrect[-2]
                )
            )
            for cohort, sel in [("all", np.ones(16, bool)), ("learned", aa[0].all(1))]:

                def log(endpoint, method, a, b, tf=True):
                    m = pathrow(a[sel], b)
                    if not tf:
                        m["A_tokens"] = np.nan
                    measures.append(dict(**g, cohort=cohort, endpoint=endpoint, method=method, **m))

                log("pre", "none", aa[0], bb[0])
                for endpoint, idx, z, tag in [("step32", 4, v, "32"), ("mastery", -1, u, "")]:
                    ok = aa[idx]
                    before = bb[idx]
                    free = z["free" + tag]
                    cue = z["cue" + tag]
                    fixed = np.where(free[:, :1], free, cue)
                    assert np.array_equal(ok.all(1), free.all(1))
                    assert np.array_equal(fixed.all(1), ok[:, 1:].all(1))
                    assert np.array_equal(cue.all(1), (~ok).sum(1) <= 1)
                    log(endpoint, "none", ok, before)
                    log(endpoint, "slot1", fixed, before, False)
                    log(endpoint, "error", cue, before, False)
                    log(endpoint, "every", np.ones_like(ok), before, False)
                    for m in ["key", "random", "dense"] + (["first"] if idx == -1 else []):
                        log(endpoint, m, z[m], z[m + "_B"], idx == -1)
                    if cohort == "learned":
                        for i in np.flatnonzero(sel):
                            items.append(
                                dict(
                                    **g,
                                    endpoint=endpoint,
                                    item=i,
                                    lost=not ok[i].all(),
                                    at1=not ok[i, 0],
                                    errors=(~free[i]).sum(),
                                    edits=(~ok[i]).sum(),
                                    after_fixed=(~fixed[i]).sum(),
                                    after_error=(~cue[i]).sum(),
                                    fixed_ok=fixed[i].all(),
                                    cue_ok=cue[i].all()
                                )
                            )
    df = pd.DataFrame(branches)
    if preview:
        print(
            df.groupby(["study", "arm"])
            .agg({"steps": ["size", "min", "median", "max"], "A_end": "sum", "B_end": "mean"})
            .to_string()
        )
        return
    assert len(df.query("study=='grid'")) == 72
    write(df, "mastery_branches.csv")
    path = pd.DataFrame(checkpoints)
    write(path, "mastery_trace.csv")
    counts = df.groupby(["study", "arm"]).size().rename("branches")
    common = aggregate(path, ["study", "arm", "step"]).join(counts, on=["study", "arm"])
    common = common[common.n_B == 64 * common.branches]
    write(common.sort_values(["study", "arm", "step"]), "fixed_steps.csv")
    raw = pd.DataFrame(measures)
    data = aggregate(raw, ["study", "arm", "cohort", "endpoint", "method"])
    missing = (data.endpoint != "pre") & (
        (data.method.isin(["slot1", "error", "every"]))
        | ((data.endpoint == "step32") & (data.method != "none"))
    )
    data.loc[missing, ["tf_A", "A_tokens"]] = np.nan
    write(data, "before_after.csv")
    # Verify the pre-existing 32-step estimates without rounding.
    old = pd.read_csv(D / "accuracy.csv")
    cols = ["study", "arm", "cohort", "method"]
    q = data[data.endpoint == "step32"].merge(
        old.rename(columns={"group": "cohort"}), on=cols, validate="one_to_one"
    )
    assert len(q) == 56
    for k in ["A", "B"]:
        assert np.array_equal(q[k + "_count"], q["correct_" + k])
        assert np.array_equal(q["n_" + k + "_x"], q["n_" + k + "_y"])
    write(
        aggregate(raw[raw.cohort == "all"], ["study", "source", "donor", "endpoint", "method"]),
        "by_source.csv",
    )
    it = pd.DataFrame(items)
    write(it, "mastery_items.csv")
    paired(raw, it, df)


def paired(raw, it, df):
    c, w = weights(8)
    rows = []

    def add(study, endpoint, metric, g, num, den):
        estimates = []
        for arm in ["own", "cross"]:
            v = g[g.arm == arm].groupby("seed")[[num, den]].sum().sort_index()
            assert len(v) == 8
            a, b = v[num].values, v[den].values
            with np.errstate(invalid="ignore", divide="ignore"):
                estimates.append(np.r_[a.sum() / b.sum(), (c @ a) / (c @ b)])
        l, r = estimates
        lo, hi = bounds((r - l)[1:], w)
        rows.append(
            dict(
                study=study,
                endpoint=endpoint,
                metric=metric,
                same=l[0],
                cross=r[0],
                difference=r[0] - l[0],
                low=lo,
                high=hi,
            )
        )

    for (study, endpoint), g in raw[(raw.cohort == "all") & (raw.method == "none")].groupby(
        ["study", "endpoint"]
    ):
        for f in ["A", "B"]:
            add(study, endpoint, "exact_" + f, g, f + "_count", "n_" + f)
            add(study, endpoint, "tf_" + f, g.assign(nt=g["n_" + f] * 16), f + "_tokens", "nt")
    for study, g in df.groupby("study"):
        add(study, "mastery", "mean_steps", g.assign(n=1), "steps", "n")
    for (study, endpoint), g in it.groupby(["study", "endpoint"]):
        g = g.assign(n=1, total=16)
        add(study, endpoint, "free_error", g, "errors", "total")
        add(study, endpoint, "at1", g, "at1", "n")
        add(study, endpoint, "edits", g, "edits", "n")
        for k, m in [("fixed", "fixed_ok"), ("error", "cue_ok")]:
            g["saved"] = g.errors - g["after_" + k]
            g["rescued"] = g.lost & g[m]
            add(study, endpoint, "fraction_" + k, g, "saved", "errors")
            add(study, endpoint, "rescue_" + k, g, "rescued", "lost")
    write(pd.DataFrame(rows), "mastery_contrasts.csv")


if __name__ == "__main__":
    if "--pack" in sys.argv:
        pack()
    main("--preview" in sys.argv)
